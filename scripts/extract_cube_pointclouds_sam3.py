#!/usr/bin/env python3
"""
保存済み RGB + depth ペアから、各フレームで SAM3 クリックによりキューブ領域の
点群を抽出するスクリプト (Phase 2)

入力:
  output/images_with_depth/cam{0,1}/color_<ts>.png
  output/images_with_depth/cam{0,1}/depth_<ts>.png  (16bit mm)
  output/images_with_depth/cam{0,1}/camera_info.json

出力 (各フレーム):
  output/cube_data/frame_<ts>.npz
    - rvec0, tvec0, rvec1, tvec1         # ChArUco PnP 結果 (cube→cam)
    - cloud0 (N,3), cloud1 (M,3)         # cam frame 上の xyz (meters)
    - color_pc0 (N,3), color_pc1 (M,3)   # BGR uint8
    - mask0, mask1                       # (H,W) uint8
  output/cube_data/index.json            # 有効フレーム一覧
  output/cube_data/debug/frame_<ts>.png  # デバッグ可視化

操作:
  左クリック = 前景  /  右クリック = 背景  /  r = マスクリセット
  s = 保存して次へ  /  n = スキップ (保存せず次へ)  /  q = 終了

SAM3 は別プロセスで実行 (CUDA × cv2 Qt 衝突回避)。

Usage:
  conda activate ffs
  python3 extract_cube_pointclouds_sam3.py
  python3 extract_cube_pointclouds_sam3.py --input_dir ... --output_dir ...
"""
import os
import sys
import argparse
import json
from pathlib import Path
import multiprocessing as mp
import numpy as np


# ─── SAM3 ワーカープロセス (CUDA 使用、cv2 なし) ───

def sam3_worker(request_queue, response_queue, token, device):
    if token:
        os.environ['HF_TOKEN'] = token

    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    from PIL import Image as PILImage
    import torch

    print("[SAM3 worker] Loading model...", flush=True)
    model = build_sam3_image_model(device=device, load_from_HF=True,
                                   enable_segmentation=True, enable_inst_interactivity=True)
    processor = Sam3Processor(model)
    print("[SAM3 worker] Ready", flush=True)

    cached_state = {}  # key -> processor state

    while True:
        try:
            req = request_queue.get()
            if req is None:
                break

            key = req['key']    # (frame_id, cam_tag)
            rgb = req['rgb']
            clicks = req['clicks']
            labels = req['labels']

            if req.get('new_image', False) or key not in cached_state:
                pil = PILImage.fromarray(rgb)
                with torch.inference_mode():
                    cached_state[key] = processor.set_image(pil)

            if len(clicks) == 0:
                response_queue.put({'key': key, 'mask': None})
                continue

            with torch.inference_mode():
                masks, scores, _ = model.predict_inst(
                    cached_state[key],
                    point_coords=np.array(clicks, dtype=np.float32),
                    point_labels=np.array(labels, dtype=np.int32),
                    multimask_output=True,
                )
            best = masks[np.argmax(scores)].astype(np.uint8)
            response_queue.put({
                'key': key,
                'mask': best,
                'score': float(np.max(scores)),
                'n_pixels': int(np.sum(best)),
            })
        except Exception as e:
            print(f"[SAM3 worker] error: {e}", flush=True)
            response_queue.put({'key': req.get('key', '?'), 'mask': None})


# ─── ChArUco キューブ PnP (process_charuco_cube_pose.py から流用) ───

SQUARES_X = 4
SQUARES_Y = 4
SQUARE_SIZE = 15
MARKER_SIZE = 11


def load_camera_info(path):
    with open(path, 'r') as f:
        info = json.load(f)
    c = info['intrinsics']['color']
    K = np.array([[c['fx'], 0, c['ppx']],
                  [0, c['fy'], c['ppy']],
                  [0, 0, 1]], dtype=np.float64)
    D = np.array(c['coeffs'], dtype=np.float64)
    return K, D, info


def _build_global_marker_lookup(model):
    """全 face の marker corners_3d をマーカ ID → corners_3d の flat dict にまとめる"""
    lookup = {}
    for fid, fd in model['faces'].items():
        for mid, md in fd['markers'].items():
            lookup[mid] = np.array(md['corners_3d'])
    return lookup


_GLOBAL_MARKER_CACHE = {}


def detect_and_pnp_charuco(img_bgr, K, D, model, aruco_dict, cv2):
    """全 face のマーカーをまとめて PnP (face 多数決しない)"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    det = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return None

    # global lookup (キャッシュ)
    mid_key = id(model)
    if mid_key not in _GLOBAL_MARKER_CACHE:
        _GLOBAL_MARKER_CACHE[mid_key] = _build_global_marker_lookup(model)
    glookup = _GLOBAL_MARKER_CACHE[mid_key]

    # 全マーカーの 3D/2D 対応を集める (face 問わず)
    obj_pts, img_pts = [], []
    face_ids_seen = set()
    for i, mid in enumerate(ids.flatten()):
        s = str(mid)
        if s in glookup:
            obj_pts.append(glookup[s])
            img_pts.append(corners[i][0])
            if s in model['marker_id_mapping']:
                face_ids_seen.add(model['marker_id_mapping'][s]['face_id'])
    if len(obj_pts) < 2:
        return None

    obj_pts = np.vstack(obj_pts).astype(np.float32)
    img_pts = np.vstack(img_pts).astype(np.float32)
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, D)
    if not ok:
        return None
    return {
        'rvec': rvec.flatten(),
        'tvec': tvec.flatten(),
        'face_id': int(min(face_ids_seen)) if face_ids_seen else -1,
        'face_ids': sorted(face_ids_seen),
        'num_markers': int(len(ids)),
        'corners': corners,
        'ids': ids,
    }


def backproject_cloud(depth_m, mask, color_bgr, K):
    """mask 領域の depth → 3D 点群 (cam frame)"""
    h_d, w_d = depth_m.shape[:2]
    h_c, w_c = color_bgr.shape[:2]
    # color と depth の解像度が違う場合は mask/color を depth に合わせる
    if (h_c, w_c) != (h_d, w_d):
        import cv2
        mask = cv2.resize(mask.astype(np.uint8), (w_d, h_d), interpolation=cv2.INTER_NEAREST)
        color_resized = cv2.resize(color_bgr, (w_d, h_d))
    else:
        color_resized = color_bgr
        mask = mask.astype(np.uint8)

    valid = (mask > 0) & np.isfinite(depth_m) & (depth_m > 0.03)
    ys, xs = np.where(valid)
    d = depth_m[valid]
    if d.size == 0:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)

    x = (xs - K[0, 2]) * d / K[0, 0]
    y = (ys - K[1, 2]) * d / K[1, 1]
    xyz = np.stack([x, y, d], axis=1).astype(np.float32)
    col = color_resized[ys, xs]  # BGR uint8
    return xyz, col


def statistical_outlier_removal(xyz, color, k=20, std_factor=1.5):
    if xyz.shape[0] <= k + 1:
        return xyz, color
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return xyz, color
    tree = cKDTree(xyz)
    dists, _ = tree.query(xyz, k=k + 1)
    mean_dists = dists[:, 1:].mean(axis=1)
    mu, sigma = float(np.mean(mean_dists)), float(np.std(mean_dists))
    keep = mean_dists <= mu + std_factor * sigma
    return xyz[keep], color[keep]


# ─── メイン ───

def main():
    ap = argparse.ArgumentParser()
    script_dir = Path(os.path.dirname(os.path.abspath(__file__)))
    pkg_dir = script_dir.parent
    ap.add_argument('--input_dir', type=str,
                    default=str(pkg_dir / 'output' / 'images_with_depth'))
    ap.add_argument('--output_dir', type=str,
                    default=str(pkg_dir / 'output' / 'cube_data'))
    ap.add_argument('--model', type=str,
                    default=str(pkg_dir / 'data' / 'charuco_cube_3d_model_complete_mini.json'))
    ap.add_argument('--token', default=os.environ.get('HF_TOKEN'))
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--max_range', type=float, default=0.5,
                    help='点群保持する最大半径 m (0で無効)')
    ap.add_argument('--sor_k', type=int, default=20)
    ap.add_argument('--sor_std', type=float, default=1.5)
    ap.add_argument('--require_charuco', action='store_true',
                    help='ChArUco PnP 両成功フレームのみ処理 (default true, False で 2D 失敗でも処理)')
    ap.set_defaults(require_charuco=True)
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    debug_dir = output_dir / 'debug'
    output_dir.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    # SAM3 worker を先に起動 (cv2 import 前)
    req_q = mp.Queue()
    res_q = mp.Queue()
    worker = mp.Process(target=sam3_worker,
                        args=(req_q, res_q, args.token, args.device), daemon=True)
    worker.start()

    import cv2

    # ChArUco 設定
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    with open(args.model) as f:
        charuco_model = json.load(f)
    print(f"ChArUco model loaded: board_size={charuco_model['board_size_m']*1000:.1f} mm")

    # camera_info
    K0, D0, info0 = load_camera_info(input_dir / 'cam0' / 'camera_info.json')
    K1, D1, info1 = load_camera_info(input_dir / 'cam1' / 'camera_info.json')
    cam0_name = info0.get('camera_name', 'cam0')
    cam1_name = info1.get('camera_name', 'cam1')
    print(f"cam0={cam0_name}, cam1={cam1_name}")

    # フレーム一覧
    timestamps = sorted(p.stem.replace('color_', '')
                        for p in (input_dir / 'cam0').glob('color_*.png'))
    print(f"Found {len(timestamps)} frames")
    if not timestamps:
        print("No frames to process")
        return

    # 状態: 各フレームでカメラ0/1独立にクリック記録
    index_entries = []
    saved_count = 0
    skipped_count = 0

    for fi, ts in enumerate(timestamps):
        c0_path = input_dir / 'cam0' / f'color_{ts}.png'
        c1_path = input_dir / 'cam1' / f'color_{ts}.png'
        d0_path = input_dir / 'cam0' / f'depth_{ts}.png'
        d1_path = input_dir / 'cam1' / f'depth_{ts}.png'

        if not (c1_path.exists() and d0_path.exists() and d1_path.exists()):
            print(f"[{fi+1}/{len(timestamps)}] {ts} skip (missing counterpart)")
            skipped_count += 1
            continue

        color0 = cv2.imread(str(c0_path))
        color1 = cv2.imread(str(c1_path))
        depth0_mm = cv2.imread(str(d0_path), cv2.IMREAD_UNCHANGED)
        depth1_mm = cv2.imread(str(d1_path), cv2.IMREAD_UNCHANGED)
        if any(x is None for x in [color0, color1, depth0_mm, depth1_mm]):
            print(f"[{fi+1}/{len(timestamps)}] {ts} skip (load error)")
            skipped_count += 1
            continue
        depth0 = depth0_mm.astype(np.float32) / 1000.0
        depth1 = depth1_mm.astype(np.float32) / 1000.0

        # ChArUco PnP
        pnp0 = detect_and_pnp_charuco(color0, K0, D0, charuco_model, aruco_dict, cv2)
        pnp1 = detect_and_pnp_charuco(color1, K1, D1, charuco_model, aruco_dict, cv2)
        if args.require_charuco and (pnp0 is None or pnp1 is None):
            print(f"[{fi+1}/{len(timestamps)}] {ts} skip (ChArUco PnP failed: cam0={pnp0 is not None}, cam1={pnp1 is not None})")
            skipped_count += 1
            continue

        # インタラクティブ SAM3
        state = {
            'cam0': {'clicks': [], 'labels': [], 'mask': None, 'pending': False, 'new_image': True,
                     'rgb': cv2.cvtColor(color0, cv2.COLOR_BGR2RGB)},
            'cam1': {'clicks': [], 'labels': [], 'mask': None, 'pending': False, 'new_image': True,
                     'rgb': cv2.cvtColor(color1, cv2.COLOR_BGR2RGB)},
        }
        win0 = f'cam0 [{cam0_name}] frame {fi+1}/{len(timestamps)}  L=fg R=bg r=reset  s=save n=skip q=quit'
        win1 = f'cam1 [{cam1_name}] frame {fi+1}/{len(timestamps)}'
        cv2.namedWindow(win0, cv2.WINDOW_AUTOSIZE)
        cv2.namedWindow(win1, cv2.WINDOW_AUTOSIZE)

        def send_req(cam_tag):
            s = state[cam_tag]
            if s['pending']:
                return
            req_q.put({
                'key': (ts, cam_tag),
                'rgb': s['rgb'],
                'clicks': list(s['clicks']),
                'labels': list(s['labels']),
                'new_image': s['new_image'],
            })
            s['pending'] = True
            s['new_image'] = False

        def make_mouse_cb(cam_tag):
            def cb(event, x, y, flags, param):
                if event == cv2.EVENT_LBUTTONDOWN:
                    state[cam_tag]['clicks'].append([x, y])
                    state[cam_tag]['labels'].append(1)
                    send_req(cam_tag)
                elif event == cv2.EVENT_RBUTTONDOWN:
                    state[cam_tag]['clicks'].append([x, y])
                    state[cam_tag]['labels'].append(0)
                    send_req(cam_tag)
            return cb
        cv2.setMouseCallback(win0, make_mouse_cb('cam0'))
        cv2.setMouseCallback(win1, make_mouse_cb('cam1'))

        def check_responses():
            while not res_q.empty():
                res = res_q.get_nowait()
                key = res['key']
                if not isinstance(key, tuple) or len(key) != 2:
                    continue
                rts, cam_tag = key
                if rts != ts or cam_tag not in state:
                    continue
                state[cam_tag]['mask'] = res['mask']
                state[cam_tag]['pending'] = False
                if res['mask'] is not None:
                    print(f"  [{cam_tag}] segmented: {res['n_pixels']} px, score={res.get('score', 0):.3f}")

        def render(cam_tag, base, pnp):
            disp = base.copy()
            s = state[cam_tag]
            if s['mask'] is not None and s['mask'].shape == base.shape[:2]:
                m = s['mask'].astype(bool)
                disp[m] = (disp[m] * 0.5 + np.array([0, 200, 0]) * 0.5).astype(np.uint8)
            for (px, py), lb in zip(s['clicks'], s['labels']):
                c = (0, 255, 0) if lb == 1 else (0, 0, 255)
                cv2.circle(disp, (px, py), 6, c, -1)
                cv2.circle(disp, (px, py), 8, (255, 255, 255), 2)
            if pnp is not None:
                cv2.aruco.drawDetectedMarkers(disp, pnp['corners'], pnp['ids'])
                cv2.drawFrameAxes(disp, K0 if cam_tag == 'cam0' else K1,
                                  D0 if cam_tag == 'cam0' else D1,
                                  pnp['rvec'].reshape(3, 1), pnp['tvec'].reshape(3, 1), 0.05)
                cv2.putText(disp, f"face={pnp['face_id']} markers={pnp['num_markers']}",
                            (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            else:
                cv2.putText(disp, "ChArUco FAILED", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.putText(disp, f"{cam_tag} n_click={len(s['clicks'])}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            return disp

        action = None  # 's', 'n', 'q'
        while action is None:
            check_responses()
            cv2.imshow(win0, render('cam0', color0, pnp0))
            cv2.imshow(win1, render('cam1', color1, pnp1))
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                action = 'q'
            elif key == ord('s'):
                if state['cam0']['mask'] is None or state['cam1']['mask'] is None:
                    print("  ! 両カメラでマスクが必要です (クリックしてください)")
                    continue
                action = 's'
            elif key == ord('n'):
                action = 'n'
            elif key == ord('r'):
                for t_ in ('cam0', 'cam1'):
                    state[t_]['clicks'].clear()
                    state[t_]['labels'].clear()
                    state[t_]['mask'] = None
                    state[t_]['new_image'] = True
                print("  reset masks")

        cv2.destroyWindow(win0)
        cv2.destroyWindow(win1)

        if action == 'q':
            print("  quit")
            break
        if action == 'n':
            print(f"[{fi+1}/{len(timestamps)}] {ts} user-skipped")
            skipped_count += 1
            continue

        # action == 's' → 保存
        mask0 = state['cam0']['mask']
        mask1 = state['cam1']['mask']
        xyz0, col0 = backproject_cloud(depth0, mask0, color0, K0)
        xyz1, col1 = backproject_cloud(depth1, mask1, color1, K1)

        # max_range フィルタ
        if args.max_range > 0:
            r0 = np.linalg.norm(xyz0, axis=1)
            r1 = np.linalg.norm(xyz1, axis=1)
            xyz0, col0 = xyz0[r0 <= args.max_range], col0[r0 <= args.max_range]
            xyz1, col1 = xyz1[r1 <= args.max_range], col1[r1 <= args.max_range]

        xyz0, col0 = statistical_outlier_removal(xyz0, col0, args.sor_k, args.sor_std)
        xyz1, col1 = statistical_outlier_removal(xyz1, col1, args.sor_k, args.sor_std)

        if xyz0.shape[0] < 10 or xyz1.shape[0] < 10:
            print(f"  ! 点群が少なすぎ (cam0={xyz0.shape[0]}, cam1={xyz1.shape[0]}) → skip")
            skipped_count += 1
            continue

        np.savez(str(output_dir / f'frame_{ts}.npz'),
                 rvec0=pnp0['rvec'], tvec0=pnp0['tvec'],
                 rvec1=pnp1['rvec'], tvec1=pnp1['tvec'],
                 face_id0=pnp0['face_id'], face_id1=pnp1['face_id'],
                 cloud0=xyz0, cloud1=xyz1,
                 color_pc0=col0, color_pc1=col1,
                 mask0=mask0, mask1=mask1,
                 K0=K0, K1=K1, D0=D0, D1=D1)

        # debug 可視化
        dbg0 = render('cam0', color0, pnp0)
        dbg1 = render('cam1', color1, pnp1)
        h0, h1 = dbg0.shape[0], dbg1.shape[0]
        h = max(h0, h1)
        if h0 < h:
            dbg0 = cv2.copyMakeBorder(dbg0, 0, h - h0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        if h1 < h:
            dbg1 = cv2.copyMakeBorder(dbg1, 0, h - h1, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        cv2.imwrite(str(debug_dir / f'frame_{ts}.png'), np.hstack([dbg0, dbg1]))

        index_entries.append({
            'timestamp': ts,
            'n_cloud0': int(xyz0.shape[0]),
            'n_cloud1': int(xyz1.shape[0]),
            'face_id0': int(pnp0['face_id']),
            'face_id1': int(pnp1['face_id']),
        })
        saved_count += 1
        print(f"[{fi+1}/{len(timestamps)}] {ts} saved (cloud: {xyz0.shape[0]}/{xyz1.shape[0]})")

    # index.json
    with open(output_dir / 'index.json', 'w') as f:
        json.dump({
            'cam0_name': cam0_name,
            'cam1_name': cam1_name,
            'frames': index_entries,
            'total': len(index_entries),
        }, f, indent=2)

    print("=" * 60)
    print(f"Saved: {saved_count}, Skipped: {skipped_count}")
    print(f"Output: {output_dir}")

    req_q.put(None)
    worker.join(timeout=3)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
