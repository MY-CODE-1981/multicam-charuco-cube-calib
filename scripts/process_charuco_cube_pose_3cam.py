#!/usr/bin/env python3
"""
3 カメラ版 ChArUco キューブ PnP 姿勢推定。

入力レイアウト (capture_3cam_d405_with_ffs_depth.py の出力):
    <input_dir>/<timestamp>/
        cam0/color.png    intrinsics.json
        cam1/color.png    intrinsics.json
        cam2/color.png    intrinsics.json

各フレームで各カメラの Charuco キューブ面を検出し PnP → rvec, tvec (cube→camera)。
全ペア (0-1, 0-2, 1-2) の相対姿勢も算出して保存。

Usage:
    python process_charuco_cube_pose_3cam.py \
        --input_dir <capture_root> --output_dir <output>
"""
import os, json, argparse
from pathlib import Path
import cv2
import numpy as np

SQUARES_X = 5
SQUARES_Y = 5
SQUARE_SIZE = 35  # mm
MARKER_SIZE = 26  # mm
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)

SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PKG_DIR = SCRIPT_DIR.parent
DEFAULT_MODEL_PATH = PKG_DIR / 'data' / 'charuco_cube_200mm' / 'charuco_cube_3d_model_200mm.json'


def load_K_D_from_intrinsics(path):
    with open(path) as f:
        info = json.load(f)
    c = info.get('intrinsics', {}).get('color', info.get('color'))
    K = np.array([[c['fx'], 0, c['ppx']],
                  [0, c['fy'], c['ppy']],
                  [0, 0, 1]], dtype=np.float64)
    D = np.array(c.get('coeffs', []), dtype=np.float64)
    return K, D


def detect_face_markers(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(ARUCO_DICT, params)
    corners, ids, _ = detector.detectMarkers(gray)
    return corners, ids


def marker_face_candidates(model, marker_id):
    """Return candidate face ids for a marker id.

    The 75mm mini model uses globally unique marker ids. The 200mm Calib.io
    cube reuses a few marker ids across adjacent face-id ranges, so its mapping
    stores multiple candidate faces for those ids.
    """
    mapping = model.get('marker_id_mapping', {}).get(str(marker_id))
    if mapping is None:
        return []
    if isinstance(mapping, list):
        return [int(m['face_id']) for m in mapping]
    return [int(mapping['face_id'])]


def determine_face(marker_ids, model):
    if marker_ids is None or len(marker_ids) == 0:
        return None
    face_scores = {}
    for mid in marker_ids.flatten():
        for fid in marker_face_candidates(model, mid):
            face_scores[fid] = face_scores.get(fid, 0) + 1
    if not face_scores:
        return None
    return max(face_scores.items(), key=lambda x: x[1])[0]


def pnp_from_markers(marker_corners, marker_ids, face_id, K, D, model):
    face = model['faces'][str(face_id)]['markers']
    obj_pts, img_pts = [], []
    for i, mid in enumerate(marker_ids.flatten()):
        mid_str = str(mid)
        if mid_str in face:
            obj_pts.append(np.array(face[mid_str]['corners_3d'], dtype=np.float64))
            img_pts.append(marker_corners[i][0].astype(np.float64))
    if len(obj_pts) < 1:
        return None
    ok, rvec, tvec = cv2.solvePnP(np.vstack(obj_pts).astype(np.float32),
                                  np.vstack(img_pts).astype(np.float32), K, D)
    return (rvec, tvec) if ok else None


def relative_pose(rvec_a, tvec_a, rvec_b, tvec_b):
    """cube->camA = (Ra, ta), cube->camB = (Rb, tb)
    P_B = R_AB @ P_A + t_AB なので:
        R_AB = Rb @ Ra^T
        t_AB = tb - R_AB @ ta
    baseline: |cam_A_pos - cam_B_pos| = |(-Ra^T @ ta) - (-Rb^T @ tb)|
    """
    Ra, _ = cv2.Rodrigues(rvec_a)
    Rb, _ = cv2.Rodrigues(rvec_b)
    R_AB = Rb @ Ra.T
    t_AB = tvec_b - R_AB @ tvec_a
    pos_a = -Ra.T @ tvec_a
    pos_b = -Rb.T @ tvec_b
    baseline = float(np.linalg.norm(pos_a - pos_b))
    return R_AB, t_AB.flatten(), baseline


def process_one_cam(img_path, K, D, model):
    img = cv2.imread(str(img_path))
    if img is None:
        return None, None
    corners, ids = detect_face_markers(img)
    face = determine_face(ids, model)
    if face is None:
        return img, {'success': False, 'reason': 'no_markers_or_face'}
    res = pnp_from_markers(corners, ids, face, K, D, model)
    if res is None:
        return img, {'success': False, 'reason': 'pnp_failed',
                     'face_id': int(face), 'num_markers': int(len(ids))}
    rvec, tvec = res
    R, _ = cv2.Rodrigues(rvec)
    vis = img.copy()
    cv2.aruco.drawDetectedMarkers(vis, corners, ids)
    cv2.drawFrameAxes(vis, K, D, rvec, tvec, 0.05)
    return vis, {
        'success': True,
        'face_id': int(face),
        'num_markers': int(len(ids)),
        'rvec': rvec.flatten().tolist(),
        'tvec': tvec.flatten().tolist(),
        'camera_position_in_cube': (-R.T @ tvec).flatten().tolist(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input_dir', required=True,
                   help='capture root (contains <ts>/cam{0,1,2}/color.png)')
    p.add_argument('--output_dir', required=True,
                   help='output root for per-frame JSON + combined vis')
    p.add_argument('--model', default=str(DEFAULT_MODEL_PATH))
    args = p.parse_args()

    with open(args.model) as f:
        model = json.load(f)
    print(f"Cube model: board_size={model['board_size_m']*1000:.1f}mm")

    in_root = Path(args.input_dir)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    frame_dirs = sorted(d for d in in_root.iterdir() if d.is_dir())
    print(f"Found {len(frame_dirs)} frames in {in_root}")

    all_results = []
    n_all3, n_pair, n_none = 0, 0, 0

    for fdir in frame_dirs:
        ts = fdir.name
        per_cam = {}
        imgs_vis = []
        any_success = False
        all_success = True

        Ks, Ds = {}, {}
        for i in range(3):
            info = fdir / f'cam{i}' / 'intrinsics.json'
            if not info.exists():
                all_success = False
                continue
            Ks[i], Ds[i] = load_K_D_from_intrinsics(info)

        for i in range(3):
            img_path = fdir / f'cam{i}' / 'color.png'
            if not img_path.exists() or i not in Ks:
                per_cam[f'cam{i}'] = {'success': False, 'reason': 'missing'}
                all_success = False
                imgs_vis.append(None)
                continue
            vis, res = process_one_cam(img_path, Ks[i], Ds[i], model)
            per_cam[f'cam{i}'] = res
            imgs_vis.append(vis)
            if res is None or not res.get('success'):
                all_success = False
            else:
                any_success = True

        # 相対姿勢: 成功した全ペア
        pairs = {}
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            ra = per_cam[f'cam{a}']; rb = per_cam[f'cam{b}']
            if not (ra.get('success') and rb.get('success')):
                continue
            rvec_a = np.array(ra['rvec']).reshape(3, 1)
            tvec_a = np.array(ra['tvec']).reshape(3, 1)
            rvec_b = np.array(rb['rvec']).reshape(3, 1)
            tvec_b = np.array(rb['tvec']).reshape(3, 1)
            R_AB, t_AB, baseline = relative_pose(rvec_a, tvec_a, rvec_b, tvec_b)
            pairs[f'{a}_{b}'] = {
                'R': R_AB.tolist(),
                't': t_AB.tolist(),
                'baseline_m': baseline,
                'baseline_mm': baseline * 1000,
            }

        if len(pairs) == 3:
            n_all3 += 1
        elif len(pairs) > 0:
            n_pair += 1
        else:
            n_none += 1

        result = {
            'timestamp': ts,
            'cameras': per_cam,
            'pairs': pairs,
        }
        with open(out_root / f'pose_{ts}.json', 'w') as f:
            json.dump(result, f, indent=2)

        # 可視化結合
        valid = [v for v in imgs_vis if v is not None]
        if valid:
            h = max(v.shape[0] for v in valid)
            tiles = []
            for i, v in enumerate(imgs_vis):
                tag = f"cam{i}"
                if v is None:
                    v = np.zeros((h, 640, 3), dtype=np.uint8)
                    cv2.putText(v, f"{tag}: missing", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                else:
                    res = per_cam[f'cam{i}']
                    color = (0, 255, 0) if res.get('success') else (0, 0, 255)
                    label = (f"{tag} face={res.get('face_id')} n={res.get('num_markers')}"
                             if res.get('success') else
                             f"{tag} FAIL: {res.get('reason','?')}")
                    cv2.putText(v, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, color, 2)
                if v.shape[0] != h:
                    v = cv2.copyMakeBorder(v, 0, h - v.shape[0], 0, 0,
                                           cv2.BORDER_CONSTANT, value=(0, 0, 0))
                tiles.append(v)
            combined = np.hstack(tiles)
            cv2.imwrite(str(out_root / f'pose_{ts}.png'), combined)

        all_results.append(result)
        status = 'ALL3' if len(pairs) == 3 else ('PARTIAL' if pairs else 'NONE')
        print(f"{ts}: {status}  pairs={list(pairs.keys())}")

    summary = {
        'total_frames': len(all_results),
        'all3_detected': n_all3,
        'partial': n_pair,
        'none': n_none,
        'results': all_results,
    }
    with open(out_root / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== SUMMARY ===")
    print(f"Total frames: {len(all_results)}")
    print(f"  All 3 cams detected: {n_all3}")
    print(f"  Partial (1 pair):    {n_pair}")
    print(f"  None:                {n_none}")

    # baseline 統計
    for key in ['0_1', '0_2', '1_2']:
        vals = [r['pairs'][key]['baseline_mm']
                for r in all_results if key in r.get('pairs', {})]
        if vals:
            print(f"  pair {key} baseline (mm): "
                  f"mean={np.mean(vals):.2f} std={np.std(vals):.2f} n={len(vals)}")


if __name__ == '__main__':
    main()
