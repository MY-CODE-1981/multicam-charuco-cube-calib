#!/usr/bin/env python3
"""
既存の frame_*.npz の ChArUco PnP を全マーカー使用で再計算する

SAM3 マスクや点群は変えず、rvec/tvec だけを更新。
index.json も face_id を更新。

Usage:
  python3 recompute_pnp_in_npz.py
"""
import os
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import cv2

SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PKG_DIR = SCRIPT_DIR.parent


def build_global_marker_lookup(model):
    lookup = {}
    for fid, fd in model['faces'].items():
        for mid, md in fd['markers'].items():
            lookup.setdefault(mid, []).append((int(fid), np.array(md['corners_3d'])))
    return lookup


def marker_face_candidates(model, marker_id):
    mapping = model.get('marker_id_mapping', {}).get(str(marker_id))
    if mapping is None:
        return []
    if isinstance(mapping, list):
        return [int(m['face_id']) for m in mapping]
    return [int(mapping['face_id'])]


def pnp_all_markers(img_bgr, K, D, model, glookup, aruco_dict):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    det = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return None

    face_scores = {}
    for mid in ids.flatten():
        for fid in marker_face_candidates(model, mid):
            face_scores[fid] = face_scores.get(fid, 0) + 1
    if not face_scores:
        return None
    best_face = max(face_scores.items(), key=lambda x: x[1])[0]
    face_markers = model['faces'][str(best_face)]['markers']

    obj_pts, img_pts = [], []
    for i, mid in enumerate(ids.flatten()):
        s = str(mid)
        if s in face_markers:
            obj_pts.append(np.array(face_markers[s]['corners_3d']))
            img_pts.append(corners[i][0])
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
        'face_ids': [int(best_face)],
        'num_markers': int(len(ids)),
        'num_matched': len(obj_pts) // 4,
    }


def load_camera_info(path):
    with open(path, 'r') as f:
        info = json.load(f)
    c = info['intrinsics']['color']
    K = np.array([[c['fx'], 0, c['ppx']],
                  [0, c['fy'], c['ppy']],
                  [0, 0, 1]], dtype=np.float64)
    D = np.array(c['coeffs'], dtype=np.float64)
    return K, D, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image_dir', default=str(PKG_DIR / 'output' / 'images_with_depth'))
    ap.add_argument('--cube_data', default=str(PKG_DIR / 'output' / 'cube_data'))
    ap.add_argument('--model', default=str(PKG_DIR / 'data' / 'charuco_cube_200mm' / 'charuco_cube_3d_model_200mm.json'))
    args = ap.parse_args()

    image_dir = Path(args.image_dir)
    cube_dir = Path(args.cube_data)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)

    with open(args.model) as f:
        model = json.load(f)
    glookup = build_global_marker_lookup(model)
    print(f"Global marker lookup: {len(glookup)} markers across {len(model['faces'])} faces")

    K0, D0, info0 = load_camera_info(image_dir / 'cam0' / 'camera_info.json')
    K1, D1, info1 = load_camera_info(image_dir / 'cam1' / 'camera_info.json')

    npzs = sorted(cube_dir.glob('frame_*.npz'))
    print(f"Found {len(npzs)} npz files")

    updated = 0
    failed = 0
    index_entries = []

    for npz_path in npzs:
        ts = npz_path.stem.replace('frame_', '')
        c0_path = image_dir / 'cam0' / f'color_{ts}.png'
        c1_path = image_dir / 'cam1' / f'color_{ts}.png'

        if not c0_path.exists() or not c1_path.exists():
            print(f"  {ts}: color image missing, skip")
            failed += 1
            continue

        img0 = cv2.imread(str(c0_path))
        img1 = cv2.imread(str(c1_path))

        pnp0 = pnp_all_markers(img0, K0, D0, model, glookup, aruco_dict)
        pnp1 = pnp_all_markers(img1, K1, D1, model, glookup, aruco_dict)

        if pnp0 is None or pnp1 is None:
            print(f"  {ts}: PnP failed (cam0={pnp0 is not None}, cam1={pnp1 is not None}), skip")
            failed += 1
            continue

        # 既存 npz ロードして rvec/tvec だけ上書き
        d = dict(np.load(str(npz_path)))
        d['rvec0'] = pnp0['rvec']
        d['tvec0'] = pnp0['tvec']
        d['rvec1'] = pnp1['rvec']
        d['tvec1'] = pnp1['tvec']
        d['face_id0'] = np.array(pnp0['face_ids'][0]) if pnp0['face_ids'] else np.array(-1)
        d['face_id1'] = np.array(pnp1['face_ids'][0]) if pnp1['face_ids'] else np.array(-1)
        np.savez(str(npz_path), **d)

        print(f"  {ts}: cam0 faces={pnp0['face_ids']} ({pnp0['num_matched']}m)  "
              f"cam1 faces={pnp1['face_ids']} ({pnp1['num_matched']}m)")

        index_entries.append({
            'timestamp': ts,
            'n_cloud0': int(d['cloud0'].shape[0]),
            'n_cloud1': int(d['cloud1'].shape[0]),
            'face_id0': int(pnp0['face_ids'][0]) if pnp0['face_ids'] else -1,
            'face_id1': int(pnp1['face_ids'][0]) if pnp1['face_ids'] else -1,
            'face_ids0': pnp0['face_ids'],
            'face_ids1': pnp1['face_ids'],
        })
        updated += 1

    # index.json 上書き
    with open(cube_dir / 'index.json', 'w') as f:
        json.dump({
            'cam0_name': info0.get('camera_name', 'cam0'),
            'cam1_name': info1.get('camera_name', 'cam1'),
            'frames': index_entries,
            'total': len(index_entries),
        }, f, indent=2)

    print(f"\nDone: updated={updated}, failed={failed}")


if __name__ == '__main__':
    main()
