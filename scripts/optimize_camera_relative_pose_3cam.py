#!/usr/bin/env python3
"""
3 カメラ相対姿勢のバンドル最適化 (ChArUco PnP 残差のみ)。

cam0 を基準 (world frame = cam0 coord)。変数:
    rvec_01 (3), tvec_01 (3)   cam0 → cam1
    rvec_02 (3), tvec_02 (3)   cam0 → cam2
(cam1↔cam2 は上記から導出、ループ閉じ残差は別途加算)

各フレームで 3 カメラが全て検出成功なら使用。
残差 (per frame):
    cam0 PnP: (R0, t0)  (cube→cam0)
    cam1 PnP: (R1, t1)  (cube→cam1)
    cam2 PnP: (R2, t2)  (cube→cam2)

    # 予測: cube→cam1 = (R_01 R0, R_01 t0 + t_01)
    r_rot_01   = Rodrigues(R1 @ (R_01 R0)^T)   × w_rot
    r_trans_01 = t1 - (R_01 t0 + t_01)         × w_trans
    # 同様に 0→2
    # ループ閉じ (オプション):
    R_12_pred = R_02 R_01^T, t_12_pred = t_02 - R_12_pred t_01
    R_12_obs  = R2 R1^T,     t_12_obs  = t2 - R_12_obs t1
    r_rot_12 / r_trans_12 をオプション項として追加

入力:
    output/poses_3cam/pose_<ts>.json  (process_charuco_cube_pose_3cam.py の出力)
出力:
    output/result/optimized_3cam_extrinsics.json
"""
import os, json, argparse
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R_sp


def rvec_to_R(rvec):
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    return R


def R_to_rvec(R):
    rv, _ = cv2.Rodrigues(np.asarray(R, dtype=np.float64))
    return rv.flatten()


def load_frames(input_dir):
    frames = []
    for p in sorted(Path(input_dir).glob('pose_*.json')):
        with open(p) as f:
            d = json.load(f)
        cams = d.get('cameras', {})
        # 全3カメラ成功のみ採用 (部分成功は初期版ではスキップ)
        if not all(cams.get(f'cam{i}', {}).get('success') for i in range(3)):
            continue
        entry = {'timestamp': d['timestamp']}
        for i in range(3):
            r = np.array(cams[f'cam{i}']['rvec']).reshape(3, 1)
            t = np.array(cams[f'cam{i}']['tvec']).reshape(3, 1)
            entry[f'R{i}'] = rvec_to_R(r)
            entry[f't{i}'] = t.flatten()
        frames.append(entry)
    return frames


def initial_guess_from_first(frames):
    """first frame の (Ri, ti) から cam0→camI の初期値を算出"""
    f0 = frames[0]
    R0, t0 = f0['R0'], f0['t0']
    R1, t1 = f0['R1'], f0['t1']
    R2, t2 = f0['R2'], f0['t2']
    R_01 = R1 @ R0.T; t_01 = t1 - R_01 @ t0
    R_02 = R2 @ R0.T; t_02 = t2 - R_02 @ t0
    return R_01, t_01, R_02, t_02


def params_to_rigid(x):
    rvec_01 = x[0:3]; tvec_01 = x[3:6]
    rvec_02 = x[6:9]; tvec_02 = x[9:12]
    R_01 = rvec_to_R(rvec_01); t_01 = np.asarray(tvec_01)
    R_02 = rvec_to_R(rvec_02); t_02 = np.asarray(tvec_02)
    return R_01, t_01, R_02, t_02


def residual_fn(x, frames, w_rot, w_trans, w_loop):
    R_01, t_01, R_02, t_02 = params_to_rigid(x)
    # ループ閉じ: R_12 = R_02 @ R_01^T,  t_12 = t_02 - R_12 t_01
    R_12 = R_02 @ R_01.T
    t_12 = t_02 - R_12 @ t_01

    res = []
    for f in frames:
        # 0→1
        R_pred = R_01 @ f['R0']; t_pred = R_01 @ f['t0'] + t_01
        r_rot = R_to_rvec(f['R1'] @ R_pred.T) * w_rot
        r_t = (f['t1'] - t_pred) * w_trans
        res.extend(r_rot); res.extend(r_t)
        # 0→2
        R_pred = R_02 @ f['R0']; t_pred = R_02 @ f['t0'] + t_02
        r_rot = R_to_rvec(f['R2'] @ R_pred.T) * w_rot
        r_t = (f['t2'] - t_pred) * w_trans
        res.extend(r_rot); res.extend(r_t)
        if w_loop > 0:
            # 1→2 独立観測
            R_obs = f['R2'] @ f['R1'].T
            t_obs = f['t2'] - R_obs @ f['t1']
            r_rot = R_to_rvec(R_obs @ R_12.T) * w_loop
            r_t = (t_obs - t_12) * w_loop
            res.extend(r_rot); res.extend(r_t)
    return np.array(res)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input_dir', required=True,
                   help='output/poses_3cam  (process_charuco_cube_pose_3cam.py output)')
    p.add_argument('--output_json', required=True)
    p.add_argument('--w_rot', type=float, default=1.0)
    p.add_argument('--w_trans', type=float, default=100.0)
    p.add_argument('--w_loop', type=float, default=0.5,
                   help='loop-closure weight (0 to disable)')
    args = p.parse_args()

    frames = load_frames(args.input_dir)
    if len(frames) < 2:
        print(f"Need >=2 frames with all-3 detected, got {len(frames)}")
        return
    print(f"Loaded {len(frames)} full-3-cam frames")

    R_01, t_01, R_02, t_02 = initial_guess_from_first(frames)
    x0 = np.concatenate([R_to_rvec(R_01), t_01, R_to_rvec(R_02), t_02])
    print(f"Initial:")
    print(f"  cam0→cam1 baseline = {np.linalg.norm(t_01)*1000:.2f} mm")
    print(f"  cam0→cam2 baseline = {np.linalg.norm(t_02)*1000:.2f} mm")

    res0 = residual_fn(x0, frames, args.w_rot, args.w_trans, args.w_loop)
    print(f"Initial residual norm: {np.linalg.norm(res0):.4f} (n={len(res0)})")

    sol = least_squares(residual_fn, x0,
                        args=(frames, args.w_rot, args.w_trans, args.w_loop),
                        method='lm', max_nfev=5000)
    print(f"Converged: {sol.success}, nfev={sol.nfev}")
    print(f"Final residual norm: {np.linalg.norm(sol.fun):.4f}")

    R_01, t_01, R_02, t_02 = params_to_rigid(sol.x)
    R_12 = R_02 @ R_01.T
    t_12 = t_02 - R_12 @ t_01

    def pair_dict(R, t):
        return {
            'R': R.tolist(),
            't': np.asarray(t).flatten().tolist(),
            'rvec': R_to_rvec(R).tolist(),
            'baseline_m': float(np.linalg.norm(t)),
            'baseline_mm': float(np.linalg.norm(t) * 1000),
        }

    out = {
        'n_frames': len(frames),
        'weights': {'w_rot': args.w_rot, 'w_trans': args.w_trans, 'w_loop': args.w_loop},
        'converged': bool(sol.success),
        'final_residual_norm': float(np.linalg.norm(sol.fun)),
        # world = cam0。cam0→camI の剛体変換 (P_camI = R @ P_cam0 + t)
        'cam0_to_cam1': pair_dict(R_01, t_01),
        'cam0_to_cam2': pair_dict(R_02, t_02),
        'cam1_to_cam2_derived': pair_dict(R_12, t_12),
        # world-to-cam (MVHPE スタイルで使うなら)
        'world_to_cam0': {'R': np.eye(3).tolist(), 't': [0, 0, 0]},
        'world_to_cam1': pair_dict(R_01, t_01),
        'world_to_cam2': pair_dict(R_02, t_02),
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {out_path}")
    print(f"  cam0→cam1 baseline = {np.linalg.norm(t_01)*1000:.2f} mm")
    print(f"  cam0→cam2 baseline = {np.linalg.norm(t_02)*1000:.2f} mm")
    print(f"  cam1→cam2 baseline = {np.linalg.norm(t_12)*1000:.2f} mm (derived)")


if __name__ == '__main__':
    main()
