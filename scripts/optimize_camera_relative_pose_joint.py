#!/usr/bin/env python3
"""
ジョイント最適化: ChArUco PnP 残差 + 点群 Chamfer 残差を同時最小化 (Phase 3)

入力:
  output/cube_data/frame_<ts>.npz   (extract_cube_pointclouds_sam3.py の出力)

初期値:
  output/result/optimized_relative_pose.json があればそれ、
  なければ per-frame PnP の最初のフレームから計算

変数:
  rvec_rel (3), tvec_rel (3)   ※ cam0 → cam1 の剛体変換 (P_cam1 = R_rel @ P_cam0 + t_rel)

残差 (各フレーム):
  1) ChArUco 残差:
     r_rot   = Rodrigues(R1 @ (R_rel @ R0)^T)       × w_rot
     r_trans = (t1 - (R_rel @ t0 + t_rel))          × w_trans
  2) 点群 Chamfer 残差:
     Cloud0_transformed = R_rel @ Cloud0 + t_rel
     forward  = nearest(Cloud0_transformed → Cloud1)
     backward = nearest(Cloud1 → Cloud0_transformed)
     各距離を Huber 風に max_match で truncate  × w_cloud

Usage:
  python3 optimize_camera_relative_pose_joint.py
  python3 optimize_camera_relative_pose_joint.py --w_cloud 100 --w_charuco_trans 500
"""
import os
import sys
import argparse
import json
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PKG_DIR = SCRIPT_DIR.parent


def rodrigues_to_R(rvec):
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    return R


def R_to_rodrigues(R):
    rv, _ = cv2.Rodrigues(np.asarray(R, dtype=np.float64))
    return rv.flatten()


def load_frames(input_dir, max_points=500, rng_seed=0):
    """各フレームの (pnp, cloud0, cloud1, cloud1_tree) を返す"""
    input_dir = Path(input_dir)
    npzs = sorted(input_dir.glob('frame_*.npz'))
    if not npzs:
        print(f"No frames in {input_dir}")
        sys.exit(1)

    rng = np.random.default_rng(rng_seed)
    frames = []
    for p in npzs:
        d = np.load(str(p))
        cloud0 = d['cloud0'].astype(np.float64)
        cloud1 = d['cloud1'].astype(np.float64)

        # サブサンプル
        if cloud0.shape[0] > max_points:
            idx = rng.choice(cloud0.shape[0], max_points, replace=False)
            cloud0 = cloud0[idx]
        if cloud1.shape[0] > max_points:
            idx = rng.choice(cloud1.shape[0], max_points, replace=False)
            cloud1 = cloud1[idx]

        tree1 = cKDTree(cloud1)
        tree0 = cKDTree(cloud0)
        frames.append({
            'timestamp': p.stem.replace('frame_', ''),
            'rvec0': d['rvec0'].astype(np.float64),
            'tvec0': d['tvec0'].astype(np.float64),
            'rvec1': d['rvec1'].astype(np.float64),
            'tvec1': d['tvec1'].astype(np.float64),
            'R0': rodrigues_to_R(d['rvec0']),
            'R1': rodrigues_to_R(d['rvec1']),
            't0': d['tvec0'].astype(np.float64).reshape(3),
            't1': d['tvec1'].astype(np.float64).reshape(3),
            'cloud0': cloud0,
            'cloud1': cloud1,
            'tree0': tree0,
            'tree1': tree1,
        })
    print(f"Loaded {len(frames)} frames")
    return frames


def initial_guess_from_pnp(frames):
    """PnP 観測から ChArUco-only 最適化 (既存方式) で初期値を得る"""
    # 第1フレームから解析的推定
    f0 = frames[0]
    R_rel0 = f0['R1'] @ f0['R0'].T
    t_rel0 = f0['t1'] - R_rel0 @ f0['t0']
    return R_to_rodrigues(R_rel0), t_rel0


def load_charuco_only_init(result_path):
    """optimized_relative_pose.json が存在すればそれを初期値として読む"""
    if not result_path.exists():
        return None
    try:
        with open(result_path) as f:
            data = json.load(f)
        rp = data['relative_pose']
        return np.array(rp['rvec']), np.array(rp['tvec'])
    except Exception as e:
        print(f"Failed to read {result_path}: {e}")
        return None


def compute_residuals(params, frames, weights, max_match=0.02):
    """
    weights: dict with keys w_rot, w_trans, w_cloud
    max_match: 点群 NN 距離が超えたら無視するしきい値 (m)
    """
    rvec_rel = params[:3]
    t_rel = params[3:6]
    R_rel = rodrigues_to_R(rvec_rel)

    residuals = []

    for f in frames:
        # ChArUco 残差
        R1_pred = R_rel @ f['R0']
        t1_pred = R_rel @ f['t0'] + t_rel
        R_diff = f['R1'] @ R1_pred.T
        r_rot = R_to_rodrigues(R_diff) * weights['w_rot']
        r_trans = (f['t1'] - t1_pred) * weights['w_trans']
        residuals.append(r_rot)
        residuals.append(r_trans)

        # 点群 Chamfer 残差
        if weights['w_cloud'] > 0:
            cloud0_t = (R_rel @ f['cloud0'].T).T + t_rel  # (N, 3) in cam1 frame
            # forward: each transformed cloud0 point → nearest in cloud1
            d_fwd, _ = f['tree1'].query(cloud0_t, k=1)
            d_fwd = np.minimum(d_fwd, max_match)
            # backward: each cloud1 point → nearest in transformed cloud0
            tree0_t = cKDTree(cloud0_t)
            d_bwd, _ = tree0_t.query(f['cloud1'], k=1)
            d_bwd = np.minimum(d_bwd, max_match)
            residuals.append(d_fwd * weights['w_cloud'])
            residuals.append(d_bwd * weights['w_cloud'])

    return np.concatenate(residuals)


def evaluate(frames, R_rel, t_rel, max_match=0.02):
    per_frame = []
    for f in frames:
        # ChArUco errors
        R1_pred = R_rel @ f['R0']
        t1_pred = R_rel @ f['t0'] + t_rel
        R_diff = f['R1'] @ R1_pred.T
        rot_deg = float(np.degrees(np.arccos(np.clip((np.trace(R_diff) - 1) / 2, -1, 1))))
        trans_mm = float(np.linalg.norm(f['t1'] - t1_pred) * 1000)

        # 点群 Chamfer
        cloud0_t = (R_rel @ f['cloud0'].T).T + t_rel
        d_fwd, _ = f['tree1'].query(cloud0_t, k=1)
        tree0_t = cKDTree(cloud0_t)
        d_bwd, _ = tree0_t.query(f['cloud1'], k=1)
        chamfer_mm = float((d_fwd.mean() + d_bwd.mean()) / 2 * 1000)

        per_frame.append({
            'timestamp': f['timestamp'],
            'rotation_error_deg': rot_deg,
            'translation_error_mm': trans_mm,
            'chamfer_mm': chamfer_mm,
            'n_cloud0': f['cloud0'].shape[0],
            'n_cloud1': f['cloud1'].shape[0],
        })
    return per_frame


def ransac_select_inliers(frames, args, rng):
    """ChArUco-only 残差で RANSAC しインライアフレームインデックスを返す

    1 イテレーション = K フレームをサンプリング → Stage1 最適化 →
    全フレーム評価 → インライア数を数える。ベストを保持。
    """
    n = len(frames)
    weights1 = {'w_rot': args.w_rot, 'w_trans': args.w_trans, 'w_cloud': 0.0}

    best_inliers = []
    best_params = None
    best_err = None

    K = max(args.ransac_min_sample, 2)
    if K > n:
        print(f"ransac sample size {K} > frame count {n}, skip RANSAC")
        return list(range(n)), None

    print(f"\n[RANSAC] iters={args.ransac_iters}, sample={K}, "
          f"thres rot={args.ransac_rot_deg}° trans={args.ransac_trans_mm}mm")

    for it in range(args.ransac_iters):
        sample_idx = rng.choice(n, K, replace=False)
        sample = [frames[i] for i in sample_idx]

        # サンプルから初期値 (第1 frame PnP)
        f0 = sample[0]
        R_rel0 = f0['R1'] @ f0['R0'].T
        t_rel0 = f0['t1'] - R_rel0 @ f0['t0']
        p0 = np.concatenate([R_to_rodrigues(R_rel0), t_rel0])

        try:
            r = least_squares(compute_residuals, p0,
                              args=(sample, weights1, args.max_match),
                              method='trf', loss='huber', f_scale=1.0,
                              max_nfev=30, verbose=0)
        except Exception:
            continue

        # 全フレーム評価 (ChArUco 残差のみ)
        R_rel = rodrigues_to_R(r.x[:3])
        t_rel = r.x[3:6]
        inliers = []
        rot_errs_all = []
        trans_errs_all = []
        for i, f in enumerate(frames):
            R1_pred = R_rel @ f['R0']
            t1_pred = R_rel @ f['t0'] + t_rel
            R_diff = f['R1'] @ R1_pred.T
            rot_deg = float(np.degrees(np.arccos(np.clip((np.trace(R_diff) - 1) / 2, -1, 1))))
            trans_mm = float(np.linalg.norm(f['t1'] - t1_pred) * 1000)
            rot_errs_all.append(rot_deg)
            trans_errs_all.append(trans_mm)
            if rot_deg < args.ransac_rot_deg and trans_mm < args.ransac_trans_mm:
                inliers.append(i)

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_params = r.x.copy()
            best_err = (float(np.mean(rot_errs_all)), float(np.mean(trans_errs_all)))

    if not best_inliers:
        print("[RANSAC] no inliers found, returning all frames")
        return list(range(n)), None

    print(f"[RANSAC] best inliers: {len(best_inliers)}/{n}  "
          f"(mean rot={best_err[0]:.2f}° trans={best_err[1]:.2f}mm)")
    return best_inliers, best_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input_dir', type=str,
                    default=str(PKG_DIR / 'output' / 'cube_data'))
    ap.add_argument('--output_dir', type=str,
                    default=str(PKG_DIR / 'output' / 'result'))
    ap.add_argument('--init_json', type=str,
                    default=str(PKG_DIR / 'output' / 'result' / 'optimized_relative_pose.json'),
                    help='ChArUco-only 最適化結果を初期値として使う (無ければ PnP 最初のフレーム)')
    ap.add_argument('--max_points', type=int, default=500,
                    help='各フレームの点群サブサンプル数')
    ap.add_argument('--max_match', type=float, default=0.02,
                    help='Chamfer NN 距離の上限 (m), 超えたら truncate')
    ap.add_argument('--w_rot', type=float, default=1.0,
                    help='ChArUco 回転残差の重み (rad スケール)')
    ap.add_argument('--w_trans', type=float, default=100.0,
                    help='ChArUco 並進残差の重み (m→scaled)')
    ap.add_argument('--w_cloud', type=float, default=50.0,
                    help='点群 Chamfer 残差の重み (m→scaled)')
    ap.add_argument('--f_scale', type=float, default=1.0,
                    help='least_squares loss f_scale')
    ap.add_argument('--loss', type=str, default='huber',
                    choices=['linear', 'huber', 'soft_l1', 'cauchy', 'arctan'])
    # RANSAC
    ap.add_argument('--ransac', action='store_true',
                    help='ChArUco 残差で RANSAC してインライアのみで最適化')
    ap.add_argument('--ransac_iters', type=int, default=200)
    ap.add_argument('--ransac_min_sample', type=int, default=5)
    ap.add_argument('--ransac_rot_deg', type=float, default=2.0,
                    help='RANSAC 回転誤差のインライアしきい値 (deg)')
    ap.add_argument('--ransac_trans_mm', type=float, default=10.0,
                    help='RANSAC 並進誤差のインライアしきい値 (mm)')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== Joint Optimization (ChArUco + PointCloud) ===")
    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Weights: rot={args.w_rot}, trans={args.w_trans}, cloud={args.w_cloud}")
    print(f"Loss:   {args.loss} (f_scale={args.f_scale})")

    frames_all = load_frames(input_dir, max_points=args.max_points)

    # RANSAC でインライアを選ぶ
    if args.ransac:
        rng = np.random.default_rng(args.seed)
        inlier_idx, ransac_params = ransac_select_inliers(frames_all, args, rng)
        frames = [frames_all[i] for i in inlier_idx]
        inlier_timestamps = [frames_all[i]['timestamp'] for i in inlier_idx]
        print(f"Using {len(frames)} inlier frames for optimization")
    else:
        frames = frames_all
        inlier_idx = list(range(len(frames_all)))
        inlier_timestamps = [f['timestamp'] for f in frames_all]
        ransac_params = None

    # 初期値
    init = load_charuco_only_init(Path(args.init_json))
    if args.ransac and ransac_params is not None:
        rvec_init = ransac_params[:3]
        t_init = ransac_params[3:6]
        print(f"Init from RANSAC best sample")
    else:
        if init is None:
            print("No existing result, using PnP-first-frame as init")
            rvec_init, t_init = initial_guess_from_pnp(frames)
        else:
            rvec_init, t_init = init
            print(f"Using init from {args.init_json}")

    print(f"Init:  rvec={rvec_init}, t (mm)={t_init*1000}")

    # ─── Stage 1: ChArUco のみ (cloud オフ) → warmup ───
    weights1 = {'w_rot': args.w_rot, 'w_trans': args.w_trans, 'w_cloud': 0.0}
    p0 = np.concatenate([rvec_init, t_init])
    print("\n[Stage 1] ChArUco-only warmup...")
    r1 = least_squares(compute_residuals, p0,
                       args=(frames, weights1, args.max_match),
                       method='trf', loss=args.loss, f_scale=args.f_scale,
                       verbose=1)

    # ─── Stage 2: joint (ChArUco + Cloud) ───
    print("\n[Stage 2] Joint ChArUco + Cloud...")
    weights2 = {'w_rot': args.w_rot, 'w_trans': args.w_trans, 'w_cloud': args.w_cloud}
    r2 = least_squares(compute_residuals, r1.x,
                       args=(frames, weights2, args.max_match),
                       method='trf', loss=args.loss, f_scale=args.f_scale,
                       verbose=1)

    rvec_opt = r2.x[:3]
    t_opt = r2.x[3:6]
    R_opt = rodrigues_to_R(rvec_opt)

    baseline_mm = float(np.linalg.norm(t_opt) * 1000)
    euler_deg = Rotation.from_matrix(R_opt).as_euler('xyz', degrees=True)

    print("\n=== Optimized (joint) ===")
    print(f"Baseline:   {baseline_mm:.2f} mm")
    print(f"Translation (mm): [{t_opt[0]*1000:.2f}, {t_opt[1]*1000:.2f}, {t_opt[2]*1000:.2f}]")
    print(f"Rotation    (deg): [{euler_deg[0]:.2f}, {euler_deg[1]:.2f}, {euler_deg[2]:.2f}]")

    # 評価
    per_frame = evaluate(frames, R_opt, t_opt, args.max_match)
    rot_errs = [p['rotation_error_deg'] for p in per_frame]
    trans_errs = [p['translation_error_mm'] for p in per_frame]
    chamfer = [p['chamfer_mm'] for p in per_frame]

    print(f"\nChArUco rot error:   mean={np.mean(rot_errs):.3f}°  std={np.std(rot_errs):.3f}°")
    print(f"ChArUco trans error: mean={np.mean(trans_errs):.2f} mm  std={np.std(trans_errs):.2f} mm")
    print(f"Chamfer (both dir):  mean={np.mean(chamfer):.2f} mm  std={np.std(chamfer):.2f} mm")

    # ベースライン参考値
    if init is not None:
        prev_baseline = float(np.linalg.norm(init[1]) * 1000)
        print(f"\n(Prev ChArUco-only baseline: {prev_baseline:.2f} mm → joint: {baseline_mm:.2f} mm, Δ={baseline_mm-prev_baseline:+.2f} mm)")

    # 保存
    out = {
        'method': 'joint_charuco_pointcloud' + ('_ransac' if args.ransac else ''),
        'num_observations': len(frames),
        'num_total_frames': len(frames_all),
        'ransac': {
            'enabled': bool(args.ransac),
            'iters': args.ransac_iters if args.ransac else 0,
            'min_sample': args.ransac_min_sample,
            'thres_rot_deg': args.ransac_rot_deg,
            'thres_trans_mm': args.ransac_trans_mm,
            'inlier_timestamps': inlier_timestamps if args.ransac else [],
        },
        'relative_pose': {
            'rvec': rvec_opt.tolist(),
            'tvec': t_opt.tolist(),
            'rotation_matrix': R_opt.tolist(),
            'euler_deg': euler_deg.tolist(),
            'baseline_m': float(np.linalg.norm(t_opt)),
            'baseline_mm': baseline_mm,
        },
        'weights': {
            'w_rot': args.w_rot,
            'w_trans': args.w_trans,
            'w_cloud': args.w_cloud,
            'max_match_m': args.max_match,
            'max_points_per_frame': args.max_points,
            'loss': args.loss,
            'f_scale': args.f_scale,
        },
        'consistency': {
            'rotation_error_mean_deg': float(np.mean(rot_errs)),
            'rotation_error_std_deg': float(np.std(rot_errs)),
            'translation_error_mean_mm': float(np.mean(trans_errs)),
            'translation_error_std_mm': float(np.std(trans_errs)),
            'chamfer_mean_mm': float(np.mean(chamfer)),
            'chamfer_std_mm': float(np.std(chamfer)),
        },
        'per_frame_errors': per_frame,
    }
    out_path = output_dir / 'optimized_relative_pose_joint.json'
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == '__main__':
    main()
