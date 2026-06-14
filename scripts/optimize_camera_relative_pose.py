#!/usr/bin/env python3
"""
2カメラペアの相対ポーズ最適化スクリプト

process_charuco_cube_pose.py の出力（pose_*.json）から、
複数の観測を統合して最適な相対ポーズを計算する。

Usage:
    python optimize_camera_relative_pose.py
    python optimize_camera_relative_pose.py --input_dir <path>
"""
import os
import cv2
import numpy as np
import json
import argparse
from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PKG_DIR = SCRIPT_DIR.parent
DEFAULT_INPUT_DIR = PKG_DIR / 'output' / 'poses'
DEFAULT_RESULT_DIR = PKG_DIR / 'output' / 'result'


class CameraRelativePoseOptimizer:
    """複数の観測から最適な相対ポーズを計算"""

    def __init__(self):
        self.observations = []

    def add_observation(self, rvec0, tvec0, rvec1, tvec1, frame_name=""):
        self.observations.append({
            'frame_name': frame_name,
            'rvec0': np.array(rvec0).flatten(),
            'tvec0': np.array(tvec0).flatten(),
            'rvec1': np.array(rvec1).flatten(),
            'tvec1': np.array(tvec1).flatten()
        })

    def compute_relative_pose_single(self, obs):
        """単一の観測から相対ポーズを計算"""
        R0, _ = cv2.Rodrigues(obs['rvec0'])
        R1, _ = cv2.Rodrigues(obs['rvec1'])
        t0 = obs['tvec0'].reshape(3, 1)
        t1 = obs['tvec1'].reshape(3, 1)

        R_rel = R1 @ R0.T
        t_rel = t1 - R_rel @ t0
        return R_rel, t_rel

    def initialize_relative_pose(self):
        if len(self.observations) == 0:
            return None, None
        return self.compute_relative_pose_single(self.observations[0])

    def compute_residuals(self, params):
        rvec_rel = params[:3]
        t_rel = params[3:6]
        R_rel, _ = cv2.Rodrigues(rvec_rel)

        residuals = []
        for obs in self.observations:
            R0, _ = cv2.Rodrigues(obs['rvec0'])
            R1, _ = cv2.Rodrigues(obs['rvec1'])
            t0 = obs['tvec0'].reshape(3, 1)
            t1 = obs['tvec1'].reshape(3, 1)

            R1_pred = R_rel @ R0
            t1_pred = R_rel @ t0 + t_rel.reshape(3, 1)

            R_diff = R1 @ R1_pred.T
            rvec_diff, _ = cv2.Rodrigues(R_diff)
            residuals.extend(rvec_diff.flatten())

            t_diff = t1 - t1_pred
            residuals.extend(t_diff.flatten())

        return np.array(residuals)

    def optimize(self):
        if len(self.observations) < 2:
            print("Warning: Need at least 2 observations for optimization")
            R_rel, t_rel = self.initialize_relative_pose()
            rvec_rel, _ = cv2.Rodrigues(R_rel)
            return R_rel, t_rel.flatten(), rvec_rel.flatten()

        R_init, t_init = self.initialize_relative_pose()
        rvec_init, _ = cv2.Rodrigues(R_init)
        params_init = np.concatenate([rvec_init.flatten(), t_init.flatten()])

        result = least_squares(
            self.compute_residuals,
            params_init,
            method='lm',
            verbose=0
        )

        rvec_opt = result.x[:3]
        t_opt = result.x[3:6]
        R_opt, _ = cv2.Rodrigues(rvec_opt)
        return R_opt, t_opt, rvec_opt

    def evaluate_consistency(self, R_rel, t_rel):
        errors = []
        for obs in self.observations:
            R0, _ = cv2.Rodrigues(obs['rvec0'])
            R1, _ = cv2.Rodrigues(obs['rvec1'])
            t0 = obs['tvec0'].reshape(3, 1)
            t1 = obs['tvec1'].reshape(3, 1)

            R1_pred = R_rel @ R0
            t1_pred = R_rel @ t0 + t_rel.reshape(3, 1)

            R_diff = R1 @ R1_pred.T
            angle = np.arccos(np.clip((np.trace(R_diff) - 1) / 2, -1, 1))
            rot_error_deg = np.degrees(angle)

            t_error_mm = np.linalg.norm(t1 - t1_pred) * 1000

            errors.append({
                'frame_name': obs['frame_name'],
                'rotation_error_deg': float(rot_error_deg),
                'translation_error_mm': float(t_error_mm)
            })
        return errors


def visualize_camera_poses(observations, R_rel, t_rel, output_path):
    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(121, projection='3d')

    cam0_positions = []
    cam1_positions = []

    for obs in observations:
        R0, _ = cv2.Rodrigues(np.array(obs['rvec0']))
        R1, _ = cv2.Rodrigues(np.array(obs['rvec1']))
        t0 = np.array(obs['tvec0']).reshape(3, 1)
        t1 = np.array(obs['tvec1']).reshape(3, 1)

        cam0_pos = -R0.T @ t0
        cam1_pos = -R1.T @ t1
        cam0_positions.append(cam0_pos.flatten() * 1000)  # mm
        cam1_positions.append(cam1_pos.flatten() * 1000)

    cam0_positions = np.array(cam0_positions)
    cam1_positions = np.array(cam1_positions)

    ax1.scatter(cam0_positions[:, 0], cam0_positions[:, 1], cam0_positions[:, 2],
                c='blue', marker='o', s=50, label='cam0')
    ax1.scatter(cam1_positions[:, 0], cam1_positions[:, 1], cam1_positions[:, 2],
                c='red', marker='^', s=50, label='cam1')
    ax1.scatter([0], [0], [0], c='green', marker='s', s=100, label='CharUco cube')

    ax1.set_xlabel('X (mm)')
    ax1.set_ylabel('Y (mm)')
    ax1.set_zlabel('Z (mm)')
    ax1.set_title('Camera Positions (World Coordinates)')
    ax1.legend()

    ax2 = fig.add_subplot(122)
    ax2.scatter(cam0_positions[:, 0], cam0_positions[:, 2], c='blue', marker='o', s=50, label='cam0')
    ax2.scatter(cam1_positions[:, 0], cam1_positions[:, 2], c='red', marker='^', s=50, label='cam1')
    ax2.scatter([0], [0], c='green', marker='s', s=100, label='CharUco cube')

    cam0_mean = cam0_positions.mean(axis=0)
    cam1_mean = cam1_positions.mean(axis=0)
    baseline_mm = np.linalg.norm(t_rel) * 1000

    ax2.annotate(f'cam0\n({cam0_mean[0]:.0f}, {cam0_mean[2]:.0f})',
                 (cam0_mean[0], cam0_mean[2]), textcoords="offset points",
                 xytext=(10, 10), fontsize=9)
    ax2.annotate(f'cam1\n({cam1_mean[0]:.0f}, {cam1_mean[2]:.0f})',
                 (cam1_mean[0], cam1_mean[2]), textcoords="offset points",
                 xytext=(10, 10), fontsize=9)

    ax2.set_xlabel('X (mm)')
    ax2.set_ylabel('Z (mm)')
    ax2.set_title(f'Top View (Baseline: {baseline_mm:.1f} mm)')
    ax2.legend()
    ax2.grid(True)
    ax2.axis('equal')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved visualization: {output_path}")


def visualize_errors(errors, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    rot_errors = [e['rotation_error_deg'] for e in errors]
    trans_errors = [e['translation_error_mm'] for e in errors]
    x = range(len(errors))

    axes[0].bar(x, rot_errors, color='steelblue')
    axes[0].axhline(y=np.mean(rot_errors), color='red', linestyle='--',
                    label=f'Mean: {np.mean(rot_errors):.3f}°')
    axes[0].set_xlabel('Frame')
    axes[0].set_ylabel('Rotation Error (deg)')
    axes[0].set_title('Rotation Error per Frame')
    axes[0].legend()

    axes[1].bar(x, trans_errors, color='darkorange')
    axes[1].axhline(y=np.mean(trans_errors), color='red', linestyle='--',
                    label=f'Mean: {np.mean(trans_errors):.2f} mm')
    axes[1].set_xlabel('Frame')
    axes[1].set_ylabel('Translation Error (mm)')
    axes[1].set_title('Translation Error per Frame')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved error visualization: {output_path}")


def load_pose_results(input_dir):
    input_dir = Path(input_dir)
    observations = []

    pose_jsons = sorted(input_dir.glob('pose_*.json'))

    for json_path in pose_jsons:
        try:
            with open(json_path) as f:
                data = json.load(f)
            if data['cam0']['success'] and data['cam1']['success']:
                observations.append({
                    'timestamp': data['timestamp'],
                    'rvec0': data['cam0']['rvec'],
                    'tvec0': data['cam0']['tvec'],
                    'rvec1': data['cam1']['rvec'],
                    'tvec1': data['cam1']['tvec']
                })
                print(f"  Loaded: {data['timestamp']}")
            else:
                print(f"  Skipped (incomplete): {data['timestamp']}")
        except Exception as e:
            print(f"  Error loading {json_path}: {e}")

    return observations


def main():
    parser = argparse.ArgumentParser(description='2カメラペアの相対ポーズ最適化')
    parser.add_argument('--input_dir', type=str, default=str(DEFAULT_INPUT_DIR),
                        help='process_charuco_cube_pose.pyの出力ディレクトリ')
    parser.add_argument('--output_dir', type=str, default=str(DEFAULT_RESULT_DIR),
                        help='最適化結果の出力ディレクトリ')
    parser.add_argument('--output', type=str, default=None,
                        help='出力JSONファイル名')
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output if args.output else output_dir / 'optimized_relative_pose.json'

    print("=== Camera Pair Relative Pose Optimization ===")
    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")

    print("\nLoading pose results...")
    observations = load_pose_results(input_dir)
    print(f"Loaded {len(observations)} valid observations")

    if len(observations) == 0:
        print("Error: No valid observations found")
        return

    print("\nOptimizing relative pose...")
    optimizer = CameraRelativePoseOptimizer()

    for obs in observations:
        optimizer.add_observation(
            obs['rvec0'], obs['tvec0'],
            obs['rvec1'], obs['tvec1'],
            obs['timestamp']
        )

    R_opt, t_opt, rvec_opt = optimizer.optimize()

    baseline_m = np.linalg.norm(t_opt)
    baseline_mm = baseline_m * 1000

    print(f"\n=== Optimized Results ===")
    print(f"Baseline: {baseline_mm:.2f} mm")
    print(f"Translation (mm): [{t_opt[0]*1000:.2f}, {t_opt[1]*1000:.2f}, {t_opt[2]*1000:.2f}]")

    r = Rotation.from_matrix(R_opt)
    euler_deg = r.as_euler('xyz', degrees=True)
    print(f"Rotation (deg): [{euler_deg[0]:.2f}, {euler_deg[1]:.2f}, {euler_deg[2]:.2f}]")

    print("\n=== Consistency Evaluation ===")
    errors = optimizer.evaluate_consistency(R_opt, t_opt)

    rot_errors = [e['rotation_error_deg'] for e in errors]
    trans_errors = [e['translation_error_mm'] for e in errors]

    print(f"Rotation error:    mean={np.mean(rot_errors):.3f} deg, std={np.std(rot_errors):.3f} deg")
    print(f"Translation error: mean={np.mean(trans_errors):.2f} mm, std={np.std(trans_errors):.2f} mm")

    result = {
        'num_observations': len(observations),
        'relative_pose': {
            'rvec': rvec_opt.tolist(),
            'tvec': t_opt.tolist(),
            'rotation_matrix': R_opt.tolist(),
            'euler_deg': euler_deg.tolist(),
            'baseline_m': float(baseline_m),
            'baseline_mm': float(baseline_mm)
        },
        'consistency': {
            'rotation_error_mean_deg': float(np.mean(rot_errors)),
            'rotation_error_std_deg': float(np.std(rot_errors)),
            'translation_error_mean_mm': float(np.mean(trans_errors)),
            'translation_error_std_mm': float(np.std(trans_errors))
        },
        'per_frame_errors': errors
    }

    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {output_path}")

    vis_path = output_dir / 'camera_poses.png'
    visualize_camera_poses(observations, R_opt, t_opt, vis_path)

    error_path = output_dir / 'optimization_errors.png'
    visualize_errors(errors, error_path)


if __name__ == '__main__':
    main()
