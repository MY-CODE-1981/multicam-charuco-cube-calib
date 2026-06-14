#!/usr/bin/env python3
"""
ChArUcoキューブによる2カメラのポーズ推定スクリプト

capture_stereo_pair_images.pyで保存した画像ペアと camera_info.json を入力に、
画像内の ChArUco キューブ面を検出し、PnPでカメラ→キューブの姿勢を推定する。
さらに各ペアごとの相対姿勢（baseline）も計算して保存する。

Usage:
    python process_charuco_cube_pose.py
    python process_charuco_cube_pose.py --input_dir <path> --output_dir <path>
"""
import os
import cv2
import numpy as np
import json
import argparse
from pathlib import Path

# Default ChArUco cube pattern (large 200mm cube)
SQUARES_X = 5
SQUARES_Y = 5
SQUARE_SIZE = 35  # mm
MARKER_SIZE = 26  # mm

ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)

SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PKG_DIR = SCRIPT_DIR.parent
DEFAULT_INPUT_DIR = PKG_DIR / 'output' / 'images'
DEFAULT_OUTPUT_DIR = PKG_DIR / 'output' / 'poses'
DEFAULT_MODEL_PATH = PKG_DIR / 'data' / 'charuco_cube_200mm' / 'charuco_cube_3d_model_200mm.json'


def create_charuco_board(start_id=0):
    """指定した開始IDでCharucoボードを作成"""
    num_markers = (SQUARES_X * SQUARES_Y) // 2
    ids = np.arange(start_id, start_id + num_markers, dtype=np.int32)
    board = cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y),
                                   SQUARE_SIZE / 1000.0,
                                   MARKER_SIZE / 1000.0,
                                   ARUCO_DICT,
                                   ids)
    return board


def load_camera_info(camera_info_path):
    """camera_info.json からカメラパラメータを読み込み

    capture_stereo_pair_images.py で保存した形式（intrinsics.color フィールドを持つ）
    にも、生の D405 camera_info にも対応。
    """
    with open(camera_info_path, 'r') as f:
        camera_info = json.load(f)

    color = camera_info['intrinsics']['color']
    K = np.array([
        [color['fx'], 0, color['ppx']],
        [0, color['fy'], color['ppy']],
        [0, 0, 1]
    ], dtype=np.float64)
    D = np.array(color['coeffs'], dtype=np.float64)
    return K, D, camera_info


def load_3d_model(model_path):
    with open(model_path, 'r') as f:
        return json.load(f)


def detect_aruco_markers(img, aruco_dict):
    """AruCoマーカーを検出"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    detector_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, detector_params)
    marker_corners, marker_ids, rejected = detector.detectMarkers(gray)

    face_id = None
    if marker_ids is not None and len(marker_ids) > 0:
        min_id = marker_ids.min()
        face_id = (min_id // 10) * 10  # 0, 10, 20, 30, 40, 50

    return marker_corners, marker_ids, face_id


def marker_face_candidates(model, marker_id):
    mapping = model.get('marker_id_mapping', {}).get(str(marker_id))
    if mapping is None:
        return []
    if isinstance(mapping, list):
        return [int(m['face_id']) for m in mapping]
    return [int(mapping['face_id'])]


def determine_face_from_markers(marker_ids, model):
    """検出されたマーカーIDから面を特定"""
    if marker_ids is None or len(marker_ids) == 0:
        return None, {}

    face_scores = {}
    for mid in marker_ids.flatten():
        for face_id in marker_face_candidates(model, mid):
            face_scores[face_id] = face_scores.get(face_id, 0) + 1

    if not face_scores:
        return None, {}

    best_face = max(face_scores.items(), key=lambda x: x[1])[0]
    return best_face, face_scores


def estimate_camera_pose_from_markers(marker_corners, marker_ids, face_id, K, D, model):
    """3Dモデルのマーカーコーナー位置を使ってカメラポーズを推定"""
    if marker_ids is None or len(marker_ids) < 1:
        return None, None, False

    if face_id is None or str(face_id) not in model['faces']:
        return None, None, False

    face_data = model['faces'][str(face_id)]
    markers_data = face_data['markers']

    obj_points = []
    img_points = []

    for i, mid in enumerate(marker_ids.flatten()):
        mid_str = str(mid)
        if mid_str in markers_data:
            corners_3d = np.array(markers_data[mid_str]['corners_3d'])
            corners_2d = marker_corners[i][0]
            obj_points.append(corners_3d)
            img_points.append(corners_2d)

    if len(obj_points) < 1:
        return None, None, False

    obj_points = np.vstack(obj_points).astype(np.float32)
    img_points = np.vstack(img_points).astype(np.float32)

    success, rvec, tvec = cv2.solvePnP(obj_points, img_points, K, D)
    return rvec, tvec, success


def calculate_camera_position(rvec, tvec):
    """カメラ位置をワールド座標で計算"""
    R, _ = cv2.Rodrigues(rvec)
    camera_pos = -R.T @ tvec
    return camera_pos.flatten(), R


def draw_axis(img, rvec, tvec, K, D, length=0.05):
    cv2.drawFrameAxes(img, K, D, rvec, tvec, length)
    return img


def draw_detection_info(img, face_id, num_markers, camera_name):
    cv2.putText(img, f"{camera_name}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(img, f"Face: {face_id}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(img, f"Markers: {num_markers}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    return img


def calculate_relative_pose(rvec0, tvec0, rvec1, tvec1):
    """カメラ0からカメラ1への相対ポーズ"""
    R0, _ = cv2.Rodrigues(rvec0)
    R1, _ = cv2.Rodrigues(rvec1)

    R_rel = R1 @ R0.T
    t_rel = tvec1 - R_rel @ tvec0

    cam0_pos = -R0.T @ tvec0
    cam1_pos = -R1.T @ tvec1
    baseline = np.linalg.norm(cam1_pos - cam0_pos)

    return R_rel, t_rel, baseline


def process_image_pair(img0_path, img1_path, K0, D0, K1, D1, model, output_dir, timestamp):
    img0 = cv2.imread(str(img0_path))
    img1 = cv2.imread(str(img1_path))

    if img0 is None or img1 is None:
        print(f"  Error: Could not load images")
        return None

    result = {
        'timestamp': timestamp,
        'cam0': {'image': str(img0_path), 'success': False},
        'cam1': {'image': str(img1_path), 'success': False}
    }

    # cam0
    marker_corners0, marker_ids0, _ = detect_aruco_markers(img0, ARUCO_DICT)
    face_id0, _ = determine_face_from_markers(marker_ids0, model)

    img0_vis = img0.copy()
    if marker_ids0 is not None and face_id0 is not None:
        rvec0, tvec0, success0 = estimate_camera_pose_from_markers(
            marker_corners0, marker_ids0, face_id0, K0, D0, model
        )
        if success0:
            cam0_pos, _ = calculate_camera_position(rvec0, tvec0)
            result['cam0'] = {
                'image': str(img0_path),
                'success': True,
                'face_id': int(face_id0),
                'num_markers': int(len(marker_ids0)),
                'rvec': rvec0.flatten().tolist(),
                'tvec': tvec0.flatten().tolist(),
                'camera_position': cam0_pos.tolist()
            }
            cv2.aruco.drawDetectedMarkers(img0_vis, marker_corners0, marker_ids0)
            img0_vis = draw_axis(img0_vis, rvec0, tvec0, K0, D0)
            img0_vis = draw_detection_info(img0_vis, face_id0, len(marker_ids0), "cam0")
        else:
            cv2.putText(img0_vis, "cam0: PnP failed", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        cv2.putText(img0_vis, "cam0: No markers / face", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # cam1
    marker_corners1, marker_ids1, _ = detect_aruco_markers(img1, ARUCO_DICT)
    face_id1, _ = determine_face_from_markers(marker_ids1, model)

    img1_vis = img1.copy()
    if marker_ids1 is not None and face_id1 is not None:
        rvec1, tvec1, success1 = estimate_camera_pose_from_markers(
            marker_corners1, marker_ids1, face_id1, K1, D1, model
        )
        if success1:
            cam1_pos, _ = calculate_camera_position(rvec1, tvec1)
            result['cam1'] = {
                'image': str(img1_path),
                'success': True,
                'face_id': int(face_id1),
                'num_markers': int(len(marker_ids1)),
                'rvec': rvec1.flatten().tolist(),
                'tvec': tvec1.flatten().tolist(),
                'camera_position': cam1_pos.tolist()
            }
            cv2.aruco.drawDetectedMarkers(img1_vis, marker_corners1, marker_ids1)
            img1_vis = draw_axis(img1_vis, rvec1, tvec1, K1, D1)
            img1_vis = draw_detection_info(img1_vis, face_id1, len(marker_ids1), "cam1")
        else:
            cv2.putText(img1_vis, "cam1: PnP failed", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        cv2.putText(img1_vis, "cam1: No markers / face", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # 相対ポーズ
    if result['cam0']['success'] and result['cam1']['success']:
        rvec0 = np.array(result['cam0']['rvec']).reshape(3, 1)
        tvec0 = np.array(result['cam0']['tvec']).reshape(3, 1)
        rvec1 = np.array(result['cam1']['rvec']).reshape(3, 1)
        tvec1 = np.array(result['cam1']['tvec']).reshape(3, 1)

        R_rel, t_rel, baseline = calculate_relative_pose(rvec0, tvec0, rvec1, tvec1)

        result['relative_pose'] = {
            'baseline_m': float(baseline),
            'baseline_mm': float(baseline * 1000),
            'relative_rotation': R_rel.tolist(),
            'relative_translation': t_rel.flatten().tolist()
        }

        print(f"  Baseline: {baseline * 1000:.2f} mm")

    # 結果画像保存
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    h0, w0 = img0_vis.shape[:2]
    h1, w1 = img1_vis.shape[:2]
    max_h = max(h0, h1)
    if h0 < max_h:
        img0_vis = cv2.copyMakeBorder(img0_vis, 0, max_h - h0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    if h1 < max_h:
        img1_vis = cv2.copyMakeBorder(img1_vis, 0, max_h - h1, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))

    combined = np.hstack([img0_vis, img1_vis])

    if 'relative_pose' in result:
        cv2.putText(combined, f"Baseline: {result['relative_pose']['baseline_mm']:.2f} mm",
                    (combined.shape[1] // 2 - 150, combined.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imwrite(str(output_dir / f"pose_{timestamp}.png"), combined)

    with open(output_dir / f"pose_{timestamp}.json", 'w') as f:
        json.dump(result, f, indent=2)

    return result


def main():
    parser = argparse.ArgumentParser(description='ChArUcoキューブによる2カメラのポーズ推定')
    parser.add_argument('--input_dir', type=str, default=str(DEFAULT_INPUT_DIR),
                        help='入力画像ディレクトリ (capture_stereo_pair_images.pyの出力)')
    parser.add_argument('--output_dir', type=str, default=str(DEFAULT_OUTPUT_DIR),
                        help='出力ディレクトリ')
    parser.add_argument('--model', type=str, default=str(DEFAULT_MODEL_PATH),
                        help='3Dモデルファイルパス')
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    model_path = Path(args.model)

    if not model_path.exists():
        print(f"Error: Model file not found: {model_path}")
        return

    print(f"Loading 3D model: {model_path}")
    model = load_3d_model(model_path)
    print(f"  Board size: {model['board_size_m'] * 1000} mm")

    cam0_info_path = input_dir / 'cam0' / 'camera_info.json'
    cam1_info_path = input_dir / 'cam1' / 'camera_info.json'

    if not cam0_info_path.exists() or not cam1_info_path.exists():
        print(f"Error: camera_info.json not found in {input_dir}/cam[01]/")
        return

    print(f"Loading camera parameters...")
    K0, D0, info0 = load_camera_info(cam0_info_path)
    K1, D1, info1 = load_camera_info(cam1_info_path)
    print(f"  cam0: {info0.get('camera_name', 'unknown')}")
    print(f"  cam1: {info1.get('camera_name', 'unknown')}")

    cam0_images = sorted((input_dir / 'cam0').glob('color_*.png'))
    print(f"\nFound {len(cam0_images)} images in cam0")

    successful = 0
    failed = 0
    all_results = []

    for cam0_img in cam0_images:
        timestamp = cam0_img.stem.replace('color_', '')
        cam1_img = input_dir / 'cam1' / f'color_{timestamp}.png'

        if not cam1_img.exists():
            print(f"Skipping {timestamp}: cam1 image not found")
            continue

        print(f"\nProcessing: {timestamp}")
        result = process_image_pair(cam0_img, cam1_img, K0, D0, K1, D1, model, output_dir, timestamp)

        if result and result['cam0']['success'] and result['cam1']['success']:
            successful += 1
            all_results.append(result)
        else:
            failed += 1

    summary = {
        'total_pairs': successful + failed,
        'successful': successful,
        'failed': failed,
        'results': all_results
    }
    with open(output_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"SUMMARY")
    print(f"{'=' * 60}")
    print(f"Total pairs: {successful + failed}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Output: {output_dir}")

    if all_results:
        baselines = [r['relative_pose']['baseline_mm']
                     for r in all_results if 'relative_pose' in r]
        if baselines:
            print(f"\nBaseline statistics:")
            print(f"  Mean: {np.mean(baselines):.2f} mm")
            print(f"  Std:  {np.std(baselines):.2f} mm")
            print(f"  Min:  {np.min(baselines):.2f} mm")
            print(f"  Max:  {np.max(baselines):.2f} mm")


if __name__ == '__main__':
    main()
