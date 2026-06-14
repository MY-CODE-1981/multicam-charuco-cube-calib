#!/usr/bin/env python3
"""
3 カメラの extrinsics (バンドル調整出力) を colored point cloud で検証。

入力:
    <frame_dir>/cam{0,1,2}/{color.png, depth.png (uint16 mm, IR_left frame),
                            intrinsics.json}
    <extrinsics_json>  (optimize_camera_relative_pose_3cam.py の出力)

処理 (各カメラ):
    1. depth を IR_left 系で 3D に逆投影
    2. ir_left_to_color で color 系に変換
    3. 同じ点を color 画像にプロジェクトして RGB サンプリング
    4. バンドル extrinsics (cam0_to_camI, color 系基準) の逆で cam0 color 系に移動
    5. 3 雲を合成して PLY 保存 + (option) Open3D で表示

Usage:
    python verify_extrinsics_pointcloud.py \
        --frame_dir <path/to/<timestamp>> \
        --extrinsics <path/to/optimized_3cam_extrinsics.json> \
        --out_ply <path/to/merged.ply> \
        [--show]
"""
import os, json, argparse
from pathlib import Path
import numpy as np
import cv2


def back_project_ir_depth(depth_mm, intr, mask=None):
    """depth.png (uint16 mm, IR_left frame) を IR_left 3D に逆投影。
    mask が与えられたら mask>0 の画素のみ採用。"""
    ir = intr['ir_left']
    H, W = depth_mm.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z = depth_mm.astype(np.float32) / 1000.0
    valid = z > 0
    if mask is not None:
        valid &= (mask > 0)
    x = (u - ir['ppx']) * z / ir['fx']
    y = (v - ir['ppy']) * z / ir['fy']
    pts = np.stack([x, y, z], axis=-1)[valid]  # (N, 3) in IR_left frame
    return pts, valid


def transform(pts, R, t):
    return pts @ np.asarray(R).T + np.asarray(t).reshape(1, 3)


def sample_color_from_projection(pts_color_frame, color_bgr, color_intr):
    """色カメラ系の 3D 点を color 画像に投影して RGB (0..1) を取得"""
    z = pts_color_frame[:, 2]
    ok = z > 1e-4
    u = pts_color_frame[ok, 0] / z[ok] * color_intr['fx'] + color_intr['ppx']
    v = pts_color_frame[ok, 1] / z[ok] * color_intr['fy'] + color_intr['ppy']
    H, W = color_bgr.shape[:2]
    in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    rgb = np.zeros((pts_color_frame.shape[0], 3), dtype=np.float32)
    idx = np.where(ok)[0][in_img]
    ui = u[in_img].astype(int); vi = v[in_img].astype(int)
    rgb[idx] = color_bgr[vi, ui][:, ::-1] / 255.0  # BGR → RGB
    valid = np.zeros(pts_color_frame.shape[0], dtype=bool)
    valid[idx] = True
    return rgb, valid


def load_cam(cam_dir):
    color = cv2.imread(str(cam_dir / 'color.png'), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(cam_dir / 'depth.png'), cv2.IMREAD_UNCHANGED)
    with open(cam_dir / 'intrinsics.json') as f:
        intr = json.load(f)
    return color, depth, intr


def save_ply_colored(path, pts, rgb):
    assert pts.shape[0] == rgb.shape[0]
    n = pts.shape[0]
    with open(path, 'wb') as f:
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {n}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            "end_header\n"
        )
        f.write(header.encode())
        arr = np.zeros(n, dtype=[('xyz', np.float32, 3),
                                 ('rgb', np.uint8, 3)])
        arr['xyz'] = pts.astype(np.float32)
        arr['rgb'] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        f.write(arr.tobytes())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--frame_dir', required=True,
                   help='<ts> dir with cam{0,1,2}/color.png depth.png intrinsics.json')
    p.add_argument('--extrinsics', required=True,
                   help='optimized_3cam_extrinsics.json')
    p.add_argument('--out_ply', required=True)
    p.add_argument('--max_depth', type=float, default=1.5,
                   help='距離フィルタ (m)')
    p.add_argument('--voxel', type=float, default=0.0,
                   help='voxel downsample size (m), 0=off')
    p.add_argument('--sor_k', type=int, default=0,
                   help='Statistical Outlier Removal: 近傍点数 k (0=無効)')
    p.add_argument('--sor_std', type=float, default=2.0,
                   help='SOR: 平均距離が μ+std×σ を超える点を除外')
    p.add_argument('--radius', type=float, default=0.0,
                   help='Radius outlier removal の半径 [m] (0=無効)')
    p.add_argument('--radius_min_pts', type=int, default=10,
                   help='Radius 内最低点数')
    p.add_argument('--cluster_eps', type=float, default=0.0,
                   help='DBSCAN eps [m] (>0 で最大クラスタ抽出)')
    p.add_argument('--cluster_min_pts', type=int, default=30,
                   help='DBSCAN min_points')
    p.add_argument('--show', action='store_true',
                   help='Open3D で可視化 (GUI 必要)')
    p.add_argument('--bbox_json', type=str, default=None,
                   help='SAM3 bbox JSON (cam{i}.png キー)。指定時は bbox 内のみ抽出')
    p.add_argument('--mask_dir', type=str, default=None,
                   help='SAM3 mask PNG ディレクトリ (cam{i}_mask.png)。bbox より優先')
    p.add_argument('--mask_erode', type=int, default=0,
                   help='mask を N pixel erode (FFS depth のエッジ noise 除去)')
    args = p.parse_args()

    with open(args.extrinsics) as f:
        ext = json.load(f)
    # camI の color frame から cam0 color frame への変換 (T_0<-I = T_0_to_I の逆)
    # ext['cam0_to_cam1'] は (R,t) such that P_cam1 = R P_cam0 + t
    # 逆: P_cam0 = R^T (P_cam1 - t) = R^T P_cam1 - R^T t
    def inv_Rt(R, t):
        R = np.asarray(R); t = np.asarray(t)
        return R.T, (-R.T @ t).flatten()
    R10, t10 = inv_Rt(ext['cam0_to_cam1']['R'], ext['cam0_to_cam1']['t'])
    R20, t20 = inv_Rt(ext['cam0_to_cam2']['R'], ext['cam0_to_cam2']['t'])
    T_cam0_from = {
        0: (np.eye(3), np.zeros(3)),
        1: (R10, t10),
        2: (R20, t20),
    }

    frame_dir = Path(args.frame_dir)
    all_pts, all_rgb = [], []
    # Per-cam debug color (R/G/B) を merged 別バージョンとしても同時保存
    debug_rgb_per_cam = [(1.0, 0.1, 0.1), (0.1, 1.0, 0.1), (0.1, 0.1, 1.0)]
    all_pts_debug, all_rgb_debug = [], []

    bbox_map = {}
    if args.bbox_json:
        with open(args.bbox_json) as f:
            bbox_map = json.load(f)

    for i in range(3):
        color, depth, intr = load_cam(frame_dir / f'cam{i}')

        # 手領域マスク決定 (mask_dir > bbox_json > なし)
        cam_mask = None
        if args.mask_dir:
            mp = Path(args.mask_dir) / f'cam{i}_mask.png'
            if mp.exists():
                cam_mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if cam_mask.shape != depth.shape:
                    cam_mask = cv2.resize(cam_mask, (depth.shape[1], depth.shape[0]),
                                          interpolation=cv2.INTER_NEAREST)
        elif f'cam{i}.png' in bbox_map:
            x0, y0, x1, y1 = bbox_map[f'cam{i}.png']['bbox']
            cam_mask = np.zeros(depth.shape, dtype=np.uint8)
            cam_mask[int(y0):int(y1), int(x0):int(x1)] = 255
        if cam_mask is not None and args.mask_erode > 0:
            k = args.mask_erode
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*k+1, 2*k+1))
            cam_mask = cv2.erode(cam_mask, kernel)
        # 1) depth → IR_left frame 3D (mask 内のみ)
        pts_ir, _ = back_project_ir_depth(depth, intr, mask=cam_mask)
        # 2) IR_left → color frame
        R_ic = np.array(intr['ir_left_to_color']['R']).reshape(3, 3)
        t_ic = np.array(intr['ir_left_to_color']['T'])
        pts_c = transform(pts_ir, R_ic, t_ic)
        # 3) RGB sampling
        rgb, valid = sample_color_from_projection(pts_c, color, intr['color'])
        pts_c = pts_c[valid]; rgb = rgb[valid]
        # max_depth filter
        mdep = pts_c[:, 2] < args.max_depth
        pts_c = pts_c[mdep]; rgb = rgb[mdep]
        # 4) → cam0 color frame
        R_to_cam0, t_to_cam0 = T_cam0_from[i]
        pts_0 = transform(pts_c, R_to_cam0, t_to_cam0)
        print(f"  cam{i}: {pts_0.shape[0]:7d} pts")
        all_pts.append(pts_0); all_rgb.append(rgb)
        all_pts_debug.append(pts_0)
        all_rgb_debug.append(np.tile(debug_rgb_per_cam[i],
                                     (pts_0.shape[0], 1)).astype(np.float32))

    merged_pts = np.vstack(all_pts)
    merged_rgb = np.vstack(all_rgb)
    print(f"Merged: {merged_pts.shape[0]} points")

    # optional voxel downsample / SOR / radius / cluster (Open3D があれば)
    debug_pts = np.vstack(all_pts_debug)
    debug_rgb = np.vstack(all_rgb_debug)
    need_post = (args.voxel > 0 or args.sor_k > 0 or args.radius > 0
                 or args.cluster_eps > 0)
    if need_post:
        try:
            import open3d as o3d
            def post(pts, rgb):
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(pts)
                pcd.colors = o3d.utility.Vector3dVector(rgb)
                if args.voxel > 0:
                    pcd = pcd.voxel_down_sample(args.voxel)
                if args.sor_k > 0:
                    pcd, _ = pcd.remove_statistical_outlier(
                        nb_neighbors=args.sor_k, std_ratio=args.sor_std)
                if args.radius > 0:
                    pcd, _ = pcd.remove_radius_outlier(
                        nb_points=args.radius_min_pts, radius=args.radius)
                if args.cluster_eps > 0 and len(pcd.points) > 0:
                    labels = np.array(pcd.cluster_dbscan(
                        eps=args.cluster_eps, min_points=args.cluster_min_pts))
                    if labels.max() >= 0:
                        # 最大クラスタを残す (-1 はノイズ)
                        sizes = np.bincount(labels[labels >= 0])
                        biggest = int(np.argmax(sizes))
                        keep = labels == biggest
                        pcd = pcd.select_by_index(np.where(keep)[0])
                        print(f"  DBSCAN: {len(sizes)} clusters, "
                              f"kept biggest with {sizes[biggest]} pts "
                              f"(noise: {(labels == -1).sum()})")
                    else:
                        print("  DBSCAN: no cluster found")
                return np.asarray(pcd.points), np.asarray(pcd.colors)
            n0 = merged_pts.shape[0]
            merged_pts, merged_rgb = post(merged_pts, merged_rgb)
            debug_pts, debug_rgb = post(debug_pts, debug_rgb)
            print(f"After post-process: {n0} -> {merged_pts.shape[0]} points")
        except ImportError:
            print("open3d not installed, skipping post-process")

    out_path = Path(args.out_ply)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_ply_colored(str(out_path), merged_pts, merged_rgb)
    print(f"Saved {out_path}")

    debug_path = out_path.with_name(out_path.stem + '_cam_colored.ply')
    save_ply_colored(str(debug_path), debug_pts, debug_rgb)
    print(f"Saved {debug_path} (cam0=R cam1=G cam2=B)")

    if args.show:
        try:
            import open3d as o3d
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(merged_pts)
            pcd.colors = o3d.utility.Vector3dVector(merged_rgb)
            o3d.visualization.draw_geometries([pcd],
                window_name='3-cam merged (cam0 frame)')
        except ImportError:
            print("open3d not installed; install with: pip install open3d")


if __name__ == '__main__':
    main()
