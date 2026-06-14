#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2台のカメラの depth scale を統一するキャリブツール

手順:
  1. 両カメラの視野中央に既知サイズの平面物体(キューブの面、本など)を置く
  2. このスクリプトを実行 → 各カメラの中央領域のmedian depthを取得
  3. 既知距離(--ref_dist)を入力すれば、両カメラを既知距離に合わせる scale を算出
     未指定なら、cam0の値を基準にcam1の scale を算出
  4. 結果を JSON に保存。per_camera_pointcloud_publisher.py が読み込んで使う

Usage:
  rosrun multi_camera_extrinsic_calib calibrate_depth_scale.py
  rosrun multi_camera_extrinsic_calib calibrate_depth_scale.py _ref_dist:=0.30
  rosrun multi_camera_extrinsic_calib calibrate_depth_scale.py _roi_size:=80
"""
import os
import json
from pathlib import Path

import numpy as np
import rospy
from sensor_msgs.msg import Image

SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PKG_DIR = SCRIPT_DIR.parent
DEFAULT_OUT = PKG_DIR / 'output' / 'result' / 'depth_scale.json'


def imgmsg_to_depth(msg):
    return np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width).copy()


def get_center_median(ns, roi_half, n_frames=20, timeout=10.0):
    """指定camera_nsの depth トピックから center ROI の median を取得"""
    samples = []
    received = {'msg': None}

    def cb(msg):
        received['msg'] = msg

    sub = rospy.Subscriber(f'/{ns}/depth', Image, cb, queue_size=1, tcp_nodelay=True)

    rospy.loginfo(f"[{ns}] sampling {n_frames} frames...")
    t0 = rospy.get_time()
    last_seq = -1
    while len(samples) < n_frames and (rospy.get_time() - t0) < timeout:
        if received['msg'] is not None and received['msg'].header.seq != last_seq:
            msg = received['msg']
            last_seq = msg.header.seq
            depth = imgmsg_to_depth(msg)
            h, w = depth.shape
            cy, cx = h // 2, w // 2
            roi = depth[cy - roi_half:cy + roi_half, cx - roi_half:cx + roi_half]
            valid = roi[(np.isfinite(roi)) & (roi > 0.05) & (roi < 0.495)]
            if valid.size > 100:
                samples.append(np.median(valid))
        rospy.sleep(0.05)

    sub.unregister()
    if not samples:
        return None
    return float(np.median(samples))


def main():
    rospy.init_node('calibrate_depth_scale', anonymous=True)

    cam0 = rospy.get_param('~cam0', 'stereo_cam')
    cam1 = rospy.get_param('~cam1', 'side_cam')
    ref_dist = rospy.get_param('~ref_dist', 0.0)  # m, 0=cam0基準
    roi_size = rospy.get_param('~roi_size', 60)   # 中央ROIの半径(pixel)
    n_frames = rospy.get_param('~n_frames', 20)
    out_path = rospy.get_param('~output', str(DEFAULT_OUT))

    rospy.loginfo("=== Depth Scale Calibration ===")
    rospy.loginfo("Place a flat reference (cube face, book, ...) at the center of BOTH cameras")
    rospy.loginfo("ROI half-size = %d px, frames = %d", roi_size, n_frames)
    if ref_dist > 0:
        rospy.loginfo("Reference distance = %.4f m (will rescale both cameras)", ref_dist)
    else:
        rospy.loginfo("No ref_dist; will use %s as baseline (scale=1.0) and adjust %s", cam0, cam1)

    rospy.sleep(2.0)

    z0 = get_center_median(cam0, roi_size, n_frames)
    z1 = get_center_median(cam1, roi_size, n_frames)

    if z0 is None or z1 is None:
        rospy.logerr("Failed to get depth samples (z0=%s, z1=%s)", z0, z1)
        return

    rospy.loginfo("[%s] median center depth = %.4f m", cam0, z0)
    rospy.loginfo("[%s] median center depth = %.4f m", cam1, z1)

    if ref_dist > 0:
        scale0 = ref_dist / z0
        scale1 = ref_dist / z1
    else:
        scale0 = 1.0
        scale1 = z0 / z1

    rospy.loginfo("=== Result ===")
    rospy.loginfo("[%s] depth_scale = %.6f  (raw %.4f -> %.4f m)",
                  cam0, scale0, z0, z0 * scale0)
    rospy.loginfo("[%s] depth_scale = %.6f  (raw %.4f -> %.4f m)",
                  cam1, scale1, z1, z1 * scale1)
    rospy.loginfo("Discrepancy before correction: %.1f mm", abs(z0 - z1) * 1000)
    rospy.loginfo("Discrepancy after correction:  %.1f mm",
                  abs(z0 * scale0 - z1 * scale1) * 1000)

    out = {
        'cam0': cam0, 'cam1': cam1,
        'ref_dist_m': ref_dist if ref_dist > 0 else None,
        'measurements': {cam0: z0, cam1: z1},
        'scales': {cam0: scale0, cam1: scale1},
        'usage': (
            f"rosrun multi_camera_extrinsic_calib per_camera_pointcloud_publisher.py "
            f"_{cam0}_depth_scale:={scale0:.6f} _{cam1}_depth_scale:={scale1:.6f}"
        )
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    rospy.loginfo("Saved: %s", out_path)
    rospy.loginfo("\n  %s\n", out['usage'])


if __name__ == '__main__':
    main()
