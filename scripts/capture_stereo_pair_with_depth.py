#!/usr/bin/env python3
"""
2台のステレオカメラの left rectified 画像 + depth を同期取得するスクリプト

`capture_stereo_pair_images.py` の depth 対応版。既存スクリプトはそのまま残し、
ジョイント最適化 (charuco + pointcloud) 用のデータ収集はこちらで行う。

  - color: /<cam>/left/image_rect (bgr8/rgb8)
  - depth: /<cam>/depth (32FC1, meters)  ※ FFS 出力想定
  - info : /<cam>/left/camera_info_rect

保存形式:
  cam{0,1}/color_<ts>.png   : BGR8 PNG
  cam{0,1}/depth_<ts>.png   : 16bit PNG (mm 単位, 0=invalid)
  cam{0,1}/camera_info.json : K, D, R, P

Usage:
    python capture_stereo_pair_with_depth.py                        # 表示のみ
    python capture_stereo_pair_with_depth.py --save                 # 's' で保存
    python capture_stereo_pair_with_depth.py --cam0 stereo_cam --cam1 side_cam --save
"""
import os
import sys
import argparse
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import cv2

import rospy
import message_filters
from sensor_msgs.msg import Image, CameraInfo


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT_DIR = os.path.join(SCRIPT_DIR, '..', 'output', 'images_with_depth')


def imgmsg_to_bgr(msg):
    enc = msg.encoding
    if enc in ('bgr8', 'rgb8'):
        buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        if enc == 'rgb8':
            buf = cv2.cvtColor(buf, cv2.COLOR_RGB2BGR)
        else:
            buf = buf.copy()
        return buf
    elif enc == 'mono8':
        buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width)
        return cv2.cvtColor(buf, cv2.COLOR_GRAY2BGR)
    else:
        raise ValueError(f"Unsupported encoding: {enc}")


def imgmsg_to_depth_meters(msg):
    """FFS の depth (32FC1, meters) を float32 ndarray にデコード"""
    if msg.encoding == '32FC1':
        return np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width).copy()
    if msg.encoding == '16UC1':
        d = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width).astype(np.float32)
        return d / 1000.0
    raise ValueError(f"Unsupported depth encoding: {msg.encoding}")


def depth_meters_to_uint16_mm(depth_m):
    """meters の float depth → mm の uint16 (PNG 保存用)。NaN/負値/65.535m超は 0"""
    d = depth_m.copy()
    d[~np.isfinite(d)] = 0.0
    d[d < 0] = 0.0
    d_mm = np.round(d * 1000.0)
    d_mm[d_mm > 65535] = 0  # 範囲外は invalid 扱い
    return d_mm.astype(np.uint16)


def colorize_depth(depth_m, vmin=0.05, vmax=0.6):
    """表示用に depth を colormap 化"""
    d = depth_m.copy()
    d[~np.isfinite(d)] = 0.0
    valid = d > 0
    norm = np.zeros_like(d, dtype=np.uint8)
    if valid.any():
        clipped = np.clip(d, vmin, vmax)
        norm[valid] = (255 * (clipped[valid] - vmin) / (vmax - vmin)).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_JET)


class StereoPairWithDepthCapture:

    def __init__(self, cam0_name, cam1_name, output_dir, save_enabled, slop=0.15):
        self.cam0_name = cam0_name
        self.cam1_name = cam1_name
        self.output_dir = Path(output_dir)
        self.save_enabled = save_enabled

        # latest: dict with keys color0/1, depth0/1, stamp
        self.latest = None

        if save_enabled:
            (self.output_dir / 'cam0').mkdir(parents=True, exist_ok=True)
            (self.output_dir / 'cam1').mkdir(parents=True, exist_ok=True)

        self.cam0_info = None
        self.cam1_info = None
        self._fetch_camera_info()

        sub_l0 = message_filters.Subscriber(f'/{cam0_name}/left/image_rect', Image)
        sub_l1 = message_filters.Subscriber(f'/{cam1_name}/left/image_rect', Image)
        sub_d0 = message_filters.Subscriber(f'/{cam0_name}/depth', Image)
        sub_d1 = message_filters.Subscriber(f'/{cam1_name}/depth', Image)
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [sub_l0, sub_l1, sub_d0, sub_d1], queue_size=10, slop=slop
        )
        self.ts.registerCallback(self._sync_callback)
        rospy.loginfo("4-topic sync (color×2 + depth×2), slop=%.2fs", slop)

    def _fetch_camera_info(self):
        rospy.loginfo("Waiting for camera_info_rect topics...")
        try:
            info0 = rospy.wait_for_message(
                f'/{self.cam0_name}/left/camera_info_rect', CameraInfo, timeout=10.0)
            info1 = rospy.wait_for_message(
                f'/{self.cam1_name}/left/camera_info_rect', CameraInfo, timeout=10.0)
        except rospy.ROSException as e:
            rospy.logerr("Failed to receive camera_info_rect: %s", e)
            sys.exit(1)

        self.cam0_info = self._camera_info_to_dict(info0, self.cam0_name)
        self.cam1_info = self._camera_info_to_dict(info1, self.cam1_name)

        rospy.loginfo("Got camera_info: %s (%dx%d), %s (%dx%d)",
                      self.cam0_name, info0.width, info0.height,
                      self.cam1_name, info1.width, info1.height)

        if self.save_enabled:
            self._save_camera_info()

    @staticmethod
    def _camera_info_to_dict(msg, name):
        K = np.array(msg.K).reshape(3, 3)
        return {
            'camera_name': name,
            'width': msg.width,
            'height': msg.height,
            'distortion_model': msg.distortion_model,
            'D': list(msg.D),
            'K': K.flatten().tolist(),
            'R': list(msg.R),
            'P': list(msg.P),
            'intrinsics': {
                'color': {
                    'width': msg.width,
                    'height': msg.height,
                    'fx': float(K[0, 0]),
                    'fy': float(K[1, 1]),
                    'ppx': float(K[0, 2]),
                    'ppy': float(K[1, 2]),
                    'model': msg.distortion_model,
                    'coeffs': list(msg.D),
                }
            }
        }

    def _save_camera_info(self):
        with open(self.output_dir / 'cam0' / 'camera_info.json', 'w') as f:
            json.dump(self.cam0_info, f, indent=2)
        with open(self.output_dir / 'cam1' / 'camera_info.json', 'w') as f:
            json.dump(self.cam1_info, f, indent=2)
        rospy.loginfo("Saved camera_info.json to cam0/ and cam1/")

    def _sync_callback(self, color0, color1, depth0, depth1):
        try:
            c0 = imgmsg_to_bgr(color0)
            c1 = imgmsg_to_bgr(color1)
            d0 = imgmsg_to_depth_meters(depth0)
            d1 = imgmsg_to_depth_meters(depth1)
        except Exception as e:
            rospy.logwarn_throttle(2.0, "Decode error: %s", e)
            return
        self.latest = {
            'color0': c0, 'color1': c1,
            'depth0': d0, 'depth1': d1,
            'stamp': color0.header.stamp,
        }

    def save_pair(self, data):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

        cv2.imwrite(str(self.output_dir / 'cam0' / f'color_{ts}.png'), data['color0'])
        cv2.imwrite(str(self.output_dir / 'cam1' / f'color_{ts}.png'), data['color1'])

        d0_mm = depth_meters_to_uint16_mm(data['depth0'])
        d1_mm = depth_meters_to_uint16_mm(data['depth1'])
        cv2.imwrite(str(self.output_dir / 'cam0' / f'depth_{ts}.png'), d0_mm)
        cv2.imwrite(str(self.output_dir / 'cam1' / f'depth_{ts}.png'), d1_mm)

        return ts

    def run(self):
        save_count = 0
        rospy.loginfo("Streaming. Press 's' to save, 'q' to quit")

        rate = rospy.Rate(30)
        while not rospy.is_shutdown():
            if self.latest is None:
                rate.sleep()
                continue

            d = self.latest
            disp_c0 = d['color0'].copy()
            disp_c1 = d['color1'].copy()
            disp_d0 = colorize_depth(d['depth0'])
            disp_d1 = colorize_depth(d['depth1'])

            for img, lbl in [(disp_c0, f"{self.cam0_name} color"),
                             (disp_c1, f"{self.cam1_name} color"),
                             (disp_d0, f"{self.cam0_name} depth"),
                             (disp_d1, f"{self.cam1_name} depth")]:
                cv2.putText(img, lbl, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # depth は color と解像度違いの可能性 → リサイズ
            h0, w0 = disp_c0.shape[:2]
            h1, w1 = disp_c1.shape[:2]
            if disp_d0.shape[:2] != (h0, w0):
                disp_d0 = cv2.resize(disp_d0, (w0, h0))
            if disp_d1.shape[:2] != (h1, w1):
                disp_d1 = cv2.resize(disp_d1, (w1, h1))

            top = np.hstack([disp_c0, disp_c1]) if h0 == h1 else self._hstack_pad(disp_c0, disp_c1)
            bot = np.hstack([disp_d0, disp_d1]) if h0 == h1 else self._hstack_pad(disp_d0, disp_d1)
            combined = np.vstack([top, bot])

            display_height = 800
            if combined.shape[0] > display_height:
                scale = display_height / combined.shape[0]
                combined = cv2.resize(combined, None, fx=scale, fy=scale)

            cv2.imshow('Stereo Pair + Depth (top: color, bottom: depth)', combined)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('s') and self.save_enabled:
                ts = self.save_pair(d)
                save_count += 1
                rospy.loginfo("[%d] Saved color+depth: %s", save_count, ts)

            rate.sleep()

        cv2.destroyAllWindows()
        rospy.loginfo("Stopped. Total saved: %d", save_count)

    @staticmethod
    def _hstack_pad(a, b):
        max_h = max(a.shape[0], b.shape[0])
        if a.shape[0] < max_h:
            a = cv2.copyMakeBorder(a, 0, max_h - a.shape[0], 0, 0,
                                   cv2.BORDER_CONSTANT, value=(0, 0, 0))
        if b.shape[0] < max_h:
            b = cv2.copyMakeBorder(b, 0, max_h - b.shape[0], 0, 0,
                                   cv2.BORDER_CONSTANT, value=(0, 0, 0))
        return np.hstack([a, b])


def main():
    parser = argparse.ArgumentParser(
        description='2カメラの left rectified 画像 + depth を同期取得・保存')
    parser.add_argument('--save', action='store_true',
                        help="'s' で color+depth ペア保存を有効化")
    parser.add_argument('--cam0', type=str, default='stereo_cam')
    parser.add_argument('--cam1', type=str, default='side_cam')
    parser.add_argument('--output', type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--slop', type=float, default=0.15,
                        help='ApproximateTimeSynchronizer の slop 秒 (default 0.15)')
    args = parser.parse_args()

    rospy.init_node('capture_stereo_pair_with_depth', anonymous=True)

    rospy.loginfo("=== Capture Stereo Pair + Depth ===")
    rospy.loginfo("  cam0 color: /%s/left/image_rect", args.cam0)
    rospy.loginfo("  cam0 depth: /%s/depth", args.cam0)
    rospy.loginfo("  cam1 color: /%s/left/image_rect", args.cam1)
    rospy.loginfo("  cam1 depth: /%s/depth", args.cam1)
    rospy.loginfo("  output: %s", args.output)
    rospy.loginfo("  save: %s, slop: %.2fs", args.save, args.slop)

    cap = StereoPairWithDepthCapture(
        cam0_name=args.cam0,
        cam1_name=args.cam1,
        output_dir=args.output,
        save_enabled=args.save,
        slop=args.slop,
    )
    cap.run()


if __name__ == '__main__':
    main()
