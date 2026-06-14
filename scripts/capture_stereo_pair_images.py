#!/usr/bin/env python3
"""
2台のステレオカメラのleft rectified画像を同期取得するスクリプト

handcamera_driverのros_stereo_cam_rectified_publisher.pyから配信される
2つのカメラのleft rectified画像とcamera_infoを同期取得し、保存する。

Usage:
    python capture_stereo_pair_images.py                    # 表示のみ
    python capture_stereo_pair_images.py --save             # 's'キーで画像保存
    python capture_stereo_pair_images.py --cam0 stereo_cam --cam1 side_cam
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
DEFAULT_OUTPUT_DIR = os.path.join(SCRIPT_DIR, '..', 'output', 'images')


def imgmsg_to_bgr(msg):
    """cv_bridgeを使わずにImageメッセージをBGR ndarrayに変換

    bgr8 / rgb8 / mono8 をサポート。
    cv_bridge は numpy 2.x との互換性問題があるため自前実装する。
    """
    enc = msg.encoding
    if enc in ('bgr8', 'rgb8'):
        buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        if enc == 'rgb8':
            buf = cv2.cvtColor(buf, cv2.COLOR_RGB2BGR)
        else:
            buf = buf.copy()  # frombufferは read-only
        return buf
    elif enc == 'mono8':
        buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width)
        return cv2.cvtColor(buf, cv2.COLOR_GRAY2BGR)
    else:
        raise ValueError(f"Unsupported encoding: {enc}")


class StereoPairCapture:
    """2カメラのleft rectified画像を同期して取得・保存"""

    def __init__(self, cam0_name, cam1_name, output_dir, save_enabled):
        self.cam0_name = cam0_name
        self.cam1_name = cam1_name
        self.output_dir = Path(output_dir)
        self.save_enabled = save_enabled

        self.latest_pair = None  # (img0, img1, stamp)

        # 出力ディレクトリ作成
        if save_enabled:
            (self.output_dir / 'cam0').mkdir(parents=True, exist_ok=True)
            (self.output_dir / 'cam1').mkdir(parents=True, exist_ok=True)

        # camera_info を一度だけ取得して保存
        self.cam0_info = None
        self.cam1_info = None
        self._fetch_camera_info()

        # 同期サブスクライバ
        sub_l0 = message_filters.Subscriber(f'/{cam0_name}/left/image_rect', Image)
        sub_l1 = message_filters.Subscriber(f'/{cam1_name}/left/image_rect', Image)
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [sub_l0, sub_l1], queue_size=5, slop=0.1
        )
        self.ts.registerCallback(self._sync_callback)

    def _fetch_camera_info(self):
        """各カメラの camera_info_rect を一度だけ取得"""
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
            # color フィールド: process側で K, fx, fy, ppx, ppy として扱えるようにしておく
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

    def _sync_callback(self, msg0, msg1):
        try:
            img0 = imgmsg_to_bgr(msg0)
            img1 = imgmsg_to_bgr(msg1)
        except Exception as e:
            rospy.logwarn("Image decode error: %s", e)
            return
        self.latest_pair = (img0, img1, msg0.header.stamp)

    def save_pair(self, img0, img1):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # ms精度
        cv2.imwrite(str(self.output_dir / 'cam0' / f'color_{timestamp}.png'), img0)
        cv2.imwrite(str(self.output_dir / 'cam1' / f'color_{timestamp}.png'), img1)
        return timestamp

    def run(self):
        """メインループ: 表示と's'キー保存"""
        save_count = 0
        rospy.loginfo("Streaming. Press 's' to save, 'q' to quit")

        rate = rospy.Rate(30)
        while not rospy.is_shutdown():
            if self.latest_pair is None:
                rate.sleep()
                continue

            img0, img1, _ = self.latest_pair

            # 表示
            disp0 = img0.copy()
            disp1 = img1.copy()
            cv2.putText(disp0, f"{self.cam0_name} (left rect)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(disp1, f"{self.cam1_name} (left rect)", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # 横並び表示（高さを揃える）
            h0, w0 = disp0.shape[:2]
            h1, w1 = disp1.shape[:2]
            max_h = max(h0, h1)
            if h0 < max_h:
                disp0 = cv2.copyMakeBorder(disp0, 0, max_h - h0, 0, 0,
                                           cv2.BORDER_CONSTANT, value=(0, 0, 0))
            if h1 < max_h:
                disp1 = cv2.copyMakeBorder(disp1, 0, max_h - h1, 0, 0,
                                           cv2.BORDER_CONSTANT, value=(0, 0, 0))
            combined = np.hstack([disp0, disp1])

            # 大きすぎたら縮小
            display_height = 700
            if combined.shape[0] > display_height:
                scale = display_height / combined.shape[0]
                combined = cv2.resize(combined, None, fx=scale, fy=scale)

            cv2.imshow('Stereo Pair (left rectified)', combined)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('s') and self.save_enabled:
                ts = self.save_pair(img0, img1)
                save_count += 1
                rospy.loginfo("[%d] Saved: %s", save_count, ts)

            rate.sleep()

        cv2.destroyAllWindows()
        rospy.loginfo("Stopped. Total saved: %d", save_count)


def main():
    parser = argparse.ArgumentParser(
        description='2つのステレオカメラのleft rectified画像を同期取得')
    parser.add_argument('--save', action='store_true',
                        help="'s'キーでの画像保存を有効化")
    parser.add_argument('--cam0', type=str, default='stereo_cam',
                        help='1つ目のカメラのROS名前空間 (default: stereo_cam)')
    parser.add_argument('--cam1', type=str, default='side_cam',
                        help='2つ目のカメラのROS名前空間 (default: side_cam)')
    parser.add_argument('--output', type=str, default=DEFAULT_OUTPUT_DIR,
                        help='画像保存ディレクトリ')
    args = parser.parse_args()

    rospy.init_node('capture_stereo_pair_images', anonymous=True)

    rospy.loginfo("=== Capture Stereo Pair Images ===")
    rospy.loginfo("  cam0: /%s/left/image_rect", args.cam0)
    rospy.loginfo("  cam1: /%s/left/image_rect", args.cam1)
    rospy.loginfo("  output: %s", args.output)
    rospy.loginfo("  save: %s", args.save)

    cap = StereoPairCapture(
        cam0_name=args.cam0,
        cam1_name=args.cam1,
        output_dir=args.output,
        save_enabled=args.save,
    )
    cap.run()


if __name__ == '__main__':
    main()
