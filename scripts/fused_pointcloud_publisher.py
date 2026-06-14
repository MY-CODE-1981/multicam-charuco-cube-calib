#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2カメラのdepth + colorをカラーポイントクラウド化し、cam0座標系で統合してpublish

入力:
  /<cam0>/left/image_rect      (sensor_msgs/Image, bgr8)
  /<cam0>/depth                (sensor_msgs/Image, 32FC1, meters)
  /<cam0>/left/camera_info_rect (sensor_msgs/CameraInfo, 内部パラメータ用)
  /<cam1>/left/image_rect
  /<cam1>/depth
  /<cam1>/left/camera_info_rect

  外部キャリブ: optimized_relative_pose.json (cam0 -> cam1 の R, t)

出力:
  /fused_pointcloud  (sensor_msgs/PointCloud2, frame_id=cam0_left, RGB付き)

Usage:
  rosrun multi_camera_extrinsic_calib fused_pointcloud_publisher.py
  rosrun multi_camera_extrinsic_calib fused_pointcloud_publisher.py \
      _cam0:=stereo_cam _cam1:=side_cam _calib_path:=/path/to/optimized_relative_pose.json
"""

import os
import json
import threading

import numpy as np
import rospy
import message_filters
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from std_msgs.msg import Header

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
DEFAULT_CALIB = os.path.join(PKG_DIR, 'output', 'result', 'optimized_relative_pose.json')


def imgmsg_to_bgr(msg):
    """sensor_msgs/Image (bgr8/rgb8) -> H x W x 3 uint8"""
    if msg.encoding in ('bgr8', 'rgb8'):
        buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()
        if msg.encoding == 'rgb8':
            buf = buf[:, :, ::-1].copy()
        return buf
    raise ValueError(f"Unsupported color encoding: {msg.encoding}")


def imgmsg_to_depth(msg):
    """sensor_msgs/Image (32FC1) -> H x W float32"""
    if msg.encoding != '32FC1':
        raise ValueError(f"Unsupported depth encoding: {msg.encoding}")
    return np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width).copy()


def make_pointcloud2(points_xyz, colors_bgr, frame_id, stamp):
    """xyz(N,3 float32) + bgr(N,3 uint8) -> PointCloud2 (xyz + rgb packed)"""
    n = points_xyz.shape[0]

    # rgb を float32 にパック (PCLの慣例)
    r = colors_bgr[:, 2].astype(np.uint32)
    g = colors_bgr[:, 1].astype(np.uint32)
    b = colors_bgr[:, 0].astype(np.uint32)
    rgb_uint = (r << 16) | (g << 8) | b
    rgb_float = rgb_uint.view(np.float32)

    arr = np.zeros(n, dtype=[
        ('x', np.float32),
        ('y', np.float32),
        ('z', np.float32),
        ('rgb', np.float32),
    ])
    arr['x'] = points_xyz[:, 0]
    arr['y'] = points_xyz[:, 1]
    arr['z'] = points_xyz[:, 2]
    arr['rgb'] = rgb_float

    msg = PointCloud2()
    msg.header = Header()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = n
    msg.fields = [
        PointField(name='x',   offset=0,  datatype=PointField.FLOAT32, count=1),
        PointField(name='y',   offset=4,  datatype=PointField.FLOAT32, count=1),
        PointField(name='z',   offset=8,  datatype=PointField.FLOAT32, count=1),
        PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 16
    msg.row_step = msg.point_step * n
    msg.is_dense = False
    msg.data = arr.tobytes()
    return msg


class CameraStream:
    """1カメラ分: K行列、最新の (color, depth, stamp) を保持"""
    def __init__(self, ns):
        self.ns = ns
        self.K = None
        self.lock = threading.Lock()
        self.latest = None  # (color_bgr, depth_m, stamp)

        rospy.Subscriber(f'/{ns}/left/camera_info_rect', CameraInfo,
                         self._info_cb, queue_size=1, tcp_nodelay=True)

        sub_color = message_filters.Subscriber(
            f'/{ns}/left/image_rect', Image, queue_size=1, tcp_nodelay=True)
        sub_depth = message_filters.Subscriber(
            f'/{ns}/depth', Image, queue_size=1, tcp_nodelay=True)
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [sub_color, sub_depth], queue_size=2, slop=0.1)
        self.ts.registerCallback(self._sync_cb)

    def _info_cb(self, msg):
        if self.K is None:
            self.K = np.array(msg.K).reshape(3, 3)
            rospy.loginfo(f"[{self.ns}] K: fx={self.K[0,0]:.1f} fy={self.K[1,1]:.1f} "
                          f"cx={self.K[0,2]:.1f} cy={self.K[1,2]:.1f}")

    def _sync_cb(self, color_msg, depth_msg):
        try:
            color = imgmsg_to_bgr(color_msg)
            depth = imgmsg_to_depth(depth_msg)
        except Exception as e:
            rospy.logwarn(f"[{self.ns}] decode error: {e}")
            return

        # color と depth のサイズが違う場合は color を depth に合わせる
        if color.shape[:2] != depth.shape[:2]:
            import cv2
            color = cv2.resize(color, (depth.shape[1], depth.shape[0]),
                               interpolation=cv2.INTER_LINEAR)

        with self.lock:
            self.latest = (color, depth, color_msg.header.stamp)

    def snapshot(self):
        with self.lock:
            return self.latest


class FusedPointCloudPublisher:
    def __init__(self):
        rospy.init_node('fused_pointcloud_publisher', anonymous=False)

        self.cam0 = rospy.get_param('~cam0', 'stereo_cam')
        self.cam1 = rospy.get_param('~cam1', 'side_cam')
        self.calib_path = rospy.get_param('~calib_path', DEFAULT_CALIB)
        self.min_depth = rospy.get_param('~min_depth', 0.05)   # m
        self.max_depth = rospy.get_param('~max_depth', 0.5)    # m
        # FFSはmax_depthでクリップする(無効値も0.5になる)。
        # これを除外するため、max_depth - clip_margin より上を捨てる
        self.clip_margin = rospy.get_param('~clip_margin', 0.005)  # m
        # ユークリッド距離フィルタ(カメラ原点から) 0で無効
        self.max_range = rospy.get_param('~max_range', 0.5)    # m
        self.rate_hz = rospy.get_param('~rate', 10.0)
        self.stride = rospy.get_param('~stride', 2)            # サブサンプル
        self.frame_id = rospy.get_param('~frame_id', f'{self.cam0}_left')
        # debug_color=True で cam0=赤, cam1=青に染めて整列を確認
        self.debug_color = rospy.get_param('~debug_color', False)
        # transform_inverse=True で逆方向 (cam0 -> cam1 と解釈) で変換
        self.transform_inverse = rospy.get_param('~transform_inverse', False)

        # 外部キャリブ読み込み
        with open(self.calib_path, 'r') as f:
            calib = json.load(f)
        R_json = np.array(calib['relative_pose']['rotation_matrix'], dtype=np.float64)
        t_json = np.array(calib['relative_pose']['tvec'], dtype=np.float64).reshape(3)

        # 通常: optimize_camera_relative_pose.py の慣例で
        #   X_cam1 = R @ X_cam0 + t
        # よって cam1 -> cam0 へ変換するには:
        #   X_cam0 = R^T @ (X_cam1 - t)
        if not self.transform_inverse:
            self.R_c1_to_c0 = R_json.T
            self.t_c1_to_c0 = -R_json.T @ t_json
        else:
            # 逆解釈: JSON の (R, t) が cam1 -> cam0 だった場合
            self.R_c1_to_c0 = R_json
            self.t_c1_to_c0 = t_json
        rospy.loginfo("transform_inverse = %s", self.transform_inverse)

        rospy.loginfo("Loaded extrinsic calibration: %s", self.calib_path)
        rospy.loginfo("  baseline: %.1f mm",
                      np.linalg.norm(t_json) * 1000)

        self.cam0_stream = CameraStream(self.cam0)
        self.cam1_stream = CameraStream(self.cam1)

        self.pub = rospy.Publisher('/fused_pointcloud', PointCloud2, queue_size=1)
        rospy.loginfo("FusedPointCloudPublisher ready")
        rospy.loginfo("  cam0 (reference): %s -> %s", self.cam0, self.frame_id)
        rospy.loginfo("  cam1 (transformed): %s", self.cam1)
        rospy.loginfo("  depth range: [%.3f, %.3f] m, stride=%d",
                      self.min_depth, self.max_depth, self.stride)

    @staticmethod
    def _depth_to_xyz(depth, K, stride, dmin, dmax):
        """depth -> N x 3 (camera frame, meters), N x 2 pixel index"""
        h, w = depth.shape
        ys, xs = np.mgrid[0:h:stride, 0:w:stride]
        d = depth[::stride, ::stride]

        valid = np.isfinite(d) & (d > dmin) & (d < dmax)
        ys = ys[valid]
        xs = xs[valid]
        d = d[valid]

        fx = K[0, 0]; fy = K[1, 1]
        cx = K[0, 2]; cy = K[1, 2]
        x = (xs - cx) * d / fx
        y = (ys - cy) * d / fy
        z = d
        xyz = np.stack([x, y, z], axis=1).astype(np.float32)
        return xyz, ys, xs

    def _build_one_cloud(self, stream, dmin, dmax):
        if stream.K is None:
            return None, None
        snap = stream.snapshot()
        if snap is None:
            return None, None
        color, depth, stamp = snap
        xyz, ys, xs = self._depth_to_xyz(depth, stream.K, self.stride, dmin, dmax)
        if xyz.shape[0] == 0:
            return None, None

        # ユークリッド距離フィルタ
        if self.max_range > 0:
            rng = np.linalg.norm(xyz, axis=1)
            mask = rng <= self.max_range
            xyz = xyz[mask]
            ys = ys[mask]
            xs = xs[mask]
            if xyz.shape[0] == 0:
                return None, None

        bgr = color[ys, xs]  # N x 3 uint8
        return xyz, bgr

    @staticmethod
    def _xyz_stats(name, xyz):
        if xyz is None or xyz.shape[0] == 0:
            rospy.loginfo_throttle(2.0, f"  [{name}] EMPTY")
            return
        c = np.median(xyz, axis=0)
        mn = np.min(xyz, axis=0)
        mx = np.max(xyz, axis=0)
        rospy.loginfo_throttle(2.0,
            f"  [{name}] N={xyz.shape[0]} median=({c[0]:+.3f},{c[1]:+.3f},{c[2]:+.3f}) "
            f"x=[{mn[0]:+.3f},{mx[0]:+.3f}] y=[{mn[1]:+.3f},{mx[1]:+.3f}] z=[{mn[2]:+.3f},{mx[2]:+.3f}]")

    def run(self):
        rate = rospy.Rate(self.rate_hz)
        # FFSがmax_depthでクリップした"偽の壁"を除外するため、上限を少し下げる
        effective_max = self.max_depth - self.clip_margin
        while not rospy.is_shutdown():
            xyz0, bgr0 = self._build_one_cloud(self.cam0_stream, self.min_depth, effective_max)
            xyz1, bgr1 = self._build_one_cloud(self.cam1_stream, self.min_depth, effective_max)
            self._xyz_stats('cam0(in cam0)', xyz0)
            self._xyz_stats('cam1(in cam1)', xyz1)

            parts_xyz, parts_bgr = [], []
            if xyz0 is not None:
                if self.debug_color:
                    bgr0 = np.tile(np.array([[0, 0, 255]], dtype=np.uint8),
                                   (xyz0.shape[0], 1))  # 赤
                parts_xyz.append(xyz0)
                parts_bgr.append(bgr0)
            if xyz1 is not None:
                # cam1 -> cam0 へ変換
                xyz1_in_cam0 = (self.R_c1_to_c0 @ xyz1.T).T + self.t_c1_to_c0
                self._xyz_stats('cam1(in cam0)', xyz1_in_cam0.astype(np.float32))
                if self.debug_color:
                    bgr1 = np.tile(np.array([[255, 0, 0]], dtype=np.uint8),
                                   (xyz1.shape[0], 1))  # 青
                parts_xyz.append(xyz1_in_cam0.astype(np.float32))
                parts_bgr.append(bgr1)

            if not parts_xyz:
                rate.sleep()
                continue

            xyz_all = np.vstack(parts_xyz)
            bgr_all = np.vstack(parts_bgr)

            stamp = rospy.Time.now()
            cloud = make_pointcloud2(xyz_all, bgr_all, self.frame_id, stamp)
            self.pub.publish(cloud)

            rospy.loginfo_throttle(2.0,
                f"Published fused cloud: {xyz_all.shape[0]} pts "
                f"(cam0={0 if xyz0 is None else xyz0.shape[0]}, "
                f"cam1={0 if xyz1 is None else xyz1.shape[0]})")
            rate.sleep()


def main():
    try:
        node = FusedPointCloudPublisher()
        node.run()
    except rospy.ROSInterruptException:
        pass


if __name__ == '__main__':
    main()
