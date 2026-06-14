#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
各カメラの depth + color から PointCloud2 を生成し、
それぞれのカメラ frame で publish する。

外部キャリブの変換はコード内で行わず、TF にまかせる。
publish_camera_tf.py で TF を配信した状態で rviz に追加すれば、
rviz が自動で各点群を Fixed Frame に変換して整列表示する。

Subscribe:
  /<cam>/left/image_rect       (sensor_msgs/Image, bgr8)
  /<cam>/depth                 (sensor_msgs/Image, 32FC1, meters)
  /<cam>/left/camera_info_rect (sensor_msgs/CameraInfo)

Publish:
  /<cam>/pointcloud  (sensor_msgs/PointCloud2, frame_id=<cam>_left, RGB付き)

Usage:
  rosrun multi_camera_extrinsic_calib per_camera_pointcloud_publisher.py
  rosrun multi_camera_extrinsic_calib per_camera_pointcloud_publisher.py \
      _cams:=stereo_cam,side_cam _max_range:=0.5 _stride:=2
"""
import os
import threading

import numpy as np
import rospy
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from std_msgs.msg import Header


def imgmsg_to_bgr(msg):
    if msg.encoding in ('bgr8', 'rgb8'):
        buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()
        if msg.encoding == 'rgb8':
            buf = buf[:, :, ::-1].copy()
        return buf
    raise ValueError(f"Unsupported color encoding: {msg.encoding}")


def imgmsg_to_depth(msg):
    if msg.encoding != '32FC1':
        raise ValueError(f"Unsupported depth encoding: {msg.encoding}")
    return np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width).copy()


def make_pointcloud2(points_xyz, colors_bgr, frame_id, stamp):
    n = points_xyz.shape[0]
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


class PerCamCloud:
    def __init__(self, cam_name, frame_id, min_depth, max_depth, max_range, stride,
                 depth_scale=1.0, depth_offset=0.0, max_disp=192, median_ksize=0):
        self.cam_name = cam_name
        self.frame_id = frame_id
        self.min_depth_param = min_depth  # 0 = auto from baseline
        self.min_depth = min_depth if min_depth > 0 else 0.05  # initial fallback
        self.max_depth = max_depth
        self.max_range = max_range
        self.stride = stride
        self.depth_scale = depth_scale
        self.depth_offset = depth_offset
        self.max_disp = max_disp
        self.median_ksize = median_ksize  # 0 or 1 = off, 3/5/7 = メディアンフィルタ
        self.baseline_m = None

        self.K = None
        self.lock = threading.Lock()
        self.latest_color = None
        self.latest_depth = None
        self.latest_stamp = None

        self.pub = rospy.Publisher(f'/{cam_name}/pointcloud', PointCloud2, queue_size=1)

        rospy.Subscriber(f'/{cam_name}/left/camera_info_rect', CameraInfo,
                         self._info_l_cb, queue_size=1, tcp_nodelay=True)
        rospy.Subscriber(f'/{cam_name}/right/camera_info_rect', CameraInfo,
                         self._info_r_cb, queue_size=1, tcp_nodelay=True)
        rospy.Subscriber(f'/{cam_name}/left/image_rect', Image,
                         self._color_cb, queue_size=1, tcp_nodelay=True)
        rospy.Subscriber(f'/{cam_name}/depth', Image,
                         self._depth_cb, queue_size=1, tcp_nodelay=True)

    def _info_l_cb(self, msg):
        if self.K is None:
            self.K = np.array(msg.K).reshape(3, 3)
            rospy.loginfo(f"[{self.cam_name}] K loaded: fx={self.K[0,0]:.1f}")
            self._try_compute_min_depth()

    def _info_r_cb(self, msg):
        if self.baseline_m is None:
            P = np.array(msg.P).reshape(3, 4)
            fx = P[0, 0]
            if fx > 0 and P[0, 3] != 0:
                self.baseline_m = abs(P[0, 3]) / fx / 1000.0  # mm -> m
                rospy.loginfo(f"[{self.cam_name}] baseline={self.baseline_m*1000:.1f} mm")
                self._try_compute_min_depth()

    def _try_compute_min_depth(self):
        """K と baseline が揃ったら min_depth を自動計算"""
        if self.min_depth_param > 0:
            return  # ユーザーが明示指定した場合は自動計算しない
        if self.K is None or self.baseline_m is None:
            return
        fx = self.K[0, 0]
        # Z_min = fx * baseline / max_disp
        auto_min = fx * self.baseline_m / self.max_disp
        self.min_depth = auto_min
        rospy.loginfo(f"[{self.cam_name}] min_depth auto = {auto_min*1000:.1f} mm "
                      f"(fx={fx:.1f}, B={self.baseline_m*1000:.1f}mm, max_disp={self.max_disp})")

    def _color_cb(self, msg):
        try:
            color = imgmsg_to_bgr(msg)
        except Exception as e:
            rospy.logwarn(f"[{self.cam_name}] color decode error: {e}")
            return
        with self.lock:
            self.latest_color = color
            self.latest_stamp = msg.header.stamp

    def _depth_cb(self, msg):
        try:
            depth = imgmsg_to_depth(msg)
        except Exception as e:
            rospy.logwarn(f"[{self.cam_name}] depth decode error: {e}")
            return
        with self.lock:
            self.latest_depth = depth

    def publish_one(self):
        if self.K is None:
            return
        with self.lock:
            color = self.latest_color
            depth = self.latest_depth
            stamp = self.latest_stamp
        if color is None or depth is None:
            return
        # color/depth サイズが違えば color を depth にリサイズ
        if color.shape[:2] != depth.shape[:2]:
            import cv2
            color = cv2.resize(color, (depth.shape[1], depth.shape[0]))
        if stamp is None:
            stamp = rospy.Time.now()

        # ペッパーノイズ除去: depth にメディアンフィルタ
        if self.median_ksize > 1:
            import cv2
            depth = cv2.medianBlur(depth, self.median_ksize)

        h, w = depth.shape
        ys, xs = np.mgrid[0:h:self.stride, 0:w:self.stride]
        d = depth[::self.stride, ::self.stride]
        valid = np.isfinite(d) & (d > self.min_depth) & (d < self.max_depth)
        ys = ys[valid]; xs = xs[valid]; d = d[valid]
        if d.shape[0] == 0:
            return

        # depth_scale / offset 補正
        if self.depth_scale != 1.0 or self.depth_offset != 0.0:
            d = d * self.depth_scale + self.depth_offset

        fx = self.K[0, 0]; fy = self.K[1, 1]
        cx = self.K[0, 2]; cy = self.K[1, 2]
        x = (xs - cx) * d / fx
        y = (ys - cy) * d / fy
        z = d
        xyz = np.stack([x, y, z], axis=1).astype(np.float32)

        if self.max_range > 0:
            rng = np.linalg.norm(xyz, axis=1)
            mask = rng <= self.max_range
            xyz = xyz[mask]; ys = ys[mask]; xs = xs[mask]
            if xyz.shape[0] == 0:
                return

        bgr = color[ys, xs]
        msg = make_pointcloud2(xyz, bgr, self.frame_id, stamp)
        self.pub.publish(msg)


def main():
    rospy.init_node('per_camera_pointcloud_publisher', anonymous=False)

    cams_str = rospy.get_param('~cams', 'stereo_cam,side_cam')
    cam_names = [s.strip() for s in cams_str.split(',') if s.strip()]
    min_depth = rospy.get_param('~min_depth', 0.0)  # 0 = auto from baseline
    max_depth = rospy.get_param('~max_depth', 0.495)
    max_range = rospy.get_param('~max_range', 0.5)
    max_disp = rospy.get_param('~max_disp', 192)  # FFS TRT engine の max_disp
    stride = rospy.get_param('~stride', 2)
    rate_hz = rospy.get_param('~rate', 10.0)
    median_ksize = rospy.get_param('~median_ksize', 5)  # depth メディアンフィルタ (0=off, 3/5/7)
    # 各カメラに depth_scale / depth_offset を別々に設定可能
    # ~stereo_cam_depth_scale, ~side_cam_depth_scale, etc.

    streams = []
    for cam in cam_names:
        frame_id = f'{cam}_left'
        scale = rospy.get_param(f'~{cam}_depth_scale', 1.0)
        offset = rospy.get_param(f'~{cam}_depth_offset', 0.0)
        streams.append(PerCamCloud(cam, frame_id, min_depth, max_depth,
                                   max_range, stride, scale, offset, max_disp, median_ksize))
        rospy.loginfo("Publishing /%s/pointcloud (frame_id=%s, depth_scale=%.4f, median=%d)",
                      cam, frame_id, scale, median_ksize)

    rospy.loginfo("Use publish_camera_tf.py to provide TF tree for alignment.")

    rate = rospy.Rate(rate_hz)
    while not rospy.is_shutdown():
        for s in streams:
            try:
                s.publish_one()
            except Exception as e:
                rospy.logerr(f"[{s.cam_name}] publish error: {e}")
        rate.sleep()


if __name__ == '__main__':
    main()
