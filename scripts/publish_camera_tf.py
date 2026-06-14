#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2カメラの TF を static_transform_publisher で配信

外部キャリブの optimized_relative_pose.json から、
  map -> stereo_cam_left          (identity)
  stereo_cam_left -> side_cam_left (cam1 in cam0 frame)
を tf2 で配信する。

JSONの (R, t) は X_cam1 = R @ X_cam0 + t を満たすので:
  side_cam_left origin in stereo_cam_left = -R^T @ t
  rotation (side -> stereo)              = R^T

Usage:
  rosrun multi_camera_extrinsic_calib publish_camera_tf.py
"""
import os
import json
import numpy as np
import rospy
import tf2_ros
from geometry_msgs.msg import TransformStamped
from scipy.spatial.transform import Rotation

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(SCRIPT_DIR)
DEFAULT_CALIB = os.path.join(PKG_DIR, 'output', 'result', 'optimized_relative_pose.json')


def make_tf(parent, child, t_xyz, q_xyzw):
    msg = TransformStamped()
    msg.header.stamp = rospy.Time.now()
    msg.header.frame_id = parent
    msg.child_frame_id = child
    msg.transform.translation.x = float(t_xyz[0])
    msg.transform.translation.y = float(t_xyz[1])
    msg.transform.translation.z = float(t_xyz[2])
    msg.transform.rotation.x = float(q_xyzw[0])
    msg.transform.rotation.y = float(q_xyzw[1])
    msg.transform.rotation.z = float(q_xyzw[2])
    msg.transform.rotation.w = float(q_xyzw[3])
    return msg


def main():
    rospy.init_node('publish_camera_tf', anonymous=False)

    calib_path = rospy.get_param('~calib_path', DEFAULT_CALIB)
    cam0_frame = rospy.get_param('~cam0_frame', 'stereo_cam_left')
    cam1_frame = rospy.get_param('~cam1_frame', 'side_cam_left')
    parent_frame = rospy.get_param('~parent_frame', 'map')

    with open(calib_path, 'r') as f:
        calib = json.load(f)
    R = np.array(calib['relative_pose']['rotation_matrix'])  # cam0 -> cam1
    t = np.array(calib['relative_pose']['tvec']).reshape(3)

    # cam1 frame in cam0 frame:
    #   translation = -R^T @ t
    #   rotation    = R^T  (rotates side_cam_left axes to stereo_cam_left axes)
    R_cam1_to_cam0 = R.T
    t_cam1_in_cam0 = -R.T @ t

    q = Rotation.from_matrix(R_cam1_to_cam0).as_quat()  # x,y,z,w

    rospy.loginfo("Publishing static TF tree:")
    rospy.loginfo("  %s -> %s (identity)", parent_frame, cam0_frame)
    rospy.loginfo("  %s -> %s", cam0_frame, cam1_frame)
    rospy.loginfo("    translation (m): [%.4f, %.4f, %.4f]  (baseline=%.1f mm)",
                  t_cam1_in_cam0[0], t_cam1_in_cam0[1], t_cam1_in_cam0[2],
                  np.linalg.norm(t_cam1_in_cam0)*1000)
    rospy.loginfo("    quaternion xyzw: [%.4f, %.4f, %.4f, %.4f]",
                  q[0], q[1], q[2], q[3])

    bcast = tf2_ros.StaticTransformBroadcaster()
    tf1 = make_tf(parent_frame, cam0_frame, [0, 0, 0], [0, 0, 0, 1])
    tf2 = make_tf(cam0_frame, cam1_frame, t_cam1_in_cam0, q)
    bcast.sendTransform([tf1, tf2])

    rospy.loginfo("TFs published. Spinning...")
    rospy.spin()


if __name__ == '__main__':
    main()
