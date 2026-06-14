#!/usr/bin/env python3
"""
カメラ画像を表示し、クリック座標を publish するだけのツール。
SAM3 とは別プロセス (recog 環境) で動かす。

左クリック → /<cam>/sam3_overlay/mouse_click に PointStamped を publish
r → /<cam>/sam3_reset に Empty を publish
q → 終了

Usage:
  conda activate recog  # SAM3 不要、cv2 だけ
  python3 click_publisher.py --cam side_cam
  python3 click_publisher.py --cam stereo_cam
"""
import argparse
import numpy as np
import cv2
import rospy
from sensor_msgs.msg import Image
from geometry_msgs.msg import PointStamped
from std_msgs.msg import Empty


def imgmsg_to_bgr(msg):
    if msg.encoding in ('bgr8', 'rgb8'):
        buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()
        if msg.encoding == 'rgb8':
            buf = buf[:, :, ::-1].copy()
        return buf
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cam', required=True, help='Camera name (stereo_cam or side_cam)')
    args = p.parse_args()
    cam = args.cam

    rospy.init_node(f'click_publisher_{cam}', anonymous=True)

    pub_click = rospy.Publisher(f'/{cam}/sam3_overlay/mouse_click', PointStamped, queue_size=5)
    pub_reset = rospy.Publisher(f'/{cam}/sam3_reset', Empty, queue_size=1)

    latest = {'img': None}

    def overlay_cb(msg):
        latest['img'] = imgmsg_to_bgr(msg)

    rospy.Subscriber(f'/{cam}/sam3_overlay', Image, overlay_cb, queue_size=1)

    win = f'{cam} [L-click=select, r=reset, q=quit]'
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            msg = PointStamped()
            msg.header.stamp = rospy.Time.now()
            msg.point.x = x
            msg.point.y = y
            msg.point.z = 0
            pub_click.publish(msg)
            rospy.loginfo(f"click ({x}, {y}) → /{cam}/sam3_overlay/mouse_click")

    cv2.setMouseCallback(win, on_mouse)

    rospy.loginfo(f"Showing /{cam}/sam3_overlay — click to segment, r=reset, q=quit")

    rate = rospy.Rate(30)
    while not rospy.is_shutdown():
        if latest['img'] is not None:
            cv2.imshow(win, latest['img'])

        key = cv2.waitKey(1) & 0xFF
        if key == ord('r'):
            pub_reset.publish(Empty())
            rospy.loginfo("reset")
        elif key == ord('q'):
            break
        rate.sleep()

    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
