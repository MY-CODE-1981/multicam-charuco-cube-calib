#!/usr/bin/env python3
"""
2カメラの left rectified 画像 + depth + depth_vis を同期して HDF5 に保存

Usage:
  python3 save_synced_images_hdf5.py --cam0 new_cam --cam1 b4_cam --fps 1
  python3 save_synced_images_hdf5.py --cam0 new_cam --cam1 b4_cam --fps 1 --no_depth
  python3 save_synced_images_hdf5.py --cam0 new_cam --cam1 b4_cam --fps 2 --output data.h5
"""
import os
import argparse
import time
from datetime import datetime

import numpy as np
import h5py

import rospy
import message_filters
from sensor_msgs.msg import Image


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT = os.path.join(SCRIPT_DIR, '..', 'output',
                              f'synced_images_{datetime.now().strftime("%Y%m%d_%H%M%S")}.h5')


def imgmsg_to_bgr(msg):
    enc = msg.encoding
    if enc in ('bgr8', 'rgb8'):
        buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()
        if enc == 'rgb8':
            buf = buf[:, :, ::-1].copy()
        return buf
    elif enc == 'mono8':
        buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width)
        return np.stack([buf, buf, buf], axis=2)
    raise ValueError(f"Unsupported encoding: {enc}")


def imgmsg_to_depth(msg):
    """32FC1 (meters) → float32 ndarray"""
    return np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width).copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cam0', default='new_cam')
    parser.add_argument('--cam1', default='b4_cam')
    parser.add_argument('--fps', type=float, default=1.0)
    parser.add_argument('--output', type=str, default=DEFAULT_OUTPUT)
    parser.add_argument('--slop', type=float, default=0.15,
                        help='同期許容時間差 (秒)')
    parser.add_argument('--max_frames', type=int, default=0,
                        help='保存上限 (0=無制限)')
    parser.add_argument('--compression', type=str, default='gzip',
                        choices=['gzip', 'lzf', 'none'])
    parser.add_argument('--no_depth', action='store_true',
                        help='depth/depth_vis なしで RGB のみ保存')
    args = parser.parse_args()

    rospy.init_node('save_synced_images_hdf5', anonymous=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    interval = 1.0 / args.fps
    state = {'last_save': 0.0, 'count': 0}
    comp = args.compression if args.compression != 'none' else None
    with_depth = not args.no_depth

    hf = h5py.File(args.output, 'w')
    hf.attrs['cam0'] = args.cam0
    hf.attrs['cam1'] = args.cam1
    hf.attrs['fps'] = args.fps
    hf.attrs['with_depth'] = with_depth
    hf.attrs['created'] = datetime.now().isoformat()

    datasets = {}  # key -> h5py dataset (lazy init)
    ds_ts = hf.create_dataset('timestamps', shape=(0,), maxshape=(None,), dtype='f8')

    def ensure_dataset(name, shape_hw3_or_hw, dtype):
        """初回フレームでデータセット作成"""
        if name not in datasets:
            s = (0,) + shape_hw3_or_hw
            ms = (None,) + shape_hw3_or_hw
            cs = (1,) + shape_hw3_or_hw
            datasets[name] = hf.create_dataset(
                name, shape=s, maxshape=ms, dtype=dtype,
                chunks=cs, compression=comp)

    def sync_callback(*msgs):
        now = time.time()
        if now - state['last_save'] < interval:
            return
        if args.max_frames > 0 and state['count'] >= args.max_frames:
            return

        n = state['count']

        if with_depth:
            msg_rgb0, msg_rgb1, msg_d0, msg_d1, msg_dv0, msg_dv1 = msgs
        else:
            msg_rgb0, msg_rgb1 = msgs

        img0 = imgmsg_to_bgr(msg_rgb0)
        img1 = imgmsg_to_bgr(msg_rgb1)

        ensure_dataset(f'{args.cam0}/image_rect', img0.shape, 'uint8')
        ensure_dataset(f'{args.cam1}/image_rect', img1.shape, 'uint8')

        if with_depth:
            dep0 = imgmsg_to_depth(msg_d0)
            dep1 = imgmsg_to_depth(msg_d1)
            dv0 = imgmsg_to_bgr(msg_dv0)
            dv1 = imgmsg_to_bgr(msg_dv1)
            ensure_dataset(f'{args.cam0}/depth', dep0.shape, 'float32')
            ensure_dataset(f'{args.cam1}/depth', dep1.shape, 'float32')
            ensure_dataset(f'{args.cam0}/depth_vis', dv0.shape, 'uint8')
            ensure_dataset(f'{args.cam1}/depth_vis', dv1.shape, 'uint8')

        # resize all
        for ds in datasets.values():
            ds.resize(n + 1, axis=0)
        ds_ts.resize(n + 1, axis=0)

        datasets[f'{args.cam0}/image_rect'][n] = img0
        datasets[f'{args.cam1}/image_rect'][n] = img1
        if with_depth:
            datasets[f'{args.cam0}/depth'][n] = dep0
            datasets[f'{args.cam1}/depth'][n] = dep1
            datasets[f'{args.cam0}/depth_vis'][n] = dv0
            datasets[f'{args.cam1}/depth_vis'][n] = dv1
        ds_ts[n] = msg_rgb0.header.stamp.to_sec()

        state['count'] = n + 1
        state['last_save'] = now

        if n == 0:
            rospy.loginfo("First frame: %s=%dx%d, %s=%dx%d",
                          args.cam0, img0.shape[1], img0.shape[0],
                          args.cam1, img1.shape[1], img1.shape[0])
        rospy.loginfo("[%d] saved", n + 1)

    # subscribers
    subs = [
        message_filters.Subscriber(f'/{args.cam0}/left/image_rect', Image),
        message_filters.Subscriber(f'/{args.cam1}/left/image_rect', Image),
    ]
    if with_depth:
        subs += [
            message_filters.Subscriber(f'/{args.cam0}/depth', Image),
            message_filters.Subscriber(f'/{args.cam1}/depth', Image),
            message_filters.Subscriber(f'/{args.cam0}/depth_vis', Image),
            message_filters.Subscriber(f'/{args.cam1}/depth_vis', Image),
        ]

    ts = message_filters.ApproximateTimeSynchronizer(
        subs, queue_size=10, slop=args.slop)
    ts.registerCallback(sync_callback)

    mode = "RGB + depth + depth_vis" if with_depth else "RGB only"
    rospy.loginfo("=== Synced HDF5 Recorder ===")
    rospy.loginfo("  %s + %s → %s", args.cam0, args.cam1, args.output)
    rospy.loginfo("  mode=%s, fps=%.1f, slop=%.2fs", mode, args.fps, args.slop)
    rospy.loginfo("  Ctrl+C to stop")

    try:
        rospy.spin()
    except KeyboardInterrupt:
        pass
    finally:
        hf.flush()
        hf.close()
        rospy.loginfo("Saved %d frames to %s", state['count'], args.output)


if __name__ == '__main__':
    main()
