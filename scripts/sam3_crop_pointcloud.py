#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SAM3 でクリック選択した物体のカラーポイントクラウドをクロップ表示

cv2 ウィンドウで画像表示 + クリック操作。
SAM3 CUDA と cv2 Qt の衝突を避けるため、SAM3 推論は別プロセスで実行。

操作:
  左クリック = 前景選択
  右クリック = 背景除外
  r = マスクリセット
  q = 終了

Usage:
  conda activate ffs
  ros1
  python3 sam3_crop_pointcloud.py
  python3 sam3_crop_pointcloud.py --cams side_cam --max_range 0.3
"""
import os, sys, argparse, threading, time
import multiprocessing as mp
import numpy as np

# ─── SAM3 ワーカープロセス (CUDA, cv2 なし) ───

def sam3_worker(request_queue, response_queue, token, device):
    """別プロセスで SAM3 推論を実行。cv2 を一切使わない。"""
    if token:
        os.environ['HF_TOKEN'] = token

    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    from PIL import Image as PILImage
    import torch

    print("[SAM3 worker] Loading model...", flush=True)
    model = build_sam3_image_model(device=device, load_from_HF=True,
                                   enable_segmentation=True, enable_inst_interactivity=True)
    processor = Sam3Processor(model)
    print("[SAM3 worker] Ready", flush=True)

    cached_state = {}  # cam_name -> state

    while True:
        try:
            req = request_queue.get()
            if req is None:
                break  # shutdown

            cam = req['cam']
            rgb = req['rgb']          # (H, W, 3) uint8 RGB
            clicks = req['clicks']    # list of [x, y]
            labels = req['labels']    # list of int (1=fg, 0=bg)

            # 画像が更新されたら再エンコード
            if req.get('new_image', False) or cam not in cached_state:
                pil = PILImage.fromarray(rgb)
                with torch.inference_mode():
                    cached_state[cam] = processor.set_image(pil)

            if len(clicks) == 0:
                response_queue.put({'cam': cam, 'mask': None})
                continue

            with torch.inference_mode():
                masks, scores, _ = model.predict_inst(
                    cached_state[cam],
                    point_coords=np.array(clicks, dtype=np.float32),
                    point_labels=np.array(labels, dtype=np.int32),
                    multimask_output=True,
                )

            best = masks[np.argmax(scores)].astype(np.uint8)  # (H, W) uint8
            response_queue.put({
                'cam': cam,
                'mask': best,
                'score': float(np.max(scores)),
                'n_pixels': int(np.sum(best)),
            })

        except Exception as e:
            print(f"[SAM3 worker] error: {e}", flush=True)
            response_queue.put({'cam': req.get('cam', '?'), 'mask': None})


# ─── メインプロセス (cv2 + ROS) ───

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cams', default='stereo_cam,side_cam')
    p.add_argument('--token', default=os.environ.get('HF_TOKEN'))
    p.add_argument('--max_range', type=float, default=0.5)
    p.add_argument('--min_depth', type=float, default=0.03)
    p.add_argument('--max_depth', type=float, default=0.495)
    p.add_argument('--device', default='cuda')
    # 統計的外れ値除去 (Statistical Outlier Removal) パラメータ
    p.add_argument('--sor_k', type=int, default=20,
                   help='k 近傍点の数 (0 で SOR 無効)')
    p.add_argument('--sor_std', type=float, default=1.5,
                   help='平均距離が μ+std_factor×σ を超える点を除外')
    args = p.parse_args()

    # SAM3 ワーカーを先に起動 (cv2 import 前)
    req_q = mp.Queue()
    res_q = mp.Queue()
    worker = mp.Process(target=sam3_worker, args=(req_q, res_q, args.token, args.device), daemon=True)
    worker.start()

    # cv2 + rospy はメインプロセスで
    import cv2
    import rospy
    from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
    from std_msgs.msg import Header

    def imgmsg_to_bgr(msg):
        if msg.encoding in ('bgr8', 'rgb8'):
            buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()
            if msg.encoding == 'rgb8':
                buf = buf[:, :, ::-1].copy()
            return buf
        return None

    def imgmsg_to_depth(msg):
        return np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width).copy()

    def make_pc2(xyz, bgr, frame_id, stamp):
        n = xyz.shape[0]
        r = bgr[:, 2].astype(np.uint32); g = bgr[:, 1].astype(np.uint32); b = bgr[:, 0].astype(np.uint32)
        arr = np.zeros(n, dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<f4')])
        arr['x']=xyz[:,0]; arr['y']=xyz[:,1]; arr['z']=xyz[:,2]
        arr['rgb']=((r<<16)|(g<<8)|b).view(np.float32)
        msg = PointCloud2()
        msg.header = Header(stamp=stamp, frame_id=frame_id)
        msg.height=1; msg.width=n
        msg.fields=[PointField('x',0,7,1),PointField('y',4,7,1),PointField('z',8,7,1),PointField('rgb',12,7,1)]
        msg.is_bigendian=False; msg.point_step=16; msg.row_step=16*n; msg.is_dense=False
        msg.data=arr.tobytes()
        return msg

    rospy.init_node('sam3_crop_pointcloud', anonymous=True)
    cam_names = [c.strip() for c in args.cams.split(',') if c.strip()]

    # 各カメラの状態
    cams = {}
    for cam in cam_names:
        state = {
            'K': None, 'color': None, 'depth': None,
            'clicks': [], 'labels': [],
            'mask': None, 'pending': False,
            'new_image': True,
            'pub_cloud': rospy.Publisher(f'/{cam}/cropped_pointcloud', PointCloud2, queue_size=1),
        }
        cams[cam] = state

        def make_info_cb(c):
            def cb(msg):
                cams[c]['K'] = np.array(msg.K).reshape(3, 3)
            return cb

        def make_color_cb(c):
            def cb(msg):
                cams[c]['color'] = imgmsg_to_bgr(msg)
                cams[c]['new_image'] = True
            return cb

        def make_depth_cb(c):
            def cb(msg):
                cams[c]['depth'] = imgmsg_to_depth(msg)
            return cb

        rospy.Subscriber(f'/{cam}/left/camera_info_rect', CameraInfo, make_info_cb(cam), queue_size=1)
        rospy.Subscriber(f'/{cam}/left/image_rect', Image, make_color_cb(cam), queue_size=1)
        rospy.Subscriber(f'/{cam}/depth', Image, make_depth_cb(cam), queue_size=1)

        # cv2 ウィンドウ + マウスコールバック
        win = f'{cam} [L=select R=exclude r=reset q=quit]'
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

        def make_mouse_cb(c, w):
            def cb(event, x, y, flags, param):
                if event == cv2.EVENT_LBUTTONDOWN:
                    cams[c]['clicks'].append([x, y])
                    cams[c]['labels'].append(1)
                    _send_request(c)
                elif event == cv2.EVENT_RBUTTONDOWN:
                    cams[c]['clicks'].append([x, y])
                    cams[c]['labels'].append(0)
                    _send_request(c)
            return cb

        cv2.setMouseCallback(win, make_mouse_cb(cam, win))
        state['win'] = win

    def _send_request(cam):
        s = cams[cam]
        if s['color'] is None or s['pending']:
            return
        rgb = s['color'][:, :, ::-1].copy()  # BGR→RGB
        req_q.put({
            'cam': cam,
            'rgb': rgb,
            'clicks': list(s['clicks']),
            'labels': list(s['labels']),
            'new_image': s['new_image'],
        })
        s['pending'] = True
        s['new_image'] = False

    def _check_responses():
        while not res_q.empty():
            res = res_q.get_nowait()
            cam = res['cam']
            if cam in cams:
                cams[cam]['mask'] = res['mask']
                cams[cam]['pending'] = False
                if res['mask'] is not None:
                    rospy.loginfo(f"[{cam}] segmented: {res['n_pixels']} px, score={res['score']:.3f}")

    def _publish_cloud(cam):
        s = cams[cam]
        if s['mask'] is None or s['depth'] is None or s['K'] is None or s['color'] is None:
            return
        mask = s['mask'].astype(bool)
        color = s['color']
        depth = s['depth']

        if color.shape[:2] != depth.shape[:2]:
            mask = cv2.resize(mask.astype(np.uint8), (depth.shape[1], depth.shape[0]),
                              interpolation=cv2.INTER_NEAREST).astype(bool)
            color = cv2.resize(color, (depth.shape[1], depth.shape[0]))

        valid = mask & np.isfinite(depth) & (depth > args.min_depth) & (depth < args.max_depth)
        ys, xs = np.where(valid)
        d = depth[valid]
        if d.shape[0] == 0:
            return
        K = s['K']
        xyz = np.stack([(xs-K[0,2])*d/K[0,0], (ys-K[1,2])*d/K[1,1], d], 1).astype(np.float32)
        if args.max_range > 0:
            w = np.linalg.norm(xyz, axis=1) <= args.max_range
            xyz = xyz[w]; ys = ys[w]; xs = xs[w]
        if xyz.shape[0] == 0:
            return

        # 統計的外れ値除去 (Statistical Outlier Removal)
        if args.sor_k > 0 and xyz.shape[0] > args.sor_k + 1:
            try:
                from scipy.spatial import cKDTree
                tree = cKDTree(xyz)
                # k+1 近傍 (自分自身を含む) → 自分を除いた平均距離
                dists, _ = tree.query(xyz, k=args.sor_k + 1)
                mean_dists = dists[:, 1:].mean(axis=1)
                mu = float(np.mean(mean_dists))
                sigma = float(np.std(mean_dists))
                inlier = mean_dists <= mu + args.sor_std * sigma
                n_before = xyz.shape[0]
                xyz = xyz[inlier]; ys = ys[inlier]; xs = xs[inlier]
                n_after = xyz.shape[0]
                rospy.loginfo_throttle(2.0,
                    f"[{cam}] SOR: {n_before} → {n_after} ({n_before-n_after} outliers removed)")
            except ImportError:
                pass

        if xyz.shape[0] == 0:
            return
        bgr = color[ys, xs]
        s['pub_cloud'].publish(make_pc2(xyz, bgr, f'{cam}_left', rospy.Time.now()))

    rospy.loginfo("SAM3 worker starting... (wait for 'Ready')")
    rospy.loginfo("Click on objects in cv2 windows. r=reset, q=quit")

    rate = rospy.Rate(15)
    while not rospy.is_shutdown():
        _check_responses()

        for cam in cam_names:
            s = cams[cam]
            if s['color'] is None:
                continue

            disp = s['color'].copy()
            if s['mask'] is not None and s['mask'].shape == s['color'].shape[:2]:
                mask_bool = s['mask'].astype(bool)
                disp[mask_bool] = (disp[mask_bool] * 0.5 + np.array([0, 200, 0]) * 0.5).astype(np.uint8)

            for (px, py), lb in zip(s['clicks'], s['labels']):
                c = (0, 255, 0) if lb == 1 else (0, 0, 255)
                cv2.circle(disp, (px, py), 6, c, -1)
                cv2.circle(disp, (px, py), 8, (255, 255, 255), 2)

            cv2.imshow(s['win'], disp)
            _publish_cloud(cam)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('r'):
            for cam in cam_names:
                cams[cam]['clicks'].clear()
                cams[cam]['labels'].clear()
                cams[cam]['mask'] = None
                cams[cam]['new_image'] = True
            rospy.loginfo("Reset all masks")
        elif key == ord('q'):
            break
        rate.sleep()

    req_q.put(None)  # shutdown worker
    worker.join(timeout=3)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)  # CUDA は fork 不可
    main()
