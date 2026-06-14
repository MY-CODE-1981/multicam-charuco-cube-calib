#!/usr/bin/env python3
"""
3台のD405から VGA (640x480) 解像度の生RGBとFFS深度を1フレームセットで取得。

依存: ffs conda env (pyrealsense2, tensorrt, torch)
TRTエンジン: Fast-FoundationStereo/output/{feature_runner,post_runner}.engine

使用例:
    conda activate ffs
    python capture_3cam_d405_with_ffs_depth.py             # 表示, 's'で保存, 'q'で終了
    python capture_3cam_d405_with_ffs_depth.py --once      # 1ショットで保存
    python capture_3cam_d405_with_ffs_depth.py --emitter   # IR emitter ON

保存:
    output/d405_3cam/<timestamp>/
      cam0/color.png        BGR8 PNG (640x480)
      cam0/depth.png        16bit PNG (mm単位, 0=invalid, IR-left frame)
      cam0/ir_left.png      raw IR L (debug用)
      cam0/intrinsics.json  color/ir_left intrinsics + IR-to-color extrinsics, baseline
      cam1/..., cam2/...
"""
import os, sys, json, time, argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import cv2
import pyrealsense2 as rs
import torch
import yaml
from omegaconf import OmegaConf

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FFS_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, '..', '..', 'Fast-FoundationStereo'))
sys.path.append(FFS_DIR)
from core.foundation_stereo import TrtRunner  # noqa: E402

DEFAULT_OUTPUT_DIR = os.path.join(SCRIPT_DIR, '..', 'output', 'd405_3cam')
DEFAULT_ENGINE_DIR = os.path.join(FFS_DIR, 'output')
WIDTH, HEIGHT, FPS = 640, 480, 30


def open_d405(serial):
    """1台のD405パイプラインを起動。color + ir1 + ir2 を VGA で有効化"""
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    cfg.enable_stream(rs.stream.infrared, 1, WIDTH, HEIGHT, rs.format.y8, FPS)
    cfg.enable_stream(rs.stream.infrared, 2, WIDTH, HEIGHT, rs.format.y8, FPS)
    profile = pipe.start(cfg)
    return pipe, profile


def set_emitter(profile, enabled):
    dev = profile.get_device()
    for sensor in dev.sensors:
        if sensor.supports(rs.option.emitter_enabled):
            sensor.set_option(rs.option.emitter_enabled, 1.0 if enabled else 0.0)


def get_intrinsics(profile):
    color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    ir_l_stream = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
    ir_r_stream = profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()

    color_intr = color_stream.get_intrinsics()
    ir_intr = ir_l_stream.get_intrinsics()
    extr_ir_to_color = ir_l_stream.get_extrinsics_to(color_stream)
    extr_l_to_r = ir_l_stream.get_extrinsics_to(ir_r_stream)
    baseline_m = float(np.linalg.norm(extr_l_to_r.translation))

    def intr_dict(intr):
        return {
            'width': intr.width, 'height': intr.height,
            'fx': intr.fx, 'fy': intr.fy,
            'ppx': intr.ppx, 'ppy': intr.ppy,
            'model': str(intr.model),
            'coeffs': list(intr.coeffs),
        }

    return {
        'color': intr_dict(color_intr),
        'ir_left': intr_dict(ir_intr),
        'baseline_m': baseline_m,
        'ir_left_to_color': {
            'R': list(extr_ir_to_color.rotation),
            'T': list(extr_ir_to_color.translation),
        },
    }


def grab_frames(pipe, timeout_ms=5000):
    """color + IR L/R を取得"""
    frames = pipe.wait_for_frames(timeout_ms)
    color = frames.get_color_frame()
    ir_l = frames.get_infrared_frame(1)
    ir_r = frames.get_infrared_frame(2)
    if not (color and ir_l and ir_r):
        return None
    color_np = np.asanyarray(color.get_data())  # BGR8
    ir_l_np = np.asanyarray(ir_l.get_data())    # mono8
    ir_r_np = np.asanyarray(ir_r.get_data())    # mono8
    return color_np, ir_l_np, ir_r_np, color.get_timestamp()


class FFSInfer:
    """TRT FFS engine wrapper. forward(ir_l, ir_r) → depth(meters) at IR resolution"""

    def __init__(self, engine_dir, max_depth=2.0):
        with open(os.path.join(engine_dir, 'onnx.yaml'), 'r') as f:
            cfg = yaml.safe_load(f)
        args = OmegaConf.create(cfg)
        self.tgt_h, self.tgt_w = cfg['image_size']
        self.max_depth = max_depth
        feature_engine = os.path.join(engine_dir, 'feature_runner.engine')
        post_engine = os.path.join(engine_dir, 'post_runner.engine')
        print(f"Loading TRT engines from {engine_dir} (image_size={cfg['image_size']})...")
        self.model = TrtRunner(args, feature_engine, post_engine)
        print("TRT engines loaded")
        self._warmed = False

    def warmup(self):
        dummy_l = torch.zeros(1, 3, self.tgt_h, self.tgt_w, device='cuda', dtype=torch.float32)
        dummy_r = torch.zeros(1, 3, self.tgt_h, self.tgt_w, device='cuda', dtype=torch.float32)
        with torch.no_grad():
            _ = self.model.forward(dummy_l, dummy_r)
        torch.cuda.synchronize()
        self._warmed = True

    def __call__(self, ir_l_np, ir_r_np, fx_ir, baseline_m):
        if not self._warmed:
            self.warmup()
        orig_h, orig_w = ir_l_np.shape[:2]
        # IR mono → 3ch (FFS expects RGB-like input)
        l3 = np.repeat(ir_l_np[..., None], 3, axis=2)
        r3 = np.repeat(ir_r_np[..., None], 3, axis=2)
        l_resized = cv2.resize(l3, (self.tgt_w, self.tgt_h)) if (orig_w, orig_h) != (self.tgt_w, self.tgt_h) else l3
        r_resized = cv2.resize(r3, (self.tgt_w, self.tgt_h)) if (orig_w, orig_h) != (self.tgt_w, self.tgt_h) else r3

        img0 = torch.as_tensor(l_resized).cuda().float()[None].permute(0, 3, 1, 2)
        img1 = torch.as_tensor(r_resized).cuda().float()[None].permute(0, 3, 1, 2)

        with torch.no_grad():
            disp = self.model.forward(img0, img1)

        disp_np = disp.detach().cpu().numpy().reshape(self.tgt_h, self.tgt_w).clip(0, None)
        fx_scale = self.tgt_w / orig_w
        disp_np = disp_np / fx_scale  # disparity を元解像度スケールへ
        if (self.tgt_w, self.tgt_h) != (orig_w, orig_h):
            disp_np = cv2.resize(disp_np, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

        depth = np.zeros_like(disp_np, dtype=np.float32)
        valid = disp_np > 0.5
        depth[valid] = fx_ir * baseline_m / disp_np[valid]
        depth[depth > self.max_depth] = 0.0  # 最大深度超は invalid
        return depth, disp_np


def depth_m_to_uint16_mm(depth_m):
    d = depth_m.copy()
    d[~np.isfinite(d)] = 0.0
    d[d < 0] = 0.0
    d_mm = np.round(d * 1000.0)
    d_mm[d_mm > 65535] = 0
    return d_mm.astype(np.uint16)


def colorize_depth(depth_m, vmin=0.05, vmax=1.0):
    d = depth_m.copy()
    d[~np.isfinite(d)] = 0.0
    valid = d > 0
    norm = np.zeros_like(d, dtype=np.uint8)
    if valid.any():
        clipped = np.clip(d, vmin, vmax)
        norm[valid] = (255 * (clipped[valid] - vmin) / (vmax - vmin)).astype(np.uint8)
    out = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    out[~valid] = 0
    return out


def detect_d405_serials():
    ctx = rs.context()
    serials = []
    for d in ctx.query_devices():
        name = d.get_info(rs.camera_info.name)
        if 'D405' in name:
            serials.append(d.get_info(rs.camera_info.serial_number))
    return sorted(serials)


def save_frame_set(out_root, cams, latest, intrinsics_list):
    ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
    frame_dir = Path(out_root) / ts
    for i, (color_np, ir_l_np, _, depth_m) in enumerate(latest):
        cam_dir = frame_dir / f'cam{i}'
        cam_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(cam_dir / 'color.png'), color_np)
        cv2.imwrite(str(cam_dir / 'ir_left.png'), ir_l_np)
        cv2.imwrite(str(cam_dir / 'depth.png'), depth_m_to_uint16_mm(depth_m))
        info = dict(intrinsics_list[i])
        info['serial'] = cams[i]['serial']
        with open(cam_dir / 'intrinsics.json', 'w') as f:
            json.dump(info, f, indent=2)
    return ts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--serials', type=str, default=None,
                        help='カンマ区切りシリアル (省略時は全D405自動検出)')
    parser.add_argument('--output-dir', type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--engine-dir', type=str, default=DEFAULT_ENGINE_DIR)
    parser.add_argument('--max-depth', type=float, default=2.0)
    parser.add_argument('--emitter', action='store_true', help='IRドットエミッタON (デフォOFF)')
    parser.add_argument('--once', action='store_true', help='1ショット撮影して終了')
    parser.add_argument('--tty', action='store_true',
                        help='GUI不要。Enter キー毎に撮影。q+Enter で終了')
    parser.add_argument('--warmup-frames', type=int, default=10,
                        help='AE安定までの捨てフレーム数 (default 10)')
    args = parser.parse_args()

    serials = args.serials.split(',') if args.serials else detect_d405_serials()
    if len(serials) != 3:
        print(f"Expected 3 D405s, found {len(serials)}: {serials}", file=sys.stderr)
        sys.exit(1)
    print(f"D405 serials: {serials}")

    ffs = FFSInfer(args.engine_dir, max_depth=args.max_depth)
    print("Warmup FFS...")
    ffs.warmup()
    print("Ready.")

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    def capture_one(serial):
        """1台の D405 を open → AE warmup → 1フレーム取得 → close → FFS推論"""
        pipe, prof = open_d405(serial)
        try:
            set_emitter(prof, args.emitter)
            intr = get_intrinsics(prof)
            for _ in range(args.warmup_frames):
                pipe.wait_for_frames()
            f = grab_frames(pipe)
            if f is None:
                raise RuntimeError(f"Frame grab failed for {serial}")
            color_np, ir_l_np, ir_r_np, _ = f
        finally:
            pipe.stop()
        t0 = time.time()
        depth, _ = ffs(ir_l_np, ir_r_np,
                       fx_ir=intr['ir_left']['fx'],
                       baseline_m=intr['baseline_m'])
        print(f"  {serial}: baseline={intr['baseline_m']*1000:.2f}mm, "
              f"FFS {int((time.time()-t0)*1000)}ms")
        return color_np, ir_l_np, ir_r_np, depth, intr

    cams = [{'serial': s} for s in serials]
    save_count = 0

    def capture_all():
        latest, intrinsics_list = [], []
        for s in serials:
            color_np, ir_l_np, ir_r_np, depth, intr = capture_one(s)
            latest.append((color_np, ir_l_np, ir_r_np, depth))
            intrinsics_list.append(intr)
        return latest, intrinsics_list

    if args.once:
        latest, intrinsics_list = capture_all()
        ts = save_frame_set(out_root, cams, latest, intrinsics_list)
        print(f"Saved frame set: {out_root}/{ts}")
        return

    if args.tty:
        print("TTY mode: Enter=capture, q+Enter=quit")
        while True:
            s = input(f"[{save_count}] >>> ").strip().lower()
            if s == 'q':
                break
            latest, intrinsics_list = capture_all()
            ts = save_frame_set(out_root, cams, latest, intrinsics_list)
            save_count += 1
            print(f"[{save_count}] Saved: {out_root}/{ts}")
        return

    while True:
        latest, intrinsics_list = capture_all()
        top = np.hstack([latest[i][0] for i in range(3)])
        bot = np.hstack([colorize_depth(latest[i][3]) for i in range(3)])
        for i in range(3):
            cv2.putText(top, f"cam{i} {cams[i]['serial']}",
                        (i * WIDTH + 10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)
        combined = np.vstack([top, bot])
        if combined.shape[1] > 1920:
            scale = 1920 / combined.shape[1]
            combined = cv2.resize(combined, None, fx=scale, fy=scale)
        cv2.imshow('D405 x3 (top: color, bottom: FFS depth)', combined)
        print("'s' to save, 'q' to quit, any other key to refresh")
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('s'):
            ts = save_frame_set(out_root, cams, latest, intrinsics_list)
            save_count += 1
            print(f"[{save_count}] Saved: {out_root}/{ts}")

    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
