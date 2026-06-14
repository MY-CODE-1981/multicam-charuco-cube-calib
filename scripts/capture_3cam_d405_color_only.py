#!/usr/bin/env python3
"""
Capture RGB frames and intrinsics from three Intel RealSense D405 cameras.

This is the lightweight capture path for ChArUco-cube extrinsic calibration.
It does not require Fast-FoundationStereo, TensorRT, CUDA, or torch.

Output:
    output/d405_3cam/<timestamp>/
      cam0/color.png
      cam0/intrinsics.json
      cam1/color.png
      cam1/intrinsics.json
      cam2/color.png
      cam2/intrinsics.json

The downstream script process_charuco_cube_pose_3cam.py consumes this layout.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = SCRIPT_DIR.parent / "output" / "d405_3cam"
WIDTH, HEIGHT, FPS = 640, 480, 30


def intr_dict(intr):
    return {
        "width": intr.width,
        "height": intr.height,
        "fx": intr.fx,
        "fy": intr.fy,
        "ppx": intr.ppx,
        "ppy": intr.ppy,
        "model": str(intr.model),
        "coeffs": list(intr.coeffs),
    }


def detect_d405_serials():
    ctx = rs.context()
    serials = []
    for dev in ctx.query_devices():
        name = dev.get_info(rs.camera_info.name)
        if "D405" in name:
            serials.append(dev.get_info(rs.camera_info.serial_number))
    return sorted(serials)


def open_d405(serial, save_ir=False):
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    if save_ir:
        cfg.enable_stream(rs.stream.infrared, 1, WIDTH, HEIGHT, rs.format.y8, FPS)
        cfg.enable_stream(rs.stream.infrared, 2, WIDTH, HEIGHT, rs.format.y8, FPS)
    profile = pipe.start(cfg)
    return pipe, profile


def set_emitter(profile, enabled):
    dev = profile.get_device()
    for sensor in dev.sensors:
        if sensor.supports(rs.option.emitter_enabled):
            sensor.set_option(rs.option.emitter_enabled, 1.0 if enabled else 0.0)


def get_intrinsics(profile, save_ir=False):
    color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    info = {"color": intr_dict(color_stream.get_intrinsics())}
    if save_ir:
        ir_l_stream = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        ir_r_stream = profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        extr_ir_to_color = ir_l_stream.get_extrinsics_to(color_stream)
        extr_l_to_r = ir_l_stream.get_extrinsics_to(ir_r_stream)
        info["ir_left"] = intr_dict(ir_l_stream.get_intrinsics())
        info["baseline_m"] = float(np.linalg.norm(extr_l_to_r.translation))
        info["ir_left_to_color"] = {
            "R": list(extr_ir_to_color.rotation),
            "T": list(extr_ir_to_color.translation),
        }
    return info


def grab_frames(pipe, save_ir=False, timeout_ms=5000):
    frames = pipe.wait_for_frames(timeout_ms)
    color = frames.get_color_frame()
    if not color:
        return None
    color_np = np.asanyarray(color.get_data())
    if not save_ir:
        return color_np, None, None
    ir_l = frames.get_infrared_frame(1)
    ir_r = frames.get_infrared_frame(2)
    if not (ir_l and ir_r):
        return None
    return color_np, np.asanyarray(ir_l.get_data()), np.asanyarray(ir_r.get_data())


def capture_one(serial, args):
    pipe, profile = open_d405(serial, save_ir=args.save_ir)
    try:
        set_emitter(profile, args.emitter)
        intrinsics = get_intrinsics(profile, save_ir=args.save_ir)
        for _ in range(args.warmup_frames):
            pipe.wait_for_frames()
        frames = grab_frames(pipe, save_ir=args.save_ir)
        if frames is None:
            raise RuntimeError(f"Frame grab failed for {serial}")
    finally:
        pipe.stop()
    intrinsics["serial"] = serial
    return frames, intrinsics


def save_frame_set(out_root, serials, latest):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    frame_dir = out_root / ts
    for i, serial in enumerate(serials):
        (color_np, ir_l_np, ir_r_np), intrinsics = latest[i]
        cam_dir = frame_dir / f"cam{i}"
        cam_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(cam_dir / "color.png"), color_np)
        if ir_l_np is not None:
            cv2.imwrite(str(cam_dir / "ir_left.png"), ir_l_np)
        if ir_r_np is not None:
            cv2.imwrite(str(cam_dir / "ir_right.png"), ir_r_np)
        with open(cam_dir / "intrinsics.json", "w") as f:
            json.dump(intrinsics, f, indent=2)
        print(f"  cam{i}: {serial}")
    return ts


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture color frames from three D405 cameras for ChArUco calibration."
    )
    parser.add_argument(
        "--serials",
        type=str,
        default=None,
        help="Comma-separated serials in cam0,cam1,cam2 order. Default: auto-detect D405s.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--warmup-frames", type=int, default=10)
    parser.add_argument("--once", action="store_true", help="Capture one frame set and exit.")
    parser.add_argument("--tty", action="store_true", help="Enter=capture, q+Enter=quit.")
    parser.add_argument("--save-ir", action="store_true", help="Also save IR left/right images.")
    parser.add_argument("--emitter", action="store_true", help="Enable IR emitter.")
    return parser.parse_args()


def main():
    args = parse_args()
    serials = args.serials.split(",") if args.serials else detect_d405_serials()
    if len(serials) != 3:
        print(f"Expected 3 D405s, found {len(serials)}: {serials}", file=sys.stderr)
        sys.exit(1)
    print(f"D405 serials: {serials}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    def capture_all():
        latest = []
        for serial in serials:
            t0 = time.time()
            frames, intrinsics = capture_one(serial, args)
            print(f"  {serial}: captured in {int((time.time() - t0) * 1000)} ms")
            latest.append((frames, intrinsics))
        return latest

    if args.once:
        latest = capture_all()
        ts = save_frame_set(args.output_dir, serials, latest)
        print(f"Saved frame set: {args.output_dir / ts}")
        return

    if args.tty:
        print("TTY mode: Enter=capture, q+Enter=quit")
        save_count = 0
        while True:
            value = input(f"[{save_count}] >>> ").strip().lower()
            if value == "q":
                break
            latest = capture_all()
            ts = save_frame_set(args.output_dir, serials, latest)
            save_count += 1
            print(f"[{save_count}] Saved: {args.output_dir / ts}")
        return

    save_count = 0
    while True:
        latest = capture_all()
        tiled = np.hstack([latest[i][0][0] for i in range(3)])
        for i, serial in enumerate(serials):
            cv2.putText(
                tiled,
                f"cam{i} {serial}",
                (i * WIDTH + 10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
        if tiled.shape[1] > 1920:
            scale = 1920 / tiled.shape[1]
            tiled = cv2.resize(tiled, None, fx=scale, fy=scale)
        cv2.imshow("D405 x3 color capture", tiled)
        print("'s' to save, 'q' to quit, any other key to refresh")
        key = cv2.waitKey(0) & 0xFF
        if key == ord("q") or key == 27:
            break
        if key == ord("s"):
            ts = save_frame_set(args.output_dir, serials, latest)
            save_count += 1
            print(f"[{save_count}] Saved: {args.output_dir / ts}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

