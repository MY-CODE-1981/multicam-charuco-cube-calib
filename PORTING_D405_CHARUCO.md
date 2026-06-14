# D405 x3 ChArUco Cube Calibration Porting Guide

This package calibrates the relative poses of three Intel RealSense D405 cameras
using a ChArUco cube. The calibration itself only needs RGB images and camera
intrinsics. FFS/TensorRT depth is optional and is only needed for point-cloud
verification.

## Copy To Another PC

Copy this package:

```bash
multi_camera_extrinsic_calib/
```

Minimum required files:

```text
multi_camera_extrinsic_calib/
  data/charuco_cube_200mm/charuco_cube_3d_model_200mm.json
  data/charuco_cube_200mm/pdf/*.pdf
  scripts/capture_3cam_d405_color_only.py
  scripts/process_charuco_cube_pose_3cam.py
  scripts/optimize_camera_relative_pose_3cam.py
  scripts/verify_extrinsics_pointcloud.py          # optional, needs depth.png
  requirements-calib.txt
```

If you want to use `capture_3cam_d405_with_ffs_depth.py`, also copy
`../Fast-FoundationStereo/` in the same relative layout:

```text
src/
  Fast-FoundationStereo/
    core/
    output/feature_runner.engine
    output/post_runner.engine
    output/onnx.yaml
  multi_camera_extrinsic_calib/
```

TensorRT engine files are tied to GPU, CUDA, and TensorRT versions. On a
different PC they may need to be rebuilt.

## Setup

Calibration-only environment:

```bash
conda create -n d405_calib python=3.10
conda activate d405_calib
pip install -r requirements-calib.txt
```

Check that the three D405 devices are visible:

```bash
python - <<'PY'
import pyrealsense2 as rs
ctx = rs.context()
for dev in ctx.query_devices():
    print(dev.get_info(rs.camera_info.name),
          dev.get_info(rs.camera_info.serial_number))
PY
```

## Capture ChArUco Cube Frames

Use the color-only capture path unless you specifically need FFS depth:

```bash
cd /path/to/multi_camera_extrinsic_calib
python scripts/capture_3cam_d405_color_only.py --tty
```

Print and assemble the `200mm` cube faces from `data/charuco_cube_200mm/pdf/`.
Press Enter once per static ChArUco cube pose. Capture 20-40 usable poses.
Move and rotate the cube so all three cameras see at least one cube face in many
frames. Quit with `q` + Enter.

If camera order matters, pin serial numbers explicitly:

```bash
python scripts/capture_3cam_d405_color_only.py \
  --serials SERIAL_CAM0,SERIAL_CAM1,SERIAL_CAM2 \
  --tty
```

The output layout is:

```text
output/d405_3cam/<timestamp>/
  cam0/color.png
  cam0/intrinsics.json
  cam1/color.png
  cam1/intrinsics.json
  cam2/color.png
  cam2/intrinsics.json
```

## Estimate Per-Frame Cube Poses

```bash
FRAME=/path/to/multi_camera_extrinsic_calib/output/d405_3cam
SCR=/path/to/multi_camera_extrinsic_calib/scripts

python $SCR/process_charuco_cube_pose_3cam.py \
  --input_dir $FRAME \
  --output_dir $FRAME/../poses_3cam
```

Review the generated `pose_*.png` images. Failed frames are okay, but the final
optimizer needs at least two frames where all three cameras detected the cube.

## Optimize Relative Camera Poses

```bash
python $SCR/optimize_camera_relative_pose_3cam.py \
  --input_dir $FRAME/../poses_3cam \
  --output_json $FRAME/../result/optimized_3cam_extrinsics.json
```

The output uses cam0 as the world frame:

- `cam0_to_cam1`: `P_cam1 = R * P_cam0 + t`
- `cam0_to_cam2`: `P_cam2 = R * P_cam0 + t`
- `world_to_cam0`, `world_to_cam1`, `world_to_cam2` are also written for
  downstream multi-view pipelines.

The default model is:

```text
data/charuco_cube_200mm/charuco_cube_3d_model_200mm.json
```

Use `--model data/charuco_cube_3d_model_complete_mini.json` only for the old
75mm mini cube.

## Optional Point-Cloud Verification

This requires each frame to contain `depth.png` and `ir_left_to_color`
intrinsics, which are produced by `capture_3cam_d405_with_ffs_depth.py`, not by
the color-only script.

```bash
python $SCR/verify_extrinsics_pointcloud.py \
  --frame_dir $FRAME/<timestamp> \
  --extrinsics $FRAME/../result/optimized_3cam_extrinsics.json \
  --out_ply $FRAME/../result/merged.ply \
  --voxel 0.001 \
  --show
```

## Current PC Reference

On this PC the previous result was:

```text
output/result/optimized_3cam_extrinsics.json
n_frames = 34
cam0->cam1 baseline = 429.3 mm
cam0->cam2 baseline = 387.4 mm
cam1->cam2 baseline = 315.8 mm
```
