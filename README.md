# Multi-Camera ChArUco Cube Calibration

Extrinsic calibration for multi-camera rigs using a ChArUco cube target.

The default target in this repository is the large `200mm` ChArUco cube under
`data/charuco_cube_200mm/`.

The core pipeline is camera-agnostic: it consumes saved images plus per-camera
intrinsics JSON files, estimates the cube pose in each camera with PnP, and
optimizes relative camera poses across multiple observations.

RealSense D4xx capture scripts are included as convenience adapters, but the
calibration stage does not require RealSense hardware.

## Pipeline

1. Capture synchronized or near-static frame sets:

   ```text
   output/d405_3cam/<timestamp>/
     cam0/color.png
     cam0/intrinsics.json
     cam1/color.png
     cam1/intrinsics.json
     cam2/color.png
     cam2/intrinsics.json
   ```

2. Detect the ChArUco cube and estimate per-camera cube poses:

   ```bash
   python scripts/process_charuco_cube_pose_3cam.py \
     --input_dir output/d405_3cam \
     --output_dir output/poses_3cam
   ```

3. Optimize camera extrinsics with cam0 as the world frame:

   ```bash
   python scripts/optimize_camera_relative_pose_3cam.py \
     --input_dir output/poses_3cam \
     --output_json output/result/optimized_3cam_extrinsics.json
   ```

## Quick Start With Three RealSense Cameras

Calibration-only setup:

```bash
conda create -n charuco_calib python=3.10
conda activate charuco_calib
pip install -r requirements-calib.txt
```

Capture RGB-only frame sets:

```bash
python scripts/capture_3cam_d405_color_only.py --tty
```

If camera order matters, pass serials explicitly:

```bash
python scripts/capture_3cam_d405_color_only.py \
  --serials SERIAL_CAM0,SERIAL_CAM1,SERIAL_CAM2 \
  --tty
```

See [PORTING_D405_CHARUCO.md](PORTING_D405_CHARUCO.md) for the detailed
porting guide and optional FFS/TensorRT depth verification path.

## Important Files

- `data/charuco_cube_200mm/charuco_cube_3d_model_200mm.json`: default 200mm cube 3D marker model.
- `data/charuco_cube_200mm/pdf/`: printable face PDFs.
- `data/charuco_cube_3d_model_complete_mini.json`: old 75mm mini cube model, kept for compatibility.
- `scripts/process_charuco_cube_pose_3cam.py`: marker detection and PnP.
- `scripts/optimize_camera_relative_pose_3cam.py`: bundle-style relative pose optimization.
- `scripts/capture_3cam_d405_color_only.py`: lightweight RealSense D4xx RGB capture adapter.
- `scripts/capture_3cam_d405_with_ffs_depth.py`: RealSense capture with FFS/TensorRT depth, for point-cloud verification.
- `scripts/verify_extrinsics_pointcloud.py`: optional colored point-cloud alignment check.

## Output Convention

`optimized_3cam_extrinsics.json` stores transforms as:

```text
cam0_to_cam1: P_cam1 = R * P_cam0 + t
cam0_to_cam2: P_cam2 = R * P_cam0 + t
```

It also writes `world_to_cam0`, `world_to_cam1`, and `world_to_cam2` for
downstream multi-view pipelines.

## Using Another Cube Model

The PnP scripts accept `--model`. For example, to use the old 75mm mini cube:

```bash
python scripts/process_charuco_cube_pose_3cam.py \
  --input_dir output/d405_3cam \
  --output_dir output/poses_3cam \
  --model data/charuco_cube_3d_model_complete_mini.json
```
