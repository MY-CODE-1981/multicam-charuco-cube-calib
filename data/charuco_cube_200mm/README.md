# 200mm ChArUco Cube Assets

This is the default cube target for the calibration scripts.

Pattern:

- Outer board size per face: `200 x 200 mm`
- ChArUco board: `5 x 5`
- Square size: `35 mm`
- Marker size: `26 mm`
- Margin: `12.5 mm`
- ArUco dictionary: `DICT_4X4_100`
- Face ids / Calib.io start ids: `00`, `10`, `20`, `30`, `40`, `50`

Files:

- `charuco_cube_3d_model_200mm.json`: marker-corner 3D model consumed by the PnP scripts.
- `pdf/*.pdf`: print files for each cube face.
- `png/*.png`: texture/source images for each cube face.
- `charuco_cube.obj`, `charuco_cube.mtl`, `charuco_cube.blend`: 200mm cube mesh and Blender source.

Some marker ids are reused across adjacent face-id ranges in the Calib.io
pattern. The JSON model records duplicate marker ids as multiple candidate
faces, and the scripts resolve the active face by voting over all detected
markers before running PnP.

