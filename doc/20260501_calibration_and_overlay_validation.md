# 2026-05-01 3カメラ D405 外部パラメータ再校正 & cube/手 オーバーレイ検証

## 1. 概要

3 台の Intel RealSense D405 (USB 接続) を用いた multi-camera セットアップで、外部パラメータを再校正し、その妥当性を 2 通りのオーバーレイで検証した。

- **校正**: ChArUco キューブ PnP + 3 カメラ相対姿勢のバンドル最適化（cam0 をワールド原点）
- **検証 1 (cube)**: 校正に使用した ChArUco キューブと、3 カメラ統合点群の表面距離を計測 → 平均 **1.23 mm** で一致
- **検証 2 (hand)**: SAM3 で手領域を選択 → 3 カメラ統合 → Open3D で目視確認 → きれいに重なる
- **前回校正 (4/27) との比較**: 物理オーバーレイ精度は **平均 24.7 mm → 1.2 mm（約 20 倍改善）**

USB の状態変化でカメラ位置が物理的に動いたため再校正が必要となったケース。

---

## 2. ハードウェア構成

| カメラ | librealsense serial | sysfs (asic) serial | USB port | /dev/video |
|---|---|---|---|---|
| cam0 | 130322270922 | 219323071000 | 4-1 | video0 |
| cam1 | 230422271452 | 418643070277 | 4-5 | video12 |
| cam2 | 353322271600 | 402323071205 | 4-2 | video6 |

- 全カメラ FW: `5.16.0.1`
- USB 3.0 (5000 Mbps) で各個別接続
- librealsense は serial で識別、`detect_d405_serials()` が **ソート順で cam0/1/2 を割当**するので USB ポートを差し替えても順番不変

---

## 3. 校正パイプライン

### 3-1. データ収集 (`capture_3cam_d405_with_ffs_depth.py`)

```bash
SCR=/home/initial/workspace/PoseRigFusion_ws/src/multi_camera_extrinsic_calib/scripts
miniconda; conda activate ffs
python $SCR/capture_3cam_d405_with_ffs_depth.py --tty
```

- VGA 640×480 @ 30FPS で `color (BGR8) + IR1 + IR2 (Y8)` を要求
- 各カメラを **1台ずつ open → AE warmup → 1フレーム取得 → close** を順次実行（同時起動なし）
- FFS (Fast-FoundationStereo) TRT エンジンで IR ステレオ → depth (uint16 mm)
- 出力: `output/d405_3cam/<timestamp>/cam{0,1,2}/{color.png, depth.png, ir_left.png, intrinsics.json}`

#### トラブル: `Frame didn't arrive within 5000`

最初の起動でストリーム設定 `Couldn't resolve requests` が起きた後、librealsense でカメラがハング状態になり、後続の起動でフレームが届かなくなった。`device.hardware_reset()` で復旧。

```python
# ffs env で実行
import pyrealsense2 as rs, time
for d in rs.context().query_devices():
    if 'D405' in d.get_info(rs.camera_info.name):
        d.hardware_reset()
time.sleep(5)
```

USB を 1 台ずつ抜き差しでも復旧可。`rs-enumerate-devices -s` で 3 台揃うのを確認してから再実行する。

### 3-2. ChArUco PnP (`process_charuco_cube_pose_3cam.py`)

```bash
FRAME=/home/initial/workspace/PoseRigFusion_ws/src/multi_camera_extrinsic_calib/output/d405_3cam
python $SCR/process_charuco_cube_pose_3cam.py \
    --input_dir $FRAME \
    --output_dir $FRAME/../poses_3cam
```

- 各フレーム × 各カメラの color 画像から ArUco マーカーを検出 → 多数決で face を確定 → `solvePnP` で `cube → cam_color` 姿勢
- 出力: `poses_3cam/pose_<ts>.json` (cameras.cam{0,1,2}.{rvec,tvec}, pairs.{0_1,0_2,1_2}.{R,t,baseline})

**結果**:
```
Total frames: 34
  All 3 cams detected: 34   ← 全フレーム3カメ成功
  pair 0_1 baseline (mm): mean=431.39 std=4.99 n=34
  pair 0_2 baseline (mm): mean=388.19 std=1.35 n=34
  pair 1_2 baseline (mm): mean=313.03 std=4.14 n=34
```

### 3-3. バンドル最適化 (`optimize_camera_relative_pose_3cam.py`)

```bash
python $SCR/optimize_camera_relative_pose_3cam.py \
    --input_dir $FRAME/../poses_3cam \
    --output_json $FRAME/../result/optimized_3cam_extrinsics.json
```

- cam0 をワールド原点に固定、`(R_01, t_01), (R_02, t_02)` を 12 変数で最適化
- 残差: 各フレームでの `cube→cam{1,2}` 予測値と PnP 観測値の差（rot + trans）+ ループ閉じ項
- weights: `w_rot=1.0, w_trans=100.0, w_loop=0.5`

**結果**:
```
Loaded 34 full-3-cam frames
Initial residual norm: 3.4284 (n=612)
Converged: True, nfev=4
Final residual norm: 3.0913
  cam0→cam1 baseline = 429.29 mm
  cam0→cam2 baseline = 387.41 mm
  cam1→cam2 baseline = 315.77 mm (derived)
```

出力 JSON:
- `cam0_to_cam1`, `cam0_to_cam2`: R / t / rvec / baseline
- `cam1_to_cam2_derived`: 派生
- `world_to_cam{0,1,2}`: cam0 をワールド原点とする世界系（cam0 は I + 0）

---

## 4. 前回校正 (4/27) との比較

### 4-1. 内部メトリクス

| 指標 | 前回 (4/27) | 今回 (5/1) |
|---|---|---|
| 使用フレーム | 79 | 34 |
| 最終残差 | 13.78 | **3.09** (-78%) |
| 同じ weights (`w_r=1, w_t=100, w_loop=0.5`) | ✓ | ✓ |

### 4-2. baseline 推定値

| ペア | 前回 (4/27) | 今回 (5/1) | Δ |
|---|---|---|---|
| cam0→cam1 | 395.23 mm | 429.29 mm | +34.06 mm |
| cam0→cam2 | 344.64 mm | 387.41 mm | +42.77 mm |
| cam1→cam2 | 308.19 mm | 315.77 mm | +7.59 mm |

### 4-3. カメラ姿勢の物理的変化（前回→今回）

| ペア | Δ回転 | Δ並進 |
|---|---|---|
| cam0→cam1 | 12.29° | 53.1 mm |
| cam0→cam2 | 11.35° | 113.0 mm |
| cam1→cam2 | 19.23° | 57.4 mm |

→ USB 抜き差しの過程で**カメラ筐体が物理的に動いた**と判断。旧 extrinsics は新セットアップに対して有効でない。

---

## 5. 検証 1: ChArUco キューブ オーバーレイ（物理精度）

### 5-1. 手順

1. 1 フレーム選択: `output/d405_3cam/20260501_110601_327`
2. SAM3 で cube 領域を選択（`sam3_pick_hand_bbox.py`）→ `hand_bbox.json` + `hand_masks/cam{0,1,2}_mask.png`
   - cam0: 8.8% / cam1: 11.6% / cam2: 8.2% の領域
3. 統合点群生成:

```bash
TS_DIR=$FRAME/20260501_110601_327
python $SCR/verify_extrinsics_pointcloud.py \
    --frame_dir $TS_DIR \
    --extrinsics output/result/optimized_3cam_extrinsics.json \
    --out_ply output/result/cube_only_20260501.ply \
    --mask_dir $TS_DIR/hand_masks \
    --mask_erode 5 \
    --voxel 0.001 \
    --sor_k 30 --sor_std 1.5 \
    --radius 0.005 --radius_min_pts 8 \
    --cluster_eps 0.01 --cluster_min_pts 50
```

| | 点数 |
|---|---|
| cam0 | 23,091 |
| cam1 | 31,521 |
| cam2 | 22,051 |
| 統合 | 76,663 |
| **DBSCAN後** | **30,657** |

4. cam0 で再 PnP → cube → cam0_color 姿勢を取得し、77mm cube モデルを Open3D 上に配置
5. `o3d.t.geometry.RaycastingScene` で各点 → cube 表面の最短距離を計算

### 5-2. 結果（NEW extrinsics）

| 統計 | 値 |
|---|---|
| 平均誤差 | **1.23 mm** |
| 中央値 | 0.93 mm |
| 標準偏差 | 1.00 mm |
| p90 | 2.79 mm |
| p95 | 3.37 mm |
| 最大 | 6.19 mm |
| ≤1mm | 52.9% |
| ≤2mm | 80.5% |
| **≤5mm** | **100%** |

77mm 立方体が ~233mm 距離にある状態で、**全点が cube 表面から 5mm 以内**。半数以上が 1mm 以内。

### 5-3. 旧 extrinsics（4/27）で同フレームを統合した場合

旧 `extr_wloop0.5.json` でも同じ手順で点群生成し、同じ cube モデルとの距離を測定。

| 統計 | OLD (4/27) | NEW (5/1) | Δ |
|---|---|---|---|
| 平均誤差 | 24.70 mm | **1.23 mm** | -23.47 mm |
| 中央値 | 15.37 mm | 0.93 mm | -14.44 |
| 標準偏差 | 26.97 mm | 1.00 mm | -25.98 |
| p90 | 71.32 mm | 2.79 mm | -68.52 |
| p95 | 82.98 mm | 3.37 mm | -79.61 |
| 最大 | 99.07 mm | 6.19 mm | -92.87 |
| ≤1mm | 19.4 % | 52.9 % | +33.5 |
| ≤2mm | 31.8 % | 80.5 % | +48.7 |
| ≤5mm | 36.9 % | **100.0 %** | **+63.1** |

→ **改善幅 約 20 倍**。bundle 残差 (13.78→3.09) の改善が、実物理精度 (24.7mm→1.2mm) として明確に出ている。

### 5-4. Open3D 表示用ヘルパスクリプト

`/tmp/o3d_cube_overlay.py` (このセッションで作成。再利用可):

```python
import json
from pathlib import Path
import numpy as np
import cv2
import open3d as o3d

TS_DIR = Path(".../d405_3cam/20260501_110601_327")
CUBE_JSON = Path(".../data/charuco_cube_3d_model_complete_mini.json")
MERGED_PLY = ".../result/cube_only_20260501.ply"

# 1) cube model 読込
cube_model = json.load(open(CUBE_JSON))
mn = np.array(cube_model['bounding_box']['min'])
mx = np.array(cube_model['bounding_box']['max'])

# 2) cam0 で PnP (cube → cam0_color)
img = cv2.imread(str(TS_DIR / 'cam0' / 'color.png'))
intr = json.load(open(TS_DIR / 'cam0' / 'intrinsics.json'))
c = intr.get('color', intr.get('intrinsics',{}).get('color'))
K = np.array([[c['fx'],0,c['ppx']],[0,c['fy'],c['ppy']],[0,0,1]])
D = np.array(c.get('coeffs',[]))
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
det = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100),
    cv2.aruco.DetectorParameters())
corners, ids, _ = det.detectMarkers(gray)
# face 多数決
face_scores = {}
for mid in ids.flatten():
    m = cube_model['marker_id_mapping'].get(str(mid))
    if m: face_scores[m['face_id']] = face_scores.get(m['face_id'],0)+1
face_id = max(face_scores.items(), key=lambda x: x[1])[0]
face = cube_model['faces'][str(face_id)]['markers']
op, ip = [], []
for i, mid in enumerate(ids.flatten()):
    if str(mid) in face:
        op.append(np.array(face[str(mid)]['corners_3d']))
        ip.append(corners[i][0])
ok, rvec, tvec = cv2.solvePnP(np.vstack(op).astype(np.float32),
                              np.vstack(ip).astype(np.float32), K, D)
R,_ = cv2.Rodrigues(rvec)
T = np.eye(4); T[:3,:3]=R; T[:3,3]=tvec.flatten()

# 3) cube wireframe (12 edges)
verts = np.array([[x,y,z] for x in (mn[0],mx[0])
                          for y in (mn[1],mx[1])
                          for z in (mn[2],mx[2])])
edges = [(0,1),(0,2),(1,3),(2,3),(4,5),(4,6),(5,7),(6,7),
         (0,4),(1,5),(2,6),(3,7)]
ls = o3d.geometry.LineSet()
ls.points = o3d.utility.Vector3dVector(verts)
ls.lines = o3d.utility.Vector2iVector(edges)
ls.colors = o3d.utility.Vector3dVector([[1,0,0]]*12)
ls.transform(T)

axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
axis.transform(T)

pcd = o3d.io.read_point_cloud(MERGED_PLY)
o3d.visualization.draw_geometries(
    [pcd, ls, axis],
    window_name="Merged PCD + Cube Wireframe")
```

### 5-5. 距離メトリクス測定の実装ノート

`o3d.t.geometry.RaycastingScene.compute_distance` を使うと、各点から triangle mesh 表面までの**符号なし最短距離**を高速で計算できる。今回は cube を `TriangleMesh.create_box` で作って `add_triangles` し、点群から `compute_distance` で一括取得した。

---

## 6. 検証 2: 手の点群 オーバーレイ（目視）

### 6-1. 手順

1. 別フレームで手を映して撮影: `output/d405_3cam/20260501_115113_563`
2. SAM3 で手領域を選択 → bbox + mask 出力
   - cam0: bbox=[129,147,474,418]、mask 7.5%
   - cam1: bbox=[197,95,639,297]、mask 11.2% (cam1 は手が画像右端に達して x_max=639)
   - cam2: bbox=[222,167,446,305]、mask 4.6%
3. 統合点群生成（同じ verify_extrinsics_pointcloud.py、新 extrinsics）

| | 点数 |
|---|---|
| cam0 (mask内) | 17,441 |
| cam1 (mask内) | 28,309 |
| cam2 (mask内) | 9,742 |
| 統合 | 55,492 |
| **DBSCAN後** | **24,380** |

### 6-2. 出力

- `output/result/hand_only_20260501_115113.ply` — 真色 RGB
- `output/result/hand_only_20260501_115113_cam_colored.ply` — cam0=R, cam1=G, cam2=B (アラインメント可視化用)

### 6-3. 表示用ヘルパ

`/tmp/o3d_hand_view.py`:
```python
import sys, open3d as o3d
mode = sys.argv[1] if len(sys.argv) > 1 else "true"
PLY = ("/home/initial/workspace/PoseRigFusion_ws/src/multi_camera_extrinsic_calib"
       "/output/result/hand_only_20260501_115113"
       + ("_cam_colored" if mode == "cam" else "") + ".ply")
pcd = o3d.io.read_point_cloud(PLY)
axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
o3d.visualization.draw_geometries(
    [pcd, axis],
    window_name=f"Hand merged 3-cam ({mode})")
```

```bash
DISPLAY=:1 python /tmp/o3d_hand_view.py true   # 真色
DISPLAY=:1 python /tmp/o3d_hand_view.py cam    # cam-colored (アラインメント確認)
```

cam-colored 版で 3 色が同一の手表面で重なって見えれば extrinsics は OK。今回は目視で良好なオーバーレイを確認。

### 6-4. cluster パラメータの調整余地

`--cluster_eps 0.01 --cluster_min_pts 50` で 55k → 24k に絞られている。手の細い指など接続性の弱い領域が落ちている可能性。範囲を広げたい場合:

```bash
--cluster_eps 0.02 --cluster_min_pts 30
```

---

## 7. 出力ファイル一覧

| パス | 内容 |
|---|---|
| `output/result/optimized_3cam_extrinsics.json` | **今回の正本 extrinsics**（後段パイプライン用） |
| `output/poses_3cam/pose_<ts>.json` × 34 | 各フレームの ChArUco PnP 結果 |
| `output/result/cube_only_20260501.ply` | cube 検証用統合点群（真色） |
| `output/result/cube_only_20260501_cam_colored.ply` | 同 cam-colored |
| `output/result/hand_only_20260501_115113.ply` | 手検証用統合点群（真色） |
| `output/result/hand_only_20260501_115113_cam_colored.ply` | 同 cam-colored |
| `output/d405_3cam/20260501_110601_327/hand_bbox.json` + `hand_masks/` | cube の SAM3 選択 |
| `output/d405_3cam/20260501_115113_563/hand_bbox.json` + `hand_masks/` | 手の SAM3 選択 |

---

## 8. 結論 & 学び

1. **再校正の必要性は USB 抜き差し由来の物理ズレ** — 旧 extrinsics は平均 24.7mm 誤差、新 extrinsics は 1.2mm。USB の物理操作が必要なときは校正済みの extrinsics は再検証必須。

2. **cube モデルとの直接距離計測は最も信頼できる検証** — bundle 残差は内部整合性しか測れないが、cube モデルとの絶対距離は depth 精度 + extrinsics + PnP の合成誤差を実物理量で見られる。

3. **D405 の `Couldn't resolve requests` 後はカメラがハング** — 失敗した `pipe.start()` の後、`hardware_reset()` または USB 抜き差しが必要。`pipe.start` 失敗の例外処理が `pipe.stop()` を呼べていない実装上の問題（`open_d405` の `try/finally` 化で改善余地あり）。

4. **3カメラ 1台ずつシリアル撮影は USB 帯域問題を回避できる** — `capture_3cam_d405_with_ffs_depth.py:capture_one()` の設計（open→capture→close を逐次）は、3 同時接続時の USB 3.0 帯域競合を避ける有効な手法。

5. **34 フレームでも残差は前回 79 フレームより低かった** — フレーム数より、cube が画面全体に均等に分布するように撮影する方が重要。今回はカメラを動かしながら多視点で撮影できた。

---

## 9. 次の推奨ステップ

- [ ] 後段の HaMeR / personalized MANO パイプラインで新 `optimized_3cam_extrinsics.json` に切り替え（旧キャリブ依存の中間生成物が `result_recalib/`, `result_recalib_filtered/` にあるので衝突確認）
- [ ] `capture_3cam_d405_with_ffs_depth.py` に `--reset-on-error` フラグを追加し、ハングしたカメラを `device.hardware_reset()` で自動復旧（運用上の利便性向上）
- [ ] cube モデルとの距離評価をスクリプト化（`/tmp/cube_metrics.py` を `scripts/eval_extrinsics_against_cube.py` として残す検討）
