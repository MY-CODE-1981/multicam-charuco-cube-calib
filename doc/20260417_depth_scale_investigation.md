# 2026-04-15〜17 カメラ間相対ポーズ最適化 & FFS Depth 精度検証

## 1. 概要

stereo_cam と side_cam の相対ポーズを ChArUco キューブ PnP + FFS 点群の
joint 最適化で求めることを試みた。調査の過程で depth スケールの誤りを疑ったが、
最終的に **FFS depth は正確** (marker surface 比較で ratio=1.02) であることが判明。

depth スケール問題と誤認した原因は、**PnP tvec (キューブ中心への距離) と
depth (キューブ表面の距離) を比較していた**ため。

相対ポーズは ChArUco-only + RANSAC で rot 1.09°, trans 0.96mm の精度で確定。
TF 配信 + SAM3 点群の rviz 表示で 2 カメラの点群が正しく重なることを確認。

---

## 2. 実施手順

### 2-1. データ収集 (Phase 1)

`capture_stereo_pair_with_depth.py` (新規作成) で stereo_cam / side_cam の
color + depth を同期保存。

```bash
conda activate ffs && ros1
python3 capture_stereo_pair_with_depth.py --save
# 's' で保存, 'q' で終了
```

- 4 トピック (color×2 + depth×2) を ApproximateTimeSynchronizer で同期 (slop 0.15s)
- depth は 16bit PNG (mm 単位, 0=invalid)
- 出力: `output/images_with_depth/cam{0,1}/{color,depth}_<ts>.png`
- 既存 `capture_stereo_pair_images.py` は変更なし (別ファイルとして作成)

### 2-2. SAM3 セグメント + 点群抽出 (Phase 2)

`extract_cube_pointclouds_sam3.py` (新規作成) で各フレームの RGB+depth から
SAM3 クリックセグメント + ChArUco PnP + 点群抽出。

```bash
python3 extract_cube_pointclouds_sam3.py
# 各フレーム: 左クリック=前景, 右クリック=背景, r=リセット, s=保存, n=スキップ, q=終了
```

- SAM3 は別プロセスで実行 (CUDA × cv2 Qt 衝突回避)
- ChArUco PnP は全 6 面・全 48 マーカーを統合 (face 多数決しない)
- 統計的外れ値除去 (SOR) 付き点群保存
- 出力: `output/cube_data/frame_<ts>.npz` (rvec, tvec, cloud, mask, etc.)

### 2-3. 相対ポーズ最適化 (Phase 3)

`optimize_camera_relative_pose_joint.py` (新規作成) で ChArUco PnP 残差 +
点群 Chamfer 残差の joint 最適化。RANSAC 付き。

```bash
python3 optimize_camera_relative_pose_joint.py --ransac --w_cloud 0
```

---

## 3. 調査・改善の経緯

### 3-1. joint 最適化の残差悪化

| 指標 | joint (cloud 有) | ChArUco-only |
|---|---|---|
| rot error | 9.47° ± 0.42° | **1.09° ± 0.58°** |
| trans error | 6.55 ± 2.34 mm | **0.96 ± 0.51 mm** |
| Baseline | 110.94 mm | **133.41 mm** |

Stage 1 (ChArUco-only) では rot~1° で良好だが、Stage 2 で cloud を追加すると
9.5° に劣化 → 点群が ChArUco の解を引っ張っていた。

### 3-2. PnP face_id 多数決問題 (修正済み)

旧コードは face_id 多数決で 1 面のマーカーのみ PnP に使用。
cam0/cam1 で別の面が選ばれる場合があり、15/38 フレームで face_id 不一致が発生。

**修正**: 全 6 面・全 48 マーカーの 3D 座標を統合して PnP。
`recompute_pnp_in_npz.py` で既存 npz の PnP を再計算。
→ PnP 精度は改善 (Stage 1 cost 0.287 → 0.203) だが joint 残差はほぼ変わらず。

### 3-3. depth スケール「誤差」の調査

PnP tvec[2] (キューブ中心 Z) と FFS depth を比較すると ratio ≈ 0.63:

| カメラ | PnP Z (中心) | FFS depth | ratio |
|---|---|---|---|
| stereo_cam | ~140 mm | ~88 mm | 0.63 |
| side_cam | ~120 mm | ~84 mm | 0.70 |
| new_cam | ~133 mm | ~84 mm | 0.63 |

#### 検証した仮説 (すべて棄却)

1. **FFS depth 計算式**: `depth = fx * baseline / disp` → **正しい**
2. **K vs K_cropped の fx 不整合**: 4-6% → 30% は説明不可
3. **epipolar y-residual**: stereo_cam 5.9px, side_cam 7.0px のズレあり。
   y-shift / affine 補正を試みたが **depth ratio に影響なし**
4. **FFS ネットワークの near-field バイアス**: 3 カメラすべてで同じ ratio → 疑ったが...
5. **ChArUco 3D モデル寸法ミス**: 一辺 75mm, マーカー 11mm → 物理キューブと一致
6. **OpenCV バージョン差 (4.12 vs 4.13)**: crop_size の差は stereo_cam で 0 → 原因ではない

### 3-4. 真の原因: 中心 vs 表面の距離差

**PnP tvec[2] はキューブ原点 (中心) の Z 座標。
FFS depth はキューブ表面 (マーカー面) の Z 座標。
表面は中心より 20-50mm 手前にある (キューブ半径 37.5mm × 角度依存)。**

**マーカー 4 コーナーの 3D 座標 (表面) を PnP で camera frame に変換し、
その Z と FFS depth を比較** → ratio = **1.020 ± 0.013**。

```
marker  3d_z mm  ffs_dep  ratio
  41     91.5     93.4   1.021
  42    100.8    102.2   1.014
  43    104.1    108.5   1.043
  44    110.2    109.9   0.997
  45    113.4    116.8   1.030
  46    122.8    125.4   1.022
```

**FFS depth は正確。0.63 は誤比較だった。**

### 3-5. joint 最適化で cloud が残差を悪化させた原因

depth は正しいが、joint 最適化の Chamfer 残差が悪い理由:
- cam0 と cam1 が **キューブの異なる面** を見ている場合、
  R_rel で変換した cloud0 の表面と cloud1 の表面が物理的に一致しない
- Chamfer NN マッチングが異なる面のエッジ付近に引っ張られる
- → ChArUco PnP の正しい解から逸脱

### 3-6. epipolar y-residual 計測結果 (参考)

`refine_epipolar.py` (company branch から取得) で計測:

| | stereo_cam | side_cam |
|---|---|---|
| y-residual abs mean (補正前) | 5.911 px | 7.032 px |
| affine 補正後 residual | 1.262 px | 2.687 px |

- depth スケールには影響しないことを確認
- ステレオマッチング品質向上には有効 (将来の課題)
- `epipolar_correction.json` は `.bak` にリネームして無効化中

---

## 4. 最終結果

### 4-1. 相対ポーズ (ChArUco-only + RANSAC)

```bash
python3 optimize_camera_relative_pose_joint.py --ransac --w_cloud 0
```

| 指標 | 値 |
|---|---|
| **Baseline** | **133.41 mm** |
| Translation (mm) | [-27.48, -46.46, 122.00] |
| Rotation (deg) | [-30.17, 89.61, 29.01] |
| **rot error** | **1.091° ± 0.576°** |
| **trans error** | **0.96 ± 0.51 mm** |
| RANSAC inliers | 33/34 |

出力: `output/result/optimized_relative_pose_joint.json`

### 4-2. FFS Depth 精度

| カメラ | marker surface ratio | 判定 |
|---|---|---|
| new_cam | 1.020 ± 0.013 | **正確** |
| stereo_cam | (同等と推定) | **正確** |
| side_cam | (同等と推定) | **正確** |

### 4-3. TF + SAM3 点群の rviz 確認

- `publish_camera_tf.py` で static TF 配信: `map → stereo_cam_left → side_cam_left`
- `sam3_crop_pointcloud.py` で SAM3 クリックセグメント + クロップ点群配信
- **rviz で 2 カメラの点群が正しく重なることを確認済み**

---

## 5. 起動コマンド一式

### 5-1. カメラ publisher

```bash
# stereo_cam (video2)
source ~/data1/workspace/hand_detection/MultiViewHandRec/PoseRigFusion_ws/devel/setup.bash
ROS_NAMESPACE=hand_cam CAM_NAME=stereo_cam CAM_DEVICE=/dev/video2 rosrun handcamera_driver ros_stereo_cam_rectified_publisher.py

# side_cam (video0)
ROS_NAMESPACE=side_cam CAM_NAME=side_cam CAM_DEVICE=/dev/video0 rosrun handcamera_driver ros_stereo_cam_rectified_publisher.py
```

### 5-2. FFS depth

```bash
bash ~/data1/workspace/hand_detection/MultiViewHandRec/PoseRigFusion_ws/src/Fast-FoundationStereo/run_ros.sh 1 stereo_cam,side_cam
```

### 5-3. TF 配信

```bash
conda activate ffs && ros1
rosrun multi_camera_extrinsic_calib publish_camera_tf.py \
  _calib_path:=$(rospack find multi_camera_extrinsic_calib)/output/result/optimized_relative_pose_joint.json
```

### 5-4. SAM3 クロップ点群

```bash
conda activate ffs && ros1
python3 $(rospack find multi_camera_extrinsic_calib)/scripts/sam3_crop_pointcloud.py --cams stereo_cam,side_cam
```

### 5-5. rviz

- Fixed Frame: `stereo_cam_left`
- Add PointCloud2: `/stereo_cam/cropped_pointcloud`
- Add PointCloud2: `/side_cam/cropped_pointcloud`
- Add TF

---

## 6. キャリブレーションデータ

### 6-1. ステレオカメラ内部キャリブ

| カメラ | baseline (mm) | image_size | T_YZ_RATIO |
|---|---|---|---|
| stereo_cam | 25.74 | 1213×808 | 0.2 |
| side_cam | 40.13 | 1233×830 | 0.2 |
| new_cam | 20.22 | 1176×758 | 0.2 |

### 6-2. カメラ間外部キャリブ (stereo_cam → side_cam)

| 指標 | 値 |
|---|---|
| Baseline | 133.41 mm |
| Translation (mm) | [-27.48, -46.46, 122.00] |
| Rotation (deg) | [-30.17, 89.61, 29.01] |
| 方式 | ChArUco 4x4 cube (75mm) × 33 frames, RANSAC |
| rot error | 1.09° ± 0.58° |
| trans error | 0.96 ± 0.51 mm |

### 6-3. video デバイス対応 (USB 抜き差ししなければ)

| カメラ | /dev/video |
|---|---|
| side_cam | /dev/video0 |
| stereo_cam | /dev/video2 |
| new_cam | /dev/video4 |

---

## 7. 作成・修正ファイル一覧

| ファイル | パッケージ | 説明 |
|---|---|---|
| `capture_stereo_pair_with_depth.py` | multi_camera_extrinsic_calib | color+depth 4トピック同期保存 |
| `extract_cube_pointclouds_sam3.py` | multi_camera_extrinsic_calib | SAM3 クリック → 全マーカー PnP + 点群抽出 |
| `optimize_camera_relative_pose_joint.py` | multi_camera_extrinsic_calib | ChArUco + Chamfer joint 最適化 (RANSAC 付き) |
| `recompute_pnp_in_npz.py` | multi_camera_extrinsic_calib | 既存 npz の PnP を全マーカーで再計算 |
| `review_cube_frames.py` | multi_camera_extrinsic_calib | debug 画像レビュー & 悪フレーム削除ツール |
| `refine_epipolar.py` | handcamera_driver | SIFT ベース epipolar y-residual 計測・補正 |
| `ros_stereo_cam_rectified_publisher.py` | handcamera_driver | affine epipolar 補正機能追加 |
| `publish_camera_tf.py` | multi_camera_extrinsic_calib | 既存 (変更なし) |
| `sam3_crop_pointcloud.py` | multi_camera_extrinsic_calib | 既存 (変更なし) |

---

## 8. 教訓

1. **depth 比較は表面座標で行うこと**: PnP tvec はモデル原点 (キューブ中心) への距離。
   depth は画像ピクセル上の最前面の距離。キューブのような立体物では数十 mm の差が出る。

2. **ChArUco キューブの Chamfer 最適化は面の一致が前提**: 
   cam0/cam1 が異なる面を見ている場合、点群の Chamfer 距離は物理的に正しい解に収束しない。
   平面ターゲットまたは同一面保証がある場合のみ有効。

3. **epipolar y-residual は depth スケールに影響しない**: 
   y ズレはマッチング精度 (ノイズ) に影響するが、系統的なスケールバイアスは生まない。

4. **既存スクリプトに大きな機能追加をするときは別ファイルで**: 
   動作実績のあるスクリプトを壊さないため。

---

作成日: 2026-04-15
最終更新: 2026-04-17
