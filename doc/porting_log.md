# multi_camera_extrinsic_calib パッケージ作成ログ

作成日: 2026-04-08

## 1. 目的

2台のステレオカメラ（`stereo_cam` / `side_cam`）の **left rectified 画像**を入力として、
ChArUcoキューブを利用してカメラ間の **相対姿勢（extrinsic）** をキャリブレーションする
ROSパッケージを作成する。

## 2. 移植元

`/home/initial/workspace/proj_ee4f/src/deform_condition_est/neural_depth/scripts/`
にある以下3スクリプトを移植元とした。

| 移植元（D405用） | 移植先（本パッケージ） | 役割 |
|---|---|---|
| `test_d405.py` | `capture_stereo_pair_images.py` | 2カメラから画像を同期取得・保存 |
| `process_d405_pose_estimation.py` | `process_charuco_cube_pose.py` | ChArUcoキューブ検出 + PnPでカメラ→キューブ姿勢推定 |
| `optimize_d405_relative_pose.py` | `optimize_camera_relative_pose.py` | 複数観測から相対姿勢を最適化 |

## 3. パッケージ構成

```
multi_camera_extrinsic_calib/
├── package.xml             # rospy, sensor_msgs, message_filters, handcamera_driver に依存
├── CMakeLists.txt          # 3スクリプトをcatkin_install_pythonで登録
├── scripts/
│   ├── capture_stereo_pair_images.py     # ROSの2カメラleft_rect画像を同期取得
│   ├── process_charuco_cube_pose.py      # ChArUcoキューブ検出 + PnP姿勢推定
│   └── optimize_camera_relative_pose.py  # 相対姿勢最適化
├── data/
│   └── charuco_cube_3d_model_complete_mini.json  # キューブ3Dモデル（移植元からコピー）
├── output/
│   ├── images/   # capture_stereo_pair_images.py の出力先 (cam0/, cam1/)
│   ├── poses/    # process_charuco_cube_pose.py の出力先 (pose_*.json/png)
│   └── result/   # optimize_camera_relative_pose.py の出力先
└── doc/
    └── porting_log.md  ← このファイル
```

## 4. 主な変更点（D405版との差異）

### 4-1. capture_stereo_pair_images.py

| 項目 | D405版 | 本版 |
|---|---|---|
| 入力ソース | `pyrealsense2` で D405 から直接取得 | **ROSトピック** `/<cam>/left/image_rect` を message_filters で同期取得 |
| カメラパラメータ取得 | RealSenseのintrinsicsを直接読む | **`/<cam>/left/camera_info_rect`** を `wait_for_message` で1回だけ取得 |
| 同期 | `wait_for_frames` 連続呼び出し | `ApproximateTimeSynchronizer(slop=0.1s)` |
| 保存形式 | `cam0/`, `cam1/` フォルダに `color_<timestamp>.png` + `camera_info.json` | 同形式（process側との互換性のため） |
| デフォルトカメラ名 | `serial1` / `serial2` | `--cam0 stereo_cam` / `--cam1 side_cam` |

#### camera_info.jsonの形式
process_charuco_cube_pose.py 側がそのまま読めるよう、移植元と同じ
`intrinsics.color.{fx,fy,ppx,ppy,coeffs}` フィールドを持たせて保存している。
これにより `load_d405_camera_info` のロジックを変更なしで再利用できる。

### 4-2. process_charuco_cube_pose.py

| 項目 | D405版 | 本版 |
|---|---|---|
| `load_d405_camera_info` | 関数名そのまま | **`load_camera_info`** にリネーム（中身は同一） |
| ChArUcoボード設定 | 4x4, 15mm, 11mm, DICT_4X4_100 | **同じ**（変更なし） |
| 検出/PnPロジック | 元のまま | **完全流用** |
| 相対姿勢計算 | `calculate_relative_pose` | **完全流用** |
| デフォルトパス | D405用の絶対パス | パッケージ内 `output/images` → `output/poses` に変更 |

### 4-3. optimize_camera_relative_pose.py

| 項目 | D405版 | 本版 |
|---|---|---|
| クラス名 | `D405RelativePoseOptimizer` | **`CameraRelativePoseOptimizer`** |
| 最適化ロジック | scipy least_squares (LM法) | **完全流用** |
| 可視化（3D・誤差） | matplotlib | **完全流用** |
| 一貫性評価 | 回転誤差(deg)・並進誤差(mm) | **完全流用** |
| デフォルトパス | D405用の絶対パス | パッケージ内 `output/poses` → `output/result` に変更 |

### 4-4. その他

- `data/charuco_cube_3d_model_complete_mini.json` を移植元からコピー
  - `face_id`: 0, 10, 20, 30, 40, 50 の6面
  - 各面に4枚のArucoマーカー、計24マーカー

## 5. cv_bridge を使わない理由

最初は `cv_bridge.CvBridge.imgmsg_to_cv2()` で実装したが、以下のエラーが出た:

```
A module that was compiled using NumPy 1.x cannot be run in NumPy 2.2.6
AttributeError: _ARRAY_API not found
Segmentation fault
```

### 原因
- ROS Noetic の `cv_bridge` は **numpy 1.x** でビルドされている
- `recog` conda 環境は **numpy 2.2.6**
- ABI不整合で segfault

### 対処
`cv_bridge` を完全に廃し、`np.frombuffer` で直接デコードする
ヘルパー関数 `imgmsg_to_bgr()` を実装した:

```python
def imgmsg_to_bgr(msg):
    enc = msg.encoding
    if enc in ('bgr8', 'rgb8'):
        buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        if enc == 'rgb8':
            buf = cv2.cvtColor(buf, cv2.COLOR_RGB2BGR)
        else:
            buf = buf.copy()  # frombuffer は read-only
        return buf
    elif enc == 'mono8':
        buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width)
        return cv2.cvtColor(buf, cv2.COLOR_GRAY2BGR)
    else:
        raise ValueError(f"Unsupported encoding: {enc}")
```

これに伴い `package.xml` / `CMakeLists.txt` からも `cv_bridge` 依存を削除した。

## 6. ビルド

```bash
cd ~/data1/workspace/hand_detection/MultiViewHandRec/PoseRigFusion_ws
catkin_make
source devel/setup.bash
```

エラーなくビルド完了。3つのスクリプトが
`devel/lib/multi_camera_extrinsic_calib/` に登録されることを確認した。

## 7. 使い方

### 前提
2台のステレオカメラが `handcamera_driver` で配信されていること:
```
/stereo_cam/left/image_rect, /stereo_cam/left/camera_info_rect
/side_cam/left/image_rect,   /side_cam/left/camera_info_rect
```

### 手順

```bash
# 0. ターミナル毎の準備
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libffi.so.7
cd ~/data1/workspace/hand_detection/MultiViewHandRec/PoseRigFusion_ws
source devel/setup.bash

# 1. ChArUcoキューブを2カメラに映してsキーで保存
#    （複数姿勢で20-30枚推奨）
rosrun multi_camera_extrinsic_calib capture_stereo_pair_images.py --save

# 2. 各画像ペアでChArUcoキューブを検出 + PnP姿勢推定
rosrun multi_camera_extrinsic_calib process_charuco_cube_pose.py

# 3. 全観測を統合して相対ポーズを最適化
rosrun multi_camera_extrinsic_calib optimize_camera_relative_pose.py
```

### オプション

```bash
# カメラ名前空間を変える
rosrun multi_camera_extrinsic_calib capture_stereo_pair_images.py \
    --save --cam0 stereo_cam --cam1 side_cam

# 入出力ディレクトリを指定
rosrun multi_camera_extrinsic_calib process_charuco_cube_pose.py \
    --input_dir <path> --output_dir <path>

rosrun multi_camera_extrinsic_calib optimize_camera_relative_pose.py \
    --input_dir <path> --output_dir <path>
```

## 8. 出力ファイル

### Step 1 (capture)
```
output/images/
├── cam0/
│   ├── camera_info.json
│   └── color_<timestamp>.png  (複数)
└── cam1/
    ├── camera_info.json
    └── color_<timestamp>.png  (複数)
```

### Step 2 (process)
```
output/poses/
├── pose_<timestamp>.json   # 各ペアのrvec/tvec/baseline
├── pose_<timestamp>.png    # 検出結果可視化
└── summary.json            # 全体統計（成功/失敗、平均ベースライン等）
```

各 `pose_*.json` の主要フィールド:
```json
{
  "timestamp": "...",
  "cam0": { "success": true, "face_id": 0, "rvec": [...], "tvec": [...], ... },
  "cam1": { "success": true, "face_id": 0, "rvec": [...], "tvec": [...], ... },
  "relative_pose": {
    "baseline_m": 0.123,
    "baseline_mm": 123.0,
    "relative_rotation": [[...]],
    "relative_translation": [...]
  }
}
```

### Step 3 (optimize)
```
output/result/
├── optimized_relative_pose.json   # 最適化後の相対姿勢
├── camera_poses.png               # 3D + 上面図のカメラ配置可視化
└── optimization_errors.png        # フレーム毎の回転/並進誤差
```

`optimized_relative_pose.json` の主要フィールド:
```json
{
  "num_observations": 30,
  "relative_pose": {
    "rvec": [...],
    "tvec": [...],
    "rotation_matrix": [[...]],
    "euler_deg": [rx, ry, rz],
    "baseline_m": 0.123,
    "baseline_mm": 123.0
  },
  "consistency": {
    "rotation_error_mean_deg": 0.5,
    "rotation_error_std_deg": 0.2,
    "translation_error_mean_mm": 1.5,
    "translation_error_std_mm": 0.8
  },
  "per_frame_errors": [...]
}
```

## 9. 注意事項

- `recog` 環境（numpy 2.x）でそのまま動くよう `cv_bridge` を排除している
- `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libffi.so.7` は libp11-kit/libffi 衝突回避のため必要
- ChArUcoキューブの3Dモデル（`data/charuco_cube_3d_model_complete_mini.json`）は
  特定のキューブに対応している。物理キューブを変えた場合は再生成が必要
- カメラの内部パラメータは **rectified後** のものを使う必要がある
  （`/<cam>/left/camera_info_rect` から取得）

## 10. 既知の制約・今後の改善余地

- 並列実行・GPU化はしていない（PnP・最適化は十分高速なので不要）
- カメラペアは2台のみ対応（3台以上は別途拡張が必要）
- ChArUcoキューブの面 face_id は 0, 10, 20, 30, 40, 50 のみ対応
  （`(min_id // 10) * 10` でグルーピング）
- 同期の slop は 0.1s（rectified画像のFPSが下がっている場合は調整必要）
