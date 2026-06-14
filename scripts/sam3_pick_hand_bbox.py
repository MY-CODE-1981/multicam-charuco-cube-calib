"""
SAM3 で画像内の手をクリックして bbox を抽出。
ffs env。SAM3 と cv2 は別プロセス (同居すると segfault)。

Usage:
    conda activate ffs
    python sam3_pick_hand_bbox.py --img_folder <dir> --out_json <path>

操作 (cv2 ウィンドウ内):
    左クリック = 前景点 (手)
    右クリック = 背景点 (除外)
    'r' / 'l'  = 右手 / 左手 確定
    'c'        = クリックリセット
    's'        = 保存して次へ
    'n'        = スキップ
    'q' / ESC  = 終了
"""
import os, sys, json, argparse
import multiprocessing as mp
from pathlib import Path
import numpy as np


def sam3_worker(req_q, res_q, token, device):
    """SAM3 推論専用プロセス。cv2 不使用。"""
    if token:
        os.environ['HF_TOKEN'] = token
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    from PIL import Image as PILImage
    import torch

    print("[SAM3 worker] Loading...", flush=True)
    model = build_sam3_image_model(device=device, load_from_HF=True,
                                   enable_segmentation=True,
                                   enable_inst_interactivity=True)
    processor = Sam3Processor(model)
    print("[SAM3 worker] Ready", flush=True)

    cached = {}
    while True:
        req = req_q.get()
        if req is None:
            break
        key = req['key']
        try:
            if req.get('set_image', False):
                with torch.inference_mode():
                    cached[key] = processor.set_image(PILImage.fromarray(req['rgb']))
                res_q.put({'key': key, 'ok': True})
                continue
            clicks = np.array(req['clicks'], dtype=np.float32)
            labels = np.array(req['labels'], dtype=np.int32)
            with torch.inference_mode():
                masks, scores, _ = model.predict_inst(
                    cached[key], point_coords=clicks, point_labels=labels,
                    multimask_output=True)
            best = masks[int(np.argmax(scores))].astype(np.uint8)
            ys, xs = np.where(best > 0)
            bbox = None if len(xs) == 0 else [int(xs.min()), int(ys.min()),
                                              int(xs.max()), int(ys.max())]
            res_q.put({'key': key, 'mask': best, 'bbox': bbox,
                       'score': float(np.max(scores))})
        except Exception as e:
            import traceback; traceback.print_exc()
            res_q.put({'key': key, 'error': str(e)})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--img_folder', required=True)
    p.add_argument('--out_json', required=True)
    p.add_argument('--file_type', nargs='+', default=['*.jpg', '*.png'])
    p.add_argument('--device', default='cuda')
    p.add_argument('--token', default=os.environ.get('HF_TOKEN'))
    args = p.parse_args()

    img_paths = []
    for pat in args.file_type:
        img_paths.extend(Path(args.img_folder).glob(pat))
    img_paths = sorted(img_paths)
    print(f"Found {len(img_paths)} images")

    mp.set_start_method('spawn', force=True)
    req_q, res_q = mp.Queue(), mp.Queue()
    worker = mp.Process(target=sam3_worker,
                        args=(req_q, res_q, args.token, args.device),
                        daemon=True)
    worker.start()

    import cv2
    results = {}
    if Path(args.out_json).exists():
        with open(args.out_json) as f:
            results = json.load(f)

    win = 'SAM3 hand: L=fg R=bg  r/l=right/left  c=clear  s=save  n=skip  q=quit'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    for img_path in img_paths:
        img_bgr = cv2.imread(str(img_path))
        img_rgb = img_bgr[:, :, ::-1]
        key = img_path.name
        req_q.put({'key': key, 'set_image': True, 'rgb': img_rgb.copy()})
        ack = res_q.get()
        if not ack.get('ok'):
            print(f"[set_image] error: {ack}"); continue

        state = {'clicks': [], 'labels': [], 'is_right': 1,
                 'mask': None, 'bbox': None, 'dirty': False}

        def on_mouse(ev, x, y, flags, param):
            if ev == cv2.EVENT_LBUTTONDOWN:
                state['clicks'].append([x, y]); state['labels'].append(1)
                state['dirty'] = True
            elif ev == cv2.EVENT_RBUTTONDOWN:
                state['clicks'].append([x, y]); state['labels'].append(0)
                state['dirty'] = True
        cv2.setMouseCallback(win, on_mouse)

        print(f"--- {key} ---")
        while True:
            if state['dirty'] and state['clicks']:
                req_q.put({'key': key, 'clicks': state['clicks'],
                           'labels': state['labels']})
                r = res_q.get()
                if 'error' in r:
                    print(f"[SAM3] error: {r['error']}")
                else:
                    state['mask'] = r['mask']; state['bbox'] = r['bbox']
                state['dirty'] = False

            disp = img_bgr.copy()
            if state['mask'] is not None:
                overlay = disp.copy(); overlay[state['mask'] > 0] = (0, 255, 0)
                disp = cv2.addWeighted(disp, 0.6, overlay, 0.4, 0)
            if state['bbox'] is not None:
                x0, y0, x1, y1 = state['bbox']
                color = (0, 255, 0) if state['is_right'] else (0, 0, 255)
                cv2.rectangle(disp, (x0, y0), (x1, y1), color, 2)
                cv2.putText(disp,
                            f"{'RIGHT' if state['is_right'] else 'LEFT'}  "
                            f"bbox=[{x0},{y0},{x1},{y1}]",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            for (px, py), lb in zip(state['clicks'], state['labels']):
                cv2.circle(disp, (px, py), 5,
                           (0, 255, 0) if lb else (0, 0, 255), -1)
            cv2.imshow(win, disp)

            k = cv2.waitKey(20) & 0xFF
            if k == ord('q') or k == 27:
                cv2.destroyAllWindows(); req_q.put(None)
                with open(args.out_json, 'w') as f:
                    json.dump(results, f, indent=2)
                print(f"Saved {args.out_json} ({len(results)} entries)")
                return
            elif k == ord('r'): state['is_right'] = 1
            elif k == ord('l'): state['is_right'] = 0
            elif k == ord('c'):
                state['clicks'].clear(); state['labels'].clear()
                state['mask'] = None; state['bbox'] = None
            elif k == ord('s'):
                if state['bbox'] is None:
                    print("  no bbox yet"); continue
                results[key] = {'bbox': state['bbox'],
                                'is_right': int(state['is_right'])}
                # mask も同名ディレクトリに PNG 保存
                if state['mask'] is not None:
                    mask_dir = Path(args.out_json).parent / 'hand_masks'
                    mask_dir.mkdir(exist_ok=True)
                    mask_png = (state['mask'] > 0).astype(np.uint8) * 255
                    cv2.imwrite(str(mask_dir / f'{Path(key).stem}_mask.png'),
                                mask_png)
                print(f"  saved {key}: bbox={state['bbox']} "
                      f"is_right={state['is_right']}")
                break
            elif k == ord('n'):
                print(f"  skipped {key}"); break

    cv2.destroyAllWindows(); req_q.put(None)
    with open(args.out_json, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved {args.out_json} ({len(results)} entries)")


if __name__ == '__main__':
    main()
