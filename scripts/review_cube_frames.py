#!/usr/bin/env python3
"""
cube_data/debug/*.png を順に表示して、悪フレームを .npz もろとも削除するツール

操作:
  SPACE / n / → : 次へ (残す)
  p / ←         : 前へ
  d             : 削除マーク / 解除 (トグル)
  s             : 確定削除 (マークされた frame_*.npz と debug/frame_*.png を rm)
  q             : 終了 (s を押さない限り削除されない)

Usage:
  python3 review_cube_frames.py
  python3 review_cube_frames.py --cube_data /path/to/cube_data
"""
import argparse
import os
import sys
from pathlib import Path
import numpy as np
import cv2


def main():
    ap = argparse.ArgumentParser()
    default_dir = Path(__file__).resolve().parent.parent / 'output' / 'cube_data'
    ap.add_argument('--cube_data', type=str, default=str(default_dir))
    ap.add_argument('--display_height', type=int, default=600)
    args = ap.parse_args()

    cube_dir = Path(args.cube_data)
    debug_dir = cube_dir / 'debug'
    if not debug_dir.exists():
        print(f"debug dir not found: {debug_dir}")
        sys.exit(1)

    debug_pngs = sorted(debug_dir.glob('frame_*.png'))
    if not debug_pngs:
        print("No debug images")
        sys.exit(1)

    print(f"{len(debug_pngs)} frames")
    print("SPACE/n/→: next  p/←: prev  d: toggle delete  s: commit  q: quit")

    marked = set()
    idx = 0
    win = 'review (d=mark s=commit SPACE=next p=prev q=quit)'
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    while True:
        png = debug_pngs[idx]
        img = cv2.imread(str(png))
        if img is None:
            print(f"load error: {png}")
            idx = (idx + 1) % len(debug_pngs)
            continue

        # 縮小
        h, w = img.shape[:2]
        if h > args.display_height:
            s = args.display_height / h
            img = cv2.resize(img, None, fx=s, fy=s)
            h, w = img.shape[:2]

        header_h = 60
        header = np.zeros((header_h, w, 3), dtype=np.uint8)
        color = (0, 0, 255) if png.name in marked else (0, 255, 0)
        status = 'MARKED FOR DELETE' if png.name in marked else 'keep'
        cv2.putText(header, f"[{idx+1}/{len(debug_pngs)}] {png.stem}  -> {status}",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(header, f"marked: {len(marked)}",
                    (w - 250, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

        disp = np.vstack([header, img])
        cv2.imshow(win, disp)

        key = cv2.waitKey(0) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key in (ord(' '), ord('n'), 83):  # 83 = →
            idx = min(idx + 1, len(debug_pngs) - 1)
        elif key in (ord('p'), 81):            # 81 = ←
            idx = max(idx - 1, 0)
        elif key == ord('d'):
            if png.name in marked:
                marked.discard(png.name)
            else:
                marked.add(png.name)
            # 同じフレームを再描画するため idx は据え置き
        elif key == ord('s'):
            if not marked:
                print("no frames marked")
                continue
            print("-" * 60)
            print(f"Deleting {len(marked)} frames:")
            for name in sorted(marked):
                ts = name.replace('frame_', '').replace('.png', '')
                npz = cube_dir / f'frame_{ts}.npz'
                dbg = debug_dir / name
                for p in [npz, dbg]:
                    if p.exists():
                        p.unlink()
                        print(f"  rm {p.relative_to(cube_dir.parent)}")
                    else:
                        print(f"  (missing) {p}")
            # 削除したので再リスト化
            debug_pngs = sorted(debug_dir.glob('frame_*.png'))
            marked.clear()
            if not debug_pngs:
                print("all frames removed")
                break
            idx = min(idx, len(debug_pngs) - 1)

    cv2.destroyAllWindows()
    print(f"\nRemaining frames: {len(sorted(debug_dir.glob('frame_*.png')))}")


if __name__ == '__main__':
    main()
