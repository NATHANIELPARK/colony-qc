# qc_folder.py — 폴더 안의 사진을 한꺼번에 판정 (개인 데이터 시험용). 모든 계산은 이 컴퓨터 안에서만 이뤄짐
# 실행 예: python qc_folder.py data/my_images --field_um 290 --method clump --hours 120
#   --field_um : 사진 가로의 실제 길이(µm). 스케일 바로 계산: 사진 가로 픽셀 수 × (스케일 바 µm ÷ 스케일 바 픽셀 수)
#   --method   : clump | single (모르면 생략)      --hours : seeding 후 시간 (모르면 생략)
#   하위 폴더 이름이 good / bad 이면 연구자 판정과의 일치도 함께 출력
# 출력: <폴더>/qc_result.csv, <폴더>/qc_sheet.png (사진 + 판정 요약)
import os
import sys
import argparse

import numpy as np

try:
    import pandas as pd
    from PIL import Image, ImageDraw
    import qc_core as Q
except ImportError as e:
    sys.exit(f"패키지/파일 누락: {e}")

EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--field_um", type=float, default=None)
    ap.add_argument("--method", choices=["clump", "single"], default=None)
    ap.add_argument("--hours", type=float, default=None)
    a = ap.parse_args()
    paths = sorted(os.path.join(d, f) for d, _, fs in os.walk(a.folder) for f in fs
                   if f.lower().endswith(EXT) and not f.startswith("qc_"))
    if not paths:
        sys.exit(f"{a.folder} 에 이미지가 없음")
    rows, thumbs = [], []
    for p in paths:
        try:
            img = Image.open(p)
            img.seek(0)
            arr = np.asarray(img)
            if arr.dtype != np.uint8:          # 16비트 TIFF 등 → 1~99% 범위를 8비트로
                lo, hi = np.percentile(arr, [1, 99])
                img = Image.fromarray(np.clip((arr - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8))
            o = Q.analyze(img, a.field_um, a.method, a.hours)
        except Exception as e:
            print(f"  건너뜀 {p}: {e}")
            continue
        parent = os.path.basename(os.path.dirname(p)).lower()
        rows.append({"file": os.path.relpath(p, a.folder), "expert": parent if parent in ("good", "bad") else "",
                     "verdict": o["verdict"], "p_good": o["p"], "elongation": o["elong"], "colony_um": o["size"]["diam_um"],
                     "in_frame": o["size"]["in_frame"], "tiles_used": o["n_used"], "um_per_px": o["um_px"],
                     "brightness": o["quality"]["bright"], "contrast": o["quality"]["contrast"], "notes": " / ".join(o["reasons"])})
        thumbs.append(Image.fromarray(Q.to_gray(img)).resize((336, 221)))
        ptxt = "-" if o["p"] is None else f"{o['p']:.2f}"
        print(f"  {rows[-1]['file']:<40} P(good) {ptxt:>5} → {o['verdict']}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.folder, "qc_result.csv"), index=False, encoding="utf-8-sig")
    n = len(df)
    cols = min(6, n)
    sheet = Image.new("RGB", (336 * cols, 261 * ((n + cols - 1) // cols)), "white")
    d = ImageDraw.Draw(sheet)
    key = lambda v: "GOOD" if v.startswith("GOOD") else ("BAD" if v.startswith("BAD") else "HOLD/NA")
    color = {"GOOD": (0, 120, 0), "BAD": (180, 0, 0), "HOLD/NA": (160, 110, 0)}
    for i, (r, t) in enumerate(zip(rows, thumbs)):
        x, y = (i % cols) * 336, (i // cols) * 261
        sheet.paste(t.convert("RGB"), (x, y + 40))
        k = key(r["verdict"])
        d.text((x + 4, y + 4), f"{i+1}. {os.path.basename(r['file'])[:38]}", fill="black")
        d.text((x + 4, y + 20), f"{k}  P(good) {'-' if r['p_good'] is None else format(r['p_good'], '.2f')}" + (f"  expert:{r['expert']}" if r["expert"] else ""), fill=color[k])
    sheet.save(os.path.join(a.folder, "qc_sheet.png"))
    print(f"\n{n}장 판정 | " + " / ".join(f"{k} {int((df.verdict.map(key) == k).sum())}" for k in color))
    lab = df[df.expert != ""]
    if len(lab):
        k = lab.verdict.map(key)
        auto = k != "HOLD/NA"
        print(f"연구자 판정이 있는 {len(lab)}장: 자동 판정 {int(auto.sum())}장 중 일치 {int((k[auto].str.lower() == lab.expert[auto]).sum())}장, "
              f"bad인데 GOOD으로 통과 {int(((lab.expert == 'bad') & (k == 'GOOD')).sum())}장, good인데 BAD {int(((lab.expert == 'good') & (k == 'BAD')).sum())}장, 보류·판정 불가 {int((~auto).sum())}장")
    print(f"저장: {a.folder}/qc_result.csv, {a.folder}/qc_sheet.png")


if __name__ == "__main__":
    main()
