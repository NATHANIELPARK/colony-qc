# explore_colony.py — 파트 1: H9 콜로니 데이터 탐색
# 출력: 그룹 구조 요약, good/bad 밝기·대비 통계, figs/colony_samples.png, figs/colony_crops.png
import os
import re
import sys
import glob
from collections import Counter, defaultdict

import numpy as np

try:
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as e:
    sys.exit(f"패키지 누락: {e}")

DATA = "data/colony/H9p36"
UM_PER_PX = 290 / 1280          # 논문: 1280x960 px ≈ 290x218 µm
CROP_UM = 144                   # 논문이 가장 유효하다고 보고한 스케일
CROP_PX = int(CROP_UM / UM_PER_PX)


def parse(name):
    """'84Dx40_bad.png' → ('84', 'bad'). 형식이 다르면 None"""
    m = re.match(r"(\d+).*x40_(good|bad)\.png$", name)
    return (m.group(1), m.group(2)) if m else None


def main():
    files = sorted(glob.glob(os.path.join(DATA, "*.png")))
    if not files:
        sys.exit(f"{DATA}에 이미지 없음 → 다운로드·압축 해제 확인")
    os.makedirs("figs", exist_ok=True)

    rows, skipped = [], []
    for f in files:
        p = parse(os.path.basename(f))
        if p:
            rows.append((f, p[0], p[1]))
        else:
            skipped.append(os.path.basename(f))
    print(f"이미지 {len(rows)}장 / 파일명 해석 실패 {len(skipped)}장 {skipped[:5]}")
    print("라벨 분포:", dict(Counter(r[2] for r in rows)))

    # ── 1) 그룹 구조 (데이터 누수 점검) ──
    groups = defaultdict(list)
    for f, g, lab in rows:
        groups[g].append(lab)
    sizes = np.array([len(v) for v in groups.values()])
    n_good_g = sum(set(v) == {"good"} for v in groups.values())
    n_bad_g = sum(set(v) == {"bad"} for v in groups.values())
    n_mixed = len(groups) - n_good_g - n_bad_g
    print(f"\n[그룹] 총 {len(groups)}개 (good 전용 {n_good_g} / bad 전용 {n_bad_g} / 혼합 {n_mixed})")
    print(f"그룹당 장수: 최소 {sizes.min()}, 중앙값 {int(np.median(sizes))}, 최대 {sizes.max()}")
    print(f"1장짜리 그룹 {np.sum(sizes == 1)}개 / 5장 이상 그룹 {np.sum(sizes >= 5)}개")
    print("장수 상위 8개 그룹:")
    for g, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:8]:
        print(f"  그룹 {g:>4}: {len(v):>2}장  라벨 {v[0]}")

    # ── 2) 이미지 형식 확인 ──
    im0 = np.array(Image.open(rows[0][0]))
    is_gray = np.allclose(im0[..., 0], im0[..., 1]) and np.allclose(im0[..., 1], im0[..., 2])
    print(f"\n[형식] {im0.shape}, dtype {im0.dtype}, 3채널이 모두 같음(실질 흑백): {is_gray}")
    print(f"[스케일] 1px ≈ {UM_PER_PX:.3f} µm → {CROP_UM} µm 크롭 ≈ {CROP_PX}px")

    # ── 3) 라벨별 밝기·대비 (흑백 기준) ──
    stats = defaultdict(list)
    for f, g, lab in rows:
        a = np.asarray(Image.open(f).convert("L"), dtype=np.float32)
        stats[lab].append((a.mean(), a.std()))
    print("\n[밝기·대비] 평균 ± 표준편차 (이미지 단위)")
    for lab in ["good", "bad"]:
        s = np.array(stats[lab])
        print(f"  {lab:>4}: 밝기 {s[:,0].mean():6.1f} ± {s[:,0].std():5.1f} | "
              f"대비(픽셀 표준편차) {s[:,1].mean():5.1f} ± {s[:,1].std():4.1f}")

    # ── 4) 샘플 그림: 서로 다른 그룹에서 good 4장 / bad 4장 ──
    rng = np.random.default_rng(0)
    pick = {}
    for lab in ["good", "bad"]:
        cand = [g for g, v in groups.items() if v[0] == lab]
        chosen = rng.choice(cand, 4, replace=False)
        pick[lab] = [next(r for r in rows if r[1] == g) for g in chosen]

    fig, axes = plt.subplots(2, 4, figsize=(16, 6.5))
    for i, lab in enumerate(["good", "bad"]):
        for j, (f, g, _) in enumerate(pick[lab]):
            axes[i, j].imshow(Image.open(f).convert("L"), cmap="gray")
            axes[i, j].set_title(f"{lab.upper()}  {os.path.basename(f)}", fontsize=9)
            axes[i, j].axis("off")
    plt.tight_layout()
    plt.savefig("figs/colony_samples.png", dpi=110)

    # ── 5) 확대 크롭: 중앙 144 µm 영역 (세포 패킹·경계 관찰용) ──
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5))
    for i, lab in enumerate(["good", "bad"]):
        for j, (f, g, _) in enumerate(pick[lab]):
            a = np.asarray(Image.open(f).convert("L"))
            h, w = a.shape
            y0, x0 = (h - CROP_PX) // 2, (w - CROP_PX) // 2
            axes[i, j].imshow(a[y0:y0 + CROP_PX, x0:x0 + CROP_PX], cmap="gray")
            axes[i, j].set_title(f"{lab.upper()} crop {CROP_UM}µm  {os.path.basename(f)}", fontsize=8)
            axes[i, j].axis("off")
    plt.tight_layout()
    plt.savefig("figs/colony_crops.png", dpi=110)
    print("\n그림 저장: figs/colony_samples.png, figs/colony_crops.png")


if __name__ == "__main__":
    main()
