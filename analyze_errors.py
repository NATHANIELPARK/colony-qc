# analyze_errors.py — 실험 A 오답 분석: 그룹별 정답률, 확률 분포, 오답 이미지 모음
# 실행: python analyze_errors.py results/expA_group_e15_preds.csv
import os
import sys

import numpy as np

try:
    import pandas as pd
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as e:
    sys.exit(f"패키지 누락: {e}")

CUT_Y = 840


def main():
    if len(sys.argv) < 2 or not os.path.exists(sys.argv[1]):
        sys.exit("사용법: python analyze_errors.py results/expA_group_e15_preds.csv")
    src = sys.argv[1]
    tag = os.path.basename(src).replace("_preds.csv", "")
    df = pd.read_csv(src, dtype={"group": str})
    df["correct"] = df.pred == df.label
    df["lab"] = df.label.map({1: "good", 0: "bad"})
    os.makedirs("figs", exist_ok=True)

    # 1) 전체·fold별 요약
    print(f"[{tag}] 전체 {len(df)}장, 정답률 {df.correct.mean():.3f}")
    print(df.groupby("fold").correct.agg(["count", "mean"]).rename(columns={"count": "n", "mean": "acc"}).round(3))

    # 2) 오답 방향: good을 bad로? bad를 good으로?
    fn = ((df.label == 1) & (df.pred == 0)).sum()   # good → bad 로 오판 (멀쩡한 걸 버림)
    fp = ((df.label == 0) & (df.pred == 1)).sum()   # bad → good 로 오판 (불량을 통과시킴)
    print(f"\n오답 방향: good→bad {fn}장 (정상 콜로니를 버림) / bad→good {fp}장 (불량을 통과시킴)")

    # 3) 라벨별 '좋음 확률' 분포 (AUC는 높은데 정확도가 낮은 이유 확인)
    print("\n라벨별 prob_good 분포 (중앙값 [10%, 90%])")
    for lab in ["good", "bad"]:
        p = df[df.lab == lab].prob_good
        print(f"  {lab:>4}: {p.median():.2f} [{p.quantile(.1):.2f}, {p.quantile(.9):.2f}]")

    # 4) 그룹별 정답률 — 특정 접시(그룹)에 오답이 몰리는지
    g = df.groupby("group").agg(n=("correct", "size"), lab=("lab", "first"), fold=("fold", "first"),
                                acc=("correct", "mean"), prob=("prob_good", "mean"))
    worst = g[g.acc < 1].sort_values(["acc", "n"], ascending=[True, False])
    print(f"\n오답이 있는 그룹 {len(worst)}개 / 전체 {len(g)}개 (정답률 낮은 순)")
    print(worst.round(2).to_string())
    g.round(3).to_csv(f"results/{tag}_by_group.csv")

    # 5) 오답 이미지 모음 (저배율 전체 시야, 확신이 강했던 오답부터)
    wrong = df[~df.correct].copy()
    wrong["conf"] = (wrong.prob_good - 0.5).abs()
    wrong = wrong.sort_values("conf", ascending=False).head(16)
    if len(wrong):
        n = len(wrong)
        cols = 4
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(16, 3.6 * rows), squeeze=False)
        for ax, (_, r) in zip(axes.flat, wrong.iterrows()):
            im = Image.open(r.path).convert("L")
            ax.imshow(im.crop((0, 0, im.width, CUT_Y)), cmap="gray")
            ax.set_title(f"TRUE {r.lab.upper()} / P(good)={r.prob_good:.2f}\n{os.path.basename(r.path)} (group {r.group}, fold {r.fold})",
                         fontsize=8)
            ax.axis("off")
        for ax in axes.flat[n:]:
            ax.axis("off")
        plt.tight_layout()
        out = f"figs/{tag}_wrong.png"
        plt.savefig(out, dpi=100)
        print(f"\n오답 이미지 저장: {out}")
    print(f"그룹별 표 저장: results/{tag}_by_group.csv")


if __name__ == "__main__":
    main()
