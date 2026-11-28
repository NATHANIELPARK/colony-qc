# lab_calibrate.py — 마감 1단계: 최종 모델의 '확률을 믿어도 되는가'(보정)와 '어디까지 자동 처리할 것인가'(운영 기준)
# 입력: results/lab/<실험>/preds.csv (5-fold x seed 3의 검증 예측, 열: seed, fold, group, label, prob_good)
# 출력: ① 보정 지표(ECE, Brier)와 신뢰도 표  ② 보류 구간 폭별 운영 표
#       ③ 정직한 운영 성능: 보류 구간을 '나머지 4개 fold'에서만 정하고 남은 fold에 적용 (사후 선택 방지)
#       ④ figs/calibration_<실험>.png, results/lab/<실험>/calibration.json
# 실행: python lab_calibrate.py p2_00_frozen            (사람 검토 목표 30%)
#       python lab_calibrate.py p2_00_frozen --review 0.2
import os
import sys
import json
import argparse

import numpy as np

try:
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.linear_model import LogisticRegression
except ImportError as e:
    sys.exit(f"패키지 누락: {e}")

OUT_ROOT = "results/lab"
BANDS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]      # 0.5 ± 폭. 0.15 = 보류 구간 0.35~0.65


def ece(p, y, bins=10):
    """ECE: 모델이 말한 확신과 실제 정답률의 평균 차이. 0에 가까울수록 확률을 그대로 믿어도 됨"""
    conf, pred = np.maximum(p, 1 - p), (p >= 0.5).astype(int)
    edges = np.linspace(0.5, 1.0, bins + 1)
    tot = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b) if a > 0.5 else (conf >= a) & (conf <= b)
        if m.any():
            tot += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return tot


def operate(p, y, half):
    """보류 구간 0.5±half 밖만 자동 판정. 반환: 자동 비율, 자동 판정 정확도, 불량 통과 수, 양품 탈락 수"""
    auto = np.abs(p - 0.5) >= half if half > 0 else np.ones(len(p), bool)
    pred = (p >= 0.5).astype(int)
    acc = (pred[auto] == y[auto]).mean() if auto.any() else float("nan")
    return auto.mean(), acc, int(((y == 0) & (pred == 1) & auto).sum()), int(((y == 1) & (pred == 0) & auto).sum())


def half_for_review(p, review):
    """검토 비율이 review가 되도록 하는 보류 구간 폭 (0.5에서 가까운 순으로 review 비율만큼이 보류)"""
    return float(np.quantile(np.abs(p - 0.5), review)) if review > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--review", type=float, default=0.3, help="사람이 검토할 목표 비율 (기본 0.3 = 10장 중 3장)")
    a = ap.parse_args()
    path = os.path.join(OUT_ROOT, a.name, "preds.csv")
    if not os.path.exists(path):
        sys.exit(f"{path} 없음")
    df = pd.read_csv(path, dtype={"group": str})
    seeds = sorted(df.seed.unique())
    print(f"모델: {a.name} | 예측 {len(df)}개 (seed {len(seeds)}개 x 이미지 {len(df)//len(seeds)}장)\n")

    # ① 보정
    rows = []
    for s in seeds:
        d = df[df.seed == s]
        p, y = d.prob_good.values, d.label.values
        cal = np.zeros(len(d))                      # Platt 보정: 나머지 fold에서 맞춘 뒤 해당 fold에 적용
        for k in sorted(d.fold.unique()):
            te, tr = (d.fold == k).values, (d.fold != k).values
            z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1 - 1e-6))
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(z[tr, None], y[tr])
            cal[te] = lr.predict_proba(z[te, None])[:, 1]
        rows.append({"seed": s, "ece": ece(p, y), "brier": np.mean((p - y) ** 2), "ece_platt": ece(cal, y), "brier_platt": np.mean((cal - y) ** 2),
                     "acc": ((p >= 0.5) == y).mean(), "acc_platt": ((cal >= 0.5) == y).mean()})
    c = pd.DataFrame(rows).mean()
    print("[① 보정] 확률을 그대로 믿어도 되는가 (seed 평균)")
    print(f"  원래 확률  : ECE {c.ece:.3f} | Brier {c.brier:.3f} | Acc {c.acc:.3f}")
    print(f"  Platt 보정 : ECE {c.ece_platt:.3f} | Brier {c.brier_platt:.3f} | Acc {c.acc_platt:.3f}")
    print(f"  → {'보정 불필요 (원래 확률이 이미 같거나 더 정확)' if c.ece <= c.ece_platt + 0.005 else '보정하면 개선됨'}")

    p_all, y_all = df.prob_good.values, df.label.values
    conf, hit = np.maximum(p_all, 1 - p_all), ((p_all >= 0.5) == y_all)
    print("\n  신뢰도 표: 모델이 말한 확신 vs 실제 정답률")
    print(f"  {'확신 구간':<12}{'비율':>7}{'평균 확신':>10}{'실제 정답률':>11}")
    rel = []
    for lo, hi in [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0001)]:
        m = (conf >= lo) & (conf < hi)
        if m.any():
            rel.append((conf[m].mean(), hit[m].mean(), m.mean()))
            print(f"  {lo:.1f}~{min(hi,1.0):.1f}     {m.mean()*100:>6.0f}%{conf[m].mean():>10.3f}{hit[m].mean():>11.3f}")

    # ② 보류 구간 폭별 운영 표 (전체 예측 기준 — 폭을 미리 정했을 때의 성능)
    print("\n[② 운영 표] 보류 구간 폭별 (seed 평균, 불량 통과·양품 탈락은 seed당 장수)")
    print(f"  {'보류 구간':<12}{'자동 처리':>8}{'사람 검토':>8}{'자동 정확도':>10}{'불량 통과':>9}{'양품 탈락':>9}")
    table = []
    for h in BANDS:
        r = np.array([operate(df[df.seed == s].prob_good.values, df[df.seed == s].label.values, h) for s in seeds]).mean(0)
        table.append({"band": [0.5 - h, 0.5 + h], "auto": r[0], "auto_acc": r[1], "bad2good": r[2], "good2bad": r[3]})
        name = "없음" if h == 0 else f"{0.5-h:.2f}~{0.5+h:.2f}"
        print(f"  {name:<12}{r[0]*100:>7.0f}%{(1-r[0])*100:>7.0f}%{r[1]:>10.3f}{r[2]:>9.1f}{r[3]:>9.1f}")

    # ③ 정직한 운영 성능: 구간 폭을 나머지 fold에서만 정함
    rows = []
    for s in seeds:
        d = df[df.seed == s]
        for k in sorted(d.fold.unique()):
            te, tr = d[d.fold == k], d[d.fold != k]
            h = half_for_review(tr.prob_good.values, a.review)
            auto, acc, b2g, g2b = operate(te.prob_good.values, te.label.values, h)
            rows.append({"seed": s, "fold": k, "half": h, "auto": auto, "acc": acc, "b2g": b2g, "g2b": g2b, "n": len(te),
                         "n_bad": int((te.label == 0).sum()), "n_auto": int(round(auto * len(te)))})
    f = pd.DataFrame(rows)
    per_seed = f.groupby("seed").agg(b2g=("b2g", "sum"), g2b=("g2b", "sum"), n_bad=("n_bad", "sum"), n=("n", "sum"), n_auto=("n_auto", "sum"))
    wacc = 1 - (per_seed.b2g + per_seed.g2b) / per_seed.n_auto
    sem = lambda v: 1.96 * np.std(v, ddof=1) / np.sqrt(len(v))
    honest = {"review_target": a.review, "band_half_mean": f.half.mean(), "band_half_min": f.half.min(), "band_half_max": f.half.max(),
              "review_real": 1 - (per_seed.n_auto / per_seed.n).mean(), "auto_acc": wacc.mean(), "auto_acc_fold_ci": sem(f.acc.dropna()),
              "bad2good_per_seed": per_seed.b2g.mean(), "good2bad_per_seed": per_seed.g2b.mean(),
              "bad_pass_rate": (per_seed.b2g / per_seed.n_bad).mean()}
    print(f"\n[③ 정직한 운영 성능] 목표: 사람 검토 {a.review*100:.0f}% — 구간 폭은 나머지 4개 fold에서만 결정")
    print(f"  결정된 보류 구간: 0.5 ± {honest['band_half_mean']:.3f} (fold별 {honest['band_half_min']:.3f}~{honest['band_half_max']:.3f})")
    print(f"  실제 사람 검토 비율 {honest['review_real']*100:.0f}% | 자동 판정 정확도 {honest['auto_acc']:.3f} (fold 간 ± {honest['auto_acc_fold_ci']:.3f})")
    print(f"  불량 통과 {honest['bad2good_per_seed']:.1f}장/seed (전체 불량의 {honest['bad_pass_rate']*100:.1f}%) | 양품 탈락 {honest['good2bad_per_seed']:.1f}장/seed")
    print(f"  참고: 보류 없이 전부 자동이면 정확도 {c.acc:.3f}, 불량 통과 {table[0]['bad2good']:.1f}장/seed")

    # ④ 그림
    os.makedirs("figs", exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    ax[0].plot([0.5, 1], [0.5, 1], "--", color="gray", label="perfect")
    ax[0].plot([r[0] for r in rel], [r[1] for r in rel], "o-", label=f"model (ECE {c.ece:.3f})")
    ax[0].set_xlabel("confidence (model)")
    ax[0].set_ylabel("accuracy (actual)")
    ax[0].set_title("Reliability")
    ax[0].legend()
    ax[1].plot([(1 - t["auto"]) * 100 for t in table], [t["auto_acc"] for t in table], "o-")
    ax[1].axvline(a.review * 100, color="gray", ls="--")
    ax[1].set_xlabel("human review (%)")
    ax[1].set_ylabel("accuracy of automatic decisions")
    ax[1].set_title("Review rate vs automatic accuracy")
    plt.tight_layout()
    fig_path = f"figs/calibration_{a.name}.png"
    plt.savefig(fig_path, dpi=110)
    with open(os.path.join(OUT_ROOT, a.name, "calibration.json"), "w") as fp:
        json.dump({"calibration": c.to_dict(), "table": table, "honest": honest}, fp, indent=2, default=float)
    print(f"\n저장: {fig_path}, {OUT_ROOT}/{a.name}/calibration.json")


if __name__ == "__main__":
    main()
