# compare_AB.py — 실험 A(저배율) vs B(고배율 크롭) 비교 + 두 확률 평균(실험 C0, 추가 학습 없음)
# 실행: python compare_AB.py results/expA_group_e15_preds.csv results/expB_group_c448_e10_preds.csv
import sys

try:
    import pandas as pd
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
except ImportError as e:
    sys.exit(f"패키지 누락: {e}")

WATCH = ["98", "32", "15", "14", "20", "26", "25", "5", "80"]   # 판독했던·문제 그룹


def report(name, y, p):
    pred = (p >= 0.5).astype(int)
    fn = int(((y == 1) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    auc = roc_auc_score(y, p) if len(set(y)) > 1 else float("nan")
    print(f"  {name:<14} acc {accuracy_score(y, pred):.3f} | F1 {f1_score(y, pred):.3f} | AUC {auc:.3f} | "
          f"good→bad {fn:>2} | bad→good {fp:>2}")


def main():
    if len(sys.argv) < 3:
        sys.exit("사용법: python compare_AB.py <A_preds.csv> <B_preds.csv>")
    a = pd.read_csv(sys.argv[1], dtype={"group": str})
    b = pd.read_csv(sys.argv[2], dtype={"group": str})
    m = a[["path", "group", "label", "fold", "prob_good"]].merge(
        b[["path", "prob_good"]], on="path", suffixes=("_A", "_B"))
    if len(m) != len(a):
        print(f"⚠️ 병합 {len(m)}장 / A {len(a)}장 — 분할이 다른지 확인")
    m["prob_C0"] = (m.prob_good_A + m.prob_good_B) / 2   # 두 시야 판단을 같은 비중으로 평균

    print("[이미지 단위, 전체 fold 합산]")
    for c, n in [("prob_good_A", "A 저배율"), ("prob_good_B", "B 고배율"), ("prob_C0", "C0 평균")]:
        report(n, m.label.values, m[c].values)

    print("\n[fold별 정확도]")
    rows = []
    for k, d in m.groupby("fold"):
        rows.append({"fold": k, **{n: accuracy_score(d.label, (d[c] >= 0.5).astype(int))
                                   for c, n in [("prob_good_A", "A"), ("prob_good_B", "B"), ("prob_C0", "C0")]}})
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    print("\n[콜로니(그룹) 단위: 그룹 내 확률 평균으로 판정]")
    g = m.groupby("group").agg(label=("label", "first"), n=("label", "size"), fold=("fold", "first"),
                               A=("prob_good_A", "mean"), B=("prob_good_B", "mean"), C0=("prob_C0", "mean"))
    for c in ["A", "B", "C0"]:
        report(c, g.label.values, g[c].values)

    print("\n[판독했던·문제 그룹: 그룹 평균 P(good)]  (label 1=good, 0=bad / 0.5 기준으로 맞으면 ✓)")
    w = g[g.index.isin(WATCH)].copy()
    for c in ["A", "B", "C0"]:
        w[c + "_ok"] = ((w[c] >= 0.5).astype(int) == w.label).map({True: "✓", False: "✗"})
    print(w[["label", "n", "fold", "A", "A_ok", "B", "B_ok", "C0", "C0_ok"]].round(2).to_string())

    out = sys.argv[2].replace("_preds.csv", "_vsA.csv")
    m.to_csv(out, index=False)
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
