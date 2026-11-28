# morph_baseline.py — 형태 수치만으로 good/bad를 얼마나 맞히나 (해석 가능한 기준선)
# 데이터: Krasnova et al. 2022, Zenodo 7150644 — H9 hESC, AD3 hiPSC, CaSR hiPSC 콜로니 150개, 형태 수치 6종
# 평가 ① 반복 층화 5-fold (세 라인 섞음)
#      ② 라인 제외 검증 (두 라인으로 학습 → 남은 한 라인 평가) = 다른 세포주로 일반화되나
#      ③ 교란 점검: 배양 시간(Time)·라인만으로 맞히면 형태가 아니라 '언제 찍었나'를 배운 것
# 실행: python morph_baseline.py
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np

try:
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict, StratifiedKFold
    from sklearn.metrics import accuracy_score, roc_auc_score, balanced_accuracy_score
except ImportError as e:
    sys.exit(f"패키지 누락: {e} → pip install openpyxl scikit-learn pandas")

PATH = "data/morph/data_colonies.xlsx"
MORPH = ["Area of the free intercellular spaces", "Area", "Perimeter", "Minor axis",
         "Feret's D", "MinFeret's D", "Shape Factor"]
# 연구자 기준과의 대응
#   기준 1 경계 매끈함  ↔ Shape Factor(원형도 4πA/P²), Perimeter
#   기준 2 세포 밀집도  ↔ Area of the free intercellular spaces(세포 사이 빈 공간 면적)
#   기준 4 성장·크기    ↔ Area, Feret's D(최대 지름)


def load():
    try:
        df = pd.read_excel(PATH)
    except Exception as e:
        sys.exit(f"{PATH} 읽기 실패: {e}")
    df["y"] = (df["Phenotype (1 of 2)"].str.strip() == "good").astype(int)
    df["Line"] = df["Line"].str.strip()
    for c in MORPH:
        if c != "Shape Factor":
            df[c] = np.log1p(df[c])      # 면적·길이는 오른쪽으로 긴 분포 → 로그 변환
    return df


def models():
    return {
        "로지스틱 회귀": lambda cols: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")),
        "랜덤 포레스트": lambda cols: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=0),
    }


def repeated_cv(df, cols, make, cat=None):
    X = df[cols]
    if cat:
        pre = ColumnTransformer([("num", StandardScaler(), [c for c in cols if c not in cat]),
                                 ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
        est = make_pipeline(pre, LogisticRegression(max_iter=2000, class_weight="balanced"))
    else:
        est = make(cols)
    accs, aucs = [], []
    for seed in range(5):   # 5-fold × 5회 반복
        p = cross_val_predict(est, X, df.y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
        accs.append(balanced_accuracy_score(df.y, p >= 0.5))
        aucs.append(roc_auc_score(df.y, p))
    return np.mean(accs), np.std(accs), np.mean(aucs)


def main():
    df = load()
    print(f"콜로니 {len(df)}개 | good {df.y.sum()} / bad {(1-df.y).sum()}")
    print(pd.crosstab([df.Line, df.Time], df.y.map({1: "good", 0: "bad"})).to_string(), "\n")

    print("① 반복 층화 5-fold (5회) — 균형 정확도 / AUC")
    for name, make in models().items():
        a, s, u = repeated_cv(df, MORPH, make)
        print(f"  형태 7종 · {name:<8}  {a:.3f} ± {s:.3f} | AUC {u:.3f}")
    a, s, u = repeated_cv(df, ["Time", "Line"], None, cat=["Time", "Line"])
    print(f"  [교란 점검] 배양 시간 + 라인만(범주) {a:.3f} ± {s:.3f} | AUC {u:.3f}")
    a, s, u = repeated_cv(df, MORPH + ["Time", "Line"], None, cat=["Time", "Line"])
    print(f"  형태 + 시간 + 라인                {a:.3f} ± {s:.3f} | AUC {u:.3f}")

    print("\n② 라인 제외 검증 (두 라인 학습 → 남은 라인 평가), 형태 7종만")
    for name, make in models().items():
        rows = []
        for line in sorted(df.Line.unique()):
            tr, te = df[df.Line != line], df[df.Line == line]
            if te.y.nunique() < 2:
                continue
            m = make(MORPH).fit(tr[MORPH], tr.y)
            p = m.predict_proba(te[MORPH])[:, 1]
            rows.append(f"{line} {balanced_accuracy_score(te.y, p >= 0.5):.2f}/AUC {roc_auc_score(te.y, p):.2f}")
        print(f"  {name:<8} " + " | ".join(rows))

    print("\n③ 단일 지표의 good/bad 구분력 (AUC, 0.5=무작위, 1=완벽, <0.5는 반대 방향)")
    for c in MORPH:
        u = roc_auc_score(df.y, df[c])
        print(f"  {c:<40} AUC {u:.3f}  ({'good일수록 큼' if u > 0.5 else 'good일수록 작음'})")


if __name__ == "__main__":
    main()
