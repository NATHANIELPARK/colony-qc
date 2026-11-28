# final_model.py — 파트 1 최종 모델 학습·저장
# DINOv2 ViT-S 고정 특징(저배율 전체 시야) + 로지스틱 회귀를 269장 전체로 학습 → models/colony_qc.joblib
# 성능 수치는 이 모델이 아니라 features.py의 그룹 5-fold 교차검증 결과를 인용할 것 (전체 학습 모델은 평가용 데이터가 없음)
# 실행: python final_model.py
import os
import sys
import json
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np

try:
    import joblib
    import pandas as pd
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError as e:
    sys.exit(f"패키지 누락: {e}")

SPLITS_CSV = "data/colony/splits.csv"
FEATS = "results/feats/dinov2_vits14.npz"
BAND = (0.35, 0.65)   # 판정 보류 구간: 연구자 결정 "10개 중 약 3개는 사람이 확인" (CV 기준 보류 약 29%)


def main():
    if not os.path.exists(FEATS):
        sys.exit(f"{FEATS} 없음 → python features.py --backbones dinov2_vits14 먼저 실행")
    df = pd.read_csv(SPLITS_CSV, dtype={"group": str})
    X = np.load(FEATS)["global"]
    y, groups = df.label.values, df.group.values
    if len(X) != len(df):
        sys.exit("특징 수와 이미지 수가 다름 → results/feats/dinov2_vits14.npz 삭제 후 features.py 재실행")

    cv = list(GroupKFold(n_splits=5).split(X, y, groups))   # C 선택도 그룹 단위
    pipe = make_pipeline(StandardScaler(),
                         LogisticRegressionCV(Cs=np.logspace(-4, 1, 11), cv=cv, scoring="roc_auc",
                                              max_iter=5000, class_weight="balanced"))
    pipe.fit(X, y)
    C = float(pipe[-1].C_[0])

    cvres = {}
    if os.path.exists("results/features_summary.csv"):
        s = pd.read_csv("results/features_summary.csv")
        r = s[(s.backbone == "dinov2_vits14") & (s.view == "global")]
        if len(r):
            cvres = {k: float(r.iloc[0][k]) for k in ["acc_mean", "acc_std", "auc_mean", "group_acc", "bad2good"]}

    os.makedirs("models", exist_ok=True)
    meta = {
        "backbone": "facebook/dinov2-small", "feature": "[CLS, mean(patch tokens)] 768-d",
        "input": "흑백 위상차 x40, 1280x960이면 y<840만 사용(스케일 바 제거) → 420x280",
        "train_images": int(len(df)), "train_colonies": int(df.group.nunique()),
        "C": C, "band": list(BAND), "cv_group_5fold": cvres,
        "data": "Mamaeva et al. 2022, H9 hESC p36 (Zenodo 7316404, CC BY 4.0)",
    }
    joblib.dump({"pipe": pipe, "meta": meta}, "models/colony_qc.joblib")
    with open("models/colony_qc_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"저장: models/colony_qc.joblib (선택된 C = {C:.4g}, 보류 구간 {BAND})")
    print("교차검증 성능(인용용):", cvres)


if __name__ == "__main__":
    main()
