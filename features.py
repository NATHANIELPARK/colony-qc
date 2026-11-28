# features.py — 파트 1 실험 D: 사전학습 백본 비교 (가중치 고정 특징 + 로지스틱 회귀)
# 왜 이 방식인가: 독립 표본이 콜로니 55개뿐 → 백본 전체를 미세조정하면 쉽게 과적합.
#   백본은 고정하고 특징만 뽑아 단순 분류기를 붙이는 방식(linear probe)이 소량 데이터에 안정적.
# 백본: resnet18(ImageNet 지도학습, 2015) / convnext_tiny(ImageNet 지도학습, 2022)
#       dinov2_vits14(자기지도 1.42억 장, 2023) / dinov3_vits16(자기지도 16.9억 장, 2025, HF 승인 필요·선택)
# 시야: global(저배율 전체) / interior(고배율 내부 타일 평균) / edge(고배율 경계 타일 평균)
# 분류기 규제 강도 C는 '학습 fold 안에서만' 그룹 교차검증으로 선택 (검증 fold는 안 봄)
# 실행: python features.py                       (3개 백본 모두)
#       python features.py --backbones dinov2_vits14
#       python features.py --backbones dinov3_vits16   (HF 승인·로그인 후)
import os
import sys
import time
import argparse
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np

try:
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from torchvision.models import resnet18, ResNet18_Weights, convnext_tiny, ConvNeXt_Tiny_Weights
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    import train_crops as tc   # 콜로니 마스크·타일 함수 재사용
except ImportError as e:
    sys.exit(f"패키지/파일 누락: {e} (train_crops.py가 같은 폴더에 있어야 함)")

SPLITS_CSV = "data/colony/splits.csv"
CUT_Y = 840
GLOBAL_HW = {"default": (280, 420), "dinov3_vits16": (288, 432)}   # ViT 패치 크기(14/16)의 배수
TILE_IN = 224            # 448px 크롭 → 224로 입력
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
VIEWS = {"global": ["global"], "interior": ["interior"], "edge": ["edge"],
         "global+edge": ["global", "edge"], "all": ["global", "interior", "edge"]}


class HFViT(nn.Module):
    """Hugging Face DINOv2/v3 → [CLS 토큰, 패치 토큰 평균] 결합 (DINOv2 논문의 linear probe 방식)"""
    def __init__(self, repo):
        super().__init__()
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained(repo)

    def forward(self, x):
        h = self.m(pixel_values=x).last_hidden_state
        n_extra = 1 + getattr(self.m.config, "num_register_tokens", 0)   # CLS + register 토큰 제외
        return torch.cat([h[:, 0], h[:, n_extra:].mean(1)], 1)


def load_backbone(name, device):
    if name == "resnet18":
        m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Identity()
    elif name == "convnext_tiny":
        m = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[2] = nn.Identity()
    elif name == "dinov2_vits14":
        m = HFViT("facebook/dinov2-small")                       # Apache-2.0, 승인 불필요
    elif name == "dinov3_vits16":
        m = HFViT("facebook/dinov3-vits16-pretrain-lvd1689m")    # HF에서 라이선스 동의 + 로그인 필요
    else:
        raise ValueError(name)
    return m.eval().to(device)


@torch.no_grad()
def embed(model, arrays, size, device, bs=32):
    """흑백 uint8 배열 목록 → 크기 조정 → 3채널 정규화 → 특징 벡터"""
    out = []
    for i in range(0, len(arrays), bs):
        x = torch.stack([torch.from_numpy(np.array(a, copy=True)).float().div(255) for a in arrays[i:i + bs]])
        x = x.unsqueeze(1).repeat(1, 3, 1, 1)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        x = ((x - MEAN) / STD).to(device)
        out.append(model(x).float().cpu().numpy())
    return np.concatenate(out)


def extract(name, df, device, cache_dir="results/feats"):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{name}.npz")
    if os.path.exists(path):
        z = np.load(path)
        print(f"  캐시 사용: {path}")
        return {k: z[k] for k in z.files}
    model = load_backbone(name, device)
    t0 = time.time()
    grays = [np.asarray(Image.open(p).convert("L"))[:CUT_Y] for p in df.path]
    feats = {"global": embed(model, grays, GLOBAL_HW.get(name, GLOBAL_HW["default"]), device)}
    for region in ["interior", "edge"]:
        data = tc.prepare(df.path.tolist(), 448, region)
        rows = []
        for it in data:
            tiles = tc.eval_tiles(it, 448)
            rows.append(embed(model, tiles, (TILE_IN, TILE_IN), device).mean(0))   # 타일 특징 평균 = 이미지 특징
        feats[region] = np.stack(rows)
    np.savez(path, **feats)
    print(f"  특징 추출 완료 {name}: " + ", ".join(f"{k} {v.shape}" for k, v in feats.items()) + f" ({time.time()-t0:.0f}s)")
    return feats


def evaluate(X, df, fold_col="fold_group", K=5):
    y, groups = df.label.values, df.group.values
    prob = np.zeros(len(df))
    fold_m = []
    for k in range(K):
        tr, va = np.where(df[fold_col] != k)[0], np.where(df[fold_col] == k)[0]
        inner = list(GroupKFold(n_splits=4).split(X[tr], y[tr], groups[tr]))   # 학습 fold 안에서만 C 선택
        clf = make_pipeline(StandardScaler(),
                            LogisticRegressionCV(Cs=np.logspace(-4, 1, 11), cv=inner, scoring="roc_auc",
                                                 max_iter=5000, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        prob[va] = clf.predict_proba(X[va])[:, 1]
        pv = (prob[va] >= 0.5).astype(int)
        fold_m.append([accuracy_score(y[va], pv), f1_score(y[va], pv), roc_auc_score(y[va], prob[va])])
    fm = np.array(fold_m)
    pred = (prob >= 0.5).astype(int)
    g = pd.DataFrame({"group": groups, "label": y, "prob": prob}).groupby("group").agg(label=("label", "first"), prob=("prob", "mean"))
    return {"acc_mean": fm[:, 0].mean(), "acc_std": fm[:, 0].std(ddof=1), "f1_mean": fm[:, 1].mean(),
            "auc_mean": fm[:, 2].mean(), "auc_std": fm[:, 2].std(ddof=1),
            "good2bad": int(((y == 1) & (pred == 0)).sum()), "bad2good": int(((y == 0) & (pred == 1)).sum()),
            "group_acc": accuracy_score(g.label, (g.prob >= 0.5).astype(int)),
            "fold_acc": " / ".join(f"{a:.2f}" for a in fm[:, 0])}, prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbones", nargs="+", default=["resnet18", "convnext_tiny", "dinov2_vits14"])
    args = ap.parse_args()
    if not os.path.exists(SPLITS_CSV):
        sys.exit(f"{SPLITS_CSV} 없음")
    df = pd.read_csv(SPLITS_CSV, dtype={"group": str})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"장치: {device} / 이미지 {len(df)}장 / 평가: group 5-fold (C는 학습 fold 내부 그룹 CV로 선택)")

    rows, probs = [], {}
    for name in args.backbones:
        print(f"\n===== {name} =====")
        try:
            feats = extract(name, df, device)
        except Exception as e:
            print(f"  ⚠️ {name} 실패, 건너뜀: {e}")
            continue
        for vname, parts in VIEWS.items():
            X = np.concatenate([feats[p] for p in parts], 1)
            r, p = evaluate(X, df)
            rows.append({"backbone": name, "view": vname, "dim": X.shape[1], **r})
            probs[f"{name}|{vname}"] = p
            print(f"  {vname:<12} acc {r['acc_mean']:.3f} ± {r['acc_std']:.3f} | AUC {r['auc_mean']:.3f} | "
                  f"콜로니 {r['group_acc']:.3f} | 불량통과 {r['bad2good']:>2} | fold {r['fold_acc']}")

    if not rows:
        sys.exit("결과 없음")
    res = pd.DataFrame(rows)
    res.to_csv("results/features_summary.csv", index=False)
    pd.DataFrame({"path": df.path, "group": df.group, "label": df.label, **probs}).to_csv("results/features_preds.csv", index=False)
    print("\n[요약: 콜로니 단위 정확도 → 이미지 정확도 순]")
    print(res.sort_values(["group_acc", "acc_mean"], ascending=False)[
        ["backbone", "view", "acc_mean", "acc_std", "auc_mean", "group_acc", "bad2good"]].round(3).to_string(index=False))
    print("\n저장: results/features_summary.csv, results/features_preds.csv, results/feats/*.npz")


if __name__ == "__main__":
    main()
