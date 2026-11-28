# app.py — 파트 1 데모: 줄기세포 콜로니 QC (good / bad / 판정 보류) + 판단 근거 지도
# 실행: python app.py → 브라우저에서 http://localhost:7860
import os
import sys
import glob
import warnings

warnings.filterwarnings("ignore")

import numpy as np

try:
    import joblib
    import torch
    import torch.nn.functional as F
    import gradio as gr
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import colormaps
    from transformers import AutoModel
except ImportError as e:
    sys.exit(f"패키지 누락: {e} → pip install gradio joblib transformers")

MODEL_PATH = "models/colony_qc.joblib"
CUT_Y, IN_HW, PATCH = 840, (280, 420), 14
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

if not os.path.exists(MODEL_PATH):
    sys.exit(f"{MODEL_PATH} 없음 → python final_model.py 먼저 실행")
bundle = joblib.load(MODEL_PATH)
PIPE, META = bundle["pipe"], bundle["meta"]
LO, HI = META["band"]
device = "cuda" if torch.cuda.is_available() else "cpu"
VIT = AutoModel.from_pretrained(META["backbone"], attn_implementation="eager").eval().to(device)


def preprocess(img):
    g = np.asarray(img.convert("L"))
    note = ""
    if g.shape == (960, 1280):
        g = g[:CUT_Y]                     # 학습과 동일: 스케일 바 영역 제거
    else:
        note = f"⚠️ 학습 이미지(1280×960, 위상차 x40)와 크기가 다름 ({g.shape[1]}×{g.shape[0]}) → 결과 신뢰도 낮음"
    x = torch.from_numpy(g.copy()).float().div(255)[None, None].repeat(1, 3, 1, 1)
    x = F.interpolate(x, size=IN_HW, mode="bilinear", align_corners=False)
    return g, ((x - MEAN) / STD).to(device), note


def overlay(gray, grid, cmap, signed):
    """패치 단위 점수(20x30)를 원본 크기로 키워 흑백 이미지 위에 반투명으로 겹침"""
    g = grid / (np.abs(grid).max() + 1e-8) if signed else (grid - grid.min()) / (np.ptp(grid) + 1e-8)
    t = torch.from_numpy(g).float()[None, None]
    up = F.interpolate(t, size=gray.shape, mode="bilinear", align_corners=False)[0, 0].numpy()
    rgba = cmap((up + 1) / 2 if signed else up)[..., :3]
    base = np.repeat(gray[..., None] / 255.0, 3, 2)
    alpha = 0.45 * (np.abs(up) if signed else up)[..., None]
    return Image.fromarray((255 * ((1 - alpha) * base + alpha * rgba)).astype(np.uint8))


@torch.no_grad()
def analyze(img):
    if img is None:
        return None, "이미지를 올려 주세요.", None, None
    gray, x, note = preprocess(img)
    out = VIT(pixel_values=x, output_attentions=True)
    h = out.last_hidden_state[0].float()
    patches = h[1:].cpu().numpy()                       # (600, 384) = 20x30 패치
    feat = np.concatenate([h[0].cpu().numpy(), patches.mean(0)])[None]
    p = float(PIPE.predict_proba(feat)[0, 1])

    if p >= HI:
        verdict = f"## ✅ GOOD (P(good) = {p:.2f})\n자동 판정: 미분화 상태 유지로 판단"
    elif p < LO:
        verdict = f"## ❌ BAD (P(good) = {p:.2f})\n자동 판정: 분화·이질성 의심"
    else:
        verdict = f"## ⚠️ 판정 보류 (P(good) = {p:.2f})\n확률이 {LO}~{HI} 구간 → **연구자 확인 필요**"
    if note:
        verdict += f"\n\n{note}"

    # ① 기여도 지도: 로지스틱 회귀의 '패치 평균' 가중치를 각 패치에 적용 → 파랑=good 쪽, 빨강=bad 쪽으로 민 영역
    scaler, lr = PIPE[0], PIPE[-1]
    w = lr.coef_[0][384:] / scaler.scale_[384:]
    contrib = ((patches - scaler.mean_[384:]) @ w).reshape(IN_HW[0] // PATCH, IN_HW[1] // PATCH)
    contrib = contrib - np.median(contrib)
    # ② 어텐션 지도: 마지막 층 CLS 토큰이 각 패치에 주는 주의(헤드 평균) → 모델이 '본' 곳
    att = out.attentions[-1][0, :, 0, 1:].mean(0).cpu().numpy().reshape(IN_HW[0] // PATCH, IN_HW[1] // PATCH)

    return ({"good": p, "bad": 1 - p}, verdict,
            overlay(gray, -contrib, colormaps["coolwarm"], True),
            overlay(gray, att, colormaps["inferno"], False))


examples = sorted(glob.glob("data/colony/H9p36/*_good.png"))[:2] + sorted(glob.glob("data/colony/H9p36/*_bad.png"))[:2]
cvr = META.get("cv_group_5fold", {})
desc = (f"H9 hESC 콜로니 위상차 이미지(x40)를 good / bad / 판정 보류로 분류합니다. "
        f"모델: DINOv2 ViT-S 고정 특징 + 로지스틱 회귀 (콜로니 {META['train_colonies']}개, 이미지 {META['train_images']}장). "
        + (f"그룹 5-fold 교차검증: 이미지 정확도 {cvr['acc_mean']:.3f} ± {cvr['acc_std']:.3f}, 콜로니 정확도 {cvr['group_acc']:.3f}. " if cvr else "")
        + f"보류 구간 {LO}~{HI} (교차검증 기준 약 30%를 연구자가 확인).")

with gr.Blocks(title="Colony QC") as demo:
    gr.Markdown("# 🔬 줄기세포 콜로니 QC 어시스턴트 (파트 1)\n" + desc)
    with gr.Row():
        inp = gr.Image(type="pil", label="콜로니 이미지 (위상차 x40, 1280×960)")
        with gr.Column():
            verdict = gr.Markdown()
            label = gr.Label(label="확률")
    with gr.Row():
        m1 = gr.Image(label="판단 기여도 (파랑 = good 쪽, 빨강 = bad 쪽으로 민 영역)")
        m2 = gr.Image(label="어텐션 (모델이 주목한 영역)")
    gr.Button("판정").click(analyze, inp, [label, verdict, m1, m2])
    if examples:
        gr.Examples(examples, inp)
    gr.Markdown("⚠️ 연구용 데모입니다. 단일 세포주·단일 실험실 데이터로 학습되어 다른 배양 조건에서는 성능이 보장되지 않습니다. "
                "데이터: Mamaeva et al. 2022 (Zenodo 7316404, CC BY 4.0)")

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
