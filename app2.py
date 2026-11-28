# app2.py — 콜로니 QC 데모 v2: 세포 상태 모델 + 연구자 규칙(배양 방식·경과 시간·크기·길쭉함) + 입력 품질 검사
# 실행: python app2.py → 브라우저에서 http://localhost:7860      (처음 한 번: python qc_core.py --calibrate)
import sys
import glob

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    import gradio as gr
    from PIL import Image, ImageDraw
    from matplotlib import colormaps
    from scipy import ndimage as ndi
    import qc_core as Q
except ImportError as e:
    sys.exit(f"패키지/파일 누락: {e}")

METHODS = {"모름": None, "clump (덩어리 계대)": "clump", "single cell (단일세포 계대)": "single"}


def heat(gray, grid, cmap, signed):
    g = grid / (np.abs(grid).max() + 1e-8) if signed else (grid - grid.min()) / (np.ptp(grid) + 1e-8)
    up = F.interpolate(torch.from_numpy(g).float()[None, None], size=gray.shape, mode="bilinear", align_corners=False)[0, 0].numpy()
    rgba = cmap((up + 1) / 2 if signed else up)[..., :3]
    base = np.repeat(gray[..., None] / 255.0, 3, 2)
    alpha = 0.45 * (np.abs(up) if signed else up)[..., None]
    return Image.fromarray((255 * ((1 - alpha) * base + alpha * rgba)).astype(np.uint8))


def overview(o):
    """표준 배율 사진 위에 콜로니 경계(노랑)와 타일별 판정(초록 good / 빨강 bad / 주황 보류 / 회색 배경) 표시"""
    g = o["g_std"]
    rgb = np.repeat(g[..., None], 3, 2).copy()
    edge = o["mask"] ^ ndi.binary_erosion(o["mask"], iterations=2)
    rgb[edge] = [255, 220, 0]
    im = Image.fromarray(rgb)
    if o["n_tiles"] > 1:
        d = ImageDraw.Draw(im)
        for t in o["tiles"]:
            x, y, w, h = t["box"]
            c = (150, 150, 150) if t["p"] is None else ((0, 200, 0) if t["p"] >= Q.BAND[1] else ((230, 0, 0) if t["p"] < Q.BAND[0] else (255, 150, 0)))
            d.rectangle([x + 2, y + 2, x + w - 3, y + h - 3], outline=c, width=4)
            if t["p"] is not None:
                d.text((x + 8, y + 6), f"{t['p']:.2f}", fill=c)
    return im


def run(img, field_um, method, hours):
    if img is None:
        return "이미지를 올려 주세요.", None, None, None, None
    field = float(field_um) if field_um and field_um > 0 else None
    hrs = float(hours) if hours is not None and hours > 0 else None
    o = Q.analyze(img, field, METHODS[method], hrs, maps=True)
    v = o["verdict"]
    icon = "✅" if v.startswith("GOOD") else ("❌" if v.startswith("BAD") else "⚠️")
    md = f"## {icon} {v}\n\n" + "\n".join(f"- {r}" for r in o["reasons"])
    if o["n_tiles"] > 1:
        md += f"\n- 사진을 학습 시야(290×190µm 비율)에 맞춰 {o['n_tiles']}개 구역으로 나눠 판정 (콜로니가 있는 {o['n_used']}개 사용, 확률은 평균)"
    label = None if o["p"] is None else {"good": o["p"], "bad": 1 - o["p"]}
    t = o["tiles"][0]
    m1 = m2 = None
    if o["n_tiles"] == 1 and t.get("contrib") is not None:
        x0, y0, w, h = t["box"]
        gt = o["g_std"][y0:y0 + h, x0:x0 + w]
        m1 = heat(gt, -t["contrib"], colormaps["coolwarm"], True)
        m2 = heat(gt, t["att"], colormaps["inferno"], False)
    return md, label, overview(o), m1, m2


examples = sorted(glob.glob("data/colony/H9p36/*_good.png"))[:2] + sorted(glob.glob("data/colony/H9p36/*_bad.png"))[:2]
with gr.Blocks(title="Colony QC v2") as demo:
    gr.Markdown("# 🔬 줄기세포 콜로니 QC 어시스턴트 v2\n"
                "고배율 위상차 사진의 **세포 상태**를 판정합니다. 배양 방식과 경과 시간을 넣으면 연구자 규칙을 함께 적용합니다.\n"
                f"규칙: seeding 후 {Q.EARLY_H}시간까지는 초기 상태로 판정 보류 · 그 이후 세포가 길쭉하면 비정상 · "
                f"5일차 최소 콜로니 크기 clump {Q.SIZE_MIN['clump']:.0f}µm / single cell {Q.SIZE_MIN['single']:.0f}µm · 확률 {Q.BAND[0]}~{Q.BAND[1]}은 연구자 확인")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="콜로니 사진 (위상차)")
            field = gr.Number(label="사진 가로의 실제 길이 (µm) — H9 x40 사진은 290, 모르면 비워 둠", value=290)
            method = gr.Radio(list(METHODS), value="모름", label="배양 방식")
            hours = gr.Number(label="seeding 후 경과 시간 (시간) — 모르면 비워 둠", value=None)
            btn = gr.Button("판정", variant="primary")
        with gr.Column():
            verdict = gr.Markdown()
            label = gr.Label(label="세포 상태 모델 확률")
            ov = gr.Image(label="찾은 콜로니 경계(노랑)와 구역별 판정")
    with gr.Row():
        m1 = gr.Image(label="판단 기여도 (파랑 = good 쪽, 빨강 = bad 쪽) — 시야 1개일 때만")
        m2 = gr.Image(label="어텐션 (모델이 주목한 영역) — 시야 1개일 때만")
    btn.click(run, [inp, field, method, hours], [verdict, label, ov, m1, m2])
    if examples:
        gr.Examples(examples, inp)
    gr.Markdown("⚠️ 연구용 데모. 세포 상태 모델은 H9 hESC 한 세포주의 4~5일차 x40 사진 269장으로 학습(그룹 교차검증 정확도 0.84). "
                "다른 세포주·배율·현미경에서는 성능이 검증되지 않았습니다. 콜로니 크기는 화면 안에 다 들어온 경우만 잴 수 있고, "
                "길쭉함 기준값은 잠정값입니다. 모든 계산은 이 컴퓨터 안에서만 이뤄집니다. 데이터: Mamaeva et al. 2022 (Zenodo 7316404, CC BY 4.0)")

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
