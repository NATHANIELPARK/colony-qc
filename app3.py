# app3.py — 줄기세포 콜로니 QC 데모 v3: ① 저배율(4X/10X) 콜로니 상태  ② 고배율 세포 상태
# 실행: python app3.py → 브라우저에서 http://localhost:7860
# 필요 파일: qc_core.py, colony_lowmag.py, colony_unet.py, colony_report.py, growth_baseline.json, models/colony_unet.pt, models/colony_qc.joblib
#           (고배율 탭을 처음 쓸 때 한 번: python qc_core.py --calibrate)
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
    import colony_lowmag as C
    import colony_report as R
except ImportError as e:
    sys.exit(f"패키지/파일 누락: {e}")

METHODS = {"모름": None, "clump (덩어리 계대)": "clump", "single cell (단일세포 계대)": "single"}
SCALES = {"10X (가로 987µm)": 987.4, "4X (가로 2469µm)": 2468.6, "H9 x40 예시 사진 (가로 290µm)": 290.0, "직접 입력": None}
MAGS = {"자동 (TIFF 메타데이터)": None, "4X": 4, "10X": 10}
COLOR = {"크기 통과": (0, 200, 0), "정상 범위": (0, 200, 0), "크기 미달": (230, 0, 0), "성장 지연": (255, 150, 0),
         "보류": (90, 170, 255), "측정 불가": (90, 170, 255), "측정만": (255, 220, 0), "검출 의심": (200, 0, 200), "작은 조각": (170, 170, 170)}


# ───────────── ① 저배율: 콜로니 상태 ─────────────
def low_overlay(o):
    g = o["gs"]
    g8 = np.clip((g - g.min()) / (np.ptp(g) + 1e-6) * 255, 0, 255).astype(np.uint8)
    rgb = np.repeat(g8[..., None], 3, 2).copy()
    for c in o["colonies"]:
        x0, y0, x1, y1 = c["bbox"]
        reg = np.pad(o["labels"][y0:y1, x0:x1] == c["label"], 1)          # 화면 가장자리에 걸린 콜로니도 테두리가 그려지도록
        edge = (reg ^ ndi.binary_erosion(reg, iterations=3))[1:-1, 1:-1]
        rgb[y0:y1, x0:x1][edge] = COLOR[c["verdict"]]
    im = Image.fromarray(rgb)
    d = ImageDraw.Draw(im)
    for c in o["colonies"]:
        d.text((c["cx"] - 4, c["cy"] - 6), str(c["no"]), fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    return im


def run_low(file, mag, day, method):
    if file is None:
        return "사진 파일을 올려 주세요.", None, None
    path = file if isinstance(file, str) else file.name
    dy = float(day) if day is not None and day > 0 else None
    try:
        o = R.report(path, MAGS[mag], dy, METHODS[method])
    except Exception as e:
        return f"⚠️ {e}", None, None
    md = f"## 콜로니 {o['n']}개 · 면적 {o['confluency']*100:.1f}% · {o['per_cm2']:.0f}개/cm²\n"
    if o["median_um"]:
        md += f"- 지름 중앙값 {o['median_um']:.0f}µm (화면 안에 다 들어온 {o['n_whole']}개 기준)\n"
    if dy:
        e, w = R.expected(dy)
        md += f"- D{dy:g} 기준선: 기대 {e:.0f}µm, 경보선 {w:.0f}µm (HLA#1 good 콜로니 27개 기준)\n"
    if o["counts"]:
        md += "- 판정: " + " · ".join(f"{k} {v}" for k, v in o["counts"].items()) + "\n"
    md += "".join(f"- ⚠️ {n}\n" for n in o["notes"])
    rows = [[c["no"], round(c["diam_um"]), "일부" if c["touch"] else "전체", f"{c['z']:+.1f}" if "z" in c else "-", c["verdict"], c["reason"]] for c in o["colonies"]]
    return md, low_overlay(o), rows


# ───────────── ② 고배율: 세포 상태 ─────────────
def heat(gray, grid, cmap, signed):
    g = grid / (np.abs(grid).max() + 1e-8) if signed else (grid - grid.min()) / (np.ptp(grid) + 1e-8)
    up = F.interpolate(torch.from_numpy(g).float()[None, None], size=gray.shape, mode="bilinear", align_corners=False)[0, 0].numpy()
    rgba = cmap((up + 1) / 2 if signed else up)[..., :3]
    base = np.repeat(gray[..., None] / 255.0, 3, 2)
    alpha = 0.45 * (np.abs(up) if signed else up)[..., None]
    return Image.fromarray((255 * ((1 - alpha) * base + alpha * rgba)).astype(np.uint8))


def high_overview(o):
    rgb = np.repeat(o["g_std"][..., None], 3, 2).copy()
    rgb[o["mask"] ^ ndi.binary_erosion(o["mask"], iterations=2)] = [255, 220, 0]
    im = Image.fromarray(rgb)
    if o["n_tiles"] > 1:
        d = ImageDraw.Draw(im)
        for t in o["tiles"]:
            x, y, w, h = t["box"]
            if not t.get("used", t["p"] is not None):                       # 판정에 쓰지 않은 구역(배경·가장자리)은 가는 회색
                d.rectangle([x + 2, y + 2, x + w - 3, y + h - 3], outline=(110, 110, 110), width=1)
                continue
            c = (0, 200, 0) if t["p"] >= Q.BAND[1] else ((230, 0, 0) if t["p"] < Q.BAND[0] else (255, 150, 0))
            d.rectangle([x + 2, y + 2, x + w - 3, y + h - 3], outline=c, width=4)
            d.text((x + 8, y + 6), f"{t['p']:.2f}", fill=c)
    return im


def run_high(img, scale, field_um, method, hours):
    if img is None:
        return "이미지를 올려 주세요.", None, None, None, None
    field = SCALES[scale] or (float(field_um) if field_um and field_um > 0 else None)
    if field is None:
        return "⚠️ '직접 입력'을 골랐으면 사진 가로의 실제 길이(µm)를 넣어 주세요. 배율이 틀리면 크기·세포 상태 판정이 모두 틀립니다.", None, None, None, None
    hrs = float(hours) if hours is not None and hours > 0 else None
    try:
        o = Q.analyze(img, field, METHODS[method], hrs, maps=True)
    except Exception as e:
        return f"⚠️ {e}", None, None, None, None
    v = o["verdict"]
    icon = "✅" if v.startswith("GOOD") else ("❌" if v.startswith("BAD") else "⚠️")
    md = f"## {icon} {v}\n\n" + "\n".join(f"- {r}" for r in o["reasons"])
    if o["n_tiles"] > 1:
        how = "콜로니 안쪽을 90% 이상 채운" if o.get("inner_used") else "콜로니가 걸친"
        md += (f"\n- 구역 나눔은 콜로니 개수가 아니라 모델 입력 크기(290×190µm)에 맞춘 것: {o['n_tiles']}개 구역 중 {how} {o['n_used']}개만 판정에 사용(굵은 테두리), 확률은 평균")
    label = None if o["p"] is None else {"good": o["p"], "bad": 1 - o["p"]}
    t = o["tiles"][0]
    m1 = m2 = None
    if o["n_tiles"] == 1 and t.get("contrib") is not None:
        x0, y0, w, h = t["box"]
        gt = o["g_std"][y0:y0 + h, x0:x0 + w]
        m1 = heat(gt, -t["contrib"], colormaps["coolwarm"], True)
        m2 = heat(gt, t["att"], colormaps["inferno"], False)
    return md, label, high_overview(o), m1, m2


examples = sorted(glob.glob("data/colony/H9p36/*_good.png"))[:2] + sorted(glob.glob("data/colony/H9p36/*_bad.png"))[:2]
with gr.Blocks(title="Colony QC v3") as demo:
    gr.Markdown("# 🔬 줄기세포 콜로니 QC 어시스턴트 v3\n저배율로 **콜로니 상태**(개수·크기·일차 대비 성장)를, 고배율로 **세포 상태**를 봅니다.")
    with gr.Tab("① 저배율 — 콜로니 상태 (4X / 10X)"):
        gr.Markdown(f"U-Net으로 콜로니를 찾아 지름을 재고 규칙을 적용합니다. D{R.EARLY_D}까지는 초기 상태로 판정 보류 · D4는 성장 기준선 대비 경보 · "
                    f"D{R.SIZE_D}부터 최소 크기 clump {R.SIZE_MIN['clump']:.0f}µm / single cell {R.SIZE_MIN['single']:.0f}µm")
        with gr.Row():
            with gr.Column(scale=1):
                lf = gr.File(label="사진 파일 (TIFF 원본 권장, JPG/PNG 가능)", file_types=[".tif", ".tiff", ".jpg", ".jpeg", ".png"], type="filepath")
                lmag = gr.Radio(list(MAGS), value="자동 (TIFF 메타데이터)", label="대물렌즈 배율 — JPG/PNG는 4X 또는 10X 선택")
                lday = gr.Number(label="seeding 후 일차 (D1 = seeding 다음 날) — 모르면 비워 둠", value=None)
                lmet = gr.Radio(list(METHODS), value="모름", label="배양 방식")
                lbtn = gr.Button("분석", variant="primary")
                lmd = gr.Markdown()
            with gr.Column(scale=2):
                lov = gr.Image(label="콜로니 경계 — 초록 통과/정상 · 빨강 크기 미달 · 주황 성장 지연 · 파랑 보류/측정 불가 · 보라 검출 의심 · 회색 작은 조각(콜로니로 안 셈)")
        ltab = gr.Dataframe(headers=["번호", "지름(µm)", "찍힌 범위", "성장 점수 z", "판정", "이유"], label="콜로니별 결과 (큰 순서)", wrap=True)
        lbtn.click(run_low, [lf, lmag, lday, lmet], [lmd, lov, ltab])
        gr.Markdown("⚠️ 이 단계는 **크기만** 봅니다. 외곽 spiky·내부 interaction·분화는 이 배율의 영역 정보로 구분되지 않았습니다(연구자 판독 대비 AUC 0.50). "
                    "크기를 통과한 콜로니도 고배율 확인이 필요합니다. 성장 기준선은 한 세포주(1×10⁴ cells/cm² 파종)에서 만든 값이라 파종 밀도가 다르면 맞지 않을 수 있습니다. "
                    "배율 환산값은 한 현미경·카메라 기준입니다.")
    with gr.Tab("② 고배율 — 세포 상태"):
        gr.Markdown(f"규칙: seeding 후 {Q.EARLY_H}시간까지는 판정 보류 · 그 이후 세포가 길쭉하면 비정상 · 확률 {Q.BAND[0]}~{Q.BAND[1]}은 연구자 확인")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="콜로니 사진 (위상차)")
                scale = gr.Radio(list(SCALES), value="10X (가로 987µm)", label="배율 — 반드시 사진에 맞게 선택 (틀리면 크기·판정이 모두 틀림)")
                field = gr.Number(label="직접 입력: 사진 가로의 실제 길이 (µm)", value=None)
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
        btn.click(run_high, [inp, scale, field, method, hours], [verdict, label, ov, m1, m2])
        if examples:
            gr.Examples([[e, "H9 x40 예시 사진 (가로 290µm)"] for e in examples], [inp, scale])
        gr.Markdown("⚠️ 세포 상태 모델은 H9 hESC 한 세포주의 4~5일차 x40 사진 269장으로 학습(그룹 교차검증 정확도 0.84, AUC 0.94). "
                    "**다른 세포주·현미경에서는 AUC 0.71로 떨어지는 것을 확인했습니다** — 그런 사진에서는 참고용으로만 쓰세요. "
                    "데이터: Mamaeva et al. 2022 (Zenodo 7316404, CC BY 4.0)")
    gr.Markdown("연구용 데모입니다. 모든 계산은 이 컴퓨터 안에서만 이뤄집니다.")

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
