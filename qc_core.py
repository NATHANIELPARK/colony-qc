# qc_core.py — 콜로니 QC 판정 핵심 로직 (데모 app2.py와 폴더 일괄 판정 qc_folder.py가 함께 사용)
# 구조: [입력 품질 검사] → [크기·길쭉함 측정] → [연구자 규칙: 배양 방식·경과 시간] → [세포 상태 모델(DINOv2 + 로지스틱 회귀)]
# 연구자 규칙 출처(박재철): ROCKi는 seeding 후 24시간에 제거, 72시간까지는 세포가 길쭉해도 정상 범위,
#   5일차 이후에도 길쭉하면 비정상, 5일차 최소 콜로니 크기 clump 500µm / single cell 300µm,
#   clump는 5일차에 완전 판정 가능, single cell은 7일 필요(5일차는 미완성일 수 있음)
# 기준값 보정: python qc_core.py --calibrate   (H9 269장에서 콜로니 영역·길쭉함·밝기 범위 기준값을 다시 계산해 models/qc_gate.json 저장)
import os
import sys
import json
import warnings

warnings.filterwarnings("ignore")

import numpy as np

try:
    import joblib
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from scipy import ndimage as ndi
    from transformers import AutoModel
except ImportError as e:
    sys.exit(f"패키지 누락: {e}")

MODEL_PATH, GATE_PATH = "models/colony_qc.joblib", "models/qc_gate.json"
FIELD_UM = (290.0, 190.0)            # 모델이 학습한 시야 (가로, 세로 µm) — H9 x40 사진에서 스케일 바를 뺀 영역
STD_WH = (640, 420)                  # 측정용 표준 크기 (0.453 µm/px)
UM_STD = FIELD_UM[0] / STD_WH[0]
IN_HW, PATCH = (280, 420), 14        # 모델 입력
BAND = (0.35, 0.65)
INNER_COV = 0.90                     # 콜로니가 구역의 이 비율 이상을 채우면 안쪽 구역
EARLY_H = 72                         # 이 시간까지는 초기 상태로 보고 판정 보류
DAY5_H = 96                          # 5일차 시작 (크기 기준 적용 시점)
FULL_H = {"clump": 96, "single": 168}        # 완전 판정이 가능한 시점
SIZE_MIN = {"clump": 500.0, "single": 300.0}  # 5일차 최소 콜로니 지름 (µm)
GATE = {"mask_thr": -2.43, "elong_thr": 0.40, "bright": [42, 116], "contrast": [3, 28]}   # --calibrate로 덮어씀
if os.path.exists(GATE_PATH):
    GATE.update(json.load(open(GATE_PATH)))
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_M = {}


def model():
    if not _M:
        if not os.path.exists(MODEL_PATH):
            sys.exit(f"{MODEL_PATH} 없음 → python final_model.py 먼저 실행")
        b = joblib.load(MODEL_PATH)
        _M["pipe"], _M["meta"] = b["pipe"], b["meta"]
        _M["dev"] = "cuda" if torch.cuda.is_available() else "cpu"
        _M["vit"] = AutoModel.from_pretrained(b["meta"]["backbone"], attn_implementation="eager").eval().to(_M["dev"])
    return _M


def to_gray(img):
    """PIL 이미지 → 흑백 배열. H9 원본(1280x960)이면 아래 스케일 바 영역 제거"""
    g = np.asarray(img.convert("L"))
    return g[:840] if g.shape == (960, 1280) else g


def texture(g, win):
    """국소 질감 = 국소 표준편차 / 국소 밝기 (밝기로 나눠 촬영 밝기 차이를 상쇄)"""
    g = g.astype(np.float32)
    m = ndi.uniform_filter(g, win)
    sd = np.sqrt(np.maximum(ndi.uniform_filter(g * g, win) - m * m, 0))
    return np.log(sd / (m + 1.0) + 1e-3)


def colony_mask(g_std):
    """표준 배율(0.453 µm/px) 흑백 → 콜로니 영역. 배경은 매끈하고 콜로니는 질감이 많다는 점을 이용"""
    pad = 20
    m = np.pad(texture(g_std, 21) > GATE["mask_thr"], pad, mode="edge")
    m = ndi.binary_opening(ndi.binary_closing(m, iterations=6), iterations=2)[pad:-pad, pad:-pad]
    lab, n = ndi.label(~m)
    if n:
        sz = np.bincount(lab.ravel())
        m = m | (np.isin(lab, np.where(sz < 0.02 * m.size)[0]) & (lab > 0))
    return m


def size_of(mask):
    """가장 큰 콜로니의 크기. 테두리에 닿으면 실제는 더 큼(in_frame=False, 값은 보이는 부분만)"""
    lab, n = ndi.label(mask)
    if n == 0:
        return {"cover": 0.0, "diam_um": 0.0, "extent_um": 0.0, "in_frame": True}
    sizes = np.bincount(lab.ravel())[1:]
    big = lab == (1 + sizes.argmax())
    H, W = big.shape
    border = (big[0].sum() + big[-1].sum() + big[:, 0].sum() + big[:, -1].sum()) / (2 * (H + W))
    ys, xs = np.where(big)
    return {"cover": float(mask.mean()), "diam_um": float(2 * np.sqrt(big.sum() / np.pi) * UM_STD),
            "extent_um": float(max(np.ptp(ys), np.ptp(xs)) * UM_STD), "in_frame": bool(border < 0.02)}


def elongation(g_std, mask):
    """콜로니 '안쪽' 세포의 길쭉함(국소 방향 일관성 0~1). 가장자리 약 10µm는 제외. 안쪽이 너무 작으면 None"""
    inner = ndi.binary_erosion(mask, iterations=int(10 / UM_STD), border_value=1)
    if inner.mean() < 0.05:
        return None
    g = g_std.astype(np.float32)
    g = (g - g.mean()) / (g.std() + 1e-6)
    gx, gy = ndi.sobel(g, 1), ndi.sobel(g, 0)
    s = 4.0 / UM_STD                                        # 약 4µm 범위에서 방향을 봄
    jxx, jyy, jxy = [ndi.gaussian_filter(a, s) for a in (gx * gx, gy * gy, gx * gy)]
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
    return float(coh[inner].mean())


@torch.no_grad()
def predict(g_field, maps=False):
    """시야 1개(290x190µm 상당) → P(good) [+ 판단 근거 지도 2장]"""
    M = model()
    x = torch.from_numpy(g_field.astype(np.float32) / 255)[None, None].repeat(1, 3, 1, 1)
    x = F.interpolate(x, size=IN_HW, mode="bilinear", align_corners=False)
    out = M["vit"](pixel_values=((x - MEAN) / STD).to(M["dev"]), output_attentions=maps)
    h = out.last_hidden_state[0].float().cpu().numpy()
    p = float(M["pipe"].predict_proba(np.concatenate([h[0], h[1:].mean(0)])[None])[0, 1])
    if not maps:
        return p, None, None
    scaler, lr = M["pipe"][0], M["pipe"][-1]
    w = lr.coef_[0][384:] / scaler.scale_[384:]
    contrib = ((h[1:] - scaler.mean_[384:]) @ w).reshape(IN_HW[0] // PATCH, IN_HW[1] // PATCH)
    att = out.attentions[-1][0, :, 0, 1:].mean(0).cpu().numpy().reshape(IN_HW[0] // PATCH, IN_HW[1] // PATCH)
    return p, contrib - np.median(contrib), att


def quality(g):
    b, c, sat = float(g.mean()), float(g.std()), float((g >= 250).mean())
    notes = []
    if not GATE["bright"][0] <= b <= GATE["bright"][1]:
        notes.append(f"밝기 {b:.0f} (학습 범위 {GATE['bright'][0]:.0f}~{GATE['bright'][1]:.0f} 밖)")
    if not GATE["contrast"][0] <= c <= GATE["contrast"][1]:
        notes.append(f"대비 {c:.0f} (학습 범위 {GATE['contrast'][0]:.0f}~{GATE['contrast'][1]:.0f} 밖)")
    if sat > 0.01:
        notes.append(f"포화(과노출) 화소 {sat*100:.1f}% → 세포 경계가 실제보다 벌어져 보일 수 있음, 재촬영 권장")
    return {"bright": b, "contrast": c, "saturated": sat, "notes": notes}


def analyze(img, field_um=None, method=None, hours=None, maps=False, inner=True):
    """img: PIL 이미지. field_um: 사진 가로의 실제 길이(µm, 모르면 None → 290으로 가정).
    method: 'clump' | 'single' | None. hours: seeding 후 시간 | None"""
    g = to_gray(img)
    assumed = field_um is None
    field_um = float(field_um or FIELD_UM[0])
    um_px = field_um / g.shape[1]
    Ws = max(64, int(round(g.shape[1] * um_px / UM_STD)))
    Hs = max(64, int(round(g.shape[0] * um_px / UM_STD)))
    g_std = np.asarray(Image.fromarray(g).resize((Ws, Hs), Image.BILINEAR))
    mask = colony_mask(g_std)
    size = size_of(mask)
    # 시야 나누기: 사진이 학습 시야보다 크면 290x190µm 타일로 나눠 각각 판정
    # 시야 나누기: 학습 시야(290x190µm, 표준 640x420px)와 같은 크기·비율의 구역으로 사진 전체를 덮는다(남는 부분은 겹쳐서 덮음).
    # 사진이 학습 시야보다 작으면 비율만 맞춘 더 작은 구역을 쓴다(이 경우 세포가 확대되어 들어가므로 신뢰도 낮음)
    tw, th = STD_WH
    w = int(min(tw, Ws, Hs * tw / th))
    h = int(w * th / tw)
    nx = 1 if Ws - w < 0.1 * w else int(np.ceil(Ws / w))
    ny = 1 if Hs - h < 0.1 * h else int(np.ceil(Hs / h))
    xs = [(Ws - w) // 2] if nx == 1 else [int(round(i * (Ws - w) / (nx - 1))) for i in range(nx)]
    ys = [(Hs - h) // 2] if ny == 1 else [int(round(j * (Hs - h) / (ny - 1))) for j in range(ny)]
    tiles = [(x, y, w, h) for y in ys for x in xs]
    small_field = w < 0.9 * tw
    res = []
    for k, (x0, y0, w, h) in enumerate(tiles):
        cov = float(mask[y0:y0 + h, x0:x0 + w].mean())
        if len(tiles) > 1 and cov < 0.10:
            res.append({"box": (x0, y0, w, h), "cover": cov, "p": None, "elong": None})
            continue
        gt = g_std[y0:y0 + h, x0:x0 + w]
        p, contrib, att = predict(gt, maps and len(tiles) == 1)
        res.append({"box": (x0, y0, w, h), "cover": cov, "p": p, "elong": elongation(gt, mask[y0:y0 + h, x0:x0 + w]),
                    "contrib": contrib, "att": att})
    used = [r for r in res if r["p"] is not None]
    # 큰 사진(저배율·10X)은 콜로니 가장자리·배경이 섞인 구역이 많고, 모델은 그런 구역을 bad 쪽으로 본다(학습 사진은 콜로니 안쪽 위주)
    # → 콜로니가 구역의 90% 이상을 채운 '안쪽 구역'이 있으면 그것만으로 판정
    inner_t = [r for r in used if r["cover"] >= INNER_COV]
    inner_used = bool(inner and len(tiles) > 1 and inner_t)
    for r in res:
        r["used"] = r["p"] is not None and (not inner_used or r["cover"] >= INNER_COV)
    if inner_used:
        used = inner_t
    p = float(np.average([r["p"] for r in used], weights=[r["cover"] + 1e-3 for r in used])) if used else None
    el = [r["elong"] for r in used if r["elong"] is not None]
    elong = float(np.median(el)) if el else None
    q = quality(g)
    # 콜로니 밖의 작은 조각(죽은 세포·부유물)은 크기 계산에 쓰지 않도록 가장 큰 덩어리 기준으로 이미 계산됨
    out = {"p": p, "elong": elong, "size": size, "quality": q, "tiles": res, "g_std": g_std, "mask": mask, "um_px": um_px,
           "field_um": field_um, "n_tiles": len(tiles), "n_used": len(used), "small_field": small_field, "inner_used": inner_used}
    out["verdict"], out["reasons"] = decide(out, method, hours, assumed)
    return out


def decide(o, method, hours, assumed_scale=False):
    """판정 계층: 연구자 규칙을 순서대로 적용. 반환 (한 줄 판정, 근거 목록)"""
    r, p, el, sz = [], o["p"], o["elong"], o["size"]
    if assumed_scale:
        r.append("사진의 실제 크기를 입력하지 않아 가로 290µm(H9 x40)로 가정 — 다른 배율이면 크기·판정 모두 틀릴 수 있음")
    if o["um_px"] > 1.0:
        r.append(f"해상도 낮음({o['um_px']:.2f} µm/px, 학습은 0.23) → 세포 상태 판정의 신뢰도 낮음")
    if o.get("small_field"):
        r.append(f"사진 시야({o['field_um']:.0f}µm)가 학습 시야(290x190µm)보다 작음 → 세포가 확대되어 들어가 판정 신뢰도 낮음")
    r += o["quality"]["notes"]
    if p is None:
        return "판정 불가 — 사진에서 콜로니를 찾지 못함", r
    long_ = el is not None and el >= GATE["elong_thr"]
    el_txt = "측정 불가(콜로니 안쪽이 너무 작음)" if el is None else f"{el:.2f} (기준 {GATE['elong_thr']:.2f})"
    r.append(f"세포 상태 모델 P(good) = {p:.2f} | 길쭉함 지표 {el_txt}")
    # 크기
    need = SIZE_MIN.get(method)
    if sz["in_frame"]:
        size_txt = f"콜로니 지름 약 {sz['diam_um']:.0f}µm (전체가 화면 안)"
        small = sz["diam_um"] < (need or min(SIZE_MIN.values()))
    else:
        size_txt = f"콜로니가 화면 밖으로 이어짐 (보이는 부분 {sz['extent_um']:.0f}µm 이상)"
        small = False
        if need and sz["extent_um"] < need:
            size_txt += f" → 기준 {need:.0f}µm 충족 여부는 저배율 사진 필요"
    r.append(size_txt)
    # 1) 초기 상태
    if hours is not None and hours <= EARLY_H:
        r.append(f"seeding 후 {hours:.0f}시간 ≤ {EARLY_H}시간: ROCKi 제거 후 세포 간 결합이 형성되는 중 → good/bad 판정 대상 아님")
        return "판정 보류 — 초기 상태", r
    # 2) 길쭉함
    if long_:
        if hours is None:
            r.append("세포가 길쭉함: 초기(ROCKi) 상태이거나 분화 → 배양 시간을 입력해야 구분 가능")
            return "판정 불가 — 세포가 길쭉함, 배양 시간 확인 필요", r
        r.append(f"seeding 후 {hours:.0f}시간인데 세포가 길쭉함 → 비정상")
        return "비정상 의심 — 연구자 확인", r
    # 3) 크기 (5일차 이후)
    if small and (hours is None or hours >= DAY5_H):
        lim = f"{need:.0f}µm({'clump' if method == 'clump' else 'single cell'})" if need else "300µm(single cell)·500µm(clump) 모두"
        if hours is None:
            r.append(f"콜로니가 작음: 5일차라면 최소 크기 {lim} 미달 → 배양 시간 확인 필요")
            return "크기 미달 의심 — 배양 시간 확인 필요", r
        r.append(f"5일차 이후인데 최소 크기 {lim} 미달 → 증식 부족. 더 키우면 내부가 분화로 빠질 위험")
        return "BAD — 콜로니 크기 미달", r
    # 4) 세포 상태 모델
    tail = ""
    if method == "single" and hours is not None and hours < FULL_H["single"]:
        tail = " (중간 판정: single cell 배양은 7일차에 완성)"
    elif method is None:
        r.append("배양 방식 미입력 → 크기 기준과 판정 시점을 적용하지 못함")
    q = o["quality"]
    if not (GATE["bright"][0] <= q["bright"] <= GATE["bright"][1] and GATE["contrast"][0] <= q["contrast"] <= GATE["contrast"][1]):
        r.append(f"모델 점수 P(good) {p:.2f}는 참고용: 사진의 밝기·대비가 학습 사진(H9 x40) 범위 밖이라 이 점수로 GOOD/BAD를 내지 않음. "
                 "이 모델은 다른 세포주·현미경 사진에서 정확도가 크게 떨어지는 것이 확인됨(AUC 0.94 → 0.71)")
        return "보류 — 학습 조건 밖 사진, 연구자 확인", r
    r.append(f"판정 근거는 모델 점수 하나: P(good) {p:.2f} (GOOD ≥ {BAND[1]}, BAD < {BAND[0]}). 어떤 형태 때문인지는 이 모델이 설명하지 못함 — 아래 기여도 그림 참고")
    if p >= BAND[1]:
        return "GOOD" + tail, r
    if p < BAND[0]:
        return "BAD" + tail, r
    return "보류 — 연구자 확인" + tail, r


def calibrate():
    import pandas as pd
    df = pd.read_csv("data/colony/splits.csv")
    G = [np.asarray(Image.fromarray(to_gray(Image.open(p))).resize(STD_WH, Image.BILINEAR)) for p in df.path]
    allv = np.concatenate([texture(g, 21)[::4, ::4].ravel() for g in G])
    hist, edges = np.histogram(allv, 256)
    pr = hist / hist.sum()
    w, mu = np.cumsum(pr), np.cumsum(pr * edges[:-1])
    GATE["mask_thr"] = float(edges[np.nanargmax((mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12))])
    el = np.array([np.nan if (v := elongation(g, colony_mask(g))) is None else v for g in G])
    GATE["elong_thr"] = float(np.nanquantile(el, 0.95))
    raw = [to_gray(Image.open(p)) for p in df.path]
    GATE["bright"] = [float(min(g.mean() for g in raw)), float(max(g.mean() for g in raw))]
    GATE["contrast"] = [float(min(g.std() for g in raw)), float(max(g.std() for g in raw))]
    os.makedirs("models", exist_ok=True)
    json.dump(GATE, open(GATE_PATH, "w"), indent=2)
    y = df.label.values
    ok = ~np.isnan(el)
    print(f"저장: {GATE_PATH} → {GATE}")
    print(f"길쭉함(콜로니 안쪽): 측정 가능 {ok.sum()}/{len(el)}장 | good 중앙값 {np.nanmedian(el[y==1]):.3f} / bad {np.nanmedian(el[y==0]):.3f} | "
          f"기준(상위 5%) 이상 {int((el >= GATE['elong_thr']).sum())}장 중 bad {int(((el >= GATE['elong_thr']) & (y == 0)).sum())}장")


if __name__ == "__main__":
    if "--calibrate" in sys.argv:
        calibrate()
    else:
        print("사용: python qc_core.py --calibrate")
