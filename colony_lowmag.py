# colony_lowmag.py — 저배율 모듈(시제품): 4X/10X 위상차 사진에서 콜로니를 하나씩 찾아 크기·외곽 모양을 잰다
# 모든 사진을 같은 배율(1.714 µm/px)로 맞춘 뒤 측정 → 4X와 10X 결과를 같은 척도로 비교
# 콜로니 찾기: 배경은 매끈하고 세포는 질감이 많다 → 국소 질감(국소 표준편차/국소 밝기)이 배경 수준보다 뚜렷이 높은 곳
#   기준값은 사진마다 배경 질감의 분포(중앙값 + 6×MAD)로 정함 → 밝기·조명 차이에 덜 민감
import re
import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import convex_hull_image

UM = 1.714                      # 측정 배율 (µm/px)
MIN_AREA_UM2 = 1500             # 이보다 작은 조각(부유물·죽은 세포·세포 1~2개)은 콜로니로 세지 않음 ≈ 지름 44µm


FIELD_UM = {4: 2468.6, 10: 987.4}       # 이 현미경·카메라의 사진 가로 실제 길이(µm): 4X, 10X (TIFF 메타데이터에서 확인)


def load(path, mag=None):
    """사진 → (흑백 배열, µm/px). TIFF는 메타데이터의 배율을 사용. JPG 등은 대물렌즈 배율(mag)로 계산"""
    if not path.lower().endswith((".tif", ".tiff")):
        a = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
        return a, FIELD_UM[mag] / a.shape[1]
    with tifffile.TiffFile(path) as t:
        p = t.pages[0]
        a = p.asarray()
        d = p.tags["ImageDescription"].value if "ImageDescription" in p.tags else ""
    m = re.search(r'PhysicalSizeX="([\d.]+)"', d)
    g = a.mean(-1) if a.ndim == 3 else a.astype(np.float32)
    return g.astype(np.float32), (float(m[1]) if m else None)


def to_scale(g, um_px, target=UM):
    s = um_px / target
    W, H = int(round(g.shape[1] * s)), int(round(g.shape[0] * s))
    return np.asarray(Image.fromarray(g).resize((W, H), Image.BILINEAR if s > 0.5 else Image.BOX), dtype=np.float32)


MIN_CONTRAST, SURE_DIAM = 9.0, 80.0     # 오검출 필터: 지름 80µm 미만이면서 배경 대비 질감이 9배 미만인 조각은 콜로니로 보지 않음
                                         # (연구자가 '콜로니 아님'으로 표시한 15개 기준으로 정함: 15개 중 11개 제거, 실제 콜로니 73개 중 3개 손실)


def segment(gs, return_texture=False):
    """gs: 1.714µm/px 흑백 → 콜로니 영역(bool)"""
    # JPG로 저장된 사진은 배경이 완전히 평평한 덩어리(질감 0)로 뭉개져 배경 통계가 깨진다 → 아주 약한 잡음을 더해 방지
    gs = gs + np.random.default_rng(0).normal(0, 0.7, gs.shape).astype(np.float32)
    bg = ndi.gaussian_filter(gs, 60)                     # 조명 얼룩(100µm 이상 규모) 제거
    f = gs - bg
    win = 7                                              # 12µm
    m = ndi.uniform_filter(f, win)
    sd = np.sqrt(np.maximum(ndi.uniform_filter(f * f, win) - m * m, 0)) / (bg + 1)
    t = np.log(sd + 1e-4)
    # 배경 질감 수준 = 질감 분포에서 가장 왼쪽 봉우리. 퍼짐은 봉우리 왼쪽 절반으로 추정
    # (콜로니가 화면의 절반 이상을 덮어도 배경 봉우리만 남아 있으면 기준이 흔들리지 않음)
    hist, edges = np.histogram(t, 256, range=(np.quantile(t, 0.001), np.quantile(t, 0.999)))
    hs = ndi.gaussian_filter1d(hist.astype(float), 3)
    peaks = [i for i in range(1, 255) if hs[i] >= hs[i - 1] and hs[i] > hs[i + 1] and hs[i] > 0.2 * hs.max()]
    mode = edges[peaks[0]] + (edges[1] - edges[0]) / 2
    left = t[t < mode]
    sigma = 1.4826 * np.median(mode - left) if left.size else 0.1
    # 봉우리가 하나(콜로니가 드문 사진)면 엄격하게 6σ, 둘(콜로니가 넓게 덮은 사진)이면 4σ.
    # (골짜기를 기준으로 쓰는 방식은 10X D7에서 배경까지 콜로니로 잡는 실패가 있어 버림)
    thr = mode + (4 if len(peaks) >= 2 else 6) * sigma
    mask = t > thr
    mask = ndi.binary_closing(mask, iterations=3)
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_opening(mask, iterations=2)
    return (mask, sd) if return_texture else mask


def colonies(mask, scalebar_box=None, sd=None):
    """콜로니별 측정값 목록"""
    lab, n = ndi.label(mask)
    H, W = mask.shape
    out = []
    bgsd = float(np.median(sd[~mask])) if sd is not None and (~mask).any() else None
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        reg = lab[sl] == i
        area = reg.sum() * UM * UM
        if area < MIN_AREA_UM2:
            continue
        y0, x0 = sl[0].start, sl[1].start
        cy, cx = ndi.center_of_mass(reg)
        if scalebar_box and scalebar_box[0] <= x0 + cx <= scalebar_box[2] and scalebar_box[1] <= y0 + cy <= scalebar_box[3] and area < 2e4:
            continue                                     # 사진에 찍힌 스케일 바·글자
        contrast = float(np.median(sd[sl][reg]) / bgsd) if bgsd else float("nan")
        diam = 2 * np.sqrt(area / np.pi)
        if bgsd and diam < SURE_DIAM and contrast < MIN_CONTRAST:
            continue
        touch = sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == H or sl[1].stop == W
        hull = convex_hull_image(reg)
        er = ndi.binary_erosion(reg)
        perim = (reg & ~er).sum() * UM
        out.append({"area_um2": float(area), "diam_um": float(2 * np.sqrt(area / np.pi)), "solidity": float(reg.sum() / hull.sum()),
                    "circularity": float(min(1.0, 4 * np.pi * area / (perim ** 2 + 1e-6))), "touch": bool(touch), "contrast": contrast,
                    "cx": float(x0 + cx), "cy": float(y0 + cy), "bbox": (x0, y0, sl[1].stop, sl[0].stop)})
    return out


def analyze(path, mag=None):
    g, um = load(path, mag)
    gs = to_scale(g, um)
    mask, sd = segment(gs, return_texture=True)
    H, W = gs.shape
    cols = colonies(mask, scalebar_box=(W * 0.70, H * 0.84, W, H), sd=sd)
    keep = np.zeros_like(mask)
    lab, _ = ndi.label(mask)
    for c in cols:
        x0, y0, x1, y1 = c["bbox"]
        keep[y0:y1, x0:x1] |= lab[y0:y1, x0:x1] == lab[int(round(c["cy"])), int(round(c["cx"]))] if lab[int(round(c["cy"])), int(round(c["cx"]))] else False
    field_mm2 = H * W * UM * UM / 1e6
    return {"um_px": um, "field_mm2": field_mm2, "gs": gs, "mask": mask, "colonies": cols,
            "confluency": float(sum(c["area_um2"] for c in cols) / (field_mm2 * 1e6))}
