"""Tách từng cây cải từ ảnh toàn cảnh chụp từ trên cao (không cần học máy).

Ý tưởng:
 1. Mặt nạ thực vật = (chỉ số Excess-Green ExG = 2G-R-B, ngưỡng Otsu) HỢP (vùng HSV
    xanh-vàng đủ bão hoà). Phần HSV vàng giúp giữ lại lá vàng/úa của cây bệnh.
 2. Làm sạch bằng phép mở/đóng hình thái, lấp lỗ.
 3. Tách các cây chạm nhau bằng distance transform + watershed.
 4. Lọc theo diện tích, trả về box + mặt nạ từng cây.

Chế độ 'grid': nếu khay/chậu cố định, có thể chia ảnh theo lưới hàng x cột
(ổn định hơn khi lá các cây đan vào nhau).
"""
import cv2
import numpy as np


def plant_mask(bgr: np.ndarray) -> np.ndarray:
    img = cv2.GaussianBlur(bgr, (3, 3), 0)
    b, g, r = [c.astype(np.float32) for c in cv2.split(img)]
    exg = 2 * g - r - b
    exg = cv2.normalize(exg, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, m1 = cv2.threshold(exg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # H của OpenCV: 0..179. ~18 = vàng/vàng nâu, ~90 = xanh lục lam
    m2 = cv2.inRange(hsv, (20, 60, 50), (95, 255, 255))
    m = cv2.bitwise_or(cv2.bitwise_and(m1, cv2.inRange(hsv, (17, 25, 30), (100, 255, 255))), m2)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    # lấp lỗ (đốm bệnh nâu/đen bên trong lá)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 255, -1)
    return filled


def split_plants(mask: np.ndarray, min_area_frac=0.004, peak_rel=0.45, merge_frac=0.02):
    """Watershed trên distance transform -> nhãn từng cây.
    merge_frac: đóng hình thái với kernel ~2% chiều rộng ảnh để các lá rời của
    cùng một cây được gom lại trước khi tách."""
    h, w = mask.shape
    k = max(3, int(round(merge_frac * w)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    # mỗi thành phần liên thông có tâm riêng: peak = dist > peak_rel * max cục bộ của thành phần
    n, cc = cv2.connectedComponents(mask)
    markers = np.zeros((h, w), np.int32)
    nid = 1
    for i in range(1, n):
        comp = cc == i
        if comp.sum() < min_area_frac * h * w:
            continue
        dmax = dist[comp].max()
        peaks = ((dist >= peak_rel * dmax) & comp).astype(np.uint8)
        pn, pcc = cv2.connectedComponents(peaks)
        for j in range(1, pn):
            markers[pcc == j] = nid
            nid += 1
    bg = (mask == 0)
    markers_ws = markers.copy()
    markers_ws[bg] = nid  # nhãn nền
    ws = cv2.watershed(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), markers_ws)
    ws[bg] = 0
    ws[ws == nid] = 0
    ws[ws == -1] = 0
    return ws, nid - 1, mask


def detect_plants(bgr: np.ndarray, min_area_frac=0.004, peak_rel=0.45, pad_frac=0.04, merge_frac=0.02):
    """Trả về list dict {box: [x1,y1,x2,y2], mask: bool HxW, area, centroid}."""
    h, w = bgr.shape[:2]
    raw = plant_mask(bgr)
    lab, n, mask = split_plants(raw, min_area_frac, peak_rel, merge_frac)
    lab[raw == 0] = 0
    out = []
    for i in range(1, n + 1):
        m = lab == i
        area = int(m.sum())
        if area < min_area_frac * h * w:
            continue
        ys, xs = np.nonzero(m)
        x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
        px, py = int((x2 - x1) * pad_frac), int((y2 - y1) * pad_frac)
        out.append({
            'box': [int(max(0, x1 - px)), int(max(0, y1 - py)), int(min(w - 1, x2 + px)), int(min(h - 1, y2 + py))],
            'mask': m, 'area': area,
            'centroid': [float(xs.mean()), float(ys.mean())],
        })
    out.sort(key=lambda d: (round(d['centroid'][1] / (h / 6)), d['centroid'][0]))  # đọc theo hàng
    return out, mask


def grid_plants(bgr: np.ndarray, rows: int, cols: int):
    """Chế độ lưới cố định: mỗi ô là một cây."""
    h, w = bgr.shape[:2]
    mask = plant_mask(bgr)
    out = []
    for r in range(rows):
        for c in range(cols):
            x1, y1 = int(c * w / cols), int(r * h / rows)
            x2, y2 = int((c + 1) * w / cols) - 1, int((r + 1) * h / rows) - 1
            m = np.zeros(mask.shape, bool)
            m[y1:y2 + 1, x1:x2 + 1] = mask[y1:y2 + 1, x1:x2 + 1] > 0
            out.append({'box': [x1, y1, x2, y2], 'mask': m, 'area': int(m.sum()),
                        'centroid': [(x1 + x2) / 2, (y1 + y2) / 2], 'cell': [r, c]})
    return out, mask


def lesion_ratio(bgr: np.ndarray, m: np.ndarray) -> float:
    """Tỉ lệ pixel vàng/nâu/úa trong mặt nạ cây (chỉ số tham khảo, dễ giải thích)."""
    if m.sum() == 0:
        return 0.0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hch, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    yellow = (hch >= 15) & (hch <= 32) & (s > 70) & (v > 80)
    brown = (hch < 18) & (s > 50) & (v < 170) & (v > 30)
    return float(((yellow | brown) & m).sum() / m.sum())
