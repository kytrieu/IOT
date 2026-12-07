"""Tạo ảnh toàn cảnh TỔNG HỢP (giả lập ESP32-CAM nhìn từ trên cao) để demo/đánh giá.

CẢNH BÁO: đây là ảnh ghép, không phải ảnh thật từ nhà kính. Mỗi "cây" là một ảnh
trong tập TEST (chia theo ảnh gốc, model chưa từng thấy) được cắt theo mặt nạ thực
vật và dán lên nền đất giả, rồi thu về 320x240 + nén JPEG như ESP32-CAM.

Dùng:
    python make_synthetic_scene.py --data DATASET_DIR --splits splits.csv --n 30 --out ../results/synthetic
"""
import argparse, csv, json, os, random
import cv2
import numpy as np
from segment import plant_mask


def soil(h, w, rnd):
    base = np.array([40, 62, 92], np.float32) * rnd.uniform(0.8, 1.2)  # BGR nâu đất
    noise = np.random.RandomState(rnd.randint(0, 1 << 30)).normal(0, 1, (h // 8, w // 8, 1)).astype(np.float32)
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
    fine = np.random.RandomState(rnd.randint(0, 1 << 30)).normal(0, 1, (h, w, 1)).astype(np.float32)
    img = base * (1 + 0.18 * noise + 0.10 * fine)
    return np.clip(img, 0, 255).astype(np.uint8)


def cutout(path, size, rnd):
    img = cv2.imread(path)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    ang = rnd.uniform(0, 360)
    M = cv2.getRotationMatrix2D((size / 2, size / 2), ang, 1.0)
    img = cv2.warpAffine(img, M, (size, size), borderMode=cv2.BORDER_REFLECT)
    yy, xx = np.mgrid[:size, :size]
    r = size / 2 * rnd.uniform(0.85, 0.98)
    disc = ((xx - size / 2) ** 2 + (yy - size / 2) ** 2) <= r * r
    pm = plant_mask(img) > 0
    m = disc & pm if pm[disc].mean() > 0.25 else disc  # ảnh cận cảnh lá: giữ cả đĩa
    m = cv2.GaussianBlur(m.astype(np.float32), (5, 5), 0)
    return img, m


def make_scene(items, rnd, rows=3, cols=4, W=1280, H=960, out_size=(320, 240), jpeg_q=60):
    canvas = soil(H, W, rnd).astype(np.float32)
    cw, ch = W / cols, H / rows
    gt = []
    picks = rnd.sample(items, rows * cols)
    for k, (path, label) in enumerate(picks):
        r, c = divmod(k, cols)
        size = int(min(cw, ch) * rnd.uniform(0.75, 0.95))
        cx = int((c + 0.5) * cw + rnd.uniform(-0.08, 0.08) * cw)
        cy = int((r + 0.5) * ch + rnd.uniform(-0.08, 0.08) * ch)
        x1, y1 = max(0, cx - size // 2), max(0, cy - size // 2)
        x2, y2 = min(W, x1 + size), min(H, y1 + size)
        img, m = cutout(path, size, rnd)
        img, m = img[:y2 - y1, :x2 - x1], m[:y2 - y1, :x2 - x1, None]
        canvas[y1:y2, x1:x2] = canvas[y1:y2, x1:x2] * (1 - m) + img * m
        ys, xs = np.nonzero(m[..., 0] > 0.5)
        sx, sy = out_size[0] / W, out_size[1] / H
        gt.append({'box': [int((x1 + xs.min()) * sx), int((y1 + ys.min()) * sy),
                           int((x1 + xs.max()) * sx), int((y1 + ys.max()) * sy)],
                   'label': 'diseased' if label else 'healthy', 'source': os.path.basename(path)})
    small = cv2.resize(canvas.astype(np.uint8), out_size, interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR), enc, gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--splits', required=True)
    ap.add_argument('--n', type=int, default=30)
    ap.add_argument('--rows', type=int, default=3)
    ap.add_argument('--cols', type=int, default=4)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--split', default='test', help="lấy cây từ tập nào ('valid' để chọn ngưỡng, 'test' để báo cáo)")
    ap.add_argument('--out', default='synthetic')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rnd = random.Random(a.seed)
    seen, items = set(), []
    with open(a.splits) as f:
        for r in csv.DictReader(f):
            if r['split'] == a.split and r['group'] not in seen:  # 1 ảnh / ảnh gốc
                seen.add(r['group'])
                items.append((os.path.join(a.data, r['path']), int(r['label'])))
    for i in range(a.n):
        _, enc, gt = make_scene(items, rnd, a.rows, a.cols)
        name = f'scene_{i:03d}'
        with open(os.path.join(a.out, name + '.jpg'), 'wb') as f:
            f.write(enc.tobytes())
        with open(os.path.join(a.out, name + '.json'), 'w') as f:
            json.dump({'synthetic': True, 'plants': gt}, f, indent=1)
    print(f'đã tạo {a.n} ảnh tổng hợp ở {a.out} (từ {len(items)} ảnh gốc tập {a.split})')


if __name__ == '__main__':
    main()
