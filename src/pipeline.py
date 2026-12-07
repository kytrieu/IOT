"""Pipeline: ảnh toàn cảnh ESP32-CAM -> tách từng cây -> phân loại bệnh -> vẽ vị trí + JSON.

Dùng:
    # ảnh trong máy
    python pipeline.py --model ../models/bokchoy_cls.onnx --input anh.jpg --out ketqua/
    # chụp trực tiếp từ ESP32-CAM
    python pipeline.py --model ../models/bokchoy_cls.onnx --input http://192.168.1.50/capture --out ketqua/
    # khay cố định 3 hàng x 4 cột
    python pipeline.py --model ... --input anh.jpg --mode grid --rows 3 --cols 4
"""
import argparse, glob, json, os, time, urllib.request
import cv2
import numpy as np
from PIL import Image

from common import OnnxClassifier
from segment import detect_plants, grid_plants, lesion_ratio

RED, GREEN, AMBER = (40, 40, 230), (60, 200, 60), (0, 180, 255)


def load_image(src: str) -> np.ndarray:
    if src.startswith('http://') or src.startswith('https://'):
        with urllib.request.urlopen(src, timeout=10) as r:
            data = np.frombuffer(r.read(), np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(src)
    if img is None:
        raise ValueError(f'không đọc được ảnh: {src}')
    return img


class DiseasePipeline:
    def __init__(self, model_path, threshold=0.5, mode='auto', rows=3, cols=4,
                 min_area_frac=0.004, peak_rel=0.45, uncertain_band=0.15):
        self.clf = OnnxClassifier(model_path)
        self.th, self.mode, self.rows, self.cols = threshold, mode, rows, cols
        self.min_area_frac, self.peak_rel, self.band = min_area_frac, peak_rel, uncertain_band

    def run(self, bgr: np.ndarray) -> dict:
        t0 = time.time()
        h, w = bgr.shape[:2]
        if self.mode == 'grid':
            plants, _ = grid_plants(bgr, self.rows, self.cols)
            plants = [p for p in plants if p['area'] > 0.15 * (w / self.cols) * (h / self.rows) * 0.2]
        else:
            plants, _ = detect_plants(bgr, self.min_area_frac, self.peak_rel)
        crops = []
        for p in plants:
            x1, y1, x2, y2 = p['box']
            crops.append(Image.fromarray(cv2.cvtColor(bgr[y1:y2 + 1, x1:x2 + 1], cv2.COLOR_BGR2RGB)))
        probs = self.clf.predict_proba(crops)
        out = []
        for i, (p, pr) in enumerate(zip(plants, probs)):
            x1, y1, x2, y2 = p['box']
            label = 'diseased' if pr >= self.th else 'healthy'
            out.append({
                'id': i + 1,
                'label': label,
                'p_diseased': round(float(pr), 3),
                'uncertain': bool(abs(pr - self.th) < self.band),
                'lesion_ratio': round(lesion_ratio(bgr, p['mask']), 3),
                'box': [x1, y1, x2, y2],
                'box_norm': [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)],
                'centroid': [round(p['centroid'][0], 1), round(p['centroid'][1], 1)],
                'area_px': p['area'],
                **({'cell': p['cell']} if 'cell' in p else {}),
            })
        return {
            'image_size': [w, h], 'mode': self.mode, 'threshold': self.th,
            'n_plants': len(out), 'n_diseased': sum(o['label'] == 'diseased' for o in out),
            'plants': out, 'elapsed_ms': int((time.time() - t0) * 1000),
        }


def draw(bgr: np.ndarray, res: dict, scale=3) -> np.ndarray:
    """Vẽ kết quả. Ảnh QVGA được phóng to x3 cho dễ nhìn (toạ độ JSON vẫn theo ảnh gốc)."""
    img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST if scale > 1 else cv2.INTER_AREA)
    for p in res['plants']:
        x1, y1, x2, y2 = [int(v * scale) for v in p['box']]
        col = RED if p['label'] == 'diseased' else GREEN
        if p['uncertain']:
            col = AMBER
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        txt = f"#{p['id']} {'BENH' if p['label'] == 'diseased' else 'KHOE'} {p['p_diseased']:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), col, -1)
        cv2.putText(img, txt, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    banner = f"{res['n_plants']} cay | {res['n_diseased']} nghi benh | {res['elapsed_ms']} ms"
    cv2.putText(img, banner, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, banner, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--input', required=True, help='file ảnh, thư mục, glob hoặc URL http://<ip>/capture')
    ap.add_argument('--out', default='out')
    ap.add_argument('--mode', choices=['auto', 'grid'], default='auto')
    ap.add_argument('--rows', type=int, default=3)
    ap.add_argument('--cols', type=int, default=4)
    ap.add_argument('--threshold', type=float, default=0.5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pipe = DiseasePipeline(a.model, a.threshold, a.mode, a.rows, a.cols)
    if a.input.startswith('http'):
        srcs = [a.input]
    elif os.path.isdir(a.input):
        srcs = sorted(glob.glob(os.path.join(a.input, '*.jpg')) + glob.glob(os.path.join(a.input, '*.png')))
    else:
        srcs = sorted(glob.glob(a.input))
    for s in srcs:
        bgr = load_image(s)
        res = pipe.run(bgr)
        name = time.strftime('capture_%Y%m%d_%H%M%S') if s.startswith('http') else os.path.splitext(os.path.basename(s))[0]
        cv2.imwrite(os.path.join(a.out, name + '_pred.jpg'), draw(bgr, res))
        with open(os.path.join(a.out, name + '_pred.json'), 'w') as f:
            json.dump(res, f, indent=1, ensure_ascii=False)
        print(f"{name}: {res['n_plants']} cây, {res['n_diseased']} nghi bệnh, {res['elapsed_ms']} ms")


if __name__ == '__main__':
    main()
