"""Đánh giá pipeline đầy đủ trên các ảnh toàn cảnh tổng hợp có nhãn (scene_xxx.json).

Ghép cây dự đoán với cây thật nếu tâm box dự đoán nằm trong box thật (mỗi cây
thật ghép tối đa 1 dự đoán, ưu tiên dự đoán có diện tích lớn nhất).
"""
import argparse, glob, json, os
import cv2
import numpy as np
from pipeline import DiseasePipeline, draw


def inside(c, b):
    return b[0] <= c[0] <= b[2] and b[1] <= c[1] <= b[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--scenes', required=True)
    ap.add_argument('--out', default='eval_out')
    ap.add_argument('--mode', default='auto')
    ap.add_argument('--rows', type=int, default=3)
    ap.add_argument('--cols', type=int, default=4)
    ap.add_argument('--threshold', type=float, default=0.5)
    ap.add_argument('--save', type=int, default=4, help='số ảnh minh hoạ lưu lại')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pipe = DiseasePipeline(a.model, threshold=a.threshold, mode=a.mode, rows=a.rows, cols=a.cols)
    n_gt = n_pred = n_match = 0
    cm = np.zeros((2, 2), int)  # [thật][dự đoán] 0=healthy 1=diseased
    times = []
    for k, jp in enumerate(sorted(glob.glob(os.path.join(a.scenes, 'scene_*.json')))):
        gt = json.load(open(jp))['plants']
        bgr = cv2.imread(jp[:-5] + '.jpg')
        res = pipe.run(bgr)
        times.append(res['elapsed_ms'])
        n_gt += len(gt); n_pred += res['n_plants']
        used = set()
        for g in gt:
            cands = [p for p in res['plants'] if p['id'] not in used and inside(p['centroid'], g['box'])]
            if not cands:
                continue
            p = max(cands, key=lambda p: p['area_px'])
            used.add(p['id']); n_match += 1
            cm[int(g['label'] == 'diseased'), int(p['label'] == 'diseased')] += 1
        if k < a.save:
            vis = draw(bgr, res)
            # vẽ nhãn thật mờ ở góc dưới mỗi box thật để so sánh
            for g in gt:
                x1, y1, x2, y2 = [v * 3 for v in g['box']]
                cv2.putText(vis, 'GT:' + ('benh' if g['label'] == 'diseased' else 'khoe'), (x1 + 2, y2 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
            name = os.path.basename(jp)[:-5]
            cv2.imwrite(os.path.join(a.out, f'{name}_{a.mode}_pred.jpg'), vis)
            json.dump(res, open(os.path.join(a.out, f'{name}_{a.mode}_pred.json'), 'w'), indent=1, ensure_ascii=False)
    acc = np.trace(cm) / max(1, cm.sum())
    rec_d = cm[1, 1] / max(1, cm[1].sum())
    spec = cm[0, 0] / max(1, cm[0].sum())
    out = {
        'mode': a.mode, 'threshold': a.threshold, 'scenes': len(times), 'gt_plants': n_gt, 'pred_plants': n_pred,
        'detection_recall': n_match / n_gt, 'detection_precision': n_match / max(1, n_pred),
        'cls_accuracy_on_matched': acc, 'diseased_recall': rec_d, 'healthy_recall': spec,
        'confusion_matrix[true][pred] (0=healthy,1=diseased)': cm.tolist(),
        'median_ms_per_image_cpu': float(np.median(times)),
    }
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(a.out, f'scene_metrics_{a.mode}_t{a.threshold}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
