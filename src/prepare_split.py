"""Chia lại dataset Roboflow theo ảnh gốc (group split) để tránh rò rỉ dữ liệu.

Bản export Roboflow v3 có các bản augment của CÙNG một ảnh gốc nằm ở cả train,
valid và test (ví dụ '73_jpg.rf.xxx' xuất hiện ở cả 3 tập). Đánh giá trên split
gốc vì vậy sẽ lạc quan quá mức. Script này gom ảnh theo tên gốc (phần trước
'.rf.') rồi chia 70/15/15 theo nhóm, phân tầng theo lớp.

Dùng:
    python prepare_split.py --data /duong/dan/dataset --out splits.csv
"""
import argparse, csv, os, random
from collections import defaultdict


def source_id(fname: str) -> str:
    return fname.split('.rf.')[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='thư mục chứa train/ valid/ test/')
    ap.add_argument('--out', default='splits.csv')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--ratios', default='0.7,0.15,0.15')
    a = ap.parse_args()

    rows = []  # (path, label, orig_split, group)
    for split in ['train', 'valid', 'test']:
        with open(os.path.join(a.data, split, '_classes.csv')) as f:
            r = csv.reader(f)
            header = [h.strip() for h in next(r)]
            i_d = header.index('diseased')
            for line in r:
                label = 1 if line[i_d].strip() == '1' else 0  # 1 = diseased, 0 = healthy
                rows.append((os.path.join(split, line[0]), label, split, source_id(line[0])))

    groups = defaultdict(list)
    for row in rows:
        groups[row[3]].append(row)

    rnd = random.Random(a.seed)
    tr, va, _ = [float(x) for x in a.ratios.split(',')]
    assign = {}
    for label in (0, 1):
        g = sorted(k for k, v in groups.items() if v[0][1] == label)
        rnd.shuffle(g)
        n = len(g)
        n_tr, n_va = int(n * tr), int(n * va)
        for k in g[:n_tr]:
            assign[k] = 'train'
        for k in g[n_tr:n_tr + n_va]:
            assign[k] = 'valid'
        for k in g[n_tr + n_va:]:
            assign[k] = 'test'

    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['path', 'label', 'orig_split', 'group', 'split'])
        for p, l, s, g in rows:
            w.writerow([p, l, s, g, assign[g]])

    for s in ['train', 'valid', 'test']:
        imgs = [r for r in rows if assign[r[3]] == s]
        gs = {r[3] for r in imgs}
        print(f'{s}: {len(imgs)} ảnh, {len(gs)} ảnh gốc, '
              f'diseased={sum(r[1] for r in imgs)}, healthy={sum(1 - r[1] for r in imgs)}')


if __name__ == '__main__':
    main()
