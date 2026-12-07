"""Huấn luyện bộ phân loại healthy/diseased (MobileNetV3-Large, transfer learning).

Dùng:
    python train_classifier.py --data DATASET_DIR --splits splits.csv \
        --weights mobilenetv3_large_100_ra-f55367f5.pth --out ../models --results ../results

Trọng số ImageNet: https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/mobilenetv3_large_100_ra-f55367f5.pth
"""
import argparse, csv, json, os, random, time
import numpy as np
import torch, torch.nn as nn
import timm
from PIL import Image
from torchvision import transforms as T
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, balanced_accuracy_score

from common import IMG_SIZE, MEAN, STD, CLASSES, esp32_degrade
from make_synthetic_scene import soil
from segment import plant_mask
import cv2

CACHE = 288


class DS(torch.utils.data.Dataset):
    def __init__(self, items, root, train, degrade_eval=False, soil_p=0.0):
        self.items, self.train, self.degrade_eval, self.soil_p = items, train, degrade_eval, soil_p
        self.cache = [Image.open(os.path.join(root, p)).convert('RGB').resize((CACHE, CACHE), Image.BILINEAR)
                      for p, _, _ in items]
        self.norm = T.Compose([T.ToTensor(), T.Normalize(MEAN.tolist(), STD.tolist())])
        self.aug = T.Compose([
            T.RandomResizedCrop(IMG_SIZE, scale=(0.3, 1.0)),
            T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
            T.RandomRotation(20),
            T.ColorJitter(0.3, 0.3, 0.2, 0.03),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img = self.cache[i]
        if self.train:
            img = self.aug(img)
            if random.random() < self.soil_p:
                img = paste_on_soil(img)
            if random.random() < 0.5:
                img = esp32_degrade(img)
        else:
            if self.degrade_eval:
                random.seed(i)
                img = esp32_degrade(img, 56, 56, (30, 30))
            img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        return self.norm(img), self.items[i][1]


def paste_on_soil(img):
    """Thu hẹp khoảng cách miền: cắt cây theo mặt nạ (đĩa tròn nếu là ảnh cận lá),
    dán lên nền đất giả ở tỉ lệ ngẫu nhiên, giống crop 1 cây trong ảnh nhìn từ trên cao."""
    rnd = random.Random(random.random())
    bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    S = bgr.shape[0]
    size = int(S * rnd.uniform(0.6, 0.95))
    pl = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[:size, :size]
    disc = ((xx - size / 2) ** 2 + (yy - size / 2) ** 2) <= (size / 2) ** 2
    pm = plant_mask(pl) > 0
    m = disc & pm if pm[disc].mean() > 0.25 else disc
    m = cv2.GaussianBlur(m.astype(np.float32), (5, 5), 0)[..., None]
    canvas = soil(S, S, rnd).astype(np.float32)
    ox, oy = rnd.randint(0, S - size), rnd.randint(0, S - size)
    canvas[oy:oy + size, ox:ox + size] = canvas[oy:oy + size, ox:ox + size] * (1 - m) + pl * m
    return Image.fromarray(cv2.cvtColor(canvas.astype(np.uint8), cv2.COLOR_BGR2RGB))


def evaluate(model, ds, bs=64):
    model.eval()
    probs = []
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=2)
    with torch.no_grad():
        for x, _ in dl:
            probs.append(torch.softmax(model(x), 1)[:, 1])
    p = torch.cat(probs).numpy()
    y = np.array([it[1] for it in ds.items])
    groups = [it[2] for it in ds.items]
    # gộp theo ảnh gốc: trung bình xác suất các bản augment
    g = {}
    for gi, pi, yi in zip(groups, p, y):
        g.setdefault(gi, [[], yi])[0].append(pi)
    gp = np.array([np.mean(v[0]) for v in g.values()])
    gy = np.array([v[1] for v in g.values()])
    return p, y, gp, gy


def summary(p, y):
    pred = (p >= 0.5).astype(int)
    return {
        'n': int(len(y)),
        'accuracy': float((pred == y).mean()),
        'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
        'auc': float(roc_auc_score(y, p)) if len(set(y)) > 1 else None,
        'confusion_matrix[true][pred] (0=healthy,1=diseased)': confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        'report': classification_report(y, pred, labels=[0, 1], target_names=CLASSES, output_dict=True, zero_division=0),
    }


def plot_cm(cm, title, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(3.6, 3.2), dpi=150)
    ax.imshow(cm, cmap='Greens')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=12)
    ax.set_xticks([0, 1], ['healthy', 'diseased'])
    ax.set_yticks([0, 1], ['healthy', 'diseased'])
    ax.set_xlabel('Dự đoán')
    ax.set_ylabel('Thực tế')
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--splits', required=True)
    ap.add_argument('--split-col', default='split', help="'split' (chia theo nhóm) hoặc 'orig_split' (split gốc Roboflow)")
    ap.add_argument('--weights', required=True)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--out', default='models')
    ap.add_argument('--results', default='results')
    ap.add_argument('--tag', default='groupsplit')
    ap.add_argument('--soil-p', type=float, default=0.0, help='xác suất augment dán cây lên nền đất (0 = tắt; đã thử 0.35, không cải thiện)')
    a = ap.parse_args()
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    torch.set_num_threads(os.cpu_count())
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.results, exist_ok=True)

    items = {'train': [], 'valid': [], 'test': []}
    with open(a.splits) as f:
        for r in csv.DictReader(f):
            items[r[a.split_col]].append((r['path'], int(r['label']), r['group']))
    t0 = time.time()
    ds_tr = DS(items['train'], a.data, True, soil_p=a.soil_p)
    ds_va = DS(items['valid'], a.data, False)
    ds_te = DS(items['test'], a.data, False)
    ds_te_lr = DS(items['test'], a.data, False, degrade_eval=True)
    print(f'nạp ảnh xong {time.time()-t0:.0f}s', {k: len(v) for k, v in items.items()}, flush=True)

    model = timm.create_model('mobilenetv3_large_100', pretrained=False)
    model.load_state_dict(torch.load(a.weights, map_location='cpu'))
    model.reset_classifier(2)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(ds_tr, batch_size=a.bs, shuffle=True, num_workers=3, drop_last=True,
                                     persistent_workers=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(dl), pct_start=0.15)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    best, best_state, hist = -1, None, []
    for ep in range(a.epochs):
        model.train(); t = time.time(); tot = 0
        for x, y in dl:
            loss = crit(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        p, y, gp, gy = evaluate(model, ds_va)
        va = balanced_accuracy_score(gy, gp >= 0.5)
        hist.append({'epoch': ep + 1, 'loss': tot / len(dl), 'valid_bal_acc_per_source': va})
        print(f'epoch {ep+1}: loss {tot/len(dl):.3f}  valid bal-acc (theo ảnh gốc) {va:.3f}  {time.time()-t:.0f}s', flush=True)
        if va >= best:
            best, best_state = va, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    res = {'split': a.split_col, 'history': hist}
    for name, ds in [('test', ds_te), ('test_esp32_sim_56px', ds_te_lr)]:
        p, y, gp, gy = evaluate(model, ds)
        res[name + '_per_image'] = summary(p, y)
        res[name + '_per_source'] = summary(gp, gy)
        plot_cm(res[name + '_per_source']['confusion_matrix[true][pred] (0=healthy,1=diseased)'],
                f'{a.tag} | {name} | {len(gy)} ảnh gốc', os.path.join(a.results, f'cm_{a.tag}_{name}.png'))
    with open(os.path.join(a.results, f'metrics_{a.tag}.json'), 'w') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    for k in res:
        if k.startswith('test'):
            r = res[k]
            print(f"{k}: n={r['n']} acc={r['accuracy']:.3f} bal_acc={r['balanced_accuracy']:.3f} auc={r['auc']:.3f} cm={r['confusion_matrix[true][pred] (0=healthy,1=diseased)']}")

    model.eval()
    torch.save(model.state_dict(), os.path.join(a.out, f'bokchoy_cls_{a.tag}.pt'))
    torch.onnx.export(model, torch.randn(1, 3, IMG_SIZE, IMG_SIZE), os.path.join(a.out, f'bokchoy_cls_{a.tag}.onnx'),
                      input_names=['input'], output_names=['logits'], dynamic_axes={'input': {0: 'n'}, 'logits': {0: 'n'}},
                      opset_version=17, dynamo=False)
    print('đã lưu model')


if __name__ == '__main__':
    main()
