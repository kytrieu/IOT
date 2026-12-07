"""Hàm dùng chung: tiền xử lý, giả lập ảnh ESP32-CAM, nạp model."""
import io, random
import numpy as np
from PIL import Image

IMG_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CLASSES = ['healthy', 'diseased']  # chỉ số 0, 1


def esp32_degrade(img: Image.Image, min_px=40, max_px=120, q_range=(20, 70)) -> Image.Image:
    """Giả lập crop 1 cây từ ảnh QVGA 320x240 của ESP32-CAM: thu nhỏ còn vài chục
    pixel, nén JPEG mạnh, rồi phóng lại."""
    w, h = img.size
    s = random.randint(min_px, max_px)
    small = img.resize((s, max(1, int(s * h / w))), Image.BILINEAR)
    buf = io.BytesIO()
    small.save(buf, 'JPEG', quality=random.randint(*q_range))
    buf.seek(0)
    return Image.open(buf).convert('RGB').resize((w, h), Image.BILINEAR)


def to_tensor_np(img: Image.Image) -> np.ndarray:
    """PIL RGB -> mảng CHW float32 đã chuẩn hoá, kích thước IMG_SIZE."""
    img = img.convert('RGB').resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)


class OnnxClassifier:
    """Bộ phân loại chạy bằng onnxruntime (không cần PyTorch khi triển khai)."""

    def __init__(self, path):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
        self.inp = self.sess.get_inputs()[0].name

    def predict_proba(self, imgs):
        """imgs: list ảnh PIL. Trả về mảng (N,) xác suất bị bệnh."""
        if not imgs:
            return np.zeros((0,), dtype=np.float32)
        x = np.stack([to_tensor_np(im) for im in imgs]).astype(np.float32)
        logits = self.sess.run(None, {self.inp: x})[0]
        e = np.exp(logits - logits.max(1, keepdims=True))
        return (e / e.sum(1, keepdims=True))[:, 1]
