# Pipeline nhận diện cải ngồng (bok choy) bị bệnh từ ảnh ESP32-CAM

Ảnh toàn cảnh từ trên cao (QVGA 320x240, `http://<ip>/capture`)
→ **tách từng cây** → **phân loại khỏe / bệnh từng cây** → **vẽ box + xuất toạ độ JSON**.

```
ESP32-CAM ──JPEG──▶ segment.py (ExG/HSV + watershed, hoặc lưới cố định)
                        │ box + mặt nạ từng cây
                        ▼
                 crop từng cây ──▶ MobileNetV3 (ONNX) ──▶ p(bệnh)
                        │
                        ▼
            pipeline.py: ảnh có box (đỏ = bệnh, xanh = khỏe, cam = không chắc) + JSON
```

## 1. Dataset (đã kiểm tra)

`Bok Choy Disease Detection.v3i.multiclass` (Roboflow, CC BY 4.0): **2 lớp `healthy` / `diseased`**, không có loại bệnh cụ thể, không có bounding box.
4.698 ảnh 640x640 nhưng chỉ khoảng **480 ảnh gốc** (mỗi ảnh gốc được augment ~3 lần hoặc hơn).

Vấn đề phát hiện được:

* **Rò rỉ dữ liệu trong split gốc**: bản augment của cùng một ảnh gốc nằm ở cả train/valid/test (251 ảnh gốc trùng giữa train và valid, 152 giữa train và test). Huấn luyện trên split gốc cho test **98,8%**, con số này cao ảo. `prepare_split.py` chia lại theo ảnh gốc (70/15/15).
* **Ảnh lấy từ web, không phải nhà kính**: nhiều ảnh có watermark (alamy, shutterstock), góc chụp đủ kiểu. Ảnh `diseased` phần lớn là **cận cảnh một lá**, ảnh `healthy` phần lớn là **cả cây**. Model có thể học một phần "cận cảnh lá ⇒ bệnh" thay vì học vết bệnh thật.
* **Khác miền với ESP32-CAM**: ảnh dataset nét, cận; ảnh ESP32 mỗi cây chỉ vài chục pixel, nhìn từ trên xuống. Đã giảm bớt bằng augment giả lập (thu nhỏ còn 40–120 px + nén JPEG mạnh) nhưng **chưa thay được ảnh thật**.

## 2. Kết quả

### Bộ phân loại (MobileNetV3-Large, ImageNet → fine-tune 8 epoch, CPU)

Đánh giá trên **74 ảnh gốc của tập test chưa từng thấy** (chia theo ảnh gốc):

| Điều kiện | Accuracy | Recall bệnh | Recall khỏe | AUC |
|---|---|---|---|---|
| Ảnh gốc 224 px | **94,6%** | 90,9% | 97,6% | 0,995 |
| Giả lập ESP32 (thu còn 56 px, JPEG q30) | **91,9%** | 93,9% | 90,2% | 0,959 |
| (Đối chứng) split gốc Roboflow, bị rò rỉ | 98,8% | – | – | 0,997 |

Ma trận nhầm lẫn: `results/cm_groupsplit_test.png`, `results/cm_groupsplit_test_esp32_sim_56px.png`; số liệu đầy đủ: `results/metrics_groupsplit.json`.
Tập test chỉ có 74 ảnh gốc, nên sai số của các con số này khoảng ±5 điểm %.

### Pipeline đầy đủ trên ảnh toàn cảnh TỔNG HỢP

> **Đây là ảnh ghép, không phải ảnh thật từ nhà kính.** Chưa có ảnh ESP32-CAM thật, nên `make_synthetic_scene.py`
> lấy cây từ tập **test** (model chưa thấy), cắt theo mặt nạ, dán lên nền đất giả theo lưới 3x4 có lệch ngẫu nhiên,
> rồi thu về 320x240 + JPEG. 40 cảnh, 480 cây.

| Chế độ tách cây | Tách được cây (recall) | Precision tách | Phân loại đúng | Recall bệnh | Recall khỏe | Thời gian CPU |
|---|---|---|---|---|---|---|
| `auto` (ExG/HSV + watershed) | 95,4% | 93,1% | **85,4%** | 88,4% | 83,0% | ~50 ms/ảnh |
| `grid` 3x4 cố định | 99,0% | 100% | 76,8% | 65,1% | 86,5% | ~40 ms/ảnh |

Chế độ `grid` tách chắc hơn nhưng phân loại kém hơn vì ô lưới chứa nhiều đất; nên dùng `auto`, hoặc `grid` khi lá các cây đan vào nhau.
Ảnh minh hoạ: `results/demo/*_pred.jpg` (nhãn `GT:` màu vàng là nhãn thật để so sánh).

Đã thử thêm augment "dán cây lên nền đất" khi huấn luyện (`--soil-p 0.35`): không cải thiện (AUC trên cảnh tổng hợp của tập valid 0,947 so với 0,963), nên model chính không dùng.

## 3. Cài đặt và chạy

```bash
pip install -r requirements.txt
cd src
```

**Chạy pipeline** (chỉ cần `onnxruntime`, không cần PyTorch):

```bash
# 1 ảnh / cả thư mục
python pipeline.py --model ../models/bokchoy_cls.onnx --input anh.jpg --out ketqua/
# chụp trực tiếp từ ESP32-CAM
python pipeline.py --model ../models/bokchoy_cls.onnx --input http://192.168.1.50/capture --out ketqua/
# khay cố định 3 hàng x 4 cột
python pipeline.py --model ../models/bokchoy_cls.onnx --input anh.jpg --mode grid --rows 3 --cols 4
# ngưỡng: --threshold 0.5 (giảm xuống nếu muốn bắt nhiều cây bệnh hơn, chấp nhận báo nhầm)
```

JSON đầu ra (mỗi cây):

```json
{"id": 2, "label": "diseased", "p_diseased": 0.96, "uncertain": false,
 "lesion_ratio": 0.08, "box": [88, 7, 145, 64], "box_norm": [0.275, 0.029, 0.453, 0.267],
 "centroid": [116.3, 35.1], "area_px": 2410}
```

* `box` theo pixel ảnh gốc 320x240, `box_norm` theo tỉ lệ 0–1 (dùng để vẽ lên web bất kể kích thước hiển thị).
* `uncertain`: `p_diseased` cách ngưỡng < 0,15 (vẽ màu cam), nên cho người kiểm tra.
* `lesion_ratio`: tỉ lệ pixel vàng/nâu trong mặt nạ cây, chỉ số tham khảo dễ giải thích, không dùng để quyết định.

**Huấn luyện lại / tái tạo kết quả**:

```bash
unzip "Bok Choy Disease Detection.v3i.multiclass.zip" -d ds
python prepare_split.py --data ds --out splits.csv
python train_classifier.py --data ds --splits splits.csv --weights ../models/mobilenetv3_large_100_imagenet.pth \
    --out ../models --results ../results            # ~15 phút trên CPU 4 nhân
python make_synthetic_scene.py --data ds --splits splits.csv --n 40 --out scenes
python eval_scenes.py --model ../models/bokchoy_cls_groupsplit.onnx --scenes scenes --out eval --mode auto
```

## 4. Tích hợp ESP32-CAM, API AI và web

`src/server.py` là dịch vụ FastAPI chạy cạnh model. Nếu API và ESP32-CAM ở cùng LAN, API lấy ảnh trực tiếp; nếu khác mạng, dùng `src/relay.py` làm cầu nối. Nhật ký ngày chỉ lưu ảnh ESP32-CAM theo lịch 07:00/19:00 và ảnh chụp thủ công; ảnh tải lên để demo chỉ phân tích tạm thời, không ghi vào nhật ký. Dữ liệu camera được lưu trong `results/captures.sqlite3`.

**Khởi chạy API/web trên máy tính** (Windows PowerShell):

```powershell
cd "D:\Project Github\bokchoy_pipeline\src"
py -3 -m uvicorn server:app --host 0.0.0.0 --port 8001
```

Mở `http://127.0.0.1:8001`. Mục **Nhật ký theo ngày** có ô chọn ngày, hai khung ảnh theo lịch buổi sáng/buổi tối và danh sách ảnh chụp thủ công trong ngày. Ảnh tải lên để demo không xuất hiện trong nhật ký. Để xem web từ điện thoại/máy khác trong mạng, dùng `http://<IP-LAN-máy-chạy-API>:8001`.

**Cấu hình chụp tự động 07:00 và 19:00 (giờ Việt Nam):**

1. Dùng `ipconfig` trên máy chạy API để tìm IPv4 của card Wi-Fi.
2. Sửa `ANALYSIS_SERVER_URL` trong `src/Nhom8_NhaKinhThongMinh_Source_Code.ino`, thay IP ví dụ `192.168.1.10` bằng IP vừa tìm được, giữ nguyên `/camera/analyze`.
3. Cho phép Windows Firewall nhận kết nối TCP cổng `8001`, nạp sketch lên ESP32-CAM và giữ máy chạy API hoạt động.
4. ESP32-CAM đồng bộ giờ qua NTP, chụp và gửi JPEG trong khung giờ 07:00–07:59 và 19:00–19:59. Nếu lần gửi lỗi, thiết bị thử lại mỗi 5 phút trong khung giờ đó; sau khi gửi thành công, Preferences lưu trạng thái để tránh gửi lặp trong ngày.
5. Mở trang web, chọn ngày để xem hai ảnh theo lịch và các lần chụp thủ công của ngày đó. Nếu chưa nhận được ảnh lịch buổi sáng/tối, giao diện sẽ báo slot tương ứng chưa có ảnh.

**Chụp và phân tích ngay khi demo:** lấy địa chỉ `http://<IP-ESP32-CAM>/capture` trong Serial Monitor sau khi board khởi động, rồi khởi chạy API với địa chỉ đó:

```powershell
$env:CAM_URL = "http://192.168.1.50/capture"
py -3 -m uvicorn server:app --host 0.0.0.0 --port 8001
```

Thay IP ví dụ bằng IP thật của ESP32-CAM. Trên web bấm **Chụp và phân tích**; ảnh chụp thủ công sẽ được thêm vào nhật ký của ngày hiện tại. Máy chạy API và ESP32-CAM cần kết nối cùng mạng; nếu IP camera đổi thì cập nhật `CAM_URL` và khởi động lại API.

### API/model ở máy khác mạng với ESP32-CAM

ESP32-CAM không tham gia mạng Radmin. Nếu máy chạy model không cùng LAN với camera, dùng `src/relay.py` trên máy Hải (máy cùng Wi-Fi với ESP32-CAM) làm cầu chuyển tiếp. Relay chỉ dùng Python standard library; không cần cài model hay các package của API trên máy Hải.

Trên **máy bạn** (máy có model), tìm IP Radmin của chính máy đó và chạy API:

```powershell
cd "<thư mục dự án>\src"
$env:CAM_URL = "http://26.228.120.81:8002/capture"
py -3 -m uvicorn server:app --host 0.0.0.0 --port 8001
```

Thay `26.228.120.81` bằng IP Radmin của máy Hải. Trên **máy Hải**, lấy IP LAN của máy Hải bằng `ipconfig`, rồi chạy relay:

```powershell
cd "<thư mục chứa relay.py>"
$env:CAMERA_URL = "http://192.168.1.4/capture"
$env:AI_API_URL = "http://<IP-Radmin-máy-bạn>:8001/camera/analyze"
py -3 relay.py
```

Cuối cùng, trong sketch, đặt `ANALYSIS_SERVER_URL` thành `http://<IP-LAN-máy-Hải>:8002/camera/analyze` rồi nạp lại nếu muốn ảnh tự động sáng/tối đi qua relay. Nút chụp thủ công trên web dùng tuyến: API máy bạn → IP Radmin máy Hải cổng 8002 → camera LAN `192.168.1.4`. Cho phép TCP `8001` trên máy bạn và TCP `8002` trên máy Hải qua Windows Firewall/Radmin; không mở các cổng này ra Internet công cộng.

Luồng dữ liệu: **ESP32-CAM → HTTP JPEG → FastAPI chạy model ONNX → SQLite/lịch sử web**. Không cần gửi kết quả dự đoán ngược về ESP32-CAM nếu chỉ cần xem trên web; nếu muốn AI tự điều khiển relay theo ảnh thì cần thêm bước gửi lệnh riêng qua MQTT/ThingsBoard.

Các endpoint chính: `POST /camera/analyze?slot=morning|evening` nhận JPEG lịch chụp từ ESP32-CAM; `POST /analyze` và `POST /predict` chỉ phân tích ảnh tải lên để demo, không lưu nhật ký; `GET /captures?day=YYYY-MM-DD` trả ảnh camera của ngày đã chọn; `GET /captures/{id}/image.jpg` trả ảnh kết quả. Nút chụp thủ công gọi `GET /analyze`, lưu vào nhật ký ngày hiện tại với slot `manual`.

Nếu cần đẩy kết quả lên ThingsBoard, đặt `TB_URL` và `TB_TOKEN` trước khi chạy API. Có thể tạo rule/alarm `plants_diseased > 0`.

## 5. Giới hạn và bước tiếp theo nên làm

1. **Chưa kiểm chứng trên ảnh nhà kính thật.** Các con số ở mục 2 là trên ảnh dataset và ảnh ghép. Ảnh thật (ánh sáng nhà kính, cây non, lá đan nhau, nền giá thể khác màu) có thể cho kết quả thấp hơn.
2. **Cách cải thiện hiệu quả nhất**: chụp 100–300 ảnh từ chính ESP32-CAM, gán nhãn từng cây (Roboflow/CVAT, dạng box + healthy/diseased) rồi fine-tune lại bộ phân loại trên crop thật; khi đủ dữ liệu có thể chuyển sang detector 1 tầng (YOLOv8n) thay cho bước tách cây bằng màu.
3. Dataset chỉ có 2 lớp nên pipeline **không phân biệt loại bệnh**.
4. Bước tách cây dựa vào màu: nền giá thể/khay màu xanh, rêu, hoặc ánh sáng tím (đèn LED trồng cây) sẽ làm sai mặt nạ. Khi đó dùng `--mode grid` hoặc chỉnh ngưỡng HSV trong `segment.py`.

## Cấu trúc thư mục

```
src/prepare_split.py        chia lại dataset theo ảnh gốc
src/train_classifier.py     huấn luyện + đánh giá + xuất ONNX
src/segment.py              tách từng cây (auto / grid), lesion_ratio
src/pipeline.py             pipeline đầy đủ, CLI
src/make_synthetic_scene.py tạo ảnh toàn cảnh tổng hợp có nhãn
src/eval_scenes.py          đánh giá pipeline trên ảnh tổng hợp
src/server.py               API FastAPI + đẩy ThingsBoard
models/bokchoy_cls.onnx     model dùng khi triển khai (~17 MB)
models/bokchoy_cls.pt       trọng số PyTorch
results/                    metrics, ma trận nhầm lẫn, ảnh demo, splits.csv
```
