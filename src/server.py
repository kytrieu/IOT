"""Dịch vụ HTTP nhỏ để tích hợp với server/web digital twin hiện có.

    pip install fastapi uvicorn python-multipart
    MODEL=../models/bokchoy_cls.onnx CAM_URL=http://192.168.1.50/capture uvicorn server:app --host 0.0.0.0 --port 8001

Endpoint:
    GET  /                   -> trang web tải ảnh
    GET  /analyze            -> chụp từ CAM_URL, trả JSON kết quả
    GET  /analyze?image=1    -> trả ảnh JPEG đã vẽ box
    POST /analyze (file=...) -> tách và phân loại từng cây trong ảnh tải lên
    POST /camera/analyze     -> nhận JPEG từ ESP32-CAM; slot: morning/evening/manual
    POST /predict (file=...) -> phân loại ảnh một cây tải lên
    GET  /latest.jpg         -> ảnh vẽ box gần nhất
    GET  /captures?day=...   -> ảnh camera trong ngày (YYYY-MM-DD)
    GET  /captures/{id}/image.jpg -> ảnh kết quả của một lần phân tích

Tuỳ chọn đẩy telemetry lên ThingsBoard: đặt TB_URL=http://<tb-host>:8080 và
TB_TOKEN=<device access token>; sau mỗi lần phân tích sẽ POST
{plants_total, plants_diseased, diseased_ids, disease_map} tới
/api/v1/<token>/telemetry.
"""
import json, os, sqlite3, urllib.error, urllib.request
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from typing import Literal
import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image

from pipeline import DiseasePipeline, draw, load_image

MODEL = os.environ.get('MODEL', os.path.join(os.path.dirname(__file__), '..', 'models', 'bokchoy_cls.onnx'))
WEB_PAGE = os.path.join(os.path.dirname(__file__), 'web', 'index.html')
CAM_URL = os.environ.get('CAM_URL', 'http://192.168.1.4/capture/capture')
TB_URL, TB_TOKEN = os.environ.get('TB_URL'), os.environ.get('TB_TOKEN')
CAPTURE_DB = os.environ.get(
    'CAPTURE_DB',
    os.path.join(os.path.dirname(__file__), '..', 'results', 'captures.sqlite3'),
)
VIETNAM_TZ = timezone(timedelta(hours=7))
pipe = DiseasePipeline(MODEL, threshold=float(os.environ.get('THRESHOLD', 0.5)),
                       mode=os.environ.get('MODE', 'auto'),
                       rows=int(os.environ.get('ROWS', 3)), cols=int(os.environ.get('COLS', 4)))
app = FastAPI(title='Bok choy disease pipeline')
_latest = {'jpg': None}


def _connect_db():
    os.makedirs(os.path.dirname(os.path.abspath(CAPTURE_DB)), exist_ok=True)
    return sqlite3.connect(CAPTURE_DB)


def _init_storage():
    with closing(_connect_db()) as db:
        with db:
            db.execute(
                'CREATE TABLE IF NOT EXISTS captures ('
                'id INTEGER PRIMARY KEY AUTOINCREMENT, '
                'captured_at TEXT NOT NULL, source TEXT NOT NULL, slot TEXT, '
                'result_json TEXT NOT NULL, annotated_jpg BLOB NOT NULL)'
            )


def _save_capture(result, jpg, source, slot=None):
    captured_at = datetime.now(VIETNAM_TZ).isoformat(timespec='seconds')
    with closing(_connect_db()) as db:
        with db:
            cursor = db.execute(
                'INSERT INTO captures (captured_at, source, slot, result_json, annotated_jpg) '
                'VALUES (?, ?, ?, ?, ?)',
                (captured_at, source, slot, json.dumps(result, ensure_ascii=False), jpg),
            )
            return cursor.lastrowid, captured_at


_init_storage()


@app.get('/', include_in_schema=False)
def home():
    return FileResponse(WEB_PAGE)


def push_thingsboard(res):
    if not (TB_URL and TB_TOKEN):
        return
    payload = {
        'plants_total': res['n_plants'],
        'plants_diseased': res['n_diseased'],
        'diseased_ids': ','.join(str(p['id']) for p in res['plants'] if p['label'] == 'diseased'),
        'disease_map': json.dumps([{'id': p['id'], 'b': p['box_norm'], 'p': p['p_diseased']} for p in res['plants']]),
    }
    req = urllib.request.Request(f'{TB_URL}/api/v1/{TB_TOKEN}/telemetry', data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    try:
        urllib.request.urlopen(req, timeout=5)
    except Exception as e:  # không để lỗi ThingsBoard làm hỏng phản hồi
        print('ThingsBoard push failed:', e)


def _respond(bgr, image, source=None, slot=None, persist_capture=False):
    res = pipe.run(bgr)
    ok, enc = cv2.imencode('.jpg', draw(bgr, res))
    if not ok:
        raise HTTPException(status_code=500, detail='Không thể mã hóa ảnh kết quả.')
    annotated_jpg = enc.tobytes()
    if persist_capture:
        _latest['jpg'] = annotated_jpg
        _save_capture(res, annotated_jpg, source, slot)
        push_thingsboard(res)
    if image:
        return Response(annotated_jpg, media_type='image/jpeg')
    return JSONResponse(res)


@app.get('/analyze')
def analyze(image: int = 0, url: str = None):
    camera_url = url or CAM_URL
    try:
        bgr = load_image(camera_url)
    except (ValueError, urllib.error.URLError, TimeoutError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f'Không lấy được ảnh từ camera tại {camera_url}: {exc}',
        ) from exc
    return _respond(
        bgr, image, source='camera pull', slot='manual', persist_capture=True
    )


@app.post('/analyze')
async def analyze_upload(file: UploadFile = File(...), image: int = 0):
    contents = await file.read()
    bgr = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail='Tệp tải lên không phải ảnh hợp lệ.')
    return _respond(bgr, image)


@app.post('/camera/analyze')
async def analyze_camera(
    request: Request,
    slot: Literal['morning', 'evening', 'manual'] = 'manual',
):
    contents = await request.body()
    if not contents:
        raise HTTPException(status_code=400, detail='Ảnh gửi lên đang trống.')
    bgr = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail='Dữ liệu gửi lên không phải ảnh hợp lệ.')
    return _respond(
        bgr, image=0, source='ESP32-CAM', slot=slot, persist_capture=True
    )


@app.post('/predict')
async def predict_upload(file: UploadFile = File(...)):
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail='Vui lòng chọn một tệp ảnh.')
    bgr = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail='Tệp tải lên không phải ảnh hợp lệ.')

    image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    probability = float(pipe.clf.predict_proba([image])[0])
    label = 'diseased' if probability >= pipe.th else 'healthy'
    result = {
        'label': label,
        'p_diseased': round(probability, 3),
        'threshold': pipe.th,
        'uncertain': bool(abs(probability - pipe.th) < pipe.band),
    }
    return JSONResponse(result)


@app.get('/latest.jpg')
def latest():
    if _latest['jpg'] is None:
        with closing(_connect_db()) as db:
            row = db.execute(
                "SELECT annotated_jpg FROM captures "
                "WHERE source IN ('ESP32-CAM', 'camera pull') "
                'ORDER BY id DESC LIMIT 1'
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail='Chưa có ảnh phân tích.')
        _latest['jpg'] = row[0]
    return Response(_latest['jpg'], media_type='image/jpeg')


@app.get('/captures')
def captures(day: str = None, limit: int = 100):
    if day is not None:
        try:
            date.fromisoformat(day)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail='Ngày phải có dạng YYYY-MM-DD.') from exc

    limit = min(max(limit, 1), 1000)
    with closing(_connect_db()) as db:
        if day is None:
            rows = db.execute(
                "SELECT id, captured_at, source, slot, result_json "
                "FROM captures WHERE source IN ('ESP32-CAM', 'camera pull') "
                'ORDER BY id DESC LIMIT ?',
                (limit,),
            ).fetchall()
        else:
            rows = db.execute(
                "SELECT id, captured_at, source, slot, result_json "
                "FROM captures WHERE source IN ('ESP32-CAM', 'camera pull') "
                'AND substr(captured_at, 1, 10) = ? ORDER BY id',
                (day,),
            ).fetchall()
    return JSONResponse({
        'captures': [
            {
                'id': row[0],
                'captured_at': row[1],
                'source': row[2],
                'slot': row[3],
                'result': json.loads(row[4]),
                'image_url': f'/captures/{row[0]}/image.jpg',
            }
            for row in rows
        ]
    })


@app.get('/captures/{capture_id}/image.jpg')
def capture_image(capture_id: int):
    with closing(_connect_db()) as db:
        row = db.execute(
            "SELECT annotated_jpg FROM captures WHERE id = ? "
            "AND source IN ('ESP32-CAM', 'camera pull')",
            (capture_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail='Không tìm thấy ảnh phân tích.')
    return Response(row[0], media_type='image/jpeg')
