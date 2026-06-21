"""
╔══════════════════════════════════════════════════════════════════╗
║   AI-POWERED SMART LANE DETECTION & DRIVER ASSISTANCE SYSTEM    ║
║   OpenCV + CNN Hybrid  |  SQLite Reports  |  LLM Chatbot        ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os, cv2, time, uuid, json, threading, base64
import numpy as np
from flask import Flask, render_template, request, jsonify, Response, send_from_directory
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

from core.lane_detector    import LaneDetector
from core.cnn_model        import CNNLaneSegmenter
from core.departure_warning import DepartureWarning
from core.safety_score     import SafetyScoreEngine
from core.chatbot          import LLMChatbot
from database.db           import Database

load_dotenv()

# ── App Setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config['SECRET_KEY']         = os.getenv('SECRET_KEY', 'smart-lane-2025')
app.config['UPLOAD_FOLDER']      = 'static/uploads'
app.config['RESULT_FOLDER']      = 'static/results'
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024

for d in [app.config['UPLOAD_FOLDER'], app.config['RESULT_FOLDER']]:
    os.makedirs(d, exist_ok=True)

ALLOWED_IMAGE = {'png', 'jpg', 'jpeg', 'bmp'}
ALLOWED_VIDEO = {'mp4', 'avi', 'mov', 'mkv'}

# ── Global Singletons ─────────────────────────────────────────────────────────
detector  = LaneDetector()
segmenter = CNNLaneSegmenter()
departure = DepartureWarning()
scorer    = SafetyScoreEngine()
chatbot   = LLMChatbot()
db        = Database()

# Webcam streaming state
_cam_lock   = threading.Lock()
_cam_active = False
_cam_cap    = None


def allowed_file(fname, allowed):
    return '.' in fname and fname.rsplit('.', 1)[1].lower() in allowed


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/detect/image', methods=['POST'])
def detect_image():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    file = request.files['file']
    mode = request.form.get('mode', 'hybrid')
    if not allowed_file(file.filename, ALLOWED_IMAGE):
        return jsonify({'error': 'Invalid format'}), 400

    uid      = str(uuid.uuid4())[:8]
    fname    = f"{uid}_{secure_filename(file.filename)}"
    src_path = os.path.join(app.config['UPLOAD_FOLDER'], fname)
    file.save(src_path)

    image = cv2.imread(src_path)
    if image is None:
        return jsonify({'error': 'Cannot read image'}), 400

    t0 = time.perf_counter()
    departure.reset()

    result, stats, averaged = _process(image, mode)
    dep_info = departure.check(image.shape[1], averaged)

    if dep_info['status'] != 'ok':
        _draw_departure_warning(result, dep_info)

    elapsed = round((time.perf_counter() - t0) * 1000, 1)

    out_name = f"result_{uid}.jpg"
    out_path = os.path.join(app.config['RESULT_FOLDER'], out_name)
    cv2.imwrite(out_path, result)

    # Safety score & DB
    score_info = scorer.score_event(dep_info)
    session_id = request.form.get('session_id', uid)
    if dep_info['status'] != 'ok':
        db.log_violation(session_id, dep_info['status'], dep_info['direction'],
                         dep_info['offset'], score_info['penalty'])

    stats.update({
        'processing_ms'    : elapsed,
        'mode'             : mode,
        'original'         : f"/static/uploads/{fname}",
        'result'           : f"/static/results/{out_name}",
        'departure_status' : dep_info['status'],
        'departure_message': dep_info['message'],
        'departure_offset' : dep_info['offset'],
        'safety_score'     : score_info['score'],
        'score_grade'      : score_info['grade'],
    })
    return jsonify(stats)


@app.route('/api/detect/video', methods=['POST'])
def detect_video():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    file = request.files['file']
    mode = request.form.get('mode', 'hybrid')
    if not allowed_file(file.filename, ALLOWED_VIDEO):
        return jsonify({'error': 'Invalid format'}), 400

    uid      = str(uuid.uuid4())[:8]
    fname    = f"{uid}_{secure_filename(file.filename)}"
    src_path = os.path.join(app.config['UPLOAD_FOLDER'], fname)
    file.save(src_path)

    out_name  = f"result_{uid}.mp4"
    out_path  = os.path.join(app.config['RESULT_FOLDER'], out_name)
    json_name = f"report_{uid}.json"
    json_path = os.path.join(app.config['RESULT_FOLDER'], json_name)

    cap   = cv2.VideoCapture(src_path)
    fps   = cap.get(cv2.CAP_PROP_FPS) or 30
    w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    departure.reset()
    scorer.reset()

    violations  = []
    frame_count = 0
    t0 = time.perf_counter()
    session_id  = uid

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        annotated, stats, averaged = _process(frame, mode)
        dep_info = departure.check(w, averaged)

        if dep_info['status'] != 'ok':
            _draw_departure_warning(annotated, dep_info)
            score_info = scorer.score_event(dep_info)
            db.log_violation(session_id, dep_info['status'],
                             dep_info['direction'], dep_info['offset'],
                             score_info['penalty'])
            violations.append({'frame': frame_count, **dep_info})

        _draw_hud(annotated, stats, frame_count, total, scorer.current_score)
        writer.write(annotated)
        frame_count += 1

    cap.release()
    writer.release()

    elapsed   = round(time.perf_counter() - t0, 2)
    final     = scorer.finalize()
    report    = {
        'session_id'     : session_id,
        'total_frames'   : frame_count,
        'processing_sec' : elapsed,
        'violations'     : violations,
        'violation_count': len(violations),
        'safety_score'   : final['score'],
        'grade'          : final['grade'],
        'result_video'   : f"/static/results/{out_name}",
    }
    with open(json_path, 'w') as f:
        json.dump(report, f, indent=2)

    db.save_report(session_id, len(violations), final['score'], final['grade'],
                   frame_count, elapsed)

    report['report_json'] = f"/static/results/{json_name}"
    return jsonify(report)


# ── Webcam Streaming ──────────────────────────────────────────────────────────

def _gen_frames(mode='hybrid'):
    global _cam_active, _cam_cap
    _cam_cap = cv2.VideoCapture(0)
    departure.reset()
    scorer.reset()
    session_id = str(uuid.uuid4())[:8]

    while _cam_active:
        ret, frame = _cam_cap.read()
        if not ret:
            break

        annotated, stats, averaged = _process(frame, mode)
        dep_info = departure.check(frame.shape[1], averaged)

        if dep_info['status'] != 'ok':
            _draw_departure_warning(annotated, dep_info)
            score_info = scorer.score_event(dep_info)
            db.log_violation(session_id, dep_info['status'],
                             dep_info['direction'], dep_info['offset'],
                             score_info['penalty'])

        _draw_hud(annotated, stats, 0, 0, scorer.current_score, live=True)

        _, buf = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
               + buf.tobytes() + b'\r\n')

    if _cam_cap:
        _cam_cap.release()


@app.route('/api/webcam/start', methods=['POST'])
def webcam_start():
    global _cam_active
    _cam_active = True
    return jsonify({'status': 'started'})


@app.route('/api/webcam/stop', methods=['POST'])
def webcam_stop():
    global _cam_active, _cam_cap
    _cam_active = False
    if _cam_cap:
        _cam_cap.release()
        _cam_cap = None
    return jsonify({'status': 'stopped'})


@app.route('/video_feed')
def video_feed():
    mode = request.args.get('mode', 'hybrid')
    return Response(_gen_frames(mode),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# ── Reports & Stats ───────────────────────────────────────────────────────────

@app.route('/api/reports/today', methods=['GET'])
def reports_today():
    data = db.get_today_summary()
    return jsonify(data)


@app.route('/api/reports/history', methods=['GET'])
def reports_history():
    rows = db.get_violation_history(limit=50)
    return jsonify(rows)


@app.route('/api/reports/all', methods=['GET'])
def reports_all():
    rows = db.get_all_reports()
    return jsonify(rows)


# ── Chatbot ───────────────────────────────────────────────────────────────────

@app.route('/api/chat', methods=['POST'])
def chat():
    body    = request.get_json() or {}
    message = body.get('message', '').strip()
    history = body.get('history', [])
    if not message:
        return jsonify({'error': 'Empty message'}), 400

    context = db.get_today_summary()
    reply   = chatbot.respond(message, context, history)
    return jsonify({'reply': reply})


# ── Demo ──────────────────────────────────────────────────────────────────────

@app.route('/api/demo', methods=['GET'])
def demo():
    image = _synthetic_road(480, 854)
    departure.reset()
    result, stats, averaged = _process(image, 'hybrid')
    dep_info = departure.check(image.shape[1], averaged)
    _draw_weather_badge(result, 'Clear Day')
    if dep_info['status'] != 'ok':
        _draw_departure_warning(result, dep_info)

    uid      = str(uuid.uuid4())[:8]
    out_name = f"demo_{uid}.jpg"
    cv2.imwrite(os.path.join(app.config['RESULT_FOLDER'], out_name), result)

    score_info = scorer.score_event(dep_info)
    stats.update({
        'mode'             : 'hybrid (demo)',
        'result'           : f"/static/results/{out_name}",
        'departure_status' : dep_info['status'],
        'departure_message': dep_info['message'],
        'safety_score'     : score_info['score'],
        'score_grade'      : score_info['grade'],
    })
    return jsonify(stats)


# ── Internal Helpers ──────────────────────────────────────────────────────────

def _process(image, mode):
    if mode == 'cnn':
        result, stats = segmenter.predict(image)
        return result, stats, None
    elif mode == 'traditional':
        return detector.process_frame(image)
    else:  # hybrid
        t_result, t_stats, averaged = detector.process_frame(image)
        c_result, c_stats           = segmenter.predict(image)
        fused = cv2.addWeighted(t_result, 0.65, c_result, 0.35, 0)
        t_stats['cnn_confidence'] = c_stats.get('confidence', 0)
        return fused, t_stats, averaged


def _draw_departure_warning(frame, dep_info):
    h, w    = frame.shape[:2]
    status  = dep_info.get('status', 'ok')
    message = dep_info.get('message', '')
    color   = (0, 0, 200) if status == 'danger' else (0, 100, 220)
    bh      = 54
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bh), (w, h), color, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    ts  = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.78, 2)[0]
    tx  = (w - ts[0]) // 2
    cv2.putText(frame, message, (tx, h - bh + 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA)


def _draw_weather_badge(frame, label):
    bx, by, bw, bh = 10, 58, 210, 34
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (20, 20, 40), -1)
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 200, 100), 1)
    cv2.putText(frame, label, (bx + 8, by + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 120), 1, cv2.LINE_AA)


def _draw_hud(frame, stats, idx, total, score, live=False):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 46), (8, 8, 25), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    cv2.putText(frame, 'AI LANE DETECTION SYSTEM',
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 200, 255), 2)

    label = 'LIVE' if live else f"Frame {idx+1}/{total}"
    cv2.putText(frame, label, (w - 160, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (180, 180, 180), 1)

    score_color = (0, 220, 100) if score >= 80 else (0, 165, 255) if score >= 60 else (0, 60, 220)
    cv2.putText(frame, f"Safety: {score:.0f}",
                (w - 160, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.54, score_color, 2)

    line = (f"L:{stats.get('left_angle', 0):.1f}  "
            f"R:{stats.get('right_angle', 0):.1f}  "
            f"Curv:{stats.get('curvature', '--')}")
    cv2.putText(frame, line, (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 150), 1)


def _synthetic_road(h, w):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (55, 55, 55)
    img[:h // 3, :] = (170, 120, 75)
    cv2.line(img, (w // 2 - 200, h), (w // 2 - 70, h // 3), (255, 255, 255), 8)
    cv2.line(img, (w // 2 + 200, h), (w // 2 + 70, h // 3), (255, 255, 255), 8)
    for i in range(0, 8):
        y1 = h - int((h - h // 3) * i / 8)
        y2 = h - int((h - h // 3) * (i + 0.45) / 8)
        xc = w // 2
        cv2.line(img, (xc - 3, y1), (xc - 3, y2), (255, 220, 0), 4)
    return img


if __name__ == '__main__':
    print("=" * 60)
    print("  AI Smart Lane Detection & Driver Assistance System")
    print("  http://localhost:5000")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
