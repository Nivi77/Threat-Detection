from flask import Flask, render_template, request, jsonify, Response, redirect, url_for
import cv2
import torch
import numpy as np
import os
import time
import threading
import shutil
import smtplib
import base64
from email.mime.text import MIMEText
from facenet_pytorch import MTCNN, InceptionResnetV1

app = Flask(__name__)

# -------------------------
# CONFIG
# -------------------------
DATASET_DIR = "dataset"
EMBEDDINGS_DIR = os.path.join(DATASET_DIR, "embeddings")
SIMILARITY_THRESHOLD = 0.65
COOLDOWN_SECONDS = 120

EMAIL_ENABLED = True
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
SENDER_EMAIL = "senderemail"
SENDER_PASSWORD = "app pw"
RECEIVER_EMAIL = "receiveremail"

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

# -------------------------
# LOAD MODELS
# -------------------------
from model_loader import get_models
mtcnn, resnet, device = get_models()

# -------------------------
# GPU WARMUP
# -------------------------
with torch.no_grad():
    dummy = torch.randn(1, 3, 160, 160).to(device)
    resnet(dummy)

# -------------------------
# LOAD EMBEDDINGS
# -------------------------
known_embeddings = {}

def reload_embeddings():
    global known_embeddings
    known_embeddings = {}
    for file in os.listdir(EMBEDDINGS_DIR):
        if file.endswith("_mean.npy"):
            name = file.replace("_mean.npy", "")
            emb = np.load(os.path.join(EMBEDDINGS_DIR, file))
            emb = emb / np.linalg.norm(emb)
            known_embeddings[name] = emb

reload_embeddings()

# -------------------------
# COSINE SIMILARITY
# -------------------------
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# -------------------------
# EMAIL
# -------------------------
last_seen = {}

def send_email(person):
    if not EMAIL_ENABLED:
        return
    msg = MIMEText(f"{person} detected.")
    msg['Subject'] = "Face Recognition Alert"
    msg['From'] = SENDER_EMAIL
    msg['To'] = RECEIVER_EMAIL
    with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.send_message(msg)

def trigger_notification(person):
    now = time.time()
    if person in last_seen:
        elapsed = now - last_seen[person]
        if elapsed < COOLDOWN_SECONDS:
            return
    last_seen[person] = now
    threading.Thread(target=send_email, args=(person,), daemon=True).start()

# -------------------------
# DECODE BASE64 FRAME (browser -> numpy BGR)
# -------------------------
def decode_frame(b64_data):
    if ',' in b64_data:
        b64_data = b64_data.split(',')[1]
    img_bytes = base64.b64decode(b64_data)
    arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return frame

# -------------------------
# FACE DETECTION + CROPPING
# -------------------------
def process_face(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    boxes, _ = mtcnn.detect(rgb)
    if boxes is None:
        return None, None
    x1, y1, x2, y2 = boxes[0].astype(int)
    face_crop = frame[y1:y2, x1:x2]
    if face_crop.size == 0:
        return None, None
    return face_crop, boxes[0]

# -------------------------
# GENERATE EMBEDDINGS
# -------------------------
def generate_embeddings_for_person(person_name):
    person_dir = os.path.join(DATASET_DIR, person_name)
    embeddings = []
    for img_name in os.listdir(person_dir):
        img_path = os.path.join(person_dir, img_name)
        frame = cv2.imread(img_path)
        if frame is None:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face = mtcnn(rgb)
        if face is not None:
            if face.ndimension() == 3:
                face = face.unsqueeze(0)
            embedding = resnet(face.to(device))
            embedding = embedding.detach().cpu().numpy()[0]
            embedding = embedding / np.linalg.norm(embedding)
            embeddings.append(embedding)
    if len(embeddings) == 0:
        return False
    embeddings = np.array(embeddings)
    np.save(os.path.join(EMBEDDINGS_DIR, f"{person_name}.npy"), embeddings)
    return True

def generate_mean_embeddings():
    for file in os.listdir(EMBEDDINGS_DIR):
        if file.endswith(".npy") and not file.endswith("_mean.npy"):
            name = file.replace(".npy", "")
            embeddings = np.load(os.path.join(EMBEDDINGS_DIR, file))
            mean_embedding = np.mean(embeddings, axis=0)
            mean_embedding = mean_embedding / np.linalg.norm(mean_embedding)
            np.save(os.path.join(EMBEDDINGS_DIR, f"{name}_mean.npy"), mean_embedding)

# -------------------------
# WEBCAM CAPTURE STATE
# (browser sends frames via POST — no server-side camera)
# -------------------------
capture_state = {
    "active": False,
    "count": 0,
    "faces": [],
}

# -------------------------
# REALTIME RECOGNITION STATE
# (browser sends frames via POST — no server-side camera)
# -------------------------
recognition_state = {
    "active": False,
    "detections": [],
}

# -------------------------
# ROUTES
# -------------------------

@app.route('/')
def index1():
    people = []
    for entry in os.listdir(DATASET_DIR):
        if entry == "embeddings":
            continue
        full_path = os.path.join(DATASET_DIR, entry)
        if os.path.isdir(full_path):
            count = len([f for f in os.listdir(full_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            has_embedding = os.path.exists(os.path.join(EMBEDDINGS_DIR, f"{entry}_mean.npy"))
            people.append({"name": entry, "image_count": count, "has_embedding": has_embedding})
    return render_template('index1.html', people=people, known_identities=list(known_embeddings.keys()))

# --- Webcam Capture (browser-side camera) ---

@app.route('/capture/start', methods=['POST'])
def capture_start():
    if capture_state["active"]:
        return jsonify({"error": "Capture already running"}), 400
    capture_state["active"] = True
    capture_state["count"] = 0
    capture_state["faces"] = []
    return jsonify({"status": "started"})

@app.route('/capture/frame', methods=['POST'])
def capture_frame():
    """Receive a single base64 frame from the browser, detect face, store crop."""
    if not capture_state["active"]:
        return jsonify({"error": "Capture not active"}), 400
    if capture_state["count"] >= 20:
        return jsonify({"count": capture_state["count"], "done": True})

    data = request.get_json()
    frame = decode_frame(data.get("frame", ""))
    if frame is None:
        return jsonify({"error": "Invalid frame"}), 400

    face_crop, location = process_face(frame)

    annotated = frame.copy()
    face_detected = False
    if location is not None and face_crop is not None:
        x1, y1, x2, y2 = location.astype(int)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        capture_state["faces"].append(face_crop)
        capture_state["count"] += 1
        face_detected = True

    _, jpeg = cv2.imencode('.jpg', annotated)
    annotated_b64 = base64.b64encode(jpeg.tobytes()).decode('utf-8')

    done = capture_state["count"] >= 20
    if done:
        capture_state["active"] = False

    return jsonify({
        "count": capture_state["count"],
        "done": done,
        "face_detected": face_detected,
        "annotated": "data:image/jpeg;base64," + annotated_b64
    })

@app.route('/capture/status')
def capture_status():
    return jsonify({
        "active": capture_state["active"],
        "count": capture_state["count"],
        "done": capture_state["count"] >= 20
    })

@app.route('/capture/save', methods=['POST'])
def capture_save():
    person_name = request.json.get("name", "").strip()
    if not person_name:
        return jsonify({"error": "Name required"}), 400
    if len(capture_state["faces"]) < 20:
        return jsonify({"error": "Not enough captures yet"}), 400

    person_dir = os.path.join(DATASET_DIR, person_name)
    if os.path.exists(person_dir):
        shutil.rmtree(person_dir)
    os.makedirs(person_dir)

    for i, face in enumerate(capture_state["faces"]):
        cv2.imwrite(os.path.join(person_dir, f"img_{i}.jpg"), face)

    success = generate_embeddings_for_person(person_name)
    if success:
        generate_mean_embeddings()
        reload_embeddings()
        return jsonify({"status": "saved", "name": person_name})
    return jsonify({"error": "No valid faces found in captures"}), 400

# --- Upload Images ---

@app.route('/upload', methods=['POST'])
def upload_images():
    person_name = request.form.get("name", "").strip()
    files = request.files.getlist("images")
    if not person_name:
        return jsonify({"error": "Name required"}), 400
    if not files:
        return jsonify({"error": "No images uploaded"}), 400

    person_dir = os.path.join(DATASET_DIR, person_name)
    os.makedirs(person_dir, exist_ok=True)

    for f in files:
        if f.filename:
            f.save(os.path.join(person_dir, f.filename))

    success = generate_embeddings_for_person(person_name)
    if success:
        generate_mean_embeddings()
        reload_embeddings()
        return jsonify({"status": "saved", "name": person_name})
    return jsonify({"error": "No valid faces found in uploaded images"}), 400

# --- Delete Person ---

@app.route('/person/<n>/delete', methods=['POST'])
def delete_person(n):
    name = n
    person_dir = os.path.join(DATASET_DIR, name)
    if os.path.exists(person_dir):
        shutil.rmtree(person_dir)
    for suffix in [".npy", "_mean.npy"]:
        f = os.path.join(EMBEDDINGS_DIR, f"{name}{suffix}")
        if os.path.exists(f):
            os.remove(f)
    reload_embeddings()
    return jsonify({"status": "deleted"})

# --- Process Full Dataset ---

@app.route('/dataset/process', methods=['POST'])
def process_dataset():
    for person_name in os.listdir(DATASET_DIR):
        if person_name == "embeddings":
            continue
        person_dir = os.path.join(DATASET_DIR, person_name)
        if not os.path.isdir(person_dir):
            continue
        generate_embeddings_for_person(person_name)
    generate_mean_embeddings()
    reload_embeddings()
    return jsonify({"status": "processed", "identities": list(known_embeddings.keys())})

# --- Realtime Recognition (browser-side camera) ---

@app.route('/recognition/start', methods=['POST'])
def recognition_start():
    if recognition_state["active"]:
        return jsonify({"error": "Recognition already running"}), 400
    recognition_state["active"] = True
    recognition_state["detections"] = []
    return jsonify({"status": "started"})

@app.route('/recognition/stop', methods=['POST'])
def recognition_stop():
    recognition_state["active"] = False
    return jsonify({"status": "stopped"})

@app.route('/recognition/frame', methods=['POST'])
def recognition_frame():
    """Receive a single base64 frame from browser, run recognition, return annotated frame + detections."""
    if not recognition_state["active"]:
        return jsonify({"error": "Recognition not active"}), 400

    data = request.get_json()
    frame = decode_frame(data.get("frame", ""))
    if frame is None:
        return jsonify({"error": "Invalid frame"}), 400

    frame = cv2.resize(frame, (640, 480))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    boxes, _ = mtcnn.detect(rgb)
    detections = []

    if boxes is not None:
        faces = mtcnn(rgb)
        if faces is not None:
            for i, face in enumerate(faces):
                embedding = resnet(face.unsqueeze(0).to(device))
                embedding = embedding.detach().cpu().numpy()[0]
                embedding = embedding / np.linalg.norm(embedding)

                best_name = "Unknown"
                best_score = 0
                for name, known_emb in known_embeddings.items():
                    score = cosine_similarity(embedding, known_emb)
                    if score > best_score:
                        best_score = score
                        best_name = name

                x1, y1, x2, y2 = boxes[i].astype(int)

                if best_score > SIMILARITY_THRESHOLD:
                    color = (0, 0, 255)
                    label = f"{best_name} ({best_score:.2f})"
                    trigger_notification(best_name)
                    detections.append({"name": best_name, "score": float(best_score)})
                else:
                    color = (0, 255, 0)
                    label = "Unknown"
                    detections.append({"name": "Unknown", "score": float(best_score)})

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    recognition_state["detections"] = detections

    _, jpeg = cv2.imencode('.jpg', frame)
    annotated_b64 = base64.b64encode(jpeg.tobytes()).decode('utf-8')

    return jsonify({
        "detections": detections,
        "annotated": "data:image/jpeg;base64," + annotated_b64
    })

@app.route('/recognition/detections')
def recognition_detections():
    return jsonify({
        "active": recognition_state["active"],
        "detections": recognition_state["detections"]
    })

# -------------------------
# RUN
# -------------------------
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
