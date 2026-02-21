import cv2
import torch
import numpy as np
import os
import time
import threading
import smtplib
from email.mime.text import MIMEText
from facenet_pytorch import MTCNN, InceptionResnetV1

# -------------------------
# CONFIG
# -------------------------
RTSP_URL = 0
EMBEDDINGS_DIR = "dataset/embeddings"
SIMILARITY_THRESHOLD = 0.65
COOLDOWN_SECONDS = 120

# Email config
EMAIL_ENABLED = True
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
SENDER_EMAIL = "senderemail"
SENDER_PASSWORD = "app pw"
RECEIVER_EMAIL = "receiveremail"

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
for file in os.listdir(EMBEDDINGS_DIR):
    if file.endswith("_mean.npy"):
        name = file.replace("_mean.npy", "")
        emb = np.load(os.path.join(EMBEDDINGS_DIR, file))
        emb = emb / np.linalg.norm(emb)  # ✅ normalize loaded embedding
        known_embeddings[name] = emb

print("Loaded identities:", list(known_embeddings.keys()))

# -------------------------
# COSINE SIMILARITY
# -------------------------
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# -------------------------
# EMAIL THREAD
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

    threading.Thread(
        target=send_email,
        args=(person,),
        daemon=True
    ).start()

# -------------------------
# RTSP STREAM
# -------------------------
cap = cv2.VideoCapture(RTSP_URL)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    boxes, _ = mtcnn.detect(rgb)

    if boxes is not None:
        faces = mtcnn(rgb)

        if faces is not None:
            for i, face in enumerate(faces):
                embedding = resnet(face.unsqueeze(0).to(device))
                embedding = embedding.detach().cpu().numpy()[0]

                # ✅ normalize realtime embedding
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
                else:
                    color = (0, 255, 0)
                    label = "Unknown"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("RTSP Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
