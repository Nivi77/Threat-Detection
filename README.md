# FaceID — Real-Time Facial Biometric Recognition System

A real-time face recognition system built with **FaceNet (InceptionResnetV1)** and **MTCNN**, served through a **Flask web dashboard**. Supports webcam/RTSP stream recognition, face enrollment via webcam or image upload, and email alerting on detection.

---

## Features

- 🎯 **Real-time face recognition** from webcam or RTSP stream
- 📹 **Webcam enrollment** — auto-captures 20 frames and generates embeddings
- 🖼 **Image upload enrollment** — drag-and-drop face images for a person
- 🗂 **Dataset management** — view, re-process, or delete enrolled identities
- 📧 **Email alerts** — notifies on detection with configurable cooldown
- ⚡ **GPU accelerated** — CUDA support via PyTorch (falls back to CPU)
- 🌐 **Web dashboard** — clean browser UI, no CLI needed after launch

---

## Project Structure

```
project/
├── app.py                  # Flask web server & routes
├── addfaces.py             # CLI tool for dataset building & embedding generation
├── realtime_rtsp.py        # Standalone RTSP/webcam recognition script
├── model_loader.py         # Singleton model loader (MTCNN + FaceNet)
├── requirements.txt
├── templates/
│   └── index.html          # Web dashboard UI
└── dataset/
    ├── <person_name>/      # Raw face images per person
    │   └── img_0.jpg
    └── embeddings/
        ├── <name>.npy          # All embeddings for a person
        └── <name>_mean.npy     # Mean (averaged) embedding used for matching
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/faceid-recognition.git
cd faceid-recognition
```

### 2. Create a conda environment (recommended)

```bash
conda create -n facegpu python=3.10
conda activate facegpu
```

### 3. Install PyTorch with CUDA (for GPU support)

Visit [pytorch.org](https://pytorch.org/get-started/locally/) and select your CUDA version. Example for CUDA 11.8:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

For CPU only:

```bash
pip install torch torchvision torchaudio
```

### 4. Install remaining dependencies

```bash
pip install -r requirements.txt
```

---

## Configuration

Open `app.py` and update the email settings near the top:

```python
EMAIL_ENABLED = True
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
SENDER_EMAIL = "your_email@gmail.com"
SENDER_PASSWORD = "your_app_password"   # Use a Gmail App Password
RECEIVER_EMAIL = "alert_receiver@gmail.com"
```

> **Note:** For Gmail, enable 2FA and generate an [App Password](https://myaccount.google.com/apppasswords). Do not use your main Gmail password.

Set `EMAIL_ENABLED = False` to disable email alerts entirely.

---

## Usage

### Web Dashboard (recommended)

```bash
python app.py
```

Open your browser at `http://127.0.0.1:5000`

**Tabs:**
- **Recognition** — Enter `0` for webcam or a full `rtsp://...` URL, then click Start
- **Enroll** — Add new faces via webcam capture or image upload
- **Dataset** — View all enrolled identities, re-process embeddings, or delete entries

---

### CLI Tools (optional)

**Enroll via webcam or process a full image dataset:**

```bash
python addfaces.py
# 1 - Capture from webcam
# 2 - Process full dataset
```

**Standalone RTSP/webcam recognition (no browser):**

```bash
python realtime_rtsp.py
```

---

## How It Works

1. **Detection** — MTCNN detects and crops faces from each frame
2. **Embedding** — InceptionResnetV1 (pretrained on VGGFace2) converts each face crop into a 512-dimensional embedding vector
3. **Matching** — Cosine similarity is computed between the live embedding and stored mean embeddings; a match is declared above the configured threshold (`0.65` by default)
4. **Alerting** — On a match, an email is sent (with a cooldown to prevent spam)

---

## Tuning

| Parameter | Location | Default | Description |
|---|---|---|---|
| `SIMILARITY_THRESHOLD` | `app.py` / `realtime_rtsp.py` | `0.65` | Minimum cosine similarity to declare a match. Increase to reduce false positives. |
| `COOLDOWN_SECONDS` | `app.py` / `realtime_rtsp.py` | `120` | Seconds between repeated email alerts for the same person |
| Capture count | `app.py` | `20` | Number of webcam frames captured during enrollment |

---

## Requirements

- Python 3.9–3.11
- CUDA-capable GPU recommended (NVIDIA)
- Webcam or RTSP-compatible IP camera
- Gmail account with App Password (if email alerts enabled)

---

## License

MIT License. See `LICENSE` for details.
