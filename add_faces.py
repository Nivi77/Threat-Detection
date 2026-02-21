import cv2
import os
import numpy as np
import shutil
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

DATASET_DIR = "dataset"
EMBEDDINGS_DIR = os.path.join(DATASET_DIR, "embeddings")
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

# -------------------------
# DEVICE
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------
# LOAD FACENET
# -------------------------
from model_loader import get_models
mtcnn, resnet, device = get_models()

# -------------------------
# GPU WARMUP
# -------------------------
with torch.no_grad():
    dummy = torch.randn(1, 3, 160, 160).to(device)
    resnet(dummy)

# ------------------------------------------
# FACE DETECTION + CROPPING  (FIX: removed grayscale)
# ------------------------------------------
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

# ------------------------------------------
# GENERATE EMBEDDINGS FROM FOLDER
# ------------------------------------------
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

            # ✅ FIX: normalize embedding
            embedding = embedding / np.linalg.norm(embedding)

            embeddings.append(embedding)

    if len(embeddings) == 0:
        print("No valid faces found for embeddings.")
        return

    embeddings = np.array(embeddings)
    np.save(os.path.join(EMBEDDINGS_DIR, f"{person_name}.npy"), embeddings)

    print(f"Saved embeddings for {person_name}")

def generate_mean_embeddings():
    for file in os.listdir(EMBEDDINGS_DIR):
        if file.endswith(".npy") and not file.endswith("_mean.npy"):
            name = file.replace(".npy", "")
            embeddings = np.load(os.path.join(EMBEDDINGS_DIR, file))
            mean_embedding = np.mean(embeddings, axis=0)

            # ✅ FIX: normalize mean embedding
            mean_embedding = mean_embedding / np.linalg.norm(mean_embedding)

            np.save(os.path.join(EMBEDDINGS_DIR, f"{name}_mean.npy"), mean_embedding)

    print("Mean embeddings generated.")

# ------------------------------------------
# MANUAL IMAGE PIPELINE (FIX: removed grayscale + re-detect)
# ------------------------------------------
def process_existing_images(person_name):
    person_dir = os.path.join(DATASET_DIR, person_name)
    os.makedirs(person_dir, exist_ok=True)

    print(f"Put images inside: {person_dir}")
    input("Press ENTER after adding images...")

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

            # ✅ FIX: normalize embedding
            embedding = embedding / np.linalg.norm(embedding)

            embeddings.append(embedding)

    if len(embeddings) == 0:
        print("No valid faces found.")
        return

    embeddings = np.array(embeddings)
    mean_embedding = np.mean(embeddings, axis=0)

    # ✅ FIX: normalize mean embedding
    mean_embedding = mean_embedding / np.linalg.norm(mean_embedding)

    np.save(os.path.join(EMBEDDINGS_DIR, f"{person_name}_mean.npy"), mean_embedding)

    print(f"Saved embeddings for {person_name}")

# ------------------------------------------
# WEBCAM CAPTURE (UNCHANGED except normalization happens later)
# ------------------------------------------
def capture_from_webcam():
    cap = cv2.VideoCapture(0)
    count = 0
    saved_faces = []

    print("Capturing 20 face images...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        processed_face, location = process_face(frame)

        if location is not None:
            x1, y1, x2, y2 = location.astype(int)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            if processed_face is not None and count < 20:
                saved_faces.append(processed_face)
                count += 1
                print(f"Captured {count}/20")

        cv2.imshow("Webcam - Press Q to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        if count >= 20:
            break

    cap.release()
    cv2.destroyAllWindows()

    if count < 20:
        print("Not enough captures.")
        return

    person_name = input("Enter person's name: ").strip()
    person_dir = os.path.join(DATASET_DIR, person_name)

    if os.path.exists(person_dir):
        shutil.rmtree(person_dir)

    os.makedirs(person_dir)

    for i, face in enumerate(saved_faces):
        cv2.imwrite(os.path.join(person_dir, f"img_{i}.jpg"), face)

    generate_embeddings_for_person(person_name)
    generate_mean_embeddings()

def process_full_dataset():
    print("Processing entire dataset...")

    for person_name in os.listdir(DATASET_DIR):
        if person_name == "embeddings":
            continue

        person_dir = os.path.join(DATASET_DIR, person_name)
        if not os.path.isdir(person_dir):
            continue

        print(f"Processing {person_name}...")
        generate_embeddings_for_person(person_name)

    generate_mean_embeddings()
    print("Dataset processing complete.")

# ------------------------------------------
# MAIN MENU (UNCHANGED)
# ------------------------------------------
if __name__ == "__main__":
    print("1 - Capture from webcam")
    print("2 - Process full dataset")

    choice = input("Choose option: ")

    if choice == "1":
        capture_from_webcam()
    elif choice == "2":
        process_full_dataset()
    else:
        print("Invalid choice")
