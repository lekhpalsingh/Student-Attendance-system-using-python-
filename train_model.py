import cv2
import os
import numpy as np

DATASET_DIR = "dataset"
MODEL_PATH = "trained_model.yml"


def train():
    if not os.path.exists(DATASET_DIR) or len(os.listdir(DATASET_DIR)) == 0:
        print("No enrolled faces found. Run enroll.py first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()

    faces = []
    labels = []

    for filename in os.listdir(DATASET_DIR):
        if not filename.endswith(".jpg"):
            continue

        face_id = int(filename.split(".")[0])  # filename is "{face_id}.jpg"

        img_path = os.path.join(DATASET_DIR, filename)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            print(f"Skipping unreadable file: {filename}")
            continue

        faces.append(img)
        labels.append(face_id)

    if len(faces) == 0:
        print("No valid training images found.")
        return

    recognizer.train(faces, np.array(labels))
    recognizer.save(MODEL_PATH)

    print(f"Training complete. Trained on {len(faces)} face(s).")
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train()