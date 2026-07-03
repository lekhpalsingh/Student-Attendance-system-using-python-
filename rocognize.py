import cv2
import os
from datetime import datetime
from database import create_db, get_student, log_detection

MODEL_PATH = "trained_model.yml"

# LBPH confidence is a DISTANCE — lower means MORE confident (opposite of percentage).
# 0 = perfect match, higher = worse match. Anything above this is treated as "Unknown".
CONFIDENCE_THRESHOLD = 70

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def run():
    if not os.path.exists(MODEL_PATH):
        print("No trained model found. Run enroll.py then train_model.py first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    cap = cv2.VideoCapture(0)
    print("Camera ON — Press S to log current match, Q to quit")

    last_match_face_id = None  # used only for the "S to log" convenience

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5
        )

        last_match_face_id = None  # reset each frame; only set if a known face is found

        for (x, y, w, h) in faces:
            face_crop = gray[y:y + h, x:x + w]
            face_crop = cv2.resize(face_crop, (200, 200))

            face_id, confidence = recognizer.predict(face_crop)

            if confidence < CONFIDENCE_THRESHOLD:
                student = get_student(face_id)

                if student:
                    _, name, roll_no, class_name, photo_path, enrolled_on = student

                    display_text = f"{name} | Roll: {roll_no} | {class_name}"
                    color = (0, 255, 0)

                    last_match_face_id = (face_id, name, confidence)
                else:
                    display_text = "Unknown (no record)"
                    color = (0, 0, 255)
            else:
                display_text = "Unknown"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            cv2.putText(
                frame,
                display_text,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            cv2.putText(
                frame,
                f"conf:{confidence:.0f}",
                (x, y + h + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1
            )

        cv2.putText(
            frame,
            f"Faces: {len(faces)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 0, 0),
            2
        )

        cv2.imshow("Face Recognition", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):
            if last_match_face_id:
                face_id, name, confidence = last_match_face_id
                now = datetime.now()

                log_detection(
                    face_id=face_id,
                    name=name,
                    date=now.strftime("%Y-%m-%d"),
                    time=now.strftime("%H:%M:%S"),
                    confidence=float(confidence)
                )

                print(f"Logged: {name} at {now.strftime('%H:%M:%S')}")
            else:
                print("No recognized student in frame right now.")

        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    create_db()
    run()