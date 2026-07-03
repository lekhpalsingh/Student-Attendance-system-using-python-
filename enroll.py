import cv2
import os
import sys
from datetime import datetime
from database import create_db, add_student, view_all_students

DATASET_DIR = "dataset"
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def get_next_face_id():
    """face_id is just count of existing students + 1"""
    students = view_all_students()
    if not students:
        return 1
    return max(s[0] for s in students) + 1


def enroll_from_photo(photo_path, name, roll_no, class_name):

    img = cv2.imread(photo_path)
    if img is None:
        print(f"Could not read image (corrupt or unsupported format): {photo_path}")
        return False

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    if len(faces) == 0:
        print("No face detected in this photo. Try a clearer, front-facing photo.")
        return False

    if len(faces) > 1:
        print(
            f"Found {len(faces)} faces in this photo – please use a photo with only one person."
        )
        return False

    (x, y, w, h) = faces[0]
    face_crop = gray[y:y + h, x:x + w]
    face_crop = cv2.resize(face_crop, (200, 200))  # consistent size for training

    os.makedirs(DATASET_DIR, exist_ok=True)
    face_id = get_next_face_id()

    # LBPH needs the face id encoded as an integer label
    save_path = os.path.join(DATASET_DIR, f"{face_id}.jpg")
    cv2.imwrite(save_path, face_crop)

    add_student(
        face_id=face_id,
        name=name,
        roll_no=roll_no,
        class_name=class_name,
        photo_path=save_path,
        enrolled_on=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

    print(
        f"Enrolled: {name} (face_id={face_id}, roll_no={roll_no}, class={class_name})"
    )
    print(f"Face image saved to: {save_path}")
    print("Remember to run train_model.py again after enrolling new students.")

    return True


def enroll_multiple_photos(
    photo_path,
    name,
    roll_no,
    class_name,
    num_extra_crops=0
):
    """
    Optional: if you want better accuracy, you can pass the SAME student's
    photo multiple times (or different angles) and they'll all be saved
    under the same face_id for richer training data. Call enroll_from_photo
    again with a different photo and the SAME name to add more samples —
    just be aware this current simple version assigns a NEW face_id each call.
    For multi-photo-per-student, see the note in the README section below.
    """
    pass


if __name__ == "__main__":
    create_db()

    if len(sys.argv) == 5:
        # Allow command-line usage:
        # python enroll.py photo.jpg "Name" "Roll" "Class"
        photo_path, name, roll_no, class_name = sys.argv[1:5]
    else:
        print("=== Student Enrollment ===")
        photo_path = input("Path to student's photo: ").strip()
        name = input("Student name: ").strip()
        roll_no = input("Roll number: ").strip()
        class_name = input("Class/Section: ").strip()

    enroll_from_photo(photo_path, name, roll_no, class_name)
    