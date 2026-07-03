# ============================================================
# view_data.py
#
# Helper script to print all enrolled students and all detection log
#
# Usage:
#     python view_data.py
# ============================================================

from database import view_all_students, view_all_detections

print("\n--- Enrolled Students ---")
students = view_all_students()

if not students:
    print("(none enrolled yet)")
else:
    for s in students:
        face_id, name, roll_no, class_name, photo_path, enrolled_on = s

        print(
            f"ID:{face_id} | {name} | Roll:{roll_no} | "
            f"{class_name} | Enrolled:{enrolled_on}"
        )

print("\n--- Detection Log ---")
detections = view_all_detections()

if not detections:
    print("(no detections logged yet)")
else:
    for d in detections:
        det_id, face_id, name, date, time, confidence = d

        print(
            f"#{det_id} | {name} (face_id={face_id}) | "
            f"{date} {time} | confidence:{confidence}"
        )