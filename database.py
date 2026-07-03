import sqlite3

DB_NAME = "students.db"


def create_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    # One row per enrolled student – their face ID links to face
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            face_id     INTEGER PRIMARY KEY,
            name        TEXT NOT NULL,
            roll_no     TEXT,
            class_name  TEXT,
            photo_path  TEXT,
            enrolled_on TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            face_id INTEGER,
            name TEXT,
            date TEXT,
            time TEXT,
            confidence REAL,
            FOREIGN KEY (face_id) REFERENCES students (face_id)
        )
    """)

    conn.commit()
    conn.close()
    print("Database ready: students.db")


def add_student(face_id, name, roll_no, class_name, photo_path, enrolled_on):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT OR REPLACE INTO students
        (face_id, name, roll_no, class_name, photo_path, enrolled_on)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (face_id, name, roll_no, class_name, photo_path, enrolled_on))

    conn.commit()
    conn.close()


def get_student(face_id):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM students WHERE face_id = ?",
        (face_id,)
    )

    row = cursor.fetchone()
    conn.close()

    return row
    # (face_id, name, roll_no, class_name, photo_path, enrolled_on) or None


def log_detection(face_id, name, date, time, confidence):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO detections
        (face_id, name, date, time, confidence)
        VALUES (?, ?, ?, ?, ?)
    """, (face_id, name, date, time, confidence))

    conn.commit()
    conn.close()


def view_all_students():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM students")
    rows = cursor.fetchall()

    conn.close()
    return rows


def view_all_detections():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM detections ORDER BY id DESC"
    )

    rows = cursor.fetchall()
    conn.close()

    return rows


if __name__ == "__main__":
    create_db()


    

    