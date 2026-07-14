import cv2
import face_recognition
import os
import sqlite3
import pandas as pd
from datetime import datetime

# -----------------------------
# Database Setup
# -----------------------------
conn = sqlite3.connect("attendance.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS attendance(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_name TEXT,
    date TEXT,
    time TEXT
)
""")

conn.commit()

# -----------------------------
# Load Known Faces
# -----------------------------
path = "students"

knownEncodings = []
studentNames = []

os.makedirs(path, exist_ok=True)

for file in sorted(os.listdir(path)):
    if not file.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    img_path = os.path.join(path, file)
    img = cv2.imread(img_path)

    if img is None:
        print(f"Warning: failed to load image: {img_path}")
        continue

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb)

    if len(encodings) == 0:
        print(f"Warning: no face found in image: {img_path}")
        continue

    knownEncodings.append(encodings[0])
    studentNames.append(os.path.splitext(file)[0])

if len(knownEncodings) == 0:
    print("Error: No known face encodings were loaded.")
    print("Place valid student images in the 'students' directory and rerun.")
    conn.close()
    raise SystemExit(1)

print("Students Loaded:", studentNames)
print("Face Encoding Completed")


# -----------------------------
# Mark Attendance
# -----------------------------
def mark_attendance(name):

    today = datetime.now().strftime("%Y-%m-%d")
    current_time = datetime.now().strftime("%H:%M:%S")

    cursor.execute("""
    SELECT * FROM attendance
    WHERE student_name=? AND date=?
    """, (name, today))

    result = cursor.fetchone()

    if result is None:

        cursor.execute("""
        INSERT INTO attendance(student_name,date,time)
        VALUES(?,?,?)
        """, (name, today, current_time))

        conn.commit()

        print(name, "Attendance Marked")

    else:

        print(name, "Already Present")


def export_attendance_report(csv_path="attendance_report.csv"):
    try:
        df = pd.read_sql_query("SELECT * FROM attendance", conn)
        df.to_csv(csv_path, index=False)
        print(f"Attendance Report Saved to {csv_path}")
    except Exception as e:
        print("Error exporting attendance:", e)


# -----------------------------
# Start Webcam
# -----------------------------
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not open webcam. Please check your camera connection.")
    conn.close()
    raise SystemExit(1)

while True:

    success, frame = camera.read()

    if not success or frame is None:
        print("Warning: Failed to read frame from webcam.")
        break

    small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)

    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    faces = face_recognition.face_locations(rgb)

    encodings = face_recognition.face_encodings(rgb, faces)

    for encodeFace, faceLoc in zip(encodings, faces):

        matches = face_recognition.compare_faces(
            knownEncodings,
            encodeFace
        )

        distances = face_recognition.face_distance(
            knownEncodings,
            encodeFace
        )

        if len(distances) == 0:
            continue

        bestMatch = distances.argmin()

        if matches[bestMatch]:

            name = studentNames[bestMatch].upper()

            y1, x2, y2, x1 = faceLoc

            y1 *= 4
            x2 *= 4
            y2 *= 4
            x1 *= 4

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.rectangle(
                frame,
                (x1, y2 - 35),
                (x2, y2),
                (0, 255, 0),
                cv2.FILLED
            )

            cv2.putText(
                frame,
                name,
                (x1 + 6, y2 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            mark_attendance(name)

    cv2.imshow("AI Attendance System", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('e'):
        export_attendance_report()

camera.release()

cv2.destroyAllWindows()

conn.close()

# -----------------------------
# Export Attendance
# -----------------------------
conn = sqlite3.connect("attendance.db")

df = pd.read_sql_query(
    "SELECT * FROM attendance",
    conn
)

df.to_csv("attendance_report.csv", index=False)

print("Attendance Report Saved")

conn.close()