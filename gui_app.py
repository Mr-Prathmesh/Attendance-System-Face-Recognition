import tkinter as tk
from tkinter import messagebox
import cv2
import numpy as np
import datetime

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("face_model.xml")
labels = np.load("labels.npy", allow_pickle=True).item()
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

cap = None
marked = set()

def mark_attendance(name):
    with open("attendance.csv", "a") as f:
        time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"{name},{time}\n")

def start_camera():
    global cap
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x,y,w,h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200,200))
            id_, conf = recognizer.predict(face)

            if conf < 70:
                name = labels[id_]
                if name not in marked:
                    mark_attendance(name)
                    marked.add(name)
            else:
                name = "Unknown"

            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
            cv2.putText(frame,name,(x,y-10),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)

        cv2.imshow("Attendance System", frame)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

root = tk.Tk()
root.title("Face Attendance System")

tk.Button(root, text="Start Attendance", command=start_camera, width=20).pack(pady=20)
tk.Button(root, text="Exit", command=root.quit, width=20).pack(pady=10)

root.mainloop()
