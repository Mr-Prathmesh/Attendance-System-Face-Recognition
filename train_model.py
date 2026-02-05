import cv2
import os
import numpy as np

dataset = "dataset"
labels = {}
label_id = 0
faces = []
face_labels = []

for person in os.listdir(dataset):
    person_path = os.path.join(dataset, person)
    if not os.path.isdir(person_path):
        continue

    labels[label_id] = person

    for img in os.listdir(person_path):
        img_path = os.path.join(person_path, img)
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        image = cv2.resize(image, (200,200))

        faces.append(image)
        face_labels.append(label_id)

    label_id += 1

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(face_labels))
recognizer.save("face_model.xml")

np.save("labels.npy", labels)

print("Model trained successfully!")
