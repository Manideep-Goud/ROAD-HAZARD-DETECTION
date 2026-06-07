# road_classifier_ai.py

import os
import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

X = []
y = []

print("Loading Normal Images...")

normal_path = "datasets/train/Normal"

for file in os.listdir(normal_path)[:100]:

    img = cv2.imread(os.path.join(normal_path, file))

    if img is not None:

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        X.append(gray.flatten())

        y.append(0)

print("Loading Pothole Images...")

pothole_path = "datasets/train/Pothole"

for file in os.listdir(pothole_path)[:100]:

    img = cv2.imread(os.path.join(pothole_path, file))

    if img is not None:

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        X.append(gray.flatten())

        y.append(1)

X = np.array(X)
y = np.array(y)

print("Images Loaded:", len(X))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Model...")

model = KNeighborsClassifier(n_neighbors=3)

model.fit(X_train, y_train)

print("Predicting...")

pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)

print("\nAccuracy =", round(accuracy * 100, 2), "%")
import joblib

joblib.dump(model, "road_model.pkl")

print("Model Saved!")
import joblib

joblib.dump(model, "road_model.pkl")

print("Model Saved Successfully!")
import joblib
import os

model_path = r"C:\Users\DELL\Desktop\NeuroDrive\road_model.pkl"

joblib.dump(model, model_path)

print("Saved model to:")
print(model_path)
print("Exists:", os.path.exists(model_path))
import os
import joblib

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/road_model.pkl")

print("MODEL SAVED")
print(os.path.abspath("models/road_model.pkl"))