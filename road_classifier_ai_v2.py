# road_classifier_ai_v2.py

import os
import cv2
import numpy as np

from skimage.feature import hog

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

X = []
y = []

for label, folder in enumerate([
    "datasets/train/Normal",
    "datasets/train/Pothole"
]):

    for file in os.listdir(folder):

        img = cv2.imread(os.path.join(folder, file))

        if img is None:
            continue

        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

        features = hog(
            gray,
            pixels_per_cell=(8,8),
            cells_per_block=(2,2)
        )

        X.append(features)
        y.append(label)

X = np.array(X)
y = np.array(y)

print("Images:", len(X))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = SVC(kernel="linear")

print("Training...")
model.fit(X_train, y_train)

pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    pred
)

print("Accuracy =", round(
    accuracy*100,
    2
), "%")