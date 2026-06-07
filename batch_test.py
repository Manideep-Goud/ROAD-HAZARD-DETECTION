import cv2
import joblib
import os

model = joblib.load("road_model.pkl")

folder = "datasets/test"

for file in os.listdir(folder):

    path = os.path.join(folder, file)

    img = cv2.imread(path)

    if img is None:
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    features = gray.flatten()

    prediction = model.predict([features])[0]

    print(file, "->", prediction)
    