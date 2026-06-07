import cv2
import joblib
import os

model = joblib.load("road_model.pkl")

correct = 0
total = 0

for file in os.listdir("datasets/test"):

    path = os.path.join("datasets/test", file)

    img = cv2.imread(path)

    if img is None:
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    features = gray.flatten()

    prediction = model.predict([features])[0]

    if file.startswith("normal"):
        actual = 0
    else:
        actual = 1

    if prediction == actual:
        correct += 1

    total += 1

print("Correct:", correct)
print("Total:", total)
print("Accuracy:", round(correct/total*100, 2), "%")