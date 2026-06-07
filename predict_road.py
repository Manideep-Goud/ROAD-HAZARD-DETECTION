import cv2
import joblib

model = joblib.load("models/road_model.pkl")

image_path = "datasets/test/normal4.jpg"

img = cv2.imread(image_path)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

features = gray.flatten()

prediction = model.predict([features])[0]

print(prediction)