import cv2
import joblib

model = joblib.load("models/road_model.pkl")

cam = cv2.VideoCapture(0)

last_prediction = None

while True:

    ret, frame = cam.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    resized = cv2.resize(gray, (64, 64))

    features = resized.flatten()

    prediction = model.predict([features])[0]

    if prediction != last_prediction:
        print("Prediction:", prediction)
        last_prediction = prediction

    cv2.putText(
        frame,
        f"Prediction: {prediction}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Road Camera", frame)

    if cv2.waitKey(1) == 27:
        break

cam.release()
cv2.destroyAllWindows()