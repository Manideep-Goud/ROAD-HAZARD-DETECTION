# road_classifier.py

import cv2

img = cv2.imread("road.jpg")

gray = cv2.cvtColor(
    img,
    cv2.COLOR_BGR2GRAY
)

blur = cv2.GaussianBlur(
    gray,
    (7,7),
    0
)

edges = cv2.Canny(
    blur,
    50,
    150
)

contours,_ = cv2.findContours(
    edges,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

road_status = 0

for cnt in contours:

    area = cv2.contourArea(cnt)

    if area > 1500:

        x,y,w,h = cv2.boundingRect(cnt)

        ratio = w / h

        if ratio > 3:

            road_status = 2

            cv2.putText(
                img,
                "Speed Breaker",
                (x,y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255,0,0),
                2
            )

        else:

            road_status = 1

            cv2.putText(
                img,
                "Pothole",
                (x,y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,0,255),
                2
            )

        cv2.rectangle(
            img,
            (x,y),
            (x+w,y+h),
            (0,255,0),
            2
        )

if road_status == 0:
    print("NORMAL ROAD")

elif road_status == 1:
    print("POTHOLE DETECTED")

elif road_status == 2:
    print("SPEED BREAKER DETECTED")

cv2.imshow("Road Analysis", img)

cv2.waitKey(0)
cv2.destroyAllWindows()