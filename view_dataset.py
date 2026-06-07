# view_dataset.py

import cv2
import os
import random

folder = "datasets/train/Pothole"

images = os.listdir(folder)

img_name = random.choice(images)

img_path = os.path.join(folder, img_name)

img = cv2.imread(img_path)

print("Showing:", img_name)

cv2.imshow("Pothole Sample", img)

cv2.waitKey(0)
cv2.destroyAllWindows()