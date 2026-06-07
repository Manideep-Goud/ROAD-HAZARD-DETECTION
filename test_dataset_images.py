# test_dataset_images.py

import cv2
import os
import random

folder = "datasets/train/Pothole"

images = os.listdir(folder)

print("Images found:", len(images))

image_name = random.choice(images)

image_path = os.path.join(folder, image_name)

print("Selected:", image_name)

img = cv2.imread(image_path)

if img is None:
    print("Image loading failed")
else:
    print("Image loaded successfully")
    print("Shape:", img.shape)

    cv2.imshow("Pothole", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()