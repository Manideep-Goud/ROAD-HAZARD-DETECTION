# dataset_checker.py

import os

for category in ["Normal", "Pothole"]:

    path = f"datasets/train/{category}"

    files = os.listdir(path)

    print(category, len(files))
    