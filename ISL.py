import cv2  
import numpy as np 
import os

base_folder = r'C:\Users\Vaishnavi\Downloads\Sign-Language-Recognition-master\Sign-Language-Recognition-master\dataset\test_set'

# Loop through each class folder (A, B, C, ...)
for class_folder in os.listdir(base_folder):
    class_path = os.path.join(base_folder, class_folder)
    if not os.path.isdir(class_path):
        continue
    # Loop through each image in the class folder
    for filename in os.listdir(class_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            img_path = os.path.join(class_path, filename)
            cap = cv2.imread(img_path)
            if cap is None:
                print(f"Could not read {img_path}")
                continue

            retval, threshold = cv2.threshold(cv2.cvtColor(cap, cv2.COLOR_BGR2GRAY), 100, 255, cv2.THRESH_BINARY)
            cv2.imshow('threshold', threshold)  

            edges = cv2.Canny(threshold, 100, 200)
            cv2.imshow('Edges', edges)

            lower = np.array([0, 48, 80], dtype="uint8")
            upper = np.array([20, 255, 255], dtype="uint8")

            converted = cv2.cvtColor(cap, cv2.COLOR_BGR2HSV)
            skinMask = cv2.inRange(converted, lower, upper)

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
            img_erosion = cv2.erode(cap, kernel, iterations=1)
            img_dilation = cv2.dilate(cap, kernel, iterations=1)

            cv2.imshow('Input', cap)
            cv2.imshow('Erosion', img_erosion)
            cv2.imshow('Dilation', img_dilation)

            print(f"Showing results for: {class_folder}/{filename}")
            key = cv2.waitKey(1000)  # Show each image for 1 second
            if key == 27:  # Press Esc to exit early
                cv2.destroyAllWindows()
                exit()

cv2.destroyAllWindows()