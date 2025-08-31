import numpy as np
import pandas as pd
import cv2
import tensorflow as tf
import os

# Load your trained model
model = tf.keras.models.load_model("CNNmodel.keras", compile=False)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
# Load test CSV
df = pd.read_csv("sign_mnist_test.csv")

# Set the path to your test images folder
img_folder = "C:\\Users\\Vaishnavi\\Downloads\\Sign-Language-Recognition-master\\Sign-Language-Recognition-master\\dataset\\test_set"

# Prepare test data
X_test = []
y_test = []

for idx, row in df.iterrows():
    img_path = os.path.join(img_folder, row["filename"])
    img = cv2.imread(img_path)
    if img is not None:
        img = cv2.resize(img, (28, 28)) 
        img = img.astype("float32") / 255.0
        if img.shape[-1] == 1 or len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        X_test.append(img)
        y_test.append(int(ord(row["label"].upper()) - ord('A')))  # If labels are A-Z

X_test = np.array(X_test)
y_test = np.array(y_test)

# One-hot encode labels if needed
y_test = tf.keras.utils.to_categorical(y_test, num_classes=36)  # 26 for A-Z, 36 for 0-9 + A-Z

# Evaluate model
loss, acc = model.evaluate(X_test, y_test)
print("Test accuracy:", acc)