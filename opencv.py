import cv2
import numpy as np
import pickle
import tensorflow as tf
import mediapipe as mp

# Load Hand Histogram
with open("hist", "rb") as f:
    hist = pickle.load(f)

# Load Model
model = tf.keras.models.load_model("CNNmodel.keras", compile=False)

# Define Class Labels
class_labels = {0: '0', 1: '1', 2: '2', 3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
                10: 'A', 11: 'B', 12: 'C', 13: 'D', 14: 'E', 15: 'F', 16: 'G', 17: 'H', 18: 'I', 19: 'J',
                20: 'K', 21: 'L', 22: 'M', 23: 'N', 24: 'O', 25: 'P', 26: 'Q', 27: 'R', 28: 'S', 29: 'T',
                30: 'U', 31: 'V', 32: 'W', 33: 'X', 34: 'Y', 35: 'Z'}

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.6)
mp_draw = mp.solutions.drawing_utils

# Start Camera
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect Hands
    results = hands.process(rgb_frame)
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Get bounding box
            h, w, _ = frame.shape
            x_min = w
            y_min = h
            x_max = 0
            y_max = 0

            for lm in hand_landmarks.landmark:
                x, y = int(lm.x * w), int(lm.y * h)
                x_min = min(x, x_min)
                y_min = min(y, y_min)
                x_max = max(x, x_max)
                y_max = max(y, y_max)

            # Extract Hand Region
            hand_img = frame[y_min:y_max, x_min:x_max]

            if hand_img.size > 0:
                hand_img = cv2.resize(hand_img, (28, 28))
                hand_img = cv2.cvtColor(hand_img, cv2.COLOR_BGR2GRAY)      # Convert to grayscale
                cv2.imshow("Hand Crop", hand_img)
                hand_img = hand_img.astype("float32") / 255.0              # Normalize
                hand_img = np.expand_dims(hand_img, axis=-1)               # Add channel dimension: (28, 28, 1)
                hand_img = np.expand_dims(hand_img, axis=0)                # Add batch dimension: (1, 28, 28, 1)
 


 

                # Predict
                preds = model.predict(hand_img)[0]
                pred_class = np.argmax(preds)
                confidence = preds[pred_class]

                # Show Prediction Only if Confidence > 0.6
                if confidence > 0.6:
                    label = f"Pred: {class_labels[pred_class]} ({confidence:.2f})"
                else:
                    label = "Uncertain Prediction"

                cv2.putText(frame, label, (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

            # Draw Landmarks
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Camera Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
