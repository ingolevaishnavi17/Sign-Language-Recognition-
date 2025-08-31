import keras.backend as K
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Clear any previous session
K.clear_session()

# Set dataset path
data_dir = "dataset"
train_path = os.path.join(data_dir, 'training_set')
test_path = os.path.join(data_dir, 'test_set')

# Check if dataset exists
if not os.path.exists(train_path) or not os.path.exists(test_path):
    raise FileNotFoundError("Training or Test dataset path is incorrect. Ensure correct path.")

# Verify class indices
print(f"Training dataset found at: {train_path}")
print(f"Testing dataset found at: {test_path}")

# Initialize CNN with improved architecture
classifier = Sequential([
    Conv2D(64, (3, 3), input_shape=(28, 28, 3), activation='relu', padding='same'),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(64, (3, 3), activation='relu', padding='same'),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(128, (3, 3), activation='relu', padding='same'),
    MaxPooling2D(pool_size=(2, 2)),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),  # Prevent overfitting
    Dense(36, activation='softmax')  # Matches A-Z (26) + 0-9 (10) = 36 classes
])

# Compile the model
classifier.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Data augmentation & preprocessing
train_datagen = ImageDataGenerator(
    rescale=1./255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

# Load dataset safely
training_set = train_datagen.flow_from_directory(
    train_path, target_size=(28, 28), batch_size=32, class_mode='categorical'
)

test_set = test_datagen.flow_from_directory(
    test_path, target_size=(28, 28), batch_size=32, class_mode='categorical'
)

# Verify class mapping
print("Class Indices:", training_set.class_indices)

# Train the model with more epochs for accuracy
classifier.fit(
    training_set,
    epochs=30,
    validation_data=test_set,
    steps_per_epoch=len(training_set),
    validation_steps=len(test_set)
)

# Save trained model
classifier.save('CNNmodel.keras')  
print("Model saved successfully as 'CNNmodel.keras'")
