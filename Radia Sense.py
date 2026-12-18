import tensorflow as tf
from tensorflow.keras import layers, models

# Load image dataset
train_data = tf.keras.utils.image_dataset_from_directory(
    "medical_images",
    image_size=(128, 128),
    batch_size=32
)

# Create CNN model
model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(128, 128, 3)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(len(train_data.class_names), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(train_data, epochs=5)

model.save("radiasense_model.keras")

print("Model Training Completed")
