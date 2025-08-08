import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt

# Load EuroSAT dataset
(ds_train, ds_test), ds_info = tfds.load(
    'eurosat',
    split=['train[:80%]', 'train[80%:]'],
    as_supervised=True,
    with_info=True
)

# Class names
class_names = ds_info.features['label'].names

# Preprocess function
def preprocess(image, label):
    image = tf.image.resize(image, (64, 64))         # optional (already 64x64)
    image = tf.cast(image, tf.float32) / 255.0       # normalize
    return image, label

# Prepare datasets
ds_train = ds_train.map(preprocess).shuffle(1000).batch(32).prefetch(tf.data.AUTOTUNE)
ds_test = ds_test.map(preprocess).batch(32).prefetch(tf.data.AUTOTUNE)

# Build model
model = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(64, 64, 3)),
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')  # 10 classes
])

# Compile model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Print model architecture
model.summary()

# Train model
model.fit(ds_train, epochs=5, validation_data=ds_test)
test_loss, test_accuracy = model.evaluate(ds_test)
print(f"Test Accuracy: {test_accuracy:.2f}")
# Take and display 5 test images with predictions
for images, labels in ds_test.take(1):
    preds = model.predict(images)
    pred_classes = tf.argmax(preds, axis=1)

    for i in range(5):
        plt.imshow(images[i].numpy())
        plt.title(f"Predicted: {class_names[pred_classes[i]]}\nActual: {class_names[labels[i]]}")
        plt.axis("off")
        plt.show()