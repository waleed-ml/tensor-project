import tensorflow as tf
import tensorflow_datasets 
import matplotlib.pyplot as plt

# Step 1: Load the cats_vs_dogs dataset from TFDS
(raw_train, raw_test), info = tensorflow_datasets.load(
    'cats_vs_dogs',
    split=['train[:80%]', 'train[80%:]'],
    with_info=True,
    as_supervised=True  # Get (image, label)
)

# Step 2: Visualize some samples
for image, label in raw_train.take(2):
    plt.imshow(image)
    plt.title("Cat" if label == 0 else "Dog")
    plt.axis("off")
    plt.show()

# Step 3: Preprocess function (resize and normalize images)
IMG_SIZE = 128  # Image size for resizing

def preprocess(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))  # Resize
    image = image / 255.0  # Normalize to [0,1]
    return image, label

# Step 4: Apply preprocessing, batching, and shuffling
BATCH_SIZE = 32

train = raw_train.map(preprocess).shuffle(1000).batch(BATCH_SIZE).prefetch(1)
test = raw_test.map(preprocess).batch(BATCH_SIZE).prefetch(1)

# Step 5: Define the CNN model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

    tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')  # Binary classification
])

# Step 6: Compile the model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Step 7: Train the model
history = model.fit(train, epochs=5, validation_data=test)

# Step 8: Evaluate the model
loss, acc = model.evaluate(test)
print("Test Accuracy: ",acc)

# Step 9: Predict a new sample
for image, label in raw_test.take(1):
    img = tf.image.resize(image, (IMG_SIZE, IMG_SIZE)) / 255.0
    img = tf.expand_dims(img, axis=0)  # Shape: (1, 128, 128, 3)
    pred = model.predict(img)[0][0]
    plt.imshow(image)
    plt.title("Prediction:", 'Dog' if pred > 0.5 else 'Cat')
    plt.axis("off")
    plt.show()