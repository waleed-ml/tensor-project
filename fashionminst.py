import tensorflow as tf

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

# Reshape data to (samples, height, width, channels)
x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

# One-hot encode the labels
y_train = tf.keras.utils.to_categorical(y_train, 10)
y_test = tf.keras.utils.to_categorical(y_test, 10)


# 4. Build CNN model
model =tf.keras.models. Sequential([
   tf.keras.layers. Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    tf.keras.layers. MaxPooling2D((2,2)),

     tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers. MaxPooling2D((2,2)),

     tf.keras.layers.Flatten(),
     tf.keras.layers.Dense(128, activation='relu'),
     tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(10, activation='softmax')  # 10 classes
])

# 5. Compile model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 6. Train
model.fit(x_train, y_train, epochs=10, batch_size=64, validation_split=0.1)

# 7. Evaluate
loss, acc = model.evaluate(x_test, y_test)
print(f"Test Accuracy: {acc:.4f}")
# 8. Predict a sample
import matplotlib.pyplot as plt
import numpy as np

# Class labels for Fashion MNIST
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# Loop through first 10 test images
for i in range(10):
    image = x_test[i].reshape(1, 28, 28, 1)  # shape: (1, 28, 28, 1)
    prediction = model.predict(image)
    predicted_label = class_names[np.argmax(prediction)]

    plt.subplot(2, 5, i+1)
    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
    plt.title(predicted_label)
    plt.axis('off')

plt.tight_layout()
plt.show()