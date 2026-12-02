import tensorflow as tf

import matplotlib.pyplot as plt

 

# 1. Load MNIST handwritten digits dataset

(x_train, _), (x_test, _) = tf.keras.datasets.mnist.load_data()

 

# 2. Normalize pixel values from 0-255 to 0-1

x_train = x_train / 255.0

x_test = x_test / 255.0

 

# 3. Flatten 28x28 images into 784 values

x_train = x_train.reshape(-1, 784)

x_test = x_test.reshape(-1, 784)

 

# 4. Create Encoder (Compress 784 values into 32 values)

encoder = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(784,)),

    tf.keras.layers.Dense(32, activation='relu')

])

 

# 5. Create Decoder (Reconstruct 784 values from 32 values)

decoder = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(32,)),

    tf.keras.layers.Dense(784, activation='sigmoid')

])

 

# 6. Combine Encoder and Decoder

autoencoder = tf.keras.Sequential([

    encoder,

    decoder

])

 

# 7. Compile Autoencoder

autoencoder.compile(

    optimizer='adam',

    loss='mse'

)

 

# 8. Train Autoencoder

# Input and target are the same images
'''

validation_data=(x_test, x_test) is used to check how well the autoencoder reconstructs unseen images during training and to monitor overfitting.

'''

autoencoder.fit(

    x_train,

    x_train,

    epochs=10,

    batch_size=256,

    validation_data=(x_test, x_test)

)

 

# 9. Compress test images

compressed_images = encoder.predict(x_test)

 

# 10. Reconstruct images

reconstructed_images = decoder.predict(compressed_images)

 

# 11. Display original and reconstructed images

plt.figure(figsize=(10, 4))

 

for i in range(5):

 

    # Original image

    plt.subplot(2, 5, i + 1)
    # plt.subplot(2, 5, 1)

    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
    #     plt.imshow(x_test[1].reshape(28, 28), cmap='gray')


    plt.title("Original")

    plt.axis('off')

 

    # Reconstructed image

    plt.subplot(2, 5, i + 6)

    plt.imshow(reconstructed_images[i].reshape(28, 28), cmap='gray')

    plt.title("Reconstructed")

    plt.axis('off')

 

plt.tight_layout()

plt.show()

