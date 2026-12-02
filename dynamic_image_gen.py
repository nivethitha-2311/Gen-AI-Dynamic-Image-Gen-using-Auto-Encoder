import tensorflow as tf

import numpy as np

import matplotlib.pyplot as plt

from datetime import datetime

import os

# 1. Load image provided by the user

image = tf.keras.utils.load_img(

    "images.jpg",

    target_size=(128, 128)

)

 

# 2. Convert image into NumPy array

image = tf.keras.utils.img_to_array(image)

 

# 3. Normalize pixel values between 0 and 1

image = image / 255.0

 

# 4. Add batch dimension

image = np.expand_dims(image, axis=0)

 

# 5. Create Autoencoder model

model = tf.keras.Sequential([

 

    # Encoder - Compress image features

    tf.keras.layers.Input(shape=(128, 128, 3)),

 

    # padding="same" are creates the same size matrix for all the image

    tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),

    tf.keras.layers.MaxPooling2D(2),

 

    tf.keras.layers.Conv2D(16, 3, activation="relu", padding="same"),

    tf.keras.layers.MaxPooling2D(2),

 

    # Decoder - Reconstruct image

    tf.keras.layers.Conv2D(16, 3, activation="relu", padding="same"),

# Doubles the pixel values

# 32×32 → UpSampling2D(2) → 64×64 → UpSampling2D(2) → 128×128

    tf.keras.layers.UpSampling2D(2),

 

    tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),

    tf.keras.layers.UpSampling2D(2),

 

    # Output layer generates RGB image

# output image is an RGB, so 3 is defined, kernel matrix is also three

# Converts output values into the range 0 to 1, matching the normalized image pixel #values.

    tf.keras.layers.Conv2D(3, 3, activation="sigmoid", padding="same")

 

])

 

# 6. Compile model

model.compile(

    optimizer="adam",

    loss="mse"

)

 

# 7. Train Autoencoder

# Input = Original image

# Target = Same original image

model.fit(

    image,

    image,

    epochs=100,

    verbose=1

)

 

# 8. Generate reconstructed image

generated_image = model.predict(image)

 

# 9. Display original image

plt.subplot(1, 2, 1)

plt.imshow(image[0])

plt.title("Original Image")

plt.axis("off")

 

# 10. Display generated image

plt.subplot(1, 2, 2)

plt.imshow(generated_image[0])

plt.title("Generated Image")

plt.axis("off")

 

plt.show()

 

# # 11. Save generated image

# tf.keras.utils.save_img(

#     "generated_image.png",

#     generated_image[0]

# )

# Create a folder to store generated images
os.makedirs("generated_images", exist_ok=True)

# Generate a unique filename using current date and time
filename = datetime.now().strftime("generated_image_%Y%m%d_%H%M%S_%f.png")
filepath = os.path.join("generated_images", filename)

# Save the generated image
tf.keras.utils.save_img(filepath, generated_image[0])

print(f"Image saved successfully: {filepath}")