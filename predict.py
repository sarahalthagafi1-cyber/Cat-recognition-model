import numpy as np
from PIL import Image
import tf_keras

# Load the trained Teachable Machine model
model = tf_keras.models.load_model("keras_model.h5")

# Load labels
with open("labels.txt", "r") as f:
    labels = [line.strip() for line in f.readlines()]

# Load test image
image = Image.open("test_image.jpg").convert("RGB")

# Resize image
image = image.resize((224, 224))

# Convert image to array
image_array = np.asarray(image).astype(np.float32)

# Normalize image
image_array = (image_array / 127.5) - 1

# Add batch dimension
input_data = np.expand_dims(image_array, axis=0)

# Predict
prediction = model.predict(input_data, verbose=0)

# Get result
predicted_index = np.argmax(prediction[0])
predicted_class = labels[predicted_index]
confidence = prediction[0][predicted_index] * 100

print("Predicted class:", predicted_class)
print("Confidence: {:.2f}%".format(confidence))