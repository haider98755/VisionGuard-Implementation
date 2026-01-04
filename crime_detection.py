import os 
import tensorflow as tf
import cv2
import numpy as np
# Load the saved model and class labels
loaded_model = tf.keras.models.load_model(os.path.join('crime_model','crime_model.h5'))
with open(os.path.join('crime_model','class_labels.txt'), 'r') as f:
    CLASS_LABELS = [line.strip() for line in f]
# Preprocess the input image (same as before)
def preprocess_image(img, target_size):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert to RGB format
    img = cv2.resize(img, target_size)         # Resize the image
    img = img / 255.0                           # Normalize pixel values
    img = np.expand_dims(img, axis=0)          # Add batch dimension
    return img

def crime_predict(frame,loaded_model=loaded_model,CLASS_LABELS=CLASS_LABELS):
    input_shape = (64, 64)  # Assuming the model input shape is (64, 64, 3)
    preprocessed_img = preprocess_image(frame, input_shape)
    predictions = loaded_model.predict(preprocessed_img)

    # Example: Get the predicted class label
    predicted_class_index = np.argmax(predictions)
    predicted_class_label = CLASS_LABELS[predicted_class_index]
    # print("Predicted class label:", predicted_class_label)
    return predicted_class_label
# image_path=r"Dataset\CrimeDataset\Test\Abuse\Abuse028_x264_0.png"
# img = cv2.imread(image_path)
# crime_predict(frame=img)
