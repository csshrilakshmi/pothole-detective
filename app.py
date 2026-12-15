
import gradio as gr
import numpy as np
import tensorflow as tf
import os

# Load trained model
model = tf.keras.models.load_model(
    "pothole_model_final.keras",
    compile=False
)

# Image classification
def classify(img):
    if img is None:
        return {"Please upload an image": 1.0}

    img = img.convert("RGB").resize((224, 224))
    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)

    prediction = float(model.predict(arr, verbose=0)[0][0])

    return {
        "Pothole": prediction,
        "Normal road": 1 - prediction
    }

# Create interface
demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="Upload a road photo"),
    outputs=gr.Label(num_top_classes=2),
    title="Pothole Detective",
    description="Upload a road image to detect potholes."
)

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)
