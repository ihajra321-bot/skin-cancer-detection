import gradio as gr
import tensorflow as tf
import numpy as np

MODEL_PATH = "ResNet50_85_70_Best.keras"

custom_functions = {
    "preprocess_input":
    tf.keras.applications.resnet50.preprocess_input
}

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects=custom_functions,
    compile=False,
    safe_mode=False
)

class_names = [
    "AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"
]

def predict(image):
    if image is None:
        return {"Please upload an image": 1.0}

    image = image.convert("RGB")
    image = image.resize((224, 224))

    image = np.array(image, dtype=np.float32)
    image = np.expand_dims(image, axis=0)

    predictions = model.predict(image, verbose=0)[0]

    return {
        class_names[i]: float(predictions[i])
        for i in range(7)
    }

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload Skin Image"),
    outputs=gr.Label(num_top_classes=7, label="Prediction Results"),
    title="SkinCare AI - Skin Cancer Detection",
    description=(
        "AI-based skin lesion classification using ResNet50. "
        "Educational prototype only, not a medical diagnosis."
    )
)

if __name__ == "__main__":
    demo.launch()
