import gradio as gr
import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.applications.efficientnet import preprocess_input

# 1. Load el model elly enta sayefto
MODEL_PATH = "model_final.keras"
model = tf.keras.models.load_model(MODEL_PATH)

# 2. Define el classes nafs elly kanet fe el training
classes = ['Call', 'Dislike', 'Fist', 'Like', 'Ok', 'Palm', 'Peace', 'Stop']

def get_gradcam(img_array, model, last_conv_layer_name="top_activation"):
    # El dade de btheseb fen el model bas fe el sora (Grad-CAM)
    
    # 3mlna model gded beyakhod el sora w ytala3 el activation bta3 akher conv layer
    
    grad_model = tf.keras.models.Model(
        [model.inputs], 
        [model.get_layer("efficientnetb0").get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        class_channel = preds[:, np.argmax(preds[0])]

    # Benhseb el gradients 3ashan n3raf el layers el mohema
    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Normalize el heatmap
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def predict_gesture(input_img):
    if input_img is None:
        return None, None

    # Preprocessing
    img_rgb = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224))
    img_array = np.expand_dims(img_resized, axis=0)
    img_array = preprocess_input(img_array)

    # Prediction
    preds = model.predict(img_array)[0]
    confidences = {classes[i]: float(preds[i]) for i in range(len(classes))}

    # Grad-CAM Generation
    try:
        heatmap = get_gradcam(img_array, model)
        
        # Overlay el heatmap 3ala el sora el aslaya
        heatmap = cv2.resize(heatmap, (input_img.shape[1], input_img.shape[0]))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        # 0.6 original image + 0.4 heatmap
        gradcam_output = cv2.addWeighted(input_img, 0.6, heatmap, 0.4, 0)
    except Exception as e:
        print(f"Grad-CAM Error: {e}")
        gradcam_output = input_img

    return confidences, gradcam_output

# 3. Gradio Interface Design
with gr.Blocks(title="Hand Gesture Recognition") as demo:
    gr.Markdown("# 🖐️ Gesture Recognition + Explainability")
    gr.Markdown("Upload sora aw eftah el webcam 3ashan teshof el model hay-predict eh w howa bas fen (Grad-CAM).")
    
    with gr.Row():
        with gr.Column():
            # Support webcam w upload 3ashan el Real-time requirements
            image_input = gr.Image(label="Input Image", sources=["upload", "webcam"])
            submit_btn = gr.Button("Analyze", variant="primary")
            
        with gr.Column():
            label_output = gr.Label(num_top_classes=3, label="Predictions")
            gradcam_output = gr.Image(label="Grad-CAM Visualization (Explainability)")

    submit_btn.click(
        fn=predict_gesture, 
        inputs=image_input, 
        outputs=[label_output, gradcam_output]
    )

# Launch el app
demo.launch()