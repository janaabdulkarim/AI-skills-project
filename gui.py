import gradio as gr
import tensorflow as tf
import numpy as np
import cv2

# 1. e3dad el paths w el classes
MODEL_PATH = "mobilenetv3_small_hagrid.keras"
# et2aked en el tartib hena howa nafs tartib el folders fel training 
class_names = ['Call', 'dislike', 'fist', 'ok', 'one', 'palm']

# 2. load el model
model = tf.keras.models.load_model(MODEL_PATH)

def get_gradcam_heatmap(img_array, model, last_conv_layer_name):
    # el base model (MobileNetV3) gowwa el final model
    base_model = model.get_layer('mobilenetv3small') 
    
    # create model ydrop outputs last conv layer w final preds
    grad_model = tf.keras.models.Model(
        [base_model.inputs], [base_model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        class_channel = preds[:, np.argmax(preds[0])]

    # calculate gradients (Gradients)
    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

   
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def predict_and_explain(input_img):
    if input_img is None:
        return None, None

    # --- 1. preprocessing ---
    img_rgb = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224))
    img_array = tf.keras.utils.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, 0)
    img_array = tf.keras.applications.mobilenet_v3.preprocess_input(img_array)

    # --- 2. prediction ---
    preds = model.predict(img_array)[0]
    confidences = {class_names[i]: float(preds[i]) for i in range(len(class_names))}

    # --- 3. make Grad-CAM ---
    # 'Conv_1' howa last conv layer fe MobileNetV3Small
    try:
        heatmap = get_gradcam_heatmap(img_array, model, "Conv_1")
        
        # combine heatmap with original image
        heatmap = cv2.resize(heatmap, (input_img.shape[1], input_img.shape[0]))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        # overlay images (orig + heatmap)
        gradcam_result = cv2.addWeighted(input_img, 0.6, heatmap, 0.4, 0)
    except Exception as e:
        print(f"Error in Grad-CAM: {e}")
        gradcam_result = input_img # show original image if Grad-CAM fails

    return confidences, gradcam_result

# --- 4. build Gradio UI ---
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 🖐️ Gesture Recognition System (HaGRID)")
    gr.Markdown("Upload an image to see the model's prediction and its visual explanation.")
    
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(label="Upload Image")
            submit_btn = gr.Button("Analyze Gesture", variant="primary")
        
        with gr.Column():
            output_label = gr.Label(num_top_classes=3, label="Top Predictions")
            output_image = gr.Image(label="Grad-CAM Visualization")

    submit_btn.click(
        fn=predict_and_explain, 
        inputs=input_image, 
        outputs=[output_label, output_image]
    )

demo.launch()
