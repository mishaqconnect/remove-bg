import os
import gdown
import onnxruntime as ort
import numpy as np
from PIL import Image
import cv2

# === Download model from Google Drive if not present ===
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "model_q4.onnx")
FILE_ID = "1jb2CsahzJ6pXRPJUXZq4CgIJAAv-ZzzL"

if not os.path.exists(MODEL_PATH):
    os.makedirs(MODEL_DIR, exist_ok=True)
    print("Downloading model...")
    gdown.download(f"https://drive.google.com/uc?id={FILE_ID}", MODEL_PATH, quiet=False)

# === ONNX session setup ===
providers = []
if 'DmlExecutionProvider' in ort.get_available_providers():
    providers.append('DmlExecutionProvider')
providers.append('CPUExecutionProvider')

session = ort.InferenceSession(MODEL_PATH, providers=providers)

# === Your preprocess/remove_background code remains unchanged ===


def preprocess(image: Image.Image):
    image = image.convert("RGB")
    image = image.resize((1024, 1024), Image.LANCZOS)
    img_np = np.array(image).astype(np.float32) / 255.0  
    img_np = np.transpose(img_np, (2, 0, 1))  
    img_np = np.expand_dims(img_np, axis=0)  
    return img_np

def postprocess(prediction, original_size):
    pred_mask = prediction[0][0]  
    pred_mask = (pred_mask * 255).astype(np.uint8)
    pred_mask = cv2.resize(pred_mask, original_size, interpolation=cv2.INTER_LINEAR)
    return pred_mask

def remove_background(image: Image.Image):
    original_size = image.size
    input_tensor = preprocess(image)
    input_tensor = input_tensor.astype(np.float32)
    ort_inputs = {session.get_inputs()[0].name: input_tensor}
    pred = session.run(None, ort_inputs)[0]
    mask = postprocess(pred, original_size)
    image = image.convert("RGBA")
    np_image = np.array(image)
    np_image[:, :, 3] = mask  
    output_image = Image.fromarray(np_image)
    return output_image