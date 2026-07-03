# experiment_quality.py
import cv2
import numpy as np
import os

def fast_enhance(img_np):
    # NLM Denoising + CLAHE + Unsharp
    denoised = cv2.fastNlMeansDenoisingColored(img_np, None, 10, 10, 7, 21)
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)
    
    blurred = cv2.GaussianBlur(enhanced, (0, 0), 3)
    sharpened = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)
    return sharpened

def heavy_enhance(img_np):
    sr = cv2.dnn_superres.DnnSuperResImpl_create()
    model_path = "models/FSRCNN_x2.pb"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}. Please ensure it exists.")
    sr.readModel(model_path)
    sr.setModel("fsrcnn", 2)
    # OpenCV expects BGR for DNN models
    bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    upscaled = sr.upsample(bgr)
    rgb = cv2.cvtColor(upscaled, cv2.COLOR_BGR2RGB)
    return rgb

if __name__ == "__main__":
    print("Running tests...")
    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
    
    try:
        fast_out = fast_enhance(dummy_img)
        print("fast_enhance ran successfully. Output shape:", fast_out.shape)
    except Exception as e:
        print("fast_enhance failed:", e)

    try:
        heavy_out = heavy_enhance(dummy_img)
        print("heavy_enhance ran successfully. Output shape:", heavy_out.shape)
    except Exception as e:
        print("heavy_enhance failed:", e)
        
    print("Quality experiment ready.")
