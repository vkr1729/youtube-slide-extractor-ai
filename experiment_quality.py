# experiment_quality.py
import cv2
import numpy as np
from PIL import Image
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
    sr.readModel("models/FSRCNN_x2.pb")
    sr.setModel("fsrcnn", 2)
    # OpenCV expects BGR for DNN models
    bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    upscaled = sr.upsample(bgr)
    rgb = cv2.cvtColor(upscaled, cv2.COLOR_BGR2RGB)
    return rgb

if __name__ == "__main__":
    print("Quality experiment ready.")
