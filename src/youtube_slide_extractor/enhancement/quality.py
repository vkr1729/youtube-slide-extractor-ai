import os
import cv2
import numpy as np
from PIL import Image

# Global instance to avoid reloading model per frame
_sr_model = None

def enhance_slide(
    img: Image.Image,
    mode: str = "fast",
    clip_limit: float = 2.0,
    tile_size: int = 8,
    sharpen_amount: float = 1.0,
) -> Image.Image:
    """
    Enhance the visual quality of a slide using either fast CLAHE or heavy DNN super-resolution.
    """
    global _sr_model
    img_np = np.array(img)
    
    if mode == "heavy":
        if _sr_model is None:
            _sr_model = cv2.dnn_superres.DnnSuperResImpl_create()
            model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../models/FSRCNN_x2.pb"))
            try:
                _sr_model.readModel(model_path)
                _sr_model.setModel("fsrcnn", 2)
            except Exception as e:
                print(f"Warning: Failed to load super-resolution model: {e}. Falling back to 'fast' mode.")
                _sr_model = None
                mode = "fast"
        
        if mode == "heavy":
            bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
            upscaled = _sr_model.upsample(bgr)
            enhanced = cv2.cvtColor(upscaled, cv2.COLOR_BGR2RGB)
            return Image.fromarray(enhanced)
        
    # Fast mode
    denoised = cv2.fastNlMeansDenoisingColored(img_np, None, 10, 10, 7, 21)
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    l = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)

    if sharpen_amount > 0:
        blurred = cv2.GaussianBlur(enhanced, (0, 0), 3)
        enhanced = cv2.addWeighted(enhanced, 1 + sharpen_amount, blurred, -sharpen_amount, 0)

    return Image.fromarray(enhanced)
