import cv2
import numpy as np
from PIL import Image


def enhance_slide(
    img: Image.Image,
    clip_limit: float = 2.0,
    tile_size: int = 8,
    sharpen_amount: float = 1.0,
) -> Image.Image:
    """Enhance slide for OCR and sharing: CLAHE + mild unsharp mask."""
    np_img = np.array(img)

    lab = cv2.cvtColor(np_img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    l = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)

    if sharpen_amount > 0:
        blurred = cv2.GaussianBlur(enhanced, (0, 0), 3)
        enhanced = cv2.addWeighted(enhanced, 1 + sharpen_amount, blurred, -sharpen_amount, 0)

    return Image.fromarray(enhanced)
