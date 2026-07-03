import cv2
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim

def dhash(image, hash_size=8):
    resized = cv2.resize(image, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    diff = gray[:, 1:] > gray[:, :-1]
    return sum([2 ** i for (i, v) in enumerate(diff.flatten()) if v])

def fast_compare(img1_np, img2_np):
    # dHash hamming distance
    h1 = dhash(img1_np)
    h2 = dhash(img2_np)
    return bin(h1 ^ h2).count('1')

def heavy_compare(img1_np, img2_np):
    # SSIM
    gray1 = cv2.cvtColor(img1_np, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(img2_np, cv2.COLOR_RGB2GRAY)
    score, _ = ssim(gray1, gray2, full=True)
    return score

if __name__ == "__main__":
    # Dummy test block to verify functions execute without error
    dummy_img1 = np.zeros((100, 100, 3), dtype=np.uint8)
    dummy_img2 = np.ones((100, 100, 3), dtype=np.uint8) * 255
    
    dist = fast_compare(dummy_img1, dummy_img2)
    score = heavy_compare(dummy_img1, dummy_img2)
    
    print(f"Fast compare distance: {dist}")
    print(f"Heavy compare score: {score}")
    print("Dedup experiment ready.")
