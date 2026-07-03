import numpy as np
from PIL import Image
from youtube_slide_extractor.extract_slides import dhash, is_new_slide

def test_dhash():
    img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    h = dhash(img)
    assert isinstance(h, int)

def test_is_new_slide_fast():
    img1 = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
    img2 = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
    
    assert type(is_new_slide(img1, img2, mode="fast")) == bool
    assert not is_new_slide(img1, img1, mode="fast")

def test_is_new_slide_heavy():
    img1 = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
    img2 = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
    
    assert is_new_slide(img1, img2, mode="heavy")
    assert not is_new_slide(img1, img1, mode="heavy")
