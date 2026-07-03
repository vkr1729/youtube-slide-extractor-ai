import numpy as np
from PIL import Image
from youtube_slide_extractor.extract_slides import dhash, is_new_slide

def test_dhash():
    img1 = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    h1 = dhash(img1)
    h2 = dhash(img1)
    
    # Identical images should have identical hashes
    assert h1 == h2
    assert isinstance(h1, int)
    
    img2 = np.zeros((100, 100, 3), dtype=np.uint8)
    img2[:50, :50] = 255
    h3 = dhash(img2)
    
    # Different images should have different hashes
    assert h1 != h3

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
