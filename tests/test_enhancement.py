import numpy as np
from PIL import Image
from youtube_slide_extractor.enhancement.quality import enhance_slide

def test_enhance_slide_fast():
    img_np = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    img = Image.fromarray(img_np)
    res = enhance_slide(img, mode="fast")
    
    assert isinstance(res, Image.Image)
    assert res.size == (100, 100)
    
    res_np = np.array(res)
    # Verify enhancement logic actually mutated pixel data
    assert not np.array_equal(img_np, res_np)

def test_enhance_slide_heavy():
    img_np = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    img = Image.fromarray(img_np)
    res = enhance_slide(img, mode="heavy")
    
    assert isinstance(res, Image.Image)
    assert res.size == (200, 200)
    
    res_np = np.array(res)
    # Verify size changes
    assert img_np.shape != res_np.shape
