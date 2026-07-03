import numpy as np
from PIL import Image
from youtube_slide_extractor.enhancement.quality import enhance_slide

def test_enhance_slide_fast():
    img = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
    res = enhance_slide(img, mode="fast")
    assert isinstance(res, Image.Image)
    assert res.size == (100, 100)

def test_enhance_slide_heavy():
    img = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
    res = enhance_slide(img, mode="heavy")
    assert isinstance(res, Image.Image)
    assert res.size == (200, 200)
