import numpy as np
import pytest
from PIL import Image

from youtube_slide_extractor.detectors.bottom_fixed import get_bottom_bar_mask
from youtube_slide_extractor.detectors.bottom_temporal import get_bottom_bar_mask as temporal_bottom
from youtube_slide_extractor.detectors.webcam_ensemble import find_webcam_mask as ensemble_webcam
from youtube_slide_extractor.detectors.webcam_frequency import find_webcam_mask as frequency_webcam
from youtube_slide_extractor.enhancement.quality import enhance_slide


def test_fixed_bottom_mask_shape():
    frame = np.zeros((720, 1280), dtype=np.uint8)
    mask = get_bottom_bar_mask(frame, ratio=0.11)
    assert mask.shape == (720, 1280)
    assert mask[720 - 80 :, :].sum() > 0
    assert mask[: 720 - 80, :].sum() == 0


def test_temporal_bottom_empty_dir(tmp_path):
    result = temporal_bottom(str(tmp_path))
    assert result is None


def test_enhance_slide_preserves_size():
    img = Image.new("RGB", (100, 100), color=(128, 128, 128))
    enhanced = enhance_slide(img)
    assert enhanced.size == (100, 100)


def test_frequency_webcam_empty_dir(tmp_path):
    assert frequency_webcam(str(tmp_path)) is None


def test_ensemble_falls_back_to_frequency(tmp_path, monkeypatch):
    """If ML detectors return None, ensemble should still use frequency if it returns a mask."""
    # Create a tiny synthetic frame sequence where a pixel region changes often
    # in a corner to trigger frequency detection.
    (tmp_path / "0001.jpg").write_bytes(_gray_jpg(100, 100, 0))
    (tmp_path / "0002.jpg").write_bytes(_gray_jpg(100, 100, 1))
    (tmp_path / "0003.jpg").write_bytes(_gray_jpg(100, 100, 2))

    # Force ML detectors to fail by patching them.
    from youtube_slide_extractor.detectors import webcam_ensemble

    monkeypatch.setattr(webcam_ensemble, "dnn_mask", lambda _: None)
    monkeypatch.setattr(webcam_ensemble, "mediapipe_mask", lambda _: None)

    mask = ensemble_webcam(str(tmp_path))
    assert mask is not None


def _gray_jpg(width, height, variant):
    """Return minimal valid grayscale-ish JPEG bytes (varies top-left corner)."""
    img = Image.new("RGB", (width, height), color=(200, 200, 200))
    px = img.load()
    for y in range(20):
        for x in range(20):
            val = 50 + variant * 50
            px[x, y] = (val, val, val)
    import io

    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()
