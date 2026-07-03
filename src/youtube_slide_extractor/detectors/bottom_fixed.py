import numpy as np


def get_bottom_bar_mask(first_frame: np.ndarray, ratio: float = 0.11) -> np.ndarray:
    """Fixed bottom-bar crop (baseline)."""
    h, w = first_frame.shape[:2]
    bottom_h = int(h * ratio)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[h - bottom_h:, :] = 255
    print(f"Fixed bottom: masking bottom {ratio:.0%} (y>={h - bottom_h})")
    return mask
