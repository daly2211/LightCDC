import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF


class BrightnessScale:
    def __init__(self, factor_range=(0.4, 0.7)):
        self.low, self.high = factor_range

    def __call__(self, image):
        factor = float(torch.empty(1).uniform_(self.low, self.high))
        return TF.adjust_brightness(image, factor)


class SyntheticFog:
    def __init__(self, alpha_range=(0.2, 0.5), color=(0.85, 0.85, 0.85)):
        self.low, self.high = alpha_range
        self.fog_color = np.asarray(color, dtype=np.float32) * 255.0

    def __call__(self, image):
        alpha = float(torch.empty(1).uniform_(self.low, self.high))
        arr = np.asarray(image.convert("RGB"), dtype=np.float32)
        out = arr * (1.0 - alpha) + self.fog_color * alpha
        return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8))
