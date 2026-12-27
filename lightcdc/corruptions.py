import numpy as np
from PIL import Image
import torchvision.transforms.functional as TF

MODERATE_SEVERITY = {
    "blur": {"kernel_size": 5, "sigma": 1.5},
    "low_light": {"brightness": 0.4},
    "fog": {"alpha": 0.45, "color": (0.85, 0.85, 0.85)},
}

CORRUPTION_NAMES = tuple(MODERATE_SEVERITY.keys())


def apply_blur(image, kernel_size=5, sigma=1.5):
    return TF.gaussian_blur(image, kernel_size=[kernel_size, kernel_size], sigma=[sigma, sigma])


def apply_low_light(image, brightness=0.4):
    return TF.adjust_brightness(image, brightness)


def apply_fog(image, alpha=0.45, color=(0.85, 0.85, 0.85)):
    arr = np.asarray(image, dtype=np.float32)
    fog = np.asarray(color, dtype=np.float32) * 255.0
    out = arr * (1.0 - alpha) + fog * alpha
    return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8))


_APPLY = {"blur": apply_blur, "low_light": apply_low_light, "fog": apply_fog}


class DeterministicCorruption:
    def __init__(self, name, severity="moderate"):
        if name not in _APPLY:
            raise ValueError(f"Unknown corruption: {name}")
        if severity != "moderate":
            raise ValueError(f"Unsupported severity: {severity}")
        self.name = name
        self.params = MODERATE_SEVERITY[name]

    def __call__(self, image):
        return _APPLY[self.name](image.convert("RGB"), **self.params)
