"""Image loading and ONNX recognizers."""
from pathlib import Path

import numpy as np
import torch

PIXELS = {"-1to1": (127.5, 127.5), "0to1": (0.0, 255.0), "0to255": (0.0, 1.0)}   # (mean, scale) of (pixel - mean) / scale
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def find_images(items):
    """Expand files and folders (searched recursively) into a list of image files, without repeats."""
    found = []
    for item in map(Path, items):
        if item.is_dir():
            found += sorted(p for p in item.rglob("*") if p.suffix.lower() in EXTENSIONS)
        elif item.is_file():
            found.append(item)
        else:
            raise FileNotFoundError(f"no such file or folder: {item}")
    return list(dict.fromkeys(found))


def load_images(paths, size=112):
    """Return (N x 3 x size x size uint8 tensor, paths whose original shape was not size x size)."""
    from PIL import Image
    arrays, resized, broken = [], [], []
    for p in paths:
        try:
            with Image.open(p) as im:
                if im.size != (size, size):
                    resized.append(p)
                arrays.append(np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.uint8))
        except OSError:
            broken.append(p)
    if broken:
        raise ValueError(f"{len(broken)} file(s) cannot be read as images: " + ", ".join(map(str, broken[:5])))
    if not arrays:
        raise ValueError("no images found")
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous(), resized


class OnnxRecognizer:
    """Embedder for RGB images in 0 to 255.

    channels ("rgb" or "bgr") and pixels ("-1to1", "0to1" or "0to255") are what the recognizer expects as input.
    """

    def __init__(self, path, channels="rgb", pixels="-1to1", gpu=False):
        if channels not in ("rgb", "bgr"):
            raise ValueError("channels must be rgb or bgr")
        if pixels not in PIXELS:
            raise ValueError("pixels must be one of " + ", ".join(PIXELS))
        import onnxruntime as ort
        providers = ["CPUExecutionProvider"]
        if gpu:
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("no GPU support found: install onnxruntime-gpu, or leave out --gpu")
            providers.insert(0, "CUDAExecutionProvider")
        self.session = ort.InferenceSession(str(path), providers=providers)
        entry = self.session.get_inputs()[0]
        self.name, shape = entry.name, entry.shape
        if len(shape) != 4 or (isinstance(shape[1], int) and shape[1] != 3):
            raise ValueError(f"expected a recognizer with input N x 3 x H x W, got {shape}")
        self.batch = shape[0] if isinstance(shape[0], int) and shape[0] > 0 else None
        self.size = shape[2] if isinstance(shape[2], int) and shape[2] > 0 else 112
        if self.batch not in (None, 1):
            raise ValueError(f"the recognizer has a fixed batch size of {self.batch}; export it with a free batch size")
        self.order = [0, 1, 2] if channels == "rgb" else [2, 1, 0]
        self.mean, self.scale = PIXELS[pixels]

    def __call__(self, x):
        v = ((x.float()[:, self.order] - self.mean) / self.scale).cpu().numpy().astype(np.float32)
        parts = [v] if self.batch is None else [v[i:i + 1] for i in range(len(v))]
        z = np.concatenate([self.session.run(None, {self.name: p})[0] for p in parts])
        return torch.from_numpy(z).to(x.device)
