"""Find the main face in a photograph and turn it into an aligned crop.

The crop places the eyes, nose and mouth corners at the standard ArcFace positions, which most face recognizers expect.
Needs OpenCV: pip install "facefrag[align]".
"""
from pathlib import Path

import numpy as np

# eyes, nose tip and mouth corners (left to right as seen in the picture) in a 112 x 112 crop
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]])
MODEL = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"


def _cv2():
    try:
        import cv2
    except ImportError:
        raise RuntimeError('face alignment needs OpenCV: pip install "facefrag[align]"') from None
    return cv2


def similarity(points, target):
    """2 x 3 matrix of the rotation, scale and shift (no mirroring) that best moves points onto target."""
    p, t = np.asarray(points, float), np.asarray(target, float)
    a, b = p - p.mean(0), t - t.mean(0)
    spread = (a ** 2).sum()
    if spread < 1e-9:
        raise ValueError("the face points coincide")
    c, s = (a * b).sum() / spread, (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / spread
    turn = np.array([[c, -s], [s, c]])
    return np.hstack([turn, (t.mean(0) - turn @ p.mean(0))[:, None]])


def crop(image, landmarks, size=112):
    """Aligned size x size crop of an RGB image, given its five face points."""
    cv2 = _cv2()
    return cv2.warpAffine(image, similarity(landmarks, TEMPLATE * size / 112), (size, size), flags=cv2.INTER_LINEAR)


class FaceFinder:
    """Face detector (YuNet). Calling it on an RGB image gives the face points of every face, largest face first."""

    def __init__(self, confidence=0.7, sides=(640, 1280, 320)):
        self.net = _cv2().FaceDetectorYN.create(str(MODEL), "", (320, 320), confidence, 0.3, 50)
        self.sides = sides

    def __call__(self, image):
        cv2 = _cv2()
        h, w = image.shape[:2]
        for side in self.sides:          # the detector knows faces of about 10 to 300 pixels: try other scales if none is found
            r = min(1.0, side / max(h, w))
            small = cv2.resize(image, (max(1, round(w * r)), max(1, round(h * r))), interpolation=cv2.INTER_AREA) if r < 1 else image
            self.net.setInputSize((small.shape[1], small.shape[0]))
            faces = self.net.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))[1]
            if faces is not None and len(faces):
                faces = faces[np.argsort(-faces[:, 2] * faces[:, 3])]
                return [f[4:14].reshape(5, 2) * (w / small.shape[1], h / small.shape[0]) for f in faces]
        return []


    def refine(self, image, points, rounds=5):
        """Look at the straightened face again and correct the points: a first look underestimates how far a head is turned."""
        cv2 = _cv2()
        view = TEMPLATE * 1.6 + 70.4                 # the face in the middle of a 320 x 320 picture
        for _ in range(rounds):
            m = similarity(points, view)
            straight = cv2.warpAffine(image, m, (320, 320), flags=cv2.INTER_LINEAR)
            self.net.setInputSize((320, 320))
            faces = self.net.detect(cv2.cvtColor(straight, cv2.COLOR_RGB2BGR))[1]
            if faces is None or not len(faces):
                break
            found = faces[:, 4:14].reshape(-1, 5, 2)
            off = np.linalg.norm(found.mean(1) - view.mean(0), axis=1)
            if off.min() > 60:                       # another face: keep the points of this one
                break
            points = (found[off.argmin()] - m[:, 2]) @ np.linalg.inv(m[:, :2]).T
        return points


def align_images(paths, size=112, finder=None):
    """Return (list of aligned crops, paths they come from, paths without a face, paths with several faces)."""
    from PIL import Image, ImageOps
    finder = finder or FaceFinder()
    crops, kept, empty, several, broken = [], [], [], [], []
    for p in paths:
        try:
            with Image.open(p) as im:
                image = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        except OSError:
            broken.append(p)
            continue
        faces = finder(image)
        if not faces:
            empty.append(p)
            continue
        if len(faces) > 1:
            several.append(p)
        crops.append(crop(image, finder.refine(image, faces[0]), size))
        kept.append(p)
    if broken:
        raise ValueError(f"{len(broken)} file(s) cannot be read as images: " + ", ".join(map(str, broken[:5])))
    return crops, kept, empty, several
