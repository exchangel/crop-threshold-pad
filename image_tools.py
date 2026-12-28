import cv2
import numpy as np

# width and height of the finished picture for each dpi
SIZES = {72: (128, 160), 96: (212, 268)}


def pick_dpi(value):
    """72 or 96. png files store 72 dpi as 72.009, and some files say 1 when they mean 96."""
    return 72 if round(float(value)) == 72 else 96


def threshold(image, blur=False):
    """black and white with otsu, optionally smoothed first against noise."""
    if blur:
        image = cv2.GaussianBlur(image, (5, 5), 0)
    _, result = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return result


def fit(image, size):
    """makes the picture exactly `size` big: shrinks it if needed, then adds white around it."""
    width, height = size
    h, w = image.shape[:2]
    if w > width or h > height:
        scale = min(width / w, height / h)
        w, h = max(1, int(w * scale)), max(1, int(h * scale))
        image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    left, top = (width - w) // 2, (height - h) // 2
    return cv2.copyMakeBorder(
        image,
        top,
        height - h - top,
        left,
        width - w - left,
        cv2.BORDER_CONSTANT,
        value=255,
    )


def to_bmp(image):
    ok, data = cv2.imencode(".bmp", image)
    if not ok:
        raise ValueError("could not write the bmp file")
    return data.tobytes()


def read(data):
    """a grey picture, or None if the file is not one."""
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
