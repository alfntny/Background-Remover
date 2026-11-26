"""Background sources: uploaded images / videos / GIFs, blur, solid colour, transparent."""
import os
import time

import cv2
import numpy as np

IMAGE_EXT = {".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv", ".flv", ".gif"}
SUPPORTED = IMAGE_EXT | VIDEO_EXT


# ---------- helpers ----------
def imread_any(path: str):
    """Unicode-safe imread; flattens alpha onto white, converts gray to BGR."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        a = img[..., 3:4].astype(np.float32) / 255.0
        img = (img[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
    return img


def cover(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Resize + center-crop so the image fully covers w x h (like CSS object-fit: cover)."""
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    nw, nh = max(w, round(iw * s)), max(h, round(ih * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    r = cv2.resize(img, (nw, nh), interpolation=interp)
    x, y = (nw - w) // 2, (nh - h) // 2
    return r[y:y + h, x:x + w]


def composite(fg: np.ndarray, bg: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask[..., None]
    return (fg.astype(np.float32) * m + bg.astype(np.float32) * (1 - m)).astype(np.uint8)


# ---------- sources ----------
class Background:
    name = "background"
    path = None
    uploaded = False

    def frame(self, src: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def release(self):
        pass


class ImageBG(Background):
    def __init__(self, path: str, img: np.ndarray):
        self.path, self.name, self.uploaded = path, os.path.basename(path), True
        self.img = img
        self._cache = None

    def frame(self, src):
        h, w = src.shape[:2]
        if self._cache is None or self._cache.shape[:2] != (h, w):
            self._cache = cover(self.img, w, h)
        return self._cache


class VideoBG(Background):
    """Looping video / GIF background, played at its native fps."""

    def __init__(self, path: str):
        self.path, self.name, self.uploaded = path, os.path.basename(path), True
        self.frames = None
        self.cap = cv2.VideoCapture(path)
        fps = 0
        if self.cap.isOpened() and self.cap.read()[0]:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            fps = self.cap.get(cv2.CAP_PROP_FPS)
        else:
            self.cap.release()
            self.cap = None
            self.frames, fps = self._load_with_pil(path)
        self.ok = self.cap is not None or bool(self.frames)
        self.dt = 1.0 / fps if fps and fps > 0 else 1 / 25
        self._i, self._t, self._cur, self._sized = 0, 0.0, None, None

    @staticmethod
    def _load_with_pil(path):
        try:
            from PIL import Image, ImageSequence
            im = Image.open(path)
            frames = [cv2.cvtColor(np.array(f.convert("RGB")), cv2.COLOR_RGB2BGR)
                      for f in ImageSequence.Iterator(im)]
            dur = im.info.get("duration", 40) or 40
            return frames, 1000.0 / dur
        except Exception:
            return None, 0

    def _next(self):
        if self.frames:
            f = self.frames[self._i % len(self.frames)]
            self._i += 1
            return f
        ok, f = self.cap.read()
        if not ok:  # loop
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, f = self.cap.read()
        return f if ok else None

    def frame(self, src):
        h, w = src.shape[:2]
        now = time.monotonic()
        new = False
        if self._cur is None or now - self._t >= self.dt:
            self._t = now
            f = self._next()
            if f is not None:
                self._cur, new = f, True
        if self._cur is None:
            return np.zeros_like(src)
        if new or self._sized is None or self._sized.shape[:2] != (h, w):
            self._sized = cover(self._cur, w, h)
        return self._sized

    def release(self):
        if self.cap is not None:
            self.cap.release()


class BlurBG(Background):
    name = "Blur"

    def __init__(self, strength_getter):
        self.get_strength = strength_getter

    def frame(self, src):
        h, w = src.shape[:2]
        s = max(1, int(self.get_strength()))
        small = cv2.resize(src, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (s * 2 + 1, s * 2 + 1), 0)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


class ColorBG(Background):
    def __init__(self, bgr, name="Solid colour"):
        self.bgr, self.name = tuple(int(c) for c in bgr), name
        self._cache = None

    def frame(self, src):
        if self._cache is None or self._cache.shape != src.shape:
            self._cache = np.empty_like(src)
            self._cache[:] = self.bgr
        return self._cache


class TransparentBG(Background):
    """Shows a checkerboard on screen; snapshots are saved as PNG with alpha."""
    name = "Transparent (PNG export)"

    def __init__(self, cell=20):
        self.cell, self._cache = cell, None

    def frame(self, src):
        h, w = src.shape[:2]
        if self._cache is None or self._cache.shape[:2] != (h, w):
            yy, xx = np.indices((h, w))
            board = ((yy // self.cell + xx // self.cell) % 2).astype(np.uint8)
            self._cache = np.where(board[..., None] == 1, 200, 150).astype(np.uint8).repeat(3, axis=2)
        return self._cache


# ---------- factory ----------
def load_background(path: str) -> Background:
    ext = os.path.splitext(path)[1].lower()
    if ext in IMAGE_EXT or ext not in VIDEO_EXT:
        img = imread_any(path)
        if img is not None:
            return ImageBG(path, img)
        if ext in IMAGE_EXT:
            raise ValueError(f"Could not decode image: {os.path.basename(path)}")
    v = VideoBG(path)
    if v.ok:
        return v
    v.release()
    raise ValueError(f"Unsupported or unreadable file: {os.path.basename(path)}")
