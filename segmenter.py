"""Person segmentation / matting engines.

Engines (all return (alpha[H,W] float32 0..1, foreground_bgr or None)):
  * RVM       - Robust Video Matting (ONNX). True alpha matting: hair strands, fingers,
                soft edges, temporally stable. Most precise.
  * MP-multi  - MediaPipe selfie_multiclass 256x256 (hair-aware) + guided-filter refinement.
  * MP-fast   - MediaPipe selfie segmenter + guided-filter refinement. Fastest.
"""
import os
import time
import urllib.request

import cv2
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

RVM_URL = "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx"
MP_FAST_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
               "selfie_segmenter/float16/latest/selfie_segmenter.tflite")
MP_MULTI_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
                "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite")

ENGINES = [
    "RVM matting (most precise)",
    "MediaPipe multiclass (hair-aware)",
    "MediaPipe selfie (fastest)",
]


def _download(url: str) -> str:
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, url.rsplit("/", 1)[-1])
    if not os.path.exists(path):
        print(f"[segmenter] downloading {os.path.basename(path)} ...")
        tmp = path + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    return path


# ---------------- edge refinement ----------------
def guided_filter(guide_bgr: np.ndarray, mask: np.ndarray, radius: int = 8,
                  eps: float = 1e-3, scale: float = 0.5) -> np.ndarray:
    """Fast guided filter (He et al.). Snaps mask edges onto real image edges."""
    I = cv2.cvtColor(guide_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    h, w = I.shape
    if scale < 1.0:
        sw, sh = max(1, int(w * scale)), max(1, int(h * scale))
        Is = cv2.resize(I, (sw, sh), interpolation=cv2.INTER_AREA)
        ps = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_AREA)
        r = max(1, int(radius * scale))
    else:
        Is, ps, r = I, mask, radius
    k = (2 * r + 1, 2 * r + 1)
    box = lambda x: cv2.boxFilter(x, -1, k)
    mI, mp_ = box(Is), box(ps)
    cov = box(Is * ps) - mI * mp_
    var = box(Is * Is) - mI * mI
    a = cov / (var + eps)
    b = mp_ - a * mI
    ma, mb = box(a), box(b)
    if scale < 1.0:
        ma = cv2.resize(ma, (w, h), interpolation=cv2.INTER_LINEAR)
        mb = cv2.resize(mb, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(ma * I + mb, 0.0, 1.0)


def soft_threshold(m: np.ndarray, t: float, band: float = 0.1) -> np.ndarray:
    lo, hi = max(t - band, 0.0), min(t + band, 1.0)
    return np.clip((m - lo) / (hi - lo + 1e-6), 0.0, 1.0)


# ---------------- MediaPipe engines ----------------
class MediaPipeSegmenter:
    def __init__(self, multiclass: bool):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self._mp = mp
        self.multiclass = multiclass
        path = _download(MP_MULTI_URL if multiclass else MP_FAST_URL)
        opts = vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=path),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._seg = vision.ImageSegmenter.create_from_options(opts)
        self._prev = None
        self._last_ts = 0

    def _raw(self, bgr):
        mp = self._mp
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ts = max(int(time.monotonic() * 1000), self._last_ts + 1)
        self._last_ts = ts
        res = self._seg.segment_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        if self.multiclass:  # category 0 = background
            m = 1.0 - res.confidence_masks[0].numpy_view().astype(np.float32)
        else:
            m = res.confidence_masks[0].numpy_view().astype(np.float32)
        m = m[..., 0] if m.ndim == 3 else m
        if m.shape != bgr.shape[:2]:
            m = cv2.resize(m, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        return m

    def __call__(self, bgr, threshold=0.5, feather=3, smoothing=0.5, refine=True, detail=None):
        m = self._raw(bgr)
        if self._prev is not None and self._prev.shape == m.shape and smoothing > 0:
            m = smoothing * self._prev + (1 - smoothing) * m
        self._prev = m
        m = soft_threshold(m, threshold)
        if refine:
            m = guided_filter(bgr, m, radius=6, eps=1e-3, scale=0.5)
            m = soft_threshold(m, 0.5, band=0.35)  # re-tighten after filtering
        if feather > 0:
            k = int(feather) | 1
            m = cv2.GaussianBlur(m, (k, k), 0)
        return m, None

    def reset(self):
        self._prev = None

    def close(self):
        self._seg.close()


# ---------------- Robust Video Matting ----------------
class RVMMatter:
    """RVM MobileNetV3 (ONNX). Recurrent: keeps hidden state across frames."""

    def __init__(self):
        import onnxruntime as ort
        path = _download(RVM_URL)
        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider",
                                 "CoreMLExecutionProvider", "CPUExecutionProvider") if p in avail]
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(path, sess_options=so, providers=providers)
        self.provider = self.sess.get_providers()[0]
        self._ds = None
        self.reset()

    def reset(self):
        z = np.zeros((1, 1, 1, 1), np.float32)
        self.rec = [z, z, z, z]

    def __call__(self, bgr, threshold=None, feather=0, smoothing=None, refine=False, detail=0.4):
        h, w = bgr.shape[:2]
        ds = float(np.clip(detail if detail else 512 / max(h, w), 0.1, 1.0))
        if ds != self._ds:
            self._ds = ds
            self.reset()
        src = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        src = np.ascontiguousarray(src.transpose(2, 0, 1)[None])
        fgr, pha, *self.rec = self.sess.run(None, {
            "src": src,
            "r1i": self.rec[0], "r2i": self.rec[1], "r3i": self.rec[2], "r4i": self.rec[3],
            "downsample_ratio": np.array([ds], np.float32),
        })
        alpha = pha[0, 0].astype(np.float32)
        fg = (fgr[0].transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
        fg = cv2.cvtColor(fg, cv2.COLOR_RGB2BGR)  # colour-decontaminated foreground (no bg spill)
        if refine:
            alpha = guided_filter(bgr, alpha, radius=2, eps=1e-4, scale=1.0)
        if feather > 0:
            k = int(feather) | 1
            alpha = cv2.GaussianBlur(alpha, (k, k), 0)
        return alpha, fg

    def close(self):
        pass


def make_segmenter(name: str):
    if name == ENGINES[0]:
        return RVMMatter()
    if name == ENGINES[1]:
        return MediaPipeSegmenter(multiclass=True)
    return MediaPipeSegmenter(multiclass=False)
