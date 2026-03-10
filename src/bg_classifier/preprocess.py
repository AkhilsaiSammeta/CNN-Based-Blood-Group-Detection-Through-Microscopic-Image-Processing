from __future__ import annotations
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Tuple


@dataclass
class PreprocessConfig:
    target_size: Tuple[int, int] = (224, 224)
    apply_clahe: bool = True
    clahe_clip: float = 2.0
    clahe_grid: Tuple[int, int] = (8, 8)


def resize_keep_aspect(img: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    h, w = img.shape[:2]
    th, tw = target_size
    scale = min(tw / w, th / h)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((th, tw, 3), dtype=img.dtype)
    y0 = (th - nh) // 2
    x0 = (tw - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def apply_clahe_bgr(img: np.ndarray, clip: float = 2.0, grid: Tuple[int, int] = (8, 8)) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid)
    l2 = clahe.apply(l)
    lab2 = cv2.merge((l2, a, b))
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)


def variance_of_laplacian(img_gray: np.ndarray) -> float:
    return cv2.Laplacian(img_gray, cv2.CV_64F).var()


def preprocess_image(img: np.ndarray, cfg: PreprocessConfig = PreprocessConfig()) -> np.ndarray:
    if img is None:
        raise ValueError('Input image is None')
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = resize_keep_aspect(img, cfg.target_size)
    if cfg.apply_clahe:
        img = apply_clahe_bgr(img, cfg.clahe_clip, cfg.clahe_grid)
    return img
