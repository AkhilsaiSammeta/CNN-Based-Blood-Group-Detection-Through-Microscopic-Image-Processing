from __future__ import annotations
import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from dataclasses import dataclass
from typing import Tuple


@dataclass
class FeatureConfig:
    hsv_bins: Tuple[int, int, int] = (16, 16, 16)
    lbp_radius: int = 2
    lbp_points: int = 16
    lbp_method: str = 'uniform'


def hsv_histogram(img_bgr: np.ndarray, bins: Tuple[int, int, int]) -> np.ndarray:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, None).flatten()
    return hist.astype('float32')


def lbp_histogram(img_bgr: np.ndarray, radius: int, points: int, method: str) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, points, radius, method)
    n_bins = points + 2 if method == 'uniform' else int(lbp.max() + 1)
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    return hist.astype('float32')


def extract_features(img_bgr: np.ndarray, cfg: FeatureConfig = FeatureConfig()) -> np.ndarray:
    h = hsv_histogram(img_bgr, cfg.hsv_bins)
    l = lbp_histogram(img_bgr, cfg.lbp_radius, cfg.lbp_points, cfg.lbp_method)
    return np.concatenate([h, l], axis=0)
