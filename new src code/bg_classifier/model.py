from __future__ import annotations
import os
import cv2
import numpy as np
import joblib
from dataclasses import dataclass, field
from typing import Tuple, Dict, Any, List, Union, Optional
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from .preprocess import preprocess_image, PreprocessConfig
from .features import extract_features, FeatureConfig


@dataclass
class ModelConfig:
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model_type: str = 'svm'  # 'svm' or 'rf'
    svm_c: float = 2.0
    svm_gamma: Union[str, float] = 'scale'
    rf_estimators: int = 200
    rf_max_depth: Optional[int] = None


def build_estimator(cfg: ModelConfig):
    if cfg.model_type == 'svm':
        clf = SVC(C=cfg.svm_c, gamma=cfg.svm_gamma, probability=True, class_weight='balanced', kernel='rbf', random_state=42)
    elif cfg.model_type == 'rf':
        clf = RandomForestClassifier(n_estimators=cfg.rf_estimators, max_depth=cfg.rf_max_depth, class_weight='balanced', random_state=42)
    else:
        raise ValueError('Unsupported model_type')
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', clf)
    ])
    return pipe


def _load_image(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f'Cannot read image: {path}')
    return img


def image_to_features(path: str, cfg: ModelConfig) -> np.ndarray:
    img = _load_image(path)
    img_p = preprocess_image(img, cfg.preprocess)
    feat = extract_features(img_p, cfg.features)
    return feat


def train_models(image_paths: List[str], abo_labels: List[str], rh_labels: List[str], cfg: ModelConfig) -> Dict[str, Any]:
    X = np.stack([image_to_features(p, cfg) for p in image_paths], axis=0)
    y_abo = np.array(abo_labels)
    y_rh = np.array(rh_labels)

    abo_model = build_estimator(cfg)
    rh_model = build_estimator(cfg)

    abo_model.fit(X, y_abo)
    rh_model.fit(X, y_rh)

    return {'abo': abo_model, 'rh': rh_model}


def evaluate_models(models: Dict[str, Any], image_paths: List[str], abo_labels: List[str], rh_labels: List[str], cfg: ModelConfig) -> Dict[str, Any]:
    X = np.stack([image_to_features(p, cfg) for p in image_paths], axis=0)
    y_abo = np.array(abo_labels)
    y_rh = np.array(rh_labels)

    yhat_abo = models['abo'].predict(X)
    yhat_rh = models['rh'].predict(X)

    metrics = {
        'abo': {
            'accuracy': float(accuracy_score(y_abo, yhat_abo)),
            'macro_f1': float(f1_score(y_abo, yhat_abo, average='macro')),
            'report': classification_report(y_abo, yhat_abo, output_dict=True),
            'confusion_matrix': confusion_matrix(y_abo, yhat_abo).tolist(),
        },
        'rh': {
            'accuracy': float(accuracy_score(y_rh, yhat_rh)),
            'macro_f1': float(f1_score(y_rh, yhat_rh, average='macro')),
            'report': classification_report(y_rh, yhat_rh, output_dict=True),
            'confusion_matrix': confusion_matrix(y_rh, yhat_rh).tolist(),
        }
    }
    return metrics


def save_models(models: Dict[str, Any], out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(models['abo'], os.path.join(out_dir, 'abo_model.joblib'))
    joblib.dump(models['rh'], os.path.join(out_dir, 'rh_model.joblib'))


def load_models(out_dir: str) -> Dict[str, Any]:
    abo = joblib.load(os.path.join(out_dir, 'abo_model.joblib'))
    rh = joblib.load(os.path.join(out_dir, 'rh_model.joblib'))
    return {'abo': abo, 'rh': rh}


def predict(models: Dict[str, Any], image_paths: List[str], cfg: ModelConfig) -> Tuple[List[str], List[str], List[float], List[float]]:
    X = np.stack([image_to_features(p, cfg) for p in image_paths], axis=0)
    abo_pred = models['abo'].predict(X)
    rh_pred = models['rh'].predict(X)

    # Optional: extract max probabilities as confidence
    if hasattr(models['abo'], 'predict_proba'):
        abo_conf = models['abo'].predict_proba(X).max(axis=1)
    else:
        abo_conf = np.ones(len(image_paths)) * np.nan
    if hasattr(models['rh'], 'predict_proba'):
        rh_conf = models['rh'].predict_proba(X).max(axis=1)
    else:
        rh_conf = np.ones(len(image_paths)) * np.nan

    return list(abo_pred), list(rh_pred), list(abo_conf.astype(float)), list(rh_conf.astype(float))


def predict_with_proba(models: Dict[str, Any], image_paths: List[str], cfg: ModelConfig) -> List[Dict[str, Any]]:
    """
    Detailed prediction for each image, including per-class probabilities for ABO and Rh.

    Returns a list of dicts with keys:
      - abo: str predicted ABO label
      - rh: str predicted Rh label
      - abo_conf: float max probability for ABO (or NaN)
      - rh_conf: float max probability for Rh (or NaN)
      - abo_classes: List[str] order of classes used for ABO probabilities
      - rh_classes: List[str] order of classes used for Rh probabilities
      - abo_proba: List[float] probabilities aligned to abo_classes (or empty if unsupported)
      - rh_proba: List[float] probabilities aligned to rh_classes (or empty if unsupported)
    """
    X = np.stack([image_to_features(p, cfg) for p in image_paths], axis=0)

    # Predictions
    abo_pred = models['abo'].predict(X)
    rh_pred = models['rh'].predict(X)

    # Probabilities and class orders
    if hasattr(models['abo'], 'predict_proba'):
        abo_proba = models['abo'].predict_proba(X)
        abo_classes = list(getattr(models['abo'], 'classes_', []))
        abo_conf = abo_proba.max(axis=1)
    else:
        abo_proba = np.zeros((len(image_paths), 0), dtype=float)
        abo_classes = []
        abo_conf = np.ones(len(image_paths)) * np.nan

    if hasattr(models['rh'], 'predict_proba'):
        rh_proba = models['rh'].predict_proba(X)
        rh_classes = list(getattr(models['rh'], 'classes_', []))
        rh_conf = rh_proba.max(axis=1)
    else:
        rh_proba = np.zeros((len(image_paths), 0), dtype=float)
        rh_classes = []
        rh_conf = np.ones(len(image_paths)) * np.nan

    results: List[Dict[str, Any]] = []
    for i in range(len(image_paths)):
        results.append({
            'abo': str(abo_pred[i]),
            'rh': str(rh_pred[i]),
            'abo_conf': float(abo_conf[i]) if abo_conf.size else float('nan'),
            'rh_conf': float(rh_conf[i]) if rh_conf.size else float('nan'),
            'abo_classes': abo_classes,
            'rh_classes': rh_classes,
            'abo_proba': abo_proba[i].astype(float).tolist() if abo_proba.size else [],
            'rh_proba': rh_proba[i].astype(float).tolist() if rh_proba.size else [],
        })
    return results
