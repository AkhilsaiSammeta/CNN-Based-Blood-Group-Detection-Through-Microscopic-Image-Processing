from __future__ import annotations
import os
import cv2
import numpy as np
import joblib
from dataclasses import dataclass, field
from typing import Tuple, Dict, Any, List, Union, Optional
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, Input, GlobalAveragePooling2D
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    KERAS_AVAILABLE = True
except ImportError:
    KERAS_AVAILABLE = False
from .preprocess import preprocess_image, PreprocessConfig
from .features import extract_features, FeatureConfig


@dataclass
class ModelConfig:
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model_type: str = 'svm'  # 'svm', 'rf', 'cnn', or 'firefly_svm'
    svm_c: float = 2.0
    svm_gamma: Union[str, float] = 'scale'
    rf_estimators: int = 200
    rf_max_depth: Optional[int] = None
    # CNN parameters
    cnn_filters: List[int] = field(default_factory=lambda: [32, 64, 128])
    cnn_kernel_size: Tuple[int, int] = (3, 3)
    cnn_dense_units: int = 128
    cnn_dropout: float = 0.3
    cnn_learning_rate: float = 0.001
    cnn_epochs: int = 50
    cnn_batch_size: int = 32
    cnn_use_augmentation: bool = True
    cnn_use_class_weights: bool = True
    cnn_backbone: str = 'custom'  # 'custom' or 'mobilenetv2'
    cnn_finetune: bool = True
    cnn_finetune_at: int = 100
    cnn_finetune_lr: float = 1e-5
    # Firefly optimization parameters
    firefly_population: int = 20
    firefly_generations: int = 30
    firefly_alpha: float = 0.2
    firefly_beta: float = 1.0
    firefly_gamma: float = 1.0


class CNNClassifier(BaseEstimator, ClassifierMixin):
    """Wrapper for CNN classifier on preprocessed images"""
    def __init__(
        self,
        input_shape,
        n_classes,
        filters,
        kernel_size,
        dense_units,
        dropout,
        lr,
        epochs,
        batch_size,
        use_augmentation=True,
        use_class_weights=True,
        backbone='custom',
        finetune=True,
        finetune_at=100,
        finetune_lr=1e-5,
    ):
        self.input_shape = input_shape
        self.n_classes = n_classes
        self.filters = filters
        self.kernel_size = kernel_size
        self.dense_units = dense_units
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.use_augmentation = use_augmentation
        self.use_class_weights = use_class_weights
        self.backbone = backbone
        self.finetune = finetune
        self.finetune_at = finetune_at
        self.finetune_lr = finetune_lr
        self.model = None
        self.classes_ = None
        self.label_encoder = {}
        self.base_model = None
        
    def _build_model(self):
        if self.backbone == 'mobilenetv2':
            inputs = tf.keras.Input(shape=self.input_shape)
            x = inputs
            if self.use_augmentation:
                x = tf.keras.layers.RandomFlip('horizontal')(x)
                x = tf.keras.layers.RandomRotation(0.08)(x)
                x = tf.keras.layers.RandomZoom(0.10)(x)
            x = tf.keras.layers.Rescaling(scale=2.0, offset=-1.0)(x)
            self.base_model = tf.keras.applications.MobileNetV2(
                input_shape=self.input_shape,
                include_top=False,
                weights='imagenet',
            )
            self.base_model.trainable = False
            x = self.base_model(x, training=False)
            x = GlobalAveragePooling2D()(x)
            x = Dropout(self.dropout)(x)
            x = Dense(self.dense_units, activation='relu')(x)
            x = Dropout(self.dropout)(x)
            outputs = Dense(self.n_classes, activation='softmax')(x)
            model = tf.keras.Model(inputs=inputs, outputs=outputs)
            model.compile(
                optimizer=Adam(learning_rate=self.lr),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy'],
            )
            return model

        model = Sequential()
        model.add(Input(shape=self.input_shape))
        if self.use_augmentation:
            model.add(tf.keras.layers.RandomFlip('horizontal'))
            model.add(tf.keras.layers.RandomRotation(0.08))
            model.add(tf.keras.layers.RandomZoom(0.10))
        model.add(Conv2D(self.filters[0], self.kernel_size, activation='relu', padding='same'))
        model.add(BatchNormalization())
        model.add(MaxPooling2D((2, 2)))

        for channels in self.filters[1:]:
            model.add(Conv2D(channels, self.kernel_size, activation='relu', padding='same'))
            model.add(BatchNormalization())
            model.add(MaxPooling2D((2, 2)))

        model.add(Flatten())
        model.add(Dense(self.dense_units, activation='relu'))
        model.add(Dropout(self.dropout))
        model.add(Dense(self.n_classes, activation='softmax'))
        model.compile(optimizer=Adam(learning_rate=self.lr),
                     loss='sparse_categorical_crossentropy',
                     metrics=['accuracy'])
        return model
    
    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        self.classes_ = np.unique(y)
        self.label_encoder = {label: idx for idx, label in enumerate(self.classes_)}
        y_encoded = np.array([self.label_encoder[label] for label in y])
        self.n_features_in_ = X.shape[-1] if hasattr(X, 'shape') and len(X.shape) > 1 else None
        
        if self.model is None:
            tf.keras.backend.clear_session()
            self.model = self._build_model()
        
        early_stop = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7)

        class_weight = None
        if self.use_class_weights:
            classes_idx = np.arange(len(self.classes_))
            weights = compute_class_weight(class_weight='balanced', classes=classes_idx, y=y_encoded)
            class_weight = {int(i): float(w) for i, w in enumerate(weights)}

        self.model.fit(
            X,
            y_encoded,
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=[early_stop, reduce_lr],
            verbose=0,
            shuffle=True,
            class_weight=class_weight,
            validation_split=0.1,
        )

        if self.backbone == 'mobilenetv2' and self.finetune and self.base_model is not None:
            self.base_model.trainable = True
            for layer in self.base_model.layers[:self.finetune_at]:
                layer.trainable = False
            self.model.compile(
                optimizer=Adam(learning_rate=self.finetune_lr),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy'],
            )
            finetune_epochs = max(3, self.epochs // 3)
            self.model.fit(
                X,
                y_encoded,
                epochs=finetune_epochs,
                batch_size=self.batch_size,
                callbacks=[early_stop, reduce_lr],
                verbose=0,
                shuffle=True,
                class_weight=class_weight,
                validation_split=0.1,
            )
        self.is_fitted_ = True
        return self
    
    def predict(self, X):
        if not getattr(self, 'is_fitted_', False):
            raise ValueError("This CNNClassifier instance is not fitted yet. Call 'fit' before using this estimator.")
        proba = self.model.predict(X, batch_size=self.batch_size, verbose=0)
        y_pred = np.argmax(proba, axis=1)
        reverse_encoder = {idx: label for label, idx in self.label_encoder.items()}
        return np.array([reverse_encoder[idx] for idx in y_pred])
    
    def predict_proba(self, X):
        if not getattr(self, 'is_fitted_', False):
            raise ValueError("This CNNClassifier instance is not fitted yet. Call 'fit' before using this estimator.")
        return self.model.predict(X, batch_size=self.batch_size, verbose=0)


def firefly_optimize_svm(X_train, y_train, X_val, y_val, cfg: ModelConfig):
    """Firefly Algorithm for SVM hyperparameter optimization"""
    n_fireflies = cfg.firefly_population
    n_iter = cfg.firefly_generations
    alpha = cfg.firefly_alpha
    beta = cfg.firefly_beta
    gamma = cfg.firefly_gamma
    
    # Parameter bounds: [log10(C), log10(gamma)] for better search space
    # C: 0.1 to 100, gamma: 0.0001 to 10
    bounds = np.array([[-1.0, 2.0], [-4.0, 1.0]])
    
    # Initialize firefly positions randomly
    fireflies = np.random.uniform(bounds[:, 0], bounds[:, 1], (n_fireflies, 2))
    intensity = np.zeros(n_fireflies)
    
    def evaluate_fitness(params):
        log_C, log_gamma = params
        C = 10 ** log_C
        gamma_val = 10 ** log_gamma
        clf = SVC(C=C, gamma=gamma_val, probability=True, class_weight='balanced', kernel='rbf', random_state=42)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_val_scaled)
        return accuracy_score(y_val, y_pred)
    
    # Evaluate initial intensities
    for i in range(n_fireflies):
        intensity[i] = evaluate_fitness(fireflies[i])
    
    best_idx = np.argmax(intensity)
    best_params = fireflies[best_idx].copy()
    best_fitness = intensity[best_idx]
    
    # Firefly algorithm iterations
    for iteration in range(n_iter):
        for i in range(n_fireflies):
            for j in range(n_fireflies):
                if intensity[j] > intensity[i]:
                    # Calculate distance
                    r = np.linalg.norm(fireflies[i] - fireflies[j])
                    # Attractiveness
                    beta_r = beta * np.exp(-gamma * r**2)
                    # Move firefly i towards j
                    fireflies[i] += beta_r * (fireflies[j] - fireflies[i]) + \
                                   alpha * (np.random.rand(2) - 0.5)
                    # Bound check
                    fireflies[i] = np.clip(fireflies[i], bounds[:, 0], bounds[:, 1])
                    # Evaluate new position
                    intensity[i] = evaluate_fitness(fireflies[i])
        
        # Update best
        current_best_idx = np.argmax(intensity)
        if intensity[current_best_idx] > best_fitness:
            best_fitness = intensity[current_best_idx]
            best_params = fireflies[current_best_idx].copy()
        
        # Reduce alpha
        alpha *= 0.97
    
    # Convert back from log space
    C_opt = 10 ** best_params[0]
    gamma_opt = 10 ** best_params[1]
    
    return {'C': float(C_opt), 'gamma': float(gamma_opt), 'fitness': best_fitness}


def build_estimator(cfg: ModelConfig, input_shape=None, n_classes=None):
    if cfg.model_type == 'svm' or cfg.model_type == 'firefly_svm':
        clf = SVC(C=cfg.svm_c, gamma=cfg.svm_gamma, probability=True, class_weight='balanced', kernel='rbf', random_state=42)
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', clf)
        ])
        return pipe
    elif cfg.model_type == 'rf':
        clf = RandomForestClassifier(n_estimators=cfg.rf_estimators, max_depth=cfg.rf_max_depth, class_weight='balanced', random_state=42)
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', clf)
        ])
        return pipe
    elif cfg.model_type == 'cnn':
        if not KERAS_AVAILABLE:
            raise ImportError('TensorFlow/Keras is required for CNN model. Install with: pip install tensorflow')
        if input_shape is None or n_classes is None:
            raise ValueError('input_shape and n_classes must be provided for CNN')
        return CNNClassifier(
            input_shape=input_shape,
            n_classes=n_classes,
            filters=cfg.cnn_filters,
            kernel_size=cfg.cnn_kernel_size,
            dense_units=cfg.cnn_dense_units,
            dropout=cfg.cnn_dropout,
            lr=cfg.cnn_learning_rate,
            epochs=cfg.cnn_epochs,
            batch_size=cfg.cnn_batch_size,
            use_augmentation=cfg.cnn_use_augmentation,
            use_class_weights=cfg.cnn_use_class_weights,
            backbone=cfg.cnn_backbone,
            finetune=cfg.cnn_finetune,
            finetune_at=cfg.cnn_finetune_at,
            finetune_lr=cfg.cnn_finetune_lr,
        )
    else:
        raise ValueError(f'Unsupported model_type: {cfg.model_type}')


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


def image_to_cnn_input(path: str, cfg: ModelConfig) -> np.ndarray:
    img = _load_image(path)
    img_p = preprocess_image(img, cfg.preprocess)
    return (img_p.astype(np.float32) / 255.0)


def _build_inputs(image_paths: List[str], cfg: ModelConfig) -> np.ndarray:
    if cfg.model_type == 'cnn':
        return np.stack([image_to_cnn_input(p, cfg) for p in image_paths], axis=0)
    return np.stack([image_to_features(p, cfg) for p in image_paths], axis=0)


def train_models(image_paths: List[str], abo_labels: List[str], rh_labels: List[str], cfg: ModelConfig) -> Dict[str, Any]:
    X = _build_inputs(image_paths, cfg)
    y_abo = np.array(abo_labels)
    y_rh = np.array(rh_labels)
    
    # For firefly optimization, use train/val split
    firefly_results = {}
    if cfg.model_type == 'firefly_svm':
        from sklearn.model_selection import train_test_split
        X_train, X_val, y_abo_train, y_abo_val = train_test_split(X, y_abo, test_size=0.2, random_state=42, stratify=y_abo)
        X_train_rh, X_val_rh, y_rh_train, y_rh_val = train_test_split(X, y_rh, test_size=0.2, random_state=42, stratify=y_rh)
        
        print("\nOptimizing ABO model with Firefly Algorithm...")
        abo_params = firefly_optimize_svm(X_train, y_abo_train, X_val, y_abo_val, cfg)
        print(f"Best ABO params: C={abo_params['C']:.3f}, gamma={abo_params['gamma']:.3f}, fitness={abo_params['fitness']:.3f}")
        
        print("\nOptimizing Rh model with Firefly Algorithm...")
        rh_params = firefly_optimize_svm(X_train_rh, y_rh_train, X_val_rh, y_rh_val, cfg)
        print(f"Best Rh params: C={rh_params['C']:.3f}, gamma={rh_params['gamma']:.3f}, fitness={rh_params['fitness']:.3f}")
        
        # Update config with optimized parameters
        cfg.svm_c = abo_params['C']
        cfg.svm_gamma = abo_params['gamma']
        firefly_results = {'abo': abo_params, 'rh': rh_params}
    
    input_shape = X.shape[1:] if cfg.model_type == 'cnn' else None
    n_classes_abo = len(np.unique(y_abo))
    n_classes_rh = len(np.unique(y_rh))

    abo_model = build_estimator(cfg, input_shape, n_classes_abo)
    rh_model = build_estimator(cfg, input_shape, n_classes_rh)

    abo_model.fit(X, y_abo)
    rh_model.fit(X, y_rh)
    
    result = {'abo': abo_model, 'rh': rh_model}
    if firefly_results:
        result['firefly_params'] = firefly_results

    return result


def evaluate_models(models: Dict[str, Any], image_paths: List[str], abo_labels: List[str], rh_labels: List[str], cfg: ModelConfig) -> Dict[str, Any]:
    X = _build_inputs(image_paths, cfg)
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
    X = _build_inputs(image_paths, cfg)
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
    X = _build_inputs(image_paths, cfg)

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
