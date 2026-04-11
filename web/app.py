from __future__ import annotations
import os
import glob
import re
import sqlite3
from datetime import timedelta, datetime
from uuid import uuid4
from typing import Dict

from flask import Flask, render_template, request, redirect, url_for, session, flash, send_from_directory
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash

# Ensure project root is on sys.path so we can import 'src' package when running from web/
import sys
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.bg_classifier.model import load_models, predict_with_proba, ModelConfig
from src.bg_classifier.preprocess import PreprocessConfig
from src.bg_classifier.features import FeatureConfig

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _save_stage_image(upload_dir: str, token: str, stage_name: str, img) -> str | None:
    import cv2
    import numpy as np

    if img is None:
        return None
    out = img
    if isinstance(out, np.ndarray) and out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    filename = f"{token}_{stage_name}.jpg"
    path = os.path.join(upload_dir, filename)
    cv2.imwrite(path, out)
    return filename


def _build_processing_stage_images(image_path: str, upload_dir: str, token: str) -> Dict[str, str]:
    import cv2
    import numpy as np

    stage_files: Dict[str, str] = {}
    original = cv2.imread(image_path)
    if original is None:
        return stage_files

    # 1) Image acquisition
    f = _save_stage_image(upload_dir, token, 'acquisition', original)
    if f:
        stage_files['Image acquisition'] = f

    # 2) Image segmentation (largest ROI from Otsu mask)
    gray0 = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    blur0 = cv2.GaussianBlur(gray0, (5, 5), 0)
    _, mask0 = cv2.threshold(blur0, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel0 = np.ones((3, 3), np.uint8)
    mask0 = cv2.morphologyEx(mask0, cv2.MORPH_OPEN, kernel0, iterations=1)
    contours, _ = cv2.findContours(mask0, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    segmented = original
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        if w > 20 and h > 20:
            pad = 8
            x0 = max(0, x - pad)
            y0 = max(0, y - pad)
            x1 = min(original.shape[1], x + w + pad)
            y1 = min(original.shape[0], y + h + pad)
            segmented = original[y0:y1, x0:x1]
    f = _save_stage_image(upload_dir, token, 'segmentation', segmented)
    if f:
        stage_files['Image segmentation'] = f

    # 3) Gray conversion
    gray = cv2.cvtColor(segmented, cv2.COLOR_BGR2GRAY)
    f = _save_stage_image(upload_dir, token, 'gray', gray)
    if f:
        stage_files['Gray conversion'] = f

    # 4) Thresholding
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    f = _save_stage_image(upload_dir, token, 'threshold', thresh)
    if f:
        stage_files['Thresholding'] = f

    # 5) Morphological processing
    kernel = np.ones((3, 3), np.uint8)
    morph = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    morph = cv2.morphologyEx(morph, cv2.MORPH_CLOSE, kernel, iterations=1)
    f = _save_stage_image(upload_dir, token, 'morphology', morph)
    if f:
        stage_files['Morphological processing'] = f

    # 6) HSL luminance plane (OpenCV uses HLS)
    hls = cv2.cvtColor(segmented, cv2.COLOR_BGR2HLS)
    luminance = hls[:, :, 1]
    f = _save_stage_image(upload_dir, token, 'hsl_luminance', luminance)
    if f:
        stage_files['HSL luminance plane'] = f

    return stage_files


def _parse_latest_metrics_from_logs(log_patterns: list[str]) -> Dict[str, Dict[str, float]]:
    candidates: list[str] = []
    for pattern in log_patterns:
        candidates.extend(glob.glob(pattern))
    if not candidates:
        return {}
    latest = max(candidates, key=os.path.getmtime)
    try:
        with open(latest, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
    except Exception:
        return {}
    def _extract_block(title: str) -> Dict[str, float]:
        pattern = re.compile(
            rf"=== {title} Metrics ===\s*"
            r"ABO Accuracy:\s*([0-9.]+)\s*"
            r"ABO F1 Score:\s*([0-9.]+)\s*"
            r"Rh Accuracy:\s*([0-9.]+)\s*"
            r"Rh F1 Score:\s*([0-9.]+)",
            re.MULTILINE,
        )
        m = pattern.search(content)
        if not m:
            return {}
        return {
            'abo_accuracy': float(m.group(1)),
            'abo_f1': float(m.group(2)),
            'rh_accuracy': float(m.group(3)),
            'rh_f1': float(m.group(4)),
        }
    parsed: Dict[str, Dict[str, float]] = {}
    val = _extract_block('Validation')
    test = _extract_block('Test')
    if val:
        parsed['validation'] = val
    if test:
        parsed['test'] = test
    return parsed


def create_app() -> Flask:
    app = Flask(__name__, static_folder="static", template_folder="templates")
    app.config["SECRET_KEY"] = os.environ.get("APP_SECRET_KEY", "dev-secret-change-me")
    app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "uploads")
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(hours=8)
    app.config["DB_PATH"] = os.environ.get("APP_DB_PATH", os.path.join(os.path.dirname(__file__), "app.db"))
    app.config["REPORTS_DIR"] = os.path.join(BASE_DIR, "reports")

    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(app.config["REPORTS_DIR"], exist_ok=True)

    def _get_db_conn() -> sqlite3.Connection:
        conn = sqlite3.connect(app.config["DB_PATH"])
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db() -> None:
        with _get_db_conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    email TEXT UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    filename TEXT NOT NULL,
                    combined TEXT,
                    shorthand TEXT,
                    abo TEXT,
                    rh TEXT,
                    abo_conf REAL,
                    rh_conf REAL,
                    report_path TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id)
                );
                """
            )
            cur = conn.execute("SELECT id FROM users WHERE username = ?", ("admin",))
            if cur.fetchone() is None:
                conn.execute(
                    "INSERT INTO users(username, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                    (
                        "admin",
                        "admin@example.local",
                        generate_password_hash("admin"),
                        datetime.utcnow().isoformat(),
                    ),
                )

    def _get_user_by_username(username: str):
        with _get_db_conn() as conn:
            return conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()

    def _create_user(username: str, email: str, password: str) -> None:
        with _get_db_conn() as conn:
            conn.execute(
                "INSERT INTO users(username, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (username, email or None, generate_password_hash(password), datetime.utcnow().isoformat()),
            )

    def _write_prediction_report(username: str, filename: str, detail: dict) -> str:
        stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        report_name = f"{username}_{stamp}_{uuid4().hex[:6]}.txt"
        report_path = os.path.join(app.config["REPORTS_DIR"], report_name)
        lines = [
            "CNN-Based Blood Group Detection Through Microscopic Image Processing",
            "=" * 64,
            f"Generated (UTC): {datetime.utcnow().isoformat()}",
            f"User: {username}",
            f"Image: {filename}",
            "",
            "Prediction",
            "-" * 12,
            f"Combined: {detail.get('combined')}",
            f"Shorthand: {detail.get('shorthand')}",
            f"ABO: {detail.get('abo')}",
            f"Rh: {detail.get('rh')}",
            f"ABO confidence: {('%.4f' % detail.get('abo_conf')) if detail.get('abo_conf') is not None else 'N/A'}",
            f"Rh confidence: {('%.4f' % detail.get('rh_conf')) if detail.get('rh_conf') is not None else 'N/A'}",
        ]
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return os.path.relpath(report_path, BASE_DIR)

    def _save_test_record(user_id: int, detail: dict, filename: str, report_rel_path: str) -> None:
        abo_conf_raw = detail.get("abo_conf")
        rh_conf_raw = detail.get("rh_conf")
        abo_conf = float(abo_conf_raw) if abo_conf_raw is not None else None
        rh_conf = float(rh_conf_raw) if rh_conf_raw is not None else None
        with _get_db_conn() as conn:
            conn.execute(
                """
                INSERT INTO tests(
                    user_id, filename, combined, shorthand, abo, rh,
                    abo_conf, rh_conf, report_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    filename,
                    detail.get("combined"),
                    detail.get("shorthand"),
                    detail.get("abo"),
                    detail.get("rh"),
                    abo_conf,
                    rh_conf,
                    report_rel_path,
                    datetime.utcnow().isoformat(),
                ),
            )

    def _recent_tests(user_id: int, limit: int = 5) -> list[dict]:
        with _get_db_conn() as conn:
            rows = conn.execute(
                """
                SELECT filename, combined, shorthand, abo_conf, rh_conf, report_path, created_at
                FROM tests
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    _init_db()

    # Try to load models at startup for staged inference: SVM -> Firefly-SVM -> CNN
    base_dir = os.environ.get("MODELS_DIR", os.path.join(os.getcwd(), "artifacts"))
    app.config["MODELS_DIR"] = base_dir

    def _try_load(dir_path):
        try:
            if os.path.isdir(dir_path):
                return load_models(dir_path)
        except Exception:
            return None
        return None

    def _resolve_model_dir(candidate: str):
        if os.path.isdir(candidate) and os.path.isfile(os.path.join(candidate, 'abo_model.joblib')) and os.path.isfile(os.path.join(candidate, 'rh_model.joblib')):
            return candidate
        nested = os.path.join(candidate, os.path.basename(candidate))
        if os.path.isdir(nested) and os.path.isfile(os.path.join(nested, 'abo_model.joblib')) and os.path.isfile(os.path.join(nested, 'rh_model.joblib')):
            return nested
        return None

    def _extract_cnn_target_size(models) -> tuple[int, int] | None:
        if not models:
            return None
        try:
            abo_model = models.get('abo')
            shape = getattr(abo_model, 'input_shape', None)
            if isinstance(shape, (tuple, list)) and len(shape) >= 2:
                h, w = int(shape[0]), int(shape[1])
                if h > 0 and w > 0:
                    return (h, w)
        except Exception:
            pass
        return None

    svm_dir = _resolve_model_dir(os.path.join(base_dir, 'svm'))
    firefly_dir = _resolve_model_dir(os.path.join(base_dir, 'firefly_svm'))
    cnn_dir = _resolve_model_dir(os.path.join(base_dir, 'cnn'))

    models_svm = _try_load(svm_dir) if svm_dir else None
    models_firefly = _try_load(firefly_dir) if firefly_dir else None
    models_cnn = _try_load(cnn_dir) if cnn_dir else None

    # Store available staged models
    app.config["MODELS_SVM"] = models_svm
    app.config["MODELS_FIREFLY"] = models_firefly
    app.config["MODELS_CNN"] = models_cnn

    # Build default ModelConfig similar to CLI
    mc = ModelConfig()
    mc.preprocess = PreprocessConfig(target_size=(224, 224), apply_clahe=True, clahe_clip=2.0, clahe_grid=(8, 8))
    mc.features = FeatureConfig(hsv_bins=(16, 16, 16), lbp_radius=2, lbp_points=16, lbp_method="uniform")

    cnn_target_size = _extract_cnn_target_size(models_cnn)
    if cnn_target_size is not None:
        mc.preprocess.target_size = cnn_target_size

    app.config["MODEL_CFG"] = mc

    # Load latest available metrics for UI dashboard (parsed from training logs)
    app.config["TRAINING_METRICS"] = {
        'svm': _parse_latest_metrics_from_logs([
            os.path.join(base_dir, '..', 'logs', 'svm*.log'),
            os.path.join(base_dir, '..', 'logs', '*svm_retrain*.log'),
        ]),
        'firefly_svm': _parse_latest_metrics_from_logs([
            os.path.join(base_dir, '..', 'logs', 'firefly*.log'),
            os.path.join(base_dir, '..', 'logs', '*firefly_retrain*.log'),
        ]),
        'cnn': _parse_latest_metrics_from_logs([
            os.path.join(base_dir, '..', 'logs', 'cnn_retrain*.log'),
            os.path.join(base_dir, '..', 'logs', 'cnn_training*.log'),
        ]),
    }

    def login_required(view_func):
        from functools import wraps
        @wraps(view_func)
        def wrapper(*args, **kwargs):
            if not session.get("user_id"):
                return redirect(url_for("login"))
            return view_func(*args, **kwargs)
        return wrapper

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if session.get("user_id"):
            return redirect(url_for("index"))
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "").strip()
            user = _get_user_by_username(username)
            if user and check_password_hash(user["password_hash"], password):
                session["user_id"] = int(user["id"])
                session["username"] = user["username"]
                session.permanent = True
                return redirect(url_for("index"))
            flash("Invalid credentials", "error")
        return render_template("login.html", active_tab="login")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if session.get("user_id"):
            return redirect(url_for("index"))
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            email = request.form.get("email", "").strip()
            password = request.form.get("password", "").strip()
            confirm = request.form.get("confirm_password", "").strip()

            if len(username) < 3:
                flash("Username must be at least 3 characters.", "error")
                return render_template("login.html", active_tab="register")
            if len(password) < 6:
                flash("Password must be at least 6 characters.", "error")
                return render_template("login.html", active_tab="register")
            if password != confirm:
                flash("Passwords do not match.", "error")
                return render_template("login.html", active_tab="register")

            try:
                _create_user(username, email, password)
                flash("Registration successful. Please login.", "info")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("Username or email already exists.", "error")
        return render_template("login.html", active_tab="register")

    @app.route("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    @app.route("/")
    @login_required
    def index():
        raw_user_id = session.get("user_id")
        if raw_user_id is None:
            session.clear()
            return redirect(url_for("login"))
        try:
            user_id = int(str(raw_user_id))
        except (TypeError, ValueError):
            session.clear()
            return redirect(url_for("login"))
        models_ready = app.config.get("MODELS_CNN") is not None
        history = _recent_tests(user_id, limit=5)
        return render_template(
            "index.html",
            models_ready=models_ready,
            history=history,
            training_metrics=app.config.get("TRAINING_METRICS", {}),
            current_user=session.get("username"),
        )

    @app.route("/predict", methods=["POST"])
    @login_required
    def do_predict():
        # Staged pipeline: preprocess -> SVM -> Firefly-SVM -> CNN(final)
        have_svm = app.config.get("MODELS_SVM") is not None
        have_firefly = app.config.get("MODELS_FIREFLY") is not None
        have_cnn = app.config.get("MODELS_CNN") is not None

        if not have_cnn:
            flash("CNN models not found. Please train and place them under 'artifacts/cnn' before predicting.", "error")
            return redirect(url_for("index"))
        if "file" not in request.files:
            flash("No file part in request", "error")
            return redirect(url_for("index"))
        file = request.files["file"]
        filename = file.filename or ""
        if filename == "":
            flash("No file selected", "error")
            return redirect(url_for("index"))
        if not allowed_file(filename):
            flash("Unsupported file type. Use JPG/PNG/BMP.", "error")
            return redirect(url_for("index"))

        fname = secure_filename(filename)
        # Ensure unique filename
        base, ext = os.path.splitext(fname)
        fname = f"{base}_{uuid4().hex[:8]}{ext}"
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], fname)
        file.save(save_path)

        stage_token = os.path.splitext(fname)[0]
        stage_files = _build_processing_stage_images(save_path, app.config["UPLOAD_FOLDER"], stage_token)

        # Gather prediction and simple quality metrics
        import cv2
        from src.bg_classifier.preprocess import variance_of_laplacian

        mc = app.config["MODEL_CFG"]

        comparisons = []

        def _format_detail(name: str, detail: dict) -> dict:
            abo_label = detail.get('abo')
            rh_label = detail.get('rh')
            sign = '+' if str(rh_label).lower() == 'positive' else '-' if rh_label is not None else ''
            combined = f"{abo_label} {rh_label}" if (abo_label and rh_label) else None
            shorthand = f"{abo_label}{sign}" if abo_label else None
            stage_notes = {
                'SVM': 'Feature-based baseline classifier using handcrafted image descriptors.',
                'Firefly-SVM': 'SVM with Firefly optimization to tune hyperparameters for better separation.',
                'CNN (Final)': 'Deep image model that learns visual patterns directly; used as final validated output.',
            }
            # Pair classes with probs for UI
            abo_pairs = []
            if detail.get('abo_classes') and detail.get('abo_proba'):
                for cls, prob in zip(detail['abo_classes'], detail['abo_proba']):
                    abo_pairs.append({'label': cls, 'prob': float(prob)})
            rh_pairs = []
            if detail.get('rh_classes') and detail.get('rh_proba'):
                for cls, prob in zip(detail['rh_classes'], detail['rh_proba']):
                    rh_pairs.append({'label': cls, 'prob': float(prob)})
            return {
                'name': name,
                'abo': abo_label,
                'rh': rh_label,
                'combined': combined,
                'shorthand': shorthand,
                'abo_conf': detail.get('abo_conf'),
                'rh_conf': detail.get('rh_conf'),
                'abo_proba_pairs': abo_pairs,
                'rh_proba_pairs': rh_pairs,
                'note': stage_notes.get(name, ''),
            }

        # Run in strict stage order; CNN is the final validated output.
        stages = [
            ('SVM', 'MODELS_SVM', 'svm'),
            ('Firefly-SVM', 'MODELS_FIREFLY', 'firefly_svm'),
            ('CNN (Final)', 'MODELS_CNN', 'cnn'),
        ]

        result = None
        for stage_name, stage_key, stage_model_type in stages:
            models = app.config.get(stage_key)
            if models is None:
                continue
            mc.model_type = stage_model_type
            if stage_model_type == 'cnn':
                cnn_target_size = _extract_cnn_target_size(models)
                if cnn_target_size is not None:
                    mc.preprocess.target_size = cnn_target_size
            details = predict_with_proba(models, [save_path], mc)
            if details:
                formatted = _format_detail(stage_name, details[0])
                comparisons.append(formatted)
                if stage_model_type == 'cnn':
                    result = formatted

        # Image info
        img = cv2.imread(save_path)
        h, w = (img.shape[0], img.shape[1]) if img is not None else (None, None)
        blur = variance_of_laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)) if img is not None else None

        payload = {
            "filename": fname,
            "image_url": url_for("uploaded_file", filename=fname),
            "width": w,
            "height": h,
            "blur_var": float(blur) if blur is not None else None,
            "final_model": "CNN",
            "processing_stages": [],
        }

        processing_notes = {
            'Image acquisition': 'Original captured sample image from camera input.',
            'Image segmentation': 'Extracts main blood-sample region to reduce background complexity.',
            'Gray conversion': 'Converts image to single intensity channel for simpler analysis.',
            'Thresholding': 'Converts grayscale to binary mask to separate foreground/background.',
            'Morphological processing': 'Refines binary structures using open/close operations.',
            'HSL luminance plane': 'Keeps luminance (lightness) information from HSL/HLS color space.',
        }
        for name, stage_fname in stage_files.items():
            payload["processing_stages"].append({
                "name": name,
                "url": url_for("uploaded_file", filename=stage_fname),
                "note": processing_notes.get(name, ''),
            })
        if result:
            payload.update(result)

        raw_user_id = session.get("user_id")
        try:
            user_id = int(raw_user_id) if raw_user_id is not None else None
        except (TypeError, ValueError):
            user_id = None
        if result and user_id:
            report_rel = _write_prediction_report(session.get("username", "user"), fname, result)
            _save_test_record(user_id, result, fname, report_rel)
        history = _recent_tests(user_id, limit=5) if user_id else []

        return render_template(
            "index.html",
            models_ready=True,
            image=payload,
            result=payload if result else None,
            comparisons=comparisons,
            history=history,
            training_metrics=app.config.get("TRAINING_METRICS", {}),
            current_user=session.get("username"),
        ) 

    @app.route("/reload-models", methods=["POST"])
    @login_required
    def reload_models():
        base_dir = app.config.get("MODELS_DIR") or os.path.join(os.getcwd(), "artifacts")
        try:
            app.config["MODELS_SVM"] = load_models(os.path.join(base_dir, 'svm')) if os.path.isdir(os.path.join(base_dir, 'svm')) else None
            app.config["MODELS_FIREFLY"] = load_models(os.path.join(base_dir, 'firefly_svm')) if os.path.isdir(os.path.join(base_dir, 'firefly_svm')) else None
            cnn_base = os.path.join(base_dir, 'cnn')
            if os.path.isdir(cnn_base) and os.path.isfile(os.path.join(cnn_base, 'abo_model.joblib')):
                app.config["MODELS_CNN"] = load_models(cnn_base)
            elif os.path.isdir(os.path.join(cnn_base, 'cnn')):
                app.config["MODELS_CNN"] = load_models(os.path.join(cnn_base, 'cnn'))
            else:
                app.config["MODELS_CNN"] = None
            mc = app.config.get("MODEL_CFG")
            if mc is not None:
                cnn_target_size = _extract_cnn_target_size(app.config.get("MODELS_CNN"))
                if cnn_target_size is not None:
                    mc.preprocess.target_size = cnn_target_size
            flash("Models reloaded successfully.", "info")
        except Exception as e:
            flash(f"Failed to reload models: {e}", "error")
        return redirect(url_for("index"))

    @app.route("/uploads/<path:filename>")
    @login_required
    def uploaded_file(filename):
        return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

    @app.route("/reports/<path:filename>")
    @login_required
    def download_report(filename):
        return send_from_directory(app.config["REPORTS_DIR"], filename)

    return app


if __name__ == "__main__":
    app = create_app()
    # Read host and port from environment variables, defaulting to local dev values
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", 5000))
    app.run(host=host, port=port, debug=True)


# To run on Ubuntu/Linux: python3 web/app.py
# To run on Windows: .\.venv\Scripts\python.exe "web\app.py"