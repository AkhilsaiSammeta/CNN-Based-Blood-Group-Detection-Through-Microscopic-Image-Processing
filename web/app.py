from __future__ import annotations
import os
from datetime import timedelta
from uuid import uuid4

from flask import Flask, render_template, request, redirect, url_for, session, flash, send_from_directory
from werkzeug.utils import secure_filename

# Ensure project root is on sys.path so we can import 'src' package when running from web/
import sys
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.bg_classifier.model import load_models, predict, predict_with_proba, ModelConfig
from src.bg_classifier.preprocess import PreprocessConfig
from src.bg_classifier.features import FeatureConfig

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def create_app() -> Flask:
    app = Flask(__name__, static_folder="static", template_folder="templates")
    app.config["SECRET_KEY"] = os.environ.get("APP_SECRET_KEY", "dev-secret-change-me")
    app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "uploads")
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(hours=8)

    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    # Try to load models at startup (support single set or side-by-side SVM/RF under artifacts/svm and artifacts/rf)
    base_dir = os.environ.get("MODELS_DIR", os.path.join(os.getcwd(), "artifacts"))
    app.config["MODELS_DIR"] = base_dir

    def _try_load(dir_path):
        try:
            if os.path.isdir(dir_path):
                return load_models(dir_path)
        except Exception:
            return None
        return None

    models_single = _try_load(base_dir)
    models_svm = _try_load(os.path.join(base_dir, 'svm'))
    models_rf = _try_load(os.path.join(base_dir, 'rf'))

    # Store available sets
    app.config["MODELS_SINGLE"] = models_single
    app.config["MODELS_SVM"] = models_svm
    app.config["MODELS_RF"] = models_rf

    # Build default ModelConfig similar to CLI
    mc = ModelConfig()
    mc.preprocess = PreprocessConfig(target_size=(224, 224), apply_clahe=True, clahe_clip=2.0, clahe_grid=(8, 8))
    mc.features = FeatureConfig(hsv_bins=(16, 16, 16), lbp_radius=2, lbp_points=16, lbp_method="uniform")
    app.config["MODEL_CFG"] = mc

    def login_required(view_func):
        from functools import wraps
        @wraps(view_func)
        def wrapper(*args, **kwargs):
            if session.get("user") != "admin":
                return redirect(url_for("login"))
            return view_func(*args, **kwargs)
        return wrapper

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "").strip()
            if username == "admin" and password == "admin":
                session["user"] = "admin"
                session.permanent = True
                return redirect(url_for("index"))
            flash("Invalid credentials", "error")
        return render_template("login.html")

    @app.route("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    @app.route("/")
    @login_required
    def index():
        models_ready = any([
            app.config.get("MODELS_SINGLE") is not None,
            app.config.get("MODELS_SVM") is not None,
            app.config.get("MODELS_RF") is not None,
        ])
        history = session.get("history", [])
        return render_template("index.html", models_ready=models_ready, history=history)

    @app.route("/predict", methods=["POST"])
    @login_required
    def do_predict():
        # Decide what to run: prefer comparison if both SVM and RF are available
        have_svm = app.config.get("MODELS_SVM") is not None
        have_rf = app.config.get("MODELS_RF") is not None
        have_single = app.config.get("MODELS_SINGLE") is not None

        if not (have_svm or have_rf or have_single):
            flash("Models not found. Train models and place them under 'artifacts' before predicting.", "error")
            return redirect(url_for("index"))
        if "file" not in request.files:
            flash("No file part in request", "error")
            return redirect(url_for("index"))
        file = request.files["file"]
        if file.filename == "":
            flash("No file selected", "error")
            return redirect(url_for("index"))
        if not allowed_file(file.filename):
            flash("Unsupported file type. Use JPG/PNG/BMP.", "error")
            return redirect(url_for("index"))

        fname = secure_filename(file.filename)
        # Ensure unique filename
        base, ext = os.path.splitext(fname)
        fname = f"{base}_{uuid4().hex[:8]}{ext}"
        save_path = os.path.join(app.config["UPLOAD_FOLDER"], fname)
        file.save(save_path)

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
            }

        # If both are present, run both
        if have_svm:
            details = predict_with_proba(app.config["MODELS_SVM"], [save_path], mc)
            if details:
                comparisons.append(_format_detail('SVM', details[0]))
        if have_rf:
            details = predict_with_proba(app.config["MODELS_RF"], [save_path], mc)
            if details:
                comparisons.append(_format_detail('Random Forest', details[0]))

        # Else fall back to single set and try to name it by classifier type
        result = None
        if not comparisons and have_single:
            details = predict_with_proba(app.config["MODELS_SINGLE"], [save_path], mc)
            if details:
                # Try to infer name
                name = 'Model'
                try:
                    clf = app.config["MODELS_SINGLE"]["abo"].named_steps.get('clf')
                    name = 'SVM' if clf.__class__.__name__.lower().startswith('svc') else 'Random Forest' if 'forest' in clf.__class__.__name__.lower() else 'Model'
                except Exception:
                    pass
                result = _format_detail(name, details[0])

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
        }
        if result:
            payload.update(result)

        # Keep a short history in session
        hist = session.get("history", [])
        # Store the first available summary (result or first comparison)
        summary = None
        if result:
            summary = result
        elif comparisons:
            summary = comparisons[0]
        if summary:
            hist.insert(0, {
                "filename": fname,
                "combined": summary.get("combined"),
                "shorthand": summary.get("shorthand"),
                "abo_conf": summary.get("abo_conf"),
                "rh_conf": summary.get("rh_conf"),
            })
        session["history"] = hist[:5]

        return render_template("index.html", models_ready=True, image=payload, result=payload if result else None, comparisons=comparisons, history=session["history"]) 

    @app.route("/reload-models", methods=["POST"])
    @login_required
    def reload_models():
        base_dir = app.config.get("MODELS_DIR")
        try:
            app.config["MODELS_SINGLE"] = load_models(base_dir) if os.path.isdir(base_dir) else None
            app.config["MODELS_SVM"] = load_models(os.path.join(base_dir, 'svm')) if os.path.isdir(os.path.join(base_dir, 'svm')) else None
            app.config["MODELS_RF"] = load_models(os.path.join(base_dir, 'rf')) if os.path.isdir(os.path.join(base_dir, 'rf')) else None
            flash("Models reloaded successfully.", "info")
        except Exception as e:
            flash(f"Failed to reload models: {e}", "error")
        return redirect(url_for("index"))

    @app.route("/uploads/<path:filename>")
    @login_required
    def uploaded_file(filename):
        return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

    return app


if __name__ == "__main__":
    app = create_app()
    # For local dev only
    app.run(host="127.0.0.1", port=5000, debug=True)


#   .\.venv\Scripts\python.exe "web\app.py" 