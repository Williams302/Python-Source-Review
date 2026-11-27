from base64 import b64encode
import functools
import importlib
import math
import pickle
import tempfile
import threading
import zipfile
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from pdf_report import render_pdf

ROOT = Path(__file__).resolve().parent
MAX_SOURCE = 256_000
MAX_ARCHIVE = 2_000_000
MAX_FILES = 12


def load_backend():
    runtime = importlib.import_module("artifacts.runtime")
    with (ROOT / "artifacts/model.pkl").open("rb") as file:
        model = pickle.load(file)  # Produced by build_model.py. Never load user uploads.

    def predict(code, verbose=False):
        if not runtime.is_valid_python(code):
            return {"error": "Authorship needs valid Python with 5–200 nonblank lines."}
        features = runtime.extract_all_features(code)
        vector = np.array([[features.get(name, 0.0) for name in model["features"]]], dtype=np.float32)
        score = float(model["pipeline"].predict_proba(vector)[0, 1])
        if not math.isfinite(score):
            return {"error": "The model returned an invalid score."}
        return {"label": "AI-generated" if score >= model["threshold"] else "Human-written", "ai_prob": score}

    runtime.predict_code_origin = predict
    runtime.run_bandit_scan = functools.partial(runtime.run_bandit_scan, timeout=8)
    runtime.MAX_PYTHON_BYTES = MAX_SOURCE
    runtime.MAX_IN_SCOPE_FILES = MAX_FILES
    runtime.MAX_ZIP_SOURCE_BYTES = MAX_ARCHIVE
    return runtime, model


def create_app(backend=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_ARCHIVE + 32_768
    slots = threading.BoundedSemaphore(1)
    if backend is None:
        backend = load_backend()
    runtime, model = backend

    @app.after_request
    def headers(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
        return response

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify(error="The upload exceeds the 2 MB request limit."), 413

    @app.get("/")
    def index():
        return render_template("index.html", model=model)

    @app.post("/scan")
    def scan():
        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            return jsonify(error="Submit from this application."), 403
        source = request.form.get("source", "")
        upload = request.files.get("file")
        if bool(source.strip()) == bool(upload and upload.filename):
            return jsonify(error="Paste Python source or choose one file."), 400
        if not slots.acquire(blocking=False):
            return jsonify(error="Another review is running. Try again shortly."), 429
        try:
            with tempfile.TemporaryDirectory(prefix="code-review-") as folder:
                root = Path(folder)
                if upload and upload.filename:
                    name = secure_filename(upload.filename)
                    suffix = Path(name).suffix.lower()
                    if suffix not in {".py", ".zip"}:
                        return jsonify(error="Choose a .py or .zip file."), 400
                    limit = MAX_SOURCE if suffix == ".py" else MAX_ARCHIVE
                    content = upload.stream.read(limit + 1)
                    if len(content) > limit or not content:
                        return jsonify(error="The file is empty or exceeds the size limit."), 400
                    path = root / name
                    path.write_bytes(content)
                    report = runtime.scan_zip(path) if suffix == ".zip" else runtime.scan_directory(root, target=name)
                else:
                    content = source.encode("utf-8")
                    if len(content) > MAX_SOURCE:
                        return jsonify(error="Python source exceeds 256 KB."), 400
                    (root / "snippet.py").write_bytes(content)
                    report = runtime.scan_directory(root, target="Pasted Python")
            if not report["files_attempted"]:
                return jsonify(error="No in-scope Python files were found."), 400
            report["model"] = {"name": model["name"], "threshold": model["threshold"],
                               "held_out_accuracy": model["accuracy"]}
            report["pdf"] = b64encode(render_pdf(report)).decode("ascii")
            return jsonify(report)
        except (ValueError, zipfile.BadZipFile, RuntimeError, OSError):
            return jsonify(error="The selected input could not be read. Use a valid Python file or a small ZIP containing Python source."), 400
        finally:
            slots.release()

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5050, debug=False)
