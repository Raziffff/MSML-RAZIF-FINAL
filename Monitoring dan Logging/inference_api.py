"""
Drug Classification Inference API + Prometheus Metrics
Nama  : Muhamad Razif
Tujuan: Kriteria 4 (Basic) - Serving + Monitoring
"""

import os
import time
import warnings

from flask import Flask, request, jsonify, Response
import pandas as pd
import joblib

from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

warnings.filterwarnings("ignore")

# ============================================================
# SETUP FLASK
# ============================================================

app = Flask(__name__)

print("=" * 70)
print(" " * 18 + "DRUG MODEL INFERENCE API")
print(" " * 15 + "with Prometheus Monitoring")
print("=" * 70)

BASE_DIR = os.path.dirname(__file__)

# ============================================================
# PROMETHEUS METRICS
# ============================================================

# Total semua prediksi yang pernah dipanggil
prediction_counter = Counter(
    "drug_predictions_total",
    "Total number of predictions made",
)

# 🔹 Baru: total prediksi per kelas obat (pakai label 'drug')
prediction_by_class = Counter(
    "drug_predictions_by_class_total",
    "Total number of predictions per drug class",
    ["drug"],  # label nama kelas obat, misal DrugA, DrugB, dst
)

# Durasi proses /predict (detik) → otomatis bikin
#   drug_prediction_duration_seconds_sum
#   drug_prediction_duration_seconds_count
#   drug_prediction_duration_seconds_bucket
prediction_duration = Histogram(
    "drug_prediction_duration_seconds",
    "Time spent processing prediction request",
)

# Menyimpan nilai akurasi model (dari hasil training)
model_accuracy = Gauge(
    "drug_model_accuracy",
    "Current model accuracy score",
)

# Isi dengan nilai akurasi dari modelling.py (contoh 0.97)
model_accuracy.set(0.97)

print("\n✓ Prometheus metrics initialized:")
print("  • drug_predictions_total (Counter)")
print("  • drug_predictions_by_class_total (Counter dengan label 'drug')")
print("  • drug_prediction_duration_seconds (Histogram)")
print("  • drug_model_accuracy (Gauge)")

# ============================================================
# LOAD MODEL
# ============================================================

print("\n📂 Loading model.pkl ...")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

model = None
try:
    model = joblib.load(MODEL_PATH)
    print(f"✓ Model loaded from: {MODEL_PATH}")
except Exception as e:
    print(f"❌ Error loading model: {e}")

# ============================================================
# API ENDPOINTS
# ============================================================


@app.route("/")
def home():
    return jsonify(
        {
            "message": "Drug Classification API (Razif)",
            "version": "1.0",
            "endpoints": {
                "/": "Home",
                "/health": "Health check",
                "/predict": "Make prediction (POST)",
                "/metrics": "Prometheus metrics",
            },
        }
    )


@app.route("/health")
def health():
    return jsonify(
        {
            "status": "healthy" if model is not None else "model_not_loaded",
            "model_loaded": model is not None,
            "model_path": MODEL_PATH,
            "model_accuracy": float(model_accuracy._value.get()),
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    """
    Terima JSON dan kembalikan prediksi drug.

    Contoh body:
    {
      "Age": 30,
      "Sex": 0,
      "BP": 2,
      "Cholesterol": 1,
      "Na_to_K": 15.0
    }
    """
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    start_time = time.time()

    try:
        # Pakai force=True supaya tetap coba baca JSON
        data = request.get_json(force=True)

        if not isinstance(data, dict):
            raise ValueError('JSON body must be an object, e.g. {"Age": 30, ...}')

        # Validasi key yang wajib ada
        expected_keys = ["Age", "Sex", "BP", "Cholesterol", "Na_to_K"]
        missing = [k for k in expected_keys if k not in data]
        if missing:
            raise ValueError(f"Missing keys in JSON: {missing}")

        # Buat DataFrame 1 baris
        df = pd.DataFrame([data])

        # Prediksi
        prediction = model.predict(df)[0]

        # Probabilitas (kalau model mendukung)
        try:
            prediction_proba = model.predict_proba(df)[0].tolist()
        except Exception:
            prediction_proba = None

        # 🔹 Update metrics
        duration = time.time() - start_time

        # total semua request
        prediction_counter.inc()
        # histogram durasi
        prediction_duration.observe(duration)
        # total per kelas obat
        prediction_by_class.labels(drug=str(prediction)).inc()

        return jsonify(
            {
                "input": data,
                "prediction": str(prediction),
                "probability": prediction_proba,
                "duration_seconds": duration,
            }
        )

    except Exception as e:
        return jsonify(
            {
                "error": str(e),
                "message": "Failed to process prediction",
            }
        ), 400


@app.route("/metrics")
def metrics():
    """Endpoint untuk Prometheus scrape."""
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("🚀 Starting Flask inference server...")
    print("=" * 70)
    print("\n📍 Endpoints:")
    print("   • Home    : http://127.0.0.1:5001/")
    print("   • Health  : http://127.0.0.1:5001/health")
    print("   • Predict : http://127.0.0.1:5001/predict  (POST)")
    print("   • Metrics : http://127.0.0.1:5001/metrics")
    print("\n⚠️  Press CTRL + C to stop server")
    print("=" * 70 + "\n")

    app.run(host="127.0.0.1", port=5001, debug=False)
