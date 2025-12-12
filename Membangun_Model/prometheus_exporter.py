"""
Prometheus Exporter untuk Drug Classification API
Nama : Muhamad Razif Akbar
"""

from flask import Flask, request, jsonify, Response
import requests
import time
import psutil
from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

app = Flask(__name__)

print("=" * 70)
print(" " * 10 + "PROMETHEUS EXPORTER - DRUG MODEL API")
print(" " * 18 + "Real-Time Monitoring")
print("=" * 70)

# ================================================================
# METRIK UNTUK API MODEL
# ================================================================

# Total request HTTP yang masuk ke exporter
REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP requests received by exporter",
)

# Waktu respon (latency) per request
REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
)

# Throughput sederhana (hitung berapa request yang pernah masuk)
THROUGHPUT = Counter(
    "http_requests_throughput",
    "Total incoming requests (for throughput)",
)

# ================================================================
# METRIK SISTEM (CPU & RAM)
# ================================================================

CPU_USAGE = Gauge(
    "system_cpu_usage",
    "System CPU usage percentage",
)

RAM_USAGE = Gauge(
    "system_ram_usage",
    "System RAM usage percentage",
)

print("\n✓ Metrics initialized:")
print("  1. http_requests_total")
print("  2. http_request_duration_seconds")
print("  3. http_requests_throughput")
print("  4. system_cpu_usage")
print("  5. system_ram_usage")

# ================================================================
# ENDPOINT /metrics UNTUK PROMETHEUS
# ================================================================


@app.route("/metrics", methods=["GET"])
def metrics():
    """Endpoint yang akan di-scrape Prometheus."""

    # Update CPU & RAM setiap kali /metrics dipanggil
    CPU_USAGE.set(psutil.cpu_percent(interval=1))
    RAM_USAGE.set(psutil.virtual_memory().percent)

    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


# ================================================================
# ENDPOINT /predict (PROXY KE inference_api.py MILIKMU)
# ================================================================


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    """
    Proxy:
    - menerima JSON dari client
    - forward ke Drug Classification API punyamu (inference_api.py)
    - sambil mengukur metrik HTTP di sisi exporter
    """
    if request.method == "OPTIONS":
        # Preflight CORS
        return "", 204

    start_time = time.time()

    # Hitung request & throughput
    REQUEST_COUNT.inc()
    THROUGHPUT.inc()

    # ❗ API tujuan = inference_api.py milik Razif
    target_url = "http://127.0.0.1:5001/predict"

    data = request.get_json(force=True)

    try:
        headers = {"Content-Type": "application/json"}
        response = requests.post(target_url, json=data, headers=headers, timeout=30)

        # Hitung durasi request
        duration = time.time() - start_time
        REQUEST_LATENCY.observe(duration)

        if response.status_code == 200:
            # Kalau response bisa di-parse JSON
            try:
                return jsonify(response.json()), 200
            except Exception:
                # Kalau bukan JSON murni
                return response.text, 200
        else:
            return jsonify({"error": response.text}), response.status_code

    except requests.exceptions.Timeout:
        duration = time.time() - start_time
        REQUEST_LATENCY.observe(duration)
        return jsonify({"error": "Model timeout"}), 504

    except requests.exceptions.ConnectionError:
        return jsonify(
            {
                "error": (
                    "Tidak bisa terhubung ke Drug API. "
                    "Pastikan inference_api.py sedang berjalan di port 5001."
                )
            }
        ), 503

    except Exception as e:
        print("❌ Error:", e)
        return jsonify({"error": str(e)}), 500


# ================================================================
# HEALTH CHECK & HOME
# ================================================================


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "healthy",
            "exporter": "prometheus_exporter_razif",
            "target_model_api": "http://127.0.0.1:5001/predict",
        }
    )


@app.route("/")
def home():
    return jsonify(
        {
            "message": "Prometheus Exporter for Drug Classification API (Razif)",
            "endpoints": {
                "/": "Home",
                "/health": "Health check",
                "/predict": "Proxy to model prediction (POST)",
                "/metrics": "Prometheus metrics",
            },
        }
    )


# ================================================================
# RUN SERVER
# ================================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("🚀 Starting Prometheus Exporter (Razif)...")
    print("=" * 70)
    print("\n📍 Endpoints:")
    print("   • Exporter : http://127.0.0.1:8000")
    print("   • Metrics  : http://127.0.0.1:8000/metrics")
    print("   • Predict  : http://127.0.0.1:8000/predict (POST)")
    print("   • Health   : http://127.0.0.1:8000/health")
    print("\n📡 Proxy target (model API):")
    print("   • http://127.0.0.1:5001/predict  (inference_api.py)")
    print("\n⚠️  Pastikan inference_api.py sudah running sebelum exporter ini.")
    print("=" * 70 + "\n")

    app.run(host="127.0.0.1", port=8000)
