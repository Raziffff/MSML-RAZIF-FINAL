import requests
import time

url = "http://127.0.0.1:5001/predict"

test_data = {
    "Age": 30,
    "Sex": 0,           # 0=Female, 1=Male
    "BP": 2,            # 0=LOW, 1=NORMAL, 2=HIGH
    "Cholesterol": 1,   # 0=NORMAL, 1=HIGH
    "Na_to_K": 15.0
}

# Kirim 5 request
for i in range(5):
    response = requests.post(url, json=test_data)
    print(f"Request {i+1}: {response.json()}")
    time.sleep(1)  # Delay 1 detik
