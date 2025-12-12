import requests
import time

url = "http://127.0.0.1:5001/predict"

test_data = {
    "Age": 30,
    "Sex": 0,       # 0=Female, 1=Male
    "BP": 2,        # 0=LOW, 1=NORMAL, 2=HIGH
    "Cholesterol": 1,  # 0=NORMAL, 1=HIGH
    "Na_to_K": 15.0
}

print("Mengirim request ke API...")
for i in range(20):
    response = requests.post(url, json=test_data)
    print(f"✓ Request {i+1}: {response.status_code}")
    time.sleep(2)  # Delay 2 detik
