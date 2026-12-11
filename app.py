import os
import re
import json
import requests
from datetime import datetime
from collections import deque
import numpy as np
import joblib
from flask import Flask, render_template, jsonify, request
import tensorflow as tf

app = Flask(__name__)

# CONFIGURATION & API
GET_URL = "https://aislyntech.com/Api/50-get.php"
UPDATE_URL = "https://aislyntech.com/Api/51-update.php"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FOLDER = os.path.join(BASE_DIR, "models")

recorded_data = []

SEQUENCE_LENGTH = 10
feature_buffer = deque(maxlen=SEQUENCE_LENGTH)

# Global manual override states & hysteresis tracking
manual_overrides = {"light": "AUTO", "motor": "AUTO"}
is_cooling_active = False
is_overload_active = False






# LOAD AI MODELS
rf_model = None
feature_scaler = None
lstm_model = None
lstm_scaler = None

rf_path = os.path.join(MODEL_FOLDER, "random_forest_danger_model.pkl")
feat_scaler_path = os.path.join(MODEL_FOLDER, "feature_scaler.pkl")
lstm_path = os.path.join(MODEL_FOLDER, "lstm_temperature_model.keras")
lstm_scaler_path = os.path.join(MODEL_FOLDER, "lstm_scaler.pkl")

try:
    if os.path.exists(rf_path) and os.path.exists(feat_scaler_path):
        rf_model = joblib.load(rf_path)
        feature_scaler = joblib.load(feat_scaler_path)
        print("[INFO] Random Forest & Feature Scaler loaded.")
except Exception as e:
    print(f"[WARN] Random Forest loading failed: {e}")

try:
    if os.path.exists(lstm_path) and os.path.exists(lstm_scaler_path):
        lstm_model = tf.keras.models.load_model(lstm_path)
        lstm_scaler = joblib.load(lstm_scaler_path)
        print("[INFO] LSTM Model & LSTM Scaler loaded.")
except Exception as e:
    print(f"[WARN] LSTM loading failed: {e}")


def calculate_soc(voltage, current):
    # Prevents SOC from clamping to 0% when testing low-voltage sensors.
    if voltage <= 5.0:
        min_v, max_v = 0.0, 5.0
    elif voltage <= 15.0:
        min_v, max_v = 10.5, 14.4
    elif voltage <= 30.0:
        min_v, max_v = 21.0, 28.8
    else:
        min_v, max_v = 38.0, 58.0

    # Calculate base percentage
    soc = ((voltage - min_v) / (max_v - min_v)) * 100

    # Add slight current compensation
    if current > 0:
        soc += current * 0.1

    # Clamp safely between 0 and 100
    return round(max(0.0, min(100.0, soc)), 2)


def get_safety_status(batt_temp, volt, curr, mq2=100.0, humidity=50.0):
    if curr >= 1.21 and mq2 > 1200.0:
        return "CRITICAL", f"High Current ({curr:.2f}A) & Gas Surge (MQ2: {mq2:.0f})"

    # Returns exactly two values to avoid ValueError when unpacking
    return "NORMAL", "All parameters within normal operating limits."


def predict_future_temp():
    if lstm_model is None or lstm_scaler is None:
        return None
    if len(feature_buffer) < SEQUENCE_LENGTH:
        return None

    try:
        # Scale the initial sequence once
        raw_sequence = np.array(feature_buffer)
        current_scaled_seq = lstm_scaler.transform(raw_sequence)
    
        FUTURE_STEPS = 60 

        for _ in range(FUTURE_STEPS):
            lstm_input = np.expand_dims(current_scaled_seq, axis=0)
            
            # Predict next temp (Use model() instead of model.predict() for fast loop execution)
            pred_scaled = lstm_model(lstm_input, training=False)[0][0].numpy()
            
            # Prepare the next step's features (in scaled space)
            # Keep volt, curr, mq2, humidity same as the last known step, but update temperature
            next_scaled_features = current_scaled_seq[-1].copy()
            next_scaled_features[0] = pred_scaled
            
            # Shift sequence and append the new step
            current_scaled_seq = np.roll(current_scaled_seq, -1, axis=0)
            current_scaled_seq[-1] = next_scaled_features

        # Inverse transform the final predicted temperature after the loop finishes
        dummy = np.zeros((1, 5))
        dummy[0, 0] = current_scaled_seq[-1][0]
        final_pred_celsius = lstm_scaler.inverse_transform(dummy)[0, 0]
        
        return round(float(final_pred_celsius), 2)
    except Exception as e:
        print(f"[ERROR] LSTM 1-hr prediction failed: {e}")
        return None


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analysis')
def analysis():
    return render_template('analysis.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/api/set_control', methods=['POST'])
def set_control():
    global manual_overrides
    data = request.json or {}
    if 'light' in data:
        manual_overrides['light'] = data['light']
    if 'motor' in data:
        manual_overrides['motor'] = data['motor']
    return jsonify({"status": "success", "overrides": manual_overrides})


@app.route('/api/fetch_and_update', methods=['GET'])
def fetch_and_update():
    global recorded_data, feature_buffer, manual_overrides, is_cooling_active, is_overload_active
    try:
        resp = requests.get(GET_URL, timeout=8)

        # Resilient JSON parsing in case endpoint returns trailing braces like }}
        try:
            raw_response = resp.json()
        except Exception:
            cleaned = re.sub(r'\}\s*\}', '}', resp.text.strip())
            raw_response = json.loads(cleaned)

        # Handle nested data dict
        if "data" in raw_response and isinstance(raw_response["data"], dict):
            sensor_data = raw_response["data"]
        else:
            sensor_data = raw_response

        # Parse hardware fields safely
        batt_temp = float(sensor_data.get('batterytemperature', 30.0))
        room_temp = float(sensor_data.get('roomtemperature', 25.0))
        volt = float(sensor_data.get('voltage', 48.0))
        curr = float(sensor_data.get('current', 0.0))
        mq2 = float(sensor_data.get('mq2', 120.0))
        humidity = float(sensor_data.get('humidity', 55.0))

        feature_buffer.append([batt_temp, volt, curr, mq2, humidity])

        soc = calculate_soc(volt, curr)
        safety_status, safety_reason = get_safety_status(batt_temp, volt, curr, mq2, humidity)
        future_temp = predict_future_temp()

        # --- HYSTERESIS LOGIC ---

        # 1. Current Hysteresis (Load State)
        # Activates High Load at 1.26A, remains High until it drops back down to 1.21A
        if curr >= 1.21:
            is_overload_active = True
        elif curr <= 1.21:
            is_overload_active = False

        load_state = "HIGH" if is_overload_active else "NORMAL"

        # 2. Temperature Hysteresis (Cooling State)
        # Starts cooling at 31°C, continues cooling until it reaches 30°C
        if batt_temp >= 31.0:
            is_cooling_active = True
        elif batt_temp <= 30.0:
            is_cooling_active = False

        if load_state == "HIGH":
            light_state = "OFF"
            motor_state = "OFF"
        else:
            light_state = manual_overrides['light'] if manual_overrides['light'] != "AUTO" else "ON"
            motor_state = manual_overrides['motor'] if manual_overrides['motor'] != "AUTO" else "ON"

        # Notification checks using the new hysteresis state variables
        temp_alert = f"Because of High Temperature ({batt_temp:.2f}°C) Coolant is processing " if is_cooling_active else ""
        load_alert = f"Overload Alert: Current, Load is HIGH. Light and Motor OFF." if is_overload_active else ""

        try:
            requests.get(
                UPDATE_URL,
                params={'light': light_state, 'motor': motor_state, 'load': load_state},
                timeout=5
            )
        except requests.exceptions.RequestException:
            pass

        new_entry = {
            "s_no": len(recorded_data) + 1,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "batterytemperature": round(batt_temp, 2),
            "roomtemperature": round(room_temp, 2),
            "predicted_temperature": future_temp if future_temp is not None else f"Buffering ({len(feature_buffer)}/{SEQUENCE_LENGTH})",
            "voltage": round(volt, 2),
            "current": round(curr, 2),
            "mq2": round(mq2, 2),
            "humidity": round(humidity, 2),
            "soc": soc,
            "safety_status": safety_status,
            "safety_reason": safety_reason,
            "light": light_state,
            "motor": motor_state,
            "load": load_state,
            "temp_alert": temp_alert,
            "load_alert": load_alert
        }
        recorded_data.append(new_entry)
        return jsonify({"status": "success", "data": new_entry})

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/delete_all_data', methods=['POST'])
def delete_all_data():
    global recorded_data, feature_buffer, is_cooling_active, is_overload_active
    recorded_data.clear()
    feature_buffer.clear()
    is_cooling_active = False
    is_overload_active = False
    return jsonify({"status": "success", "message": "All data cleared."})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)