# TensorFlow : 2.21.0
# Python     : 3.11

import os
import sys
import glob
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (
    RandomForestClassifier,
    IsolationForest
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error
)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Dropout
)
from tensorflow.keras.callbacks import EarlyStopping

# START
print("=" * 65)
print("EV BATTERY CHARGE COOLING SYSTEM")
print("AI MODEL TRAINING")
print("=" * 65)
print("\nPython version:")
print(sys.version)

print("\nTensorFlow version:")
print(tf.__version__)

# RANDOM SEED
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# PROJECT PATH
BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)
MODEL_FOLDER = os.path.join(
    BASE_DIR,
    "models"
)
os.makedirs(
    MODEL_FOLDER,
    exist_ok=True
)

print("\nProject folder:")
print(BASE_DIR)
print("\nModels folder:")
print(MODEL_FOLDER)

# 4. FIND DATASET
print("\nSearching for dataset...")
csv_files = glob.glob(
    os.path.join(
        BASE_DIR,
        "*.csv"
    )
)
xlsx_files = glob.glob(
    os.path.join(
        BASE_DIR,
        "*.xlsx"
    )
)
xls_files = glob.glob(
    os.path.join(
        BASE_DIR,
        "*.xls"
    )
)
all_files = (
    csv_files
    + xlsx_files
    + xls_files
)

if len(all_files) == 0:
    raise FileNotFoundError(
        "\nNo dataset found!\n\n"
        "Place your dataset file in:\n"
        + BASE_DIR
    )

print("\nDataset files found:")
for file in all_files:
    print(
        " -",
        os.path.basename(file)
    )

# Use first dataset
dataset_path = all_files[0]
print("\nUsing dataset:")
print(dataset_path)

# LOAD DATASET
print("\nLoading dataset...")
extension = os.path.splitext(
    dataset_path
)[1].lower()

if extension == ".csv":
    df = pd.read_csv(
        dataset_path
    )
elif extension in [".xlsx", ".xls"]:
    df = pd.read_excel(
        dataset_path
    )
else:
    raise ValueError(
        "Unsupported dataset format."
    )
print("\nDataset loaded successfully.")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# DISPLAY COLUMNS
print("\nDataset columns:")
for column in df.columns:
    print(" -", column)

# NORMALIZE COLUMN NAMES
df.columns = (
    df.columns
    .astype(str)
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

print("\nNormalized columns:")
for column in df.columns:
    print(" -", column)

# REQUIRED FEATURES
features = [
    "temperature",
    "voltage",
    "current",
    "mq2",
    "humidity"
]

print("\nChecking required sensor columns...")
missing_columns = [
    column
    for column in features
    if column not in df.columns
]

if len(missing_columns) > 0:
    print("\nMissing columns:")
    for column in missing_columns:
        print(" -", column)
    raise ValueError(
        "\nYour dataset must contain:\n"
        "temperature, voltage, current, mq2, humidity"
    )
print("All required columns found.")

# CONVERT SENSOR DATA TO NUMERIC
print("\nCleaning sensor data...")
for column in features:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# Remove invalid values
df = df.replace(
    [np.inf, -np.inf],
    np.nan
)
df = df.dropna(
    subset=features
)
df = df.reset_index(
    drop=True
)
print("Rows after cleaning:", len(df))

# DISPLAY DATA
print("\nFirst 10 rows:")
print(
    df[features].head(10)
)

def create_safety_level(row):
    temperature = float(row["temperature"])
    voltage = float(row["voltage"])
    current = float(row["current"])
    mq2 = float(row["mq2"])
    humidity = float(row["humidity"])

    # CRITICAL
    if (
        temperature >= 55
        or mq2 >= 450
        or voltage < 38
        or voltage > 58
        or (temperature >= 50 and current >= 28)
    ):
        return 2
    # WARNING
    elif (
        temperature >= 40
        or mq2 >= 300
        or current >= 28
        or humidity >= 80
        or voltage < 40
        or voltage > 56
    ):
        return 1
    # NORMAL
    else:
        return 0

# CREATE LABEL
if "alert_level" in df.columns:
    print("\nExisting alert_level found.")
    df["alert_level"] = pd.to_numeric(
        df["alert_level"],
        errors="coerce"
    )
    df = df.dropna(
        subset=["alert_level"]
    )
    df["alert_level"] = df["alert_level"].astype(int)
else:
    print("\nNo alert_level column found.")
    print("Creating safety levels...")
    df["alert_level"] = df.apply(
        create_safety_level,
        axis=1
    )

# SAFETY DISTRIBUTION
print("\nSafety level distribution:")
print(
    df["alert_level"]
    .value_counts()
    .sort_index()
)
print("\nSafety levels:")
print("0 = NORMAL")
print("1 = WARNING")
print("2 = CRITICAL")

# CHECK NUMBER OF CLASSES
number_of_classes = (
    df["alert_level"].nunique()
)
if number_of_classes < 2:
    raise ValueError(
        "\nERROR: Dataset contains only one safety class.\n\n"
        "Random Forest needs at least two classes.\n"
        "Check your temperature/current/MQ2 values."
    )

# FEATURES AND TARGET
X = df[features].astype(float)
y = df["alert_level"].astype(int)

# SCALE FEATURES
print("\nScaling sensor features...")
feature_scaler = StandardScaler()
X_scaled = feature_scaler.fit_transform(X)
scaler_path = os.path.join(
    MODEL_FOLDER,
    "feature_scaler.pkl"
)
joblib.dump(
    feature_scaler,
    scaler_path
)
print("Feature scaler saved.")

# RANDOM FOREST
print("\n")
print("=" * 65)
print("RANDOM FOREST")
print("=" * 65)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)
print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_split=2,
    min_samples_leaf=1,
    class_weight="balanced",
    random_state=SEED,
    n_jobs=-1
)
print("\nTraining Random Forest...")
rf_model.fit(
    X_train,
    y_train
)

# Prediction
rf_prediction = rf_model.predict(X_test)

# Accuracy
rf_accuracy = accuracy_score(
    y_test,
    rf_prediction
)
print("\nRandom Forest Accuracy:")
print(f"{rf_accuracy * 100:.2f}%")

# Classification report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        rf_prediction,
        labels=[0, 1, 2],
        target_names=["NORMAL", "WARNING", "CRITICAL"],
        zero_division=0
    )
)

# Confusion matrix
rf_cm = confusion_matrix(
    y_test,
    rf_prediction,
    labels=[0, 1, 2]
)
print("\nConfusion Matrix:")
print(rf_cm)

# Save RF
rf_path = os.path.join(
    MODEL_FOLDER,
    "random_forest_danger_model.pkl"
)
joblib.dump(
    rf_model,
    rf_path
)
print("\nRandom Forest saved:")
print(rf_path)

# ISOLATION FOREST
print("\n")
print("=" * 65)
print("ISOLATION FOREST")
print("=" * 65)

isolation_model = IsolationForest(
    n_estimators=200,
    contamination=0.05,
    random_state=SEED,
    n_jobs=-1
)
print("\nTraining Isolation Forest...")
isolation_model.fit(X_scaled)

# Predict
anomaly_prediction = isolation_model.predict(X_scaled)

df["anomaly"] = anomaly_prediction
normal_count = np.sum(anomaly_prediction == 1)
anomaly_count = np.sum(anomaly_prediction == -1)

print("\nNormal samples:", normal_count)
print("Anomaly samples:", anomaly_count)

# Save
isolation_path = os.path.join(
    MODEL_FOLDER,
    "isolation_forest_model.pkl"
)
joblib.dump(
    isolation_model,
    isolation_path
)
print("\nIsolation Forest saved:")
print(isolation_path)

# LSTM PREPARATION
print("\n")
print("=" * 65)
print("LSTM TEMPERATURE PREDICTION")
print("=" * 65)
lstm_data = df[features].values.astype(float)

# LSTM scaler
lstm_scaler = StandardScaler()
lstm_scaled = lstm_scaler.fit_transform(lstm_data)
lstm_scaler_path = os.path.join(
    MODEL_FOLDER,
    "lstm_scaler.pkl"
)
joblib.dump(
    lstm_scaler,
    lstm_scaler_path
)

# CREATE SEQUENCES
sequence_length = 10
X_lstm = []
y_lstm = []

print("\nCreating LSTM sequences...")
for i in range(sequence_length, len(lstm_scaled)):
    X_lstm.append(
        lstm_scaled[i - sequence_length:i]
    )
    y_lstm.append(
        lstm_scaled[i][0]
    )
X_lstm = np.array(X_lstm)
y_lstm = np.array(y_lstm)

print("\nLSTM input shape:")
print(X_lstm.shape)
print("\nLSTM target shape:")
print(y_lstm.shape)

# LSTM TRAIN / TEST
split_index = int(len(X_lstm) * 0.80)
X_lstm_train = X_lstm[:split_index]
X_lstm_test = X_lstm[split_index:]

y_lstm_train = y_lstm[:split_index]
y_lstm_test = y_lstm[split_index:]
print("\nLSTM training samples:", len(X_lstm_train))
print("LSTM testing samples:", len(X_lstm_test))

# CREATE LSTM
print("\nBuilding LSTM model...")
lstm_model = Sequential([
    Input(
        shape=(
            sequence_length,
            len(features)
        )
    ),
    LSTM(
        64,
        return_sequences=True
    ),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(
        16,
        activation="relu"
    ),
    Dense(1)
])

# COMPILE
lstm_model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)
print("\nLSTM model ready.")

# EARLY STOPPING
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

# TRAIN LSTM
print("\nStarting LSTM training...")
history = lstm_model.fit(
    X_lstm_train,
    y_lstm_train,
    validation_split=0.20,
    epochs=50,
    batch_size=32,
    callbacks=[early_stopping],
    verbose=1
)

# LSTM EVALUATION
print("\n")
print("=" * 65)
print("LSTM EVALUATION")
print("=" * 65)
lstm_loss, lstm_mae = lstm_model.evaluate(
    X_lstm_test,
    y_lstm_test,
    verbose=0
)
print("\nLSTM Test Loss:", round(lstm_loss, 6))
print("LSTM MAE:", round(lstm_mae, 6))

# TEMPERATURE PREDICTION
predicted_scaled = lstm_model.predict(
    X_lstm_test,
    verbose=0
)

# Convert prediction back to Celsius
prediction_matrix = np.zeros(
    (len(predicted_scaled), len(features))
)
prediction_matrix[:, 0] = predicted_scaled[:, 0]
predicted_temperature = (
    lstm_scaler.inverse_transform(prediction_matrix)[:, 0]
)
# Actual temperature
actual_matrix = np.zeros(
    (len(y_lstm_test), len(features))
)
actual_matrix[:, 0] = y_lstm_test
actual_temperature = (
    lstm_scaler.inverse_transform(actual_matrix)[:, 0]
)

# TEMPERATURE METRICS
temperature_mae = mean_absolute_error(
    actual_temperature,
    predicted_temperature
)
temperature_rmse = np.sqrt(
    mean_squared_error(
        actual_temperature,
        predicted_temperature
    )
)
print("\nTemperature Prediction MAE:")
print(f"{temperature_mae:.2f} °C")

print("\nTemperature Prediction RMSE:")
print(f"{temperature_rmse:.2f} °C")

# SAVE LSTM
lstm_path = os.path.join(
    MODEL_FOLDER,
    "lstm_temperature_model.keras"
)
lstm_model.save(lstm_path)

print("\nLSTM model saved:")
print(lstm_path)

# SAVE TRAINING HISTORY
history_path = os.path.join(
    MODEL_FOLDER,
    "lstm_training_history.csv"
)
history_df = pd.DataFrame(history.history)

history_df.to_csv(
    history_path,
    index=False
)
print("\nTraining history saved:")
print(history_path)


# SAVE PROCESSED DATASET
processed_path = os.path.join(
    MODEL_FOLDER,
    "processed_training_data.csv"
)
df.to_csv(
    processed_path,
    index=False
)
print("\nProcessed dataset saved:")
print(processed_path)

# SAVE MODEL INFORMATION
model_info = {
    "project": "EV Battery Charge Cooling System",
    "tensorflow_version": tf.__version__,
    "features": features,
    "random_forest": "Safety Level Classification",
    "isolation_forest": "Anomaly Detection",
    "lstm": "Future Temperature Prediction",
    "safety_levels": {
        0: "NORMAL",
        1: "WARNING",
        2: "CRITICAL"
    },
    "random_forest_accuracy": float(rf_accuracy),
    "temperature_mae": float(temperature_mae),
    "temperature_rmse": float(temperature_rmse)
}

model_info_path = os.path.join(
    MODEL_FOLDER,
    "model_info.pkl"
)

joblib.dump(
    model_info,
    model_info_path
)


# FINAL RESULT
print("\n")
print("=" * 65)
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nTensorFlow:", tf.__version__)

print("\nRandom Forest Accuracy:")
print(f"{rf_accuracy * 100:.2f}%")

print("\nLSTM Temperature MAE:")
print(f"{temperature_mae:.2f} °C")

print("\nLSTM Temperature RMSE:")
print(f"{temperature_rmse:.2f} °C")

print("\nSafety Levels:")
print("0 = NORMAL")
print("1 = WARNING")
print("2 = CRITICAL")

print("\nModels saved in:")
print(MODEL_FOLDER)

print("\nGenerated files:")
print("1. random_forest_danger_model.pkl")
print("2. isolation_forest_model.pkl")
print("3. lstm_temperature_model.keras")
print("4. feature_scaler.pkl")
print("5. lstm_scaler.pkl")
print("6. lstm_training_history.csv")
print("7. processed_training_data.csv")
print("8. model_info.pkl")

print("\n")
print("=" * 65)
print("EV BATTERY AI TRAINING FINISHED")
print("=" * 65)


