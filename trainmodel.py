import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, classification_report, confusion_matrix
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import warnings
import os
import pickle
warnings.filterwarnings('ignore')

# ------------------------------
# 1. Load the data
# ------------------------------
df = pd.read_csv('cleaned_uhi_data.csv')
df['Date'] = pd.to_datetime(df['Date'])

# ------------------------------
# 2. Feature engineering
# ------------------------------
# Cyclical encodings
df['month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)
df['doy_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
df['doy_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

# Select features
feature_cols = ['Month', 'day_of_year', 'week_of_year', 'day_of_week',
                'longitude', 'latitude', 'location_code',
                'month_sin', 'month_cos', 'doy_sin', 'doy_cos',
                'dow_sin', 'dow_cos']

target_col = 'Temperature_C'
SEQUENCE_LENGTH = 7

# Build sequence samples per location for CNN+LSTM training.
# Each sample uses the prior SEQUENCE_LENGTH days to predict the next day's temperature.
seq_X = []
seq_y = []
seq_dates = []
for code, group in df.sort_values(['location_code', 'Date']).groupby('location_code'):
    group = group.reset_index(drop=True)
    feature_values = group[feature_cols].astype(float).values
    target_values = group[target_col].astype(float).values
    dates = group['Date']
    for i in range(SEQUENCE_LENGTH, len(group)):
        seq_X.append(feature_values[i - SEQUENCE_LENGTH:i])
        seq_y.append(target_values[i])
        seq_dates.append(dates.iloc[i])

seq_X = np.asarray(seq_X)
seq_y = np.asarray(seq_y)
seq_dates = np.asarray(seq_dates, dtype='datetime64[ns]')

print(f"Generated {len(seq_X)} sequence samples using {SEQUENCE_LENGTH}-day history.")

# Keep raw feature rows for classification training.
y_clf = (df[target_col] > 30).astype(int)

# ------------------------------
# 3. Chronological split (with fallback)
# ------------------------------
df_sorted = df.sort_values('Date').reset_index(drop=True)

X_clf = df_sorted[feature_cols].astype(float)
y_reg = df_sorted[target_col].astype(float)
y_clf_sorted = y_clf.loc[df_sorted.index]

train_mask = df_sorted['Date'] < '2024-01-01'
test_mask = df_sorted['Date'] >= '2024-01-01'

if train_mask.sum() == 0 or test_mask.sum() == 0:
    print("No data in 2024, using chronological 80/20 split.")
    split_idx = int(0.8 * len(df_sorted))
    train_mask = np.zeros(len(df_sorted), dtype=bool)
    train_mask[:split_idx] = True
    test_mask = ~train_mask

X_clf_train_full, X_clf_test = X_clf[train_mask], X_clf[test_mask]
y_clf_train_full, y_clf_test = y_clf_sorted[train_mask], y_clf_sorted[test_mask]

print(f"\nTrain size: {len(X_clf_train_full)}")
print(f"Test size:  {len(X_clf_test)}")
print(f"Test set contains hot class: {y_clf_test.sum()} out of {len(y_clf_test)}")

# Sequence-based regression split based on completed target date
train_mask_seq = seq_dates < np.datetime64('2024-01-01')
test_mask_seq = seq_dates >= np.datetime64('2024-01-01')

if train_mask_seq.sum() == 0 or test_mask_seq.sum() == 0:
    print("No sequence data in 2024, using chronological 80/20 split for sequences.")
    split_idx = int(0.8 * len(seq_X))
    train_mask_seq = np.zeros(len(seq_X), dtype=bool)
    train_mask_seq[:split_idx] = True
    test_mask_seq = ~train_mask_seq

X_reg_train_full, X_reg_test = seq_X[train_mask_seq], seq_X[test_mask_seq]
y_reg_train_full, y_reg_test = seq_y[train_mask_seq], seq_y[test_mask_seq]

print(f"Sequence regression train size: {len(X_reg_train_full)}")
print(f"Sequence regression test size: {len(X_reg_test)}")

# Split training into train/validation (80/20) – preserve time order
split_idx = int(0.8 * len(X_reg_train_full))
X_reg_train, X_reg_val = (
    X_reg_train_full[:split_idx],
    X_reg_train_full[split_idx:]
)
y_reg_train, y_reg_val = (
    y_reg_train_full[:split_idx],
    y_reg_train_full[split_idx:]
)

# ------------------------------
# 4. Scale features for neural network
# ------------------------------
scaler = StandardScaler()
num_features = X_reg_train.shape[2]
X_train_flat = X_reg_train.reshape(-1, num_features)
X_val_flat = X_reg_val.reshape(-1, num_features)
X_test_flat = X_reg_test.reshape(-1, num_features)

X_train_scaled = scaler.fit_transform(X_train_flat).reshape(X_reg_train.shape)
X_val_scaled = scaler.transform(X_val_flat).reshape(X_reg_val.shape)
X_test_scaled = scaler.transform(X_test_flat).reshape(X_reg_test.shape)

# ------------------------------
# 5. CNN+LSTM model for regression (MAE and RMSE)
# ------------------------------
reg_model = models.Sequential([
    layers.Input(shape=(X_train_scaled.shape[1], X_train_scaled.shape[2])),
    layers.Conv1D(32, kernel_size=2, padding='same', activation='relu'),
    layers.MaxPooling1D(pool_size=2),
    layers.Dropout(0.2),
    layers.LSTM(64, return_sequences=False),
    layers.Dropout(0.2),
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(1)
])

reg_model.compile(optimizer='adam', loss='mse', metrics=['mae', 'mse'])
early_stop = callbacks.EarlyStopping(monitor='val_mae', patience=20, restore_best_weights=True)

print("\nTraining regression model...")
history = reg_model.fit(
    X_train_scaled, y_reg_train,
    validation_data=(X_val_scaled, y_reg_val),
    epochs=200,
    batch_size=64,
    callbacks=[early_stop],
    verbose=1
)

# ------------------------------
# 6. Plot training/validation MAE and RMSE
# ------------------------------
plt.figure(figsize=(12, 5))

# MAE plot
plt.subplot(1, 2, 1)
plt.plot(history.history['mae'], label='Train MAE')
plt.plot(history.history['val_mae'], label='Validation MAE')
plt.xlabel('Epochs')
plt.ylabel('Mean Absolute Error (°C)')
plt.title('Training and Validation MAE')
plt.legend()
plt.grid(True)

# RMSE plot (compute from MSE)
plt.subplot(1, 2, 2)
train_rmse = np.sqrt(history.history['mse'])
val_rmse = np.sqrt(history.history['val_mse'])
plt.plot(train_rmse, label='Train RMSE')
plt.plot(val_rmse, label='Validation RMSE')
plt.xlabel('Epochs')
plt.ylabel('Root Mean Square Error (°C)')
plt.title('Training and Validation RMSE')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# ------------------------------
# 7. Evaluate regression on test set
# ------------------------------
y_reg_pred = reg_model.predict(X_test_scaled).flatten()
test_mae = mean_absolute_error(y_reg_test, y_reg_pred)
test_rmse = np.sqrt(mean_squared_error(y_reg_test, y_reg_pred))
print(f"\nRegression Test MAE: {test_mae:.3f} °C")
print(f"Regression Test RMSE: {test_rmse:.3f} °C")

# Save model and scaler for app.py inference
base_dir = os.path.dirname(os.path.abspath(__file__))
model_dir = os.path.join(base_dir, 'backend', 'models')
os.makedirs(model_dir, exist_ok=True)
reg_model.save(os.path.join(model_dir, 'temp_model.keras'))
print("Saved CNN+LSTM model to backend/models/temp_model.keras")

with open(os.path.join(model_dir, 'scaler.pkl'), 'wb') as f:
    pickle.dump(scaler, f)
print("Saved updated scaler to backend/models/scaler.pkl")

# ------------------------------
# 8. Classification model (XGBoost) – prints accuracy and metrics
# ------------------------------
print("\n--- Classification: Predicting if temperature > 30°C ---")
xgb_clf = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric='logloss',
    use_label_encoder=False
)

# Fit the model on the training set
xgb_clf.fit(X_clf_train_full, y_clf_train_full)

# Predict on test set
y_clf_pred = xgb_clf.predict(X_clf_test)

# Compute metrics
clf_accuracy = accuracy_score(y_clf_test, y_clf_pred)
report = classification_report(y_clf_test, y_clf_pred, output_dict=True)
print(f"\n========== CLASSIFICATION RESULTS ==========")
print(f"Test Accuracy: {clf_accuracy:.4f}")
print(f"Macro avg precision: {report['macro avg']['precision']:.4f}")
print(f"Macro avg recall:    {report['macro avg']['recall']:.4f}")
print(f"Macro avg f1-score:  {report['macro avg']['f1-score']:.4f}")
print(f"Weighted avg f1-score: {report['weighted avg']['f1-score']:.4f}")
print("\nDetailed Classification Report:")
print(classification_report(y_clf_test, y_clf_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_clf_test, y_clf_pred))
print("===========================================")
