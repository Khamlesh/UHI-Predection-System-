import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# Replicate app.py logic
df = pd.read_csv('cleaned_uhi_data.csv')
df['Date'] = pd.to_datetime(df['Date'])
feature_cols = [
    'Month', 'day_of_year', 'week_of_year', 'day_of_week',
    'longitude', 'latitude', 'location_code',
]
# engineered features
df['month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)
df['doy_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
df['doy_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

feature_cols = [
    'Month', 'day_of_year', 'week_of_year', 'day_of_week',
    'longitude', 'latitude', 'location_code',
    'month_sin', 'month_cos', 'doy_sin', 'doy_cos', 'dow_sin', 'dow_cos'
]

df_sorted = df.sort_values('Date').copy()
train_mask = df_sorted['Date'] < '2024-01-01'
test_mask = df_sorted['Date'] >= '2024-01-01'

X_train = df_sorted.loc[train_mask, feature_cols].values
y_train = df_sorted.loc[train_mask, 'Temperature_C'].values
X_test = df_sorted.loc[test_mask, feature_cols].values
y_test = df_sorted.loc[test_mask, 'Temperature_C'].values

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

model = Ridge()
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)

y_hot_true = (y_test > 30).astype(int)
y_hot_pred = (y_pred > 30).astype(int)
acc = accuracy_score(y_hot_true, y_hot_pred)

print(f"Calculated Accuracy: {acc * 100:.2f}%")
