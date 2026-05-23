import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score

df = pd.read_csv('cleaned_uhi_data.csv')
df['Date'] = pd.to_datetime(df['Date'])
df['month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)
df['doy_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
df['doy_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

feature_cols = ['Month', 'day_of_year', 'week_of_year', 'day_of_week',
                'longitude', 'latitude', 'location_code',
                'month_sin', 'month_cos', 'doy_sin', 'doy_cos',
                'dow_sin', 'dow_cos']

target_col = 'Temperature_C'
y_clf = (df[target_col] > 30).astype(int)

df_sorted = df.sort_values('Date').reset_index(drop=True)
X_clf = df_sorted[feature_cols].astype(float)
y_clf_sorted = y_clf.loc[df_sorted.index]

train_mask = df_sorted['Date'] < '2024-01-01'
test_mask = df_sorted['Date'] >= '2024-01-01'

X_clf_train_full, X_clf_test = X_clf[train_mask], X_clf[test_mask]
y_clf_train_full, y_clf_test = y_clf_sorted[train_mask], y_clf_sorted[test_mask]

xgb_clf = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric='logloss'
)

xgb_clf.fit(X_clf_train_full, y_clf_train_full)
y_clf_pred = xgb_clf.predict(X_clf_test)
clf_accuracy = accuracy_score(y_clf_test, y_clf_pred)

print(f"XGBoost Accuracy: {clf_accuracy * 100:.2f}%")
