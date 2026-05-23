from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import pandas as pd
import pickle
import math
import os
import json
import urllib.request
import urllib.error
try:
    import xgboost as xgb
except ModuleNotFoundError:
    # XGBoost is optional for the API to run.
    xgb = None
from datetime import datetime
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score

app = Flask(__name__)
CORS(app)

# ------------------------------------------------------------------
# 1. Load models, scaler, location map
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'backend', 'models')

DATASET_PATH_CANDIDATES = [
    os.path.join(BASE_DIR, 'backend', 'data', 'cleaned_uhi_data.csv'),
    os.path.join(BASE_DIR, 'cleaned_uhi_data.csv'),
]
DATASET_PATH = next((p for p in DATASET_PATH_CANDIDATES if os.path.exists(p)), None)
if DATASET_PATH is None:
    raise FileNotFoundError(
        "Could not find `cleaned_uhi_data.csv`. Looked in: "
        + ", ".join(DATASET_PATH_CANDIDATES)
    )

# Load dataset for historical data & location names
df_orig = pd.read_csv(DATASET_PATH)
df_orig['Date'] = pd.to_datetime(df_orig['Date'])

# Build location name mapping (code → name)
loc_name = df_orig.groupby('location_code')['Location'].first().to_dict()

# location_code -> (centroid_lat, centroid_lon)
location_map_path = os.path.join(MODEL_DIR, 'location_map.pkl')
if os.path.exists(location_map_path):
    with open(location_map_path, 'rb') as f:
        location_map = pickle.load(f)
else:
    location_map = {}
    for code, grp in df_orig.groupby('location_code'):
        lat_cent = float(grp['latitude'].mean())
        lon_cent = float(grp['longitude'].mean())
        location_map[code] = (lat_cent, lon_cent)

    # Cache for faster startup next time (best-effort).
    try:
        os.makedirs(MODEL_DIR, exist_ok=True)
        with open(location_map_path, 'wb') as f:
            pickle.dump(location_map, f)
    except Exception:
        pass

# Peripheral reference pool: location_codes whose centroids are at least as far from the
# study-area center as the median (≈ outer half of the 19 stations). UHI rural baseline
# uses the four nearest of these to the query point (excluding the query's own station).
_lm_lats = [location_map[c][0] for c in location_map]
_lm_lons = [location_map[c][1] for c in location_map]
_STUDY_CENTER_LAT = float(np.mean(_lm_lats))
_STUDY_CENTER_LON = float(np.mean(_lm_lons))


def _periphery_distance_from_center(code):
    plat, plon = location_map[code]
    return math.hypot(plon - _STUDY_CENTER_LON, plat - _STUDY_CENTER_LAT)


_periphery_dists = sorted(_periphery_distance_from_center(c) for c in location_map)
_MED_PERIPHERY = float(np.median(_periphery_dists))
RURAL_REFERENCE_CODES = frozenset(
    c for c in location_map if _periphery_distance_from_center(c) >= _MED_PERIPHERY
)

# Short cache for live weather API calls in /api/areas.
_LIVE_TEMP_CACHE = {}
_LIVE_TEMP_CACHE_TTL_SEC = 600

def _build_open_meteo_url(lat, lon):
    """
    Build a dedicated Open-Meteo URL for one location.
    We request both current and hourly temperature for better traceability.
    """
    return (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={float(lat):.6f}&longitude={float(lon):.6f}"
        "&current=temperature_2m"
        "&hourly=temperature_2m"
        "&timezone=auto"
    )

# One dedicated live-weather URL per dataset location code (19 locations).
LIVE_TEMPERATURE_URLS = {
    int(code): _build_open_meteo_url(lat, lon)
    for code, (lat, lon) in location_map.items()
}


def nearest_rural_reference_codes(urban_lon, urban_lat, k=4):
    """Return up to `k` dataset location_codes: peripheral pool, nearest to (lon, lat)."""
    urban_code, _ = find_nearest_location_code(urban_lon, urban_lat)
    pool = [c for c in RURAL_REFERENCE_CODES if c != urban_code]

    def dist_to_query(code):
        plat, plon = location_map[code]
        return math.hypot(urban_lon - plon, urban_lat - plat)

    pool.sort(key=dist_to_query)
    selected = pool[:k]
    if len(selected) < k:
        rest = [c for c in location_map if c != urban_code and c not in selected]
        rest.sort(key=dist_to_query)
        for c in rest:
            if len(selected) >= k:
                break
            selected.append(c)
    return selected[:k]


def _get_live_temp_for_location(location_code, lat, lon):
    """
    Fetch live temperature from dedicated Open-Meteo URL for one location.
    Returns: (temperature_c, observed_at_local_iso, source)
    """
    cache_key = int(location_code)
    now_ts = datetime.now().timestamp()
    cached = _LIVE_TEMP_CACHE.get(cache_key)
    if cached and (now_ts - cached['ts']) < _LIVE_TEMP_CACHE_TTL_SEC:
        return cached['temp'], cached['observed_at'], 'live'

    url = LIVE_TEMPERATURE_URLS.get(int(location_code), _build_open_meteo_url(lat, lon))
    req = urllib.request.Request(url, headers={'User-Agent': 'uhi-app/1.0'})
    with urllib.request.urlopen(req, timeout=8) as resp:
        payload = json.loads(resp.read().decode('utf-8'))

    current = payload.get('current') or {}
    temp = current.get('temperature_2m')
    obs = current.get('time')
    if temp is None:
        raise ValueError("Live weather API missing temperature.")

    observed_at = str(obs) if obs else datetime.now().strftime('%Y-%m-%d %H:%M')
    _LIVE_TEMP_CACHE[cache_key] = {
        'ts': now_ts,
        'temp': float(temp),
        'observed_at': observed_at
    }
    return float(temp), observed_at, 'live'


# Feature column order used by `get_temperature()` (13 numeric features).
feature_cols = [
    'Month', 'day_of_year', 'week_of_year', 'day_of_week',
    'longitude', 'latitude', 'location_code',
    'month_sin', 'month_cos', 'doy_sin', 'doy_cos', 'dow_sin', 'dow_cos'
]

# Neural network model
model_candidates = [
    os.path.join(MODEL_DIR, 'temp_model.keras'),
]
temp_model_path = next((p for p in model_candidates if os.path.exists(p)), None)
temp_model = None
MODEL_EXPECTS_SEQUENCE = False
MODEL_SEQUENCE_LENGTH = 1
MODEL_TYPE_LABEL = 'Simulating'
if temp_model_path is not None:
    try:
        keras_model = load_model(temp_model_path, compile=False)
        input_shape = getattr(keras_model, 'input_shape', None)
        # Supported shapes:
        # - Dense model:  (batch, 13)
        # - Sequence model: (batch, timesteps, 13)
        if isinstance(input_shape, tuple) and len(input_shape) == 2 and input_shape[1] == 13:
            temp_model = keras_model
            MODEL_EXPECTS_SEQUENCE = False
            MODEL_TYPE_LABEL = 'Simulating'
        elif isinstance(input_shape, tuple) and len(input_shape) == 3 and input_shape[2] == 13:
            temp_model = keras_model
            MODEL_EXPECTS_SEQUENCE = True
            MODEL_SEQUENCE_LENGTH = int(input_shape[1]) if input_shape[1] is not None else 1
            MODEL_TYPE_LABEL = 'Simulating'
    except Exception:
        temp_model = None

# Feature scaler (fit from the dataset if missing).
scaler_path = os.path.join(MODEL_DIR, 'scaler.pkl')
if os.path.exists(scaler_path):
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
else:
    df_feat = df_orig.copy()
    df_feat['month_sin'] = np.sin(2 * np.pi * df_feat['Month'] / 12)
    df_feat['month_cos'] = np.cos(2 * np.pi * df_feat['Month'] / 12)
    df_feat['doy_sin'] = np.sin(2 * np.pi * df_feat['day_of_year'] / 365)
    df_feat['doy_cos'] = np.cos(2 * np.pi * df_feat['day_of_year'] / 365)
    df_feat['dow_sin'] = np.sin(2 * np.pi * df_feat['day_of_week'] / 7)
    df_feat['dow_cos'] = np.cos(2 * np.pi * df_feat['day_of_week'] / 7)

    feature_cols = [
        'Month', 'day_of_year', 'week_of_year', 'day_of_week',
        'longitude', 'latitude', 'location_code',
        'month_sin', 'month_cos', 'doy_sin', 'doy_cos', 'dow_sin', 'dow_cos'
    ]
    X = df_feat[feature_cols].astype(float).values

    scaler = StandardScaler()
    scaler.fit(X)

    try:
        os.makedirs(MODEL_DIR, exist_ok=True)
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
    except Exception:
        pass

# If the Keras model is missing/incompatible, train a lightweight regressor
# on the same 13-feature vector used in `get_temperature()`.
if temp_model is None:
    df_feat = df_orig.copy()
    df_feat['month_sin'] = np.sin(2 * np.pi * df_feat['Month'] / 12)
    df_feat['month_cos'] = np.cos(2 * np.pi * df_feat['Month'] / 12)
    df_feat['doy_sin'] = np.sin(2 * np.pi * df_feat['day_of_year'] / 365)
    df_feat['doy_cos'] = np.cos(2 * np.pi * df_feat['day_of_year'] / 365)
    df_feat['dow_sin'] = np.sin(2 * np.pi * df_feat['day_of_week'] / 7)
    df_feat['dow_cos'] = np.cos(2 * np.pi * df_feat['day_of_week'] / 7)

    X = df_feat[feature_cols].astype(float).values
    X_scaled = scaler.transform(X)
    y = df_feat['Temperature_C'].astype(float).values

    temp_model = Ridge()
    temp_model.fit(X_scaled, y)
    MODEL_EXPECTS_SEQUENCE = False
    MODEL_TYPE_LABEL = 'Simulating'

# ------------------------------------------------------------------
# 1b. Evaluate metrics (dataset-referenced accuracy)
# ------------------------------------------------------------------
def _evaluate_model_metrics(df: pd.DataFrame):
    df_sorted = df.sort_values('Date').copy()
    # Ensure engineered cyclical features exist
    df_sorted['month_sin'] = np.sin(2 * np.pi * df_sorted['Month'] / 12)
    df_sorted['month_cos'] = np.cos(2 * np.pi * df_sorted['Month'] / 12)
    df_sorted['doy_sin'] = np.sin(2 * np.pi * df_sorted['day_of_year'] / 365)
    df_sorted['doy_cos'] = np.cos(2 * np.pi * df_sorted['day_of_year'] / 365)
    df_sorted['dow_sin'] = np.sin(2 * np.pi * df_sorted['day_of_week'] / 7)
    df_sorted['dow_cos'] = np.cos(2 * np.pi * df_sorted['day_of_week'] / 7)

    # Chronological split: pre-2024 train, 2024+ test; fallback to 80/20
    train_mask = df_sorted['Date'] < '2024-01-01'
    test_mask = df_sorted['Date'] >= '2024-01-01'
    if train_mask.sum() == 0 or test_mask.sum() == 0:
        split_idx = int(0.8 * len(df_sorted))
        train_mask = np.zeros(len(df_sorted), dtype=bool)
        train_mask[:split_idx] = True
        test_mask = ~train_mask

    X_train = df_sorted.loc[train_mask, feature_cols].astype(float).values
    y_train = df_sorted.loc[train_mask, 'Temperature_C'].astype(float).values
    X_test = df_sorted.loc[test_mask, feature_cols].astype(float).values
    y_test = df_sorted.loc[test_mask, 'Temperature_C'].astype(float).values

    # Fit scaler on train for honest evaluation
    eval_scaler = StandardScaler()
    X_train_s = eval_scaler.fit_transform(X_train)
    X_test_s = eval_scaler.transform(X_test)

    eval_model = Ridge()
    eval_model.fit(X_train_s, y_train)

    y_pred = eval_model.predict(X_test_s)
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    # "Hot day" classification label as in training script: temp > 30°C
    y_hot_true = (y_test > 30).astype(int)
    y_hot_pred = (y_pred > 30).astype(int)
    hot_acc = float(accuracy_score(y_hot_true, y_hot_pred))

    return {
        'mae': round(mae, 3),
        'rmse': round(rmse, 3),
        'r2': round(r2, 4),
        'hot_accuracy': round(hot_acc, 4),
        'split': {
            'strategy': 'date<2024 train, date>=2024 test' if (df_sorted['Date'] < '2024-01-01').any() and (df_sorted['Date'] >= '2024-01-01').any() else 'chronological 80/20',
            'train_size': int(train_mask.sum()),
            'test_size': int(test_mask.sum()),
            'date_min': str(df_sorted['Date'].min().date()),
            'date_max': str(df_sorted['Date'].max().date()),
        },
        'dataset': {
            'path': DATASET_PATH,
            'rows': int(len(df_sorted)),
            'years': [int(df_sorted['Year'].min()), int(df_sorted['Year'].max())] if 'Year' in df_sorted.columns else None,
        }
    }

METRICS = _evaluate_model_metrics(df_orig)

# XGBoost classifier (optional).
xgb_path = os.path.join(MODEL_DIR, 'xgb_clf.json')
xgb_clf = None
if os.path.exists(xgb_path):
    try:
        xgb_clf = xgb.XGBClassifier()
        xgb_clf.load_model(xgb_path)
    except Exception:
        xgb_clf = None

# ------------------------------------------------------------------
# 2. Helper functions
# ------------------------------------------------------------------
def find_nearest_location_code(lon, lat):
    """Return (code, name) of the location whose centroid is closest."""
    best_code = None
    best_dist = float('inf')
    for code, (c_lat, c_lon) in location_map.items():
        dist = math.hypot(lon - c_lon, lat - c_lat)
        if dist < best_dist:
            best_dist = dist
            best_code = code
    return best_code, loc_name.get(best_code, "Unknown")

def compute_cyclical_features(month, doy, dow):
    return {
        'month_sin': np.sin(2 * np.pi * month / 12),
        'month_cos': np.cos(2 * np.pi * month / 12),
        'doy_sin':   np.sin(2 * np.pi * doy / 365),
        'doy_cos':   np.cos(2 * np.pi * doy / 365),
        'dow_sin':   np.sin(2 * np.pi * dow / 7),
        'dow_cos':   np.cos(2 * np.pi * dow / 7),
    }


def _sequence_features_from_history(code, target_date, seq_len):
    if seq_len <= 1 or code is None:
        return None

    loc_df = df_orig[df_orig['location_code'] == code].copy()
    loc_df = loc_df[loc_df['Date'] < target_date].sort_values('Date')
    if loc_df.empty:
        return None

    seq_df = loc_df.tail(seq_len).copy()
    if len(seq_df) < seq_len:
        pad_count = seq_len - len(seq_df)
        first_row = seq_df.iloc[[0]].copy()
        padding = pd.concat([first_row] * pad_count, ignore_index=True)
        seq_df = pd.concat([padding, seq_df], ignore_index=True)

    seq_df['month_sin'] = np.sin(2 * np.pi * seq_df['Month'] / 12)
    seq_df['month_cos'] = np.cos(2 * np.pi * seq_df['Month'] / 12)
    seq_df['doy_sin'] = np.sin(2 * np.pi * seq_df['day_of_year'] / 365)
    seq_df['doy_cos'] = np.cos(2 * np.pi * seq_df['day_of_year'] / 365)
    seq_df['dow_sin'] = np.sin(2 * np.pi * seq_df['day_of_week'] / 7)
    seq_df['dow_cos'] = np.cos(2 * np.pi * seq_df['day_of_week'] / 7)

    features = seq_df[feature_cols].astype(float).values
    features_scaled = scaler.transform(features)
    return features_scaled.reshape((1, seq_len, features_scaled.shape[1]))

DATASET_YEAR_MIN = int(df_orig['Year'].min()) if 'Year' in df_orig.columns else None
DATASET_YEAR_MAX = int(df_orig['Year'].max()) if 'Year' in df_orig.columns else None

def _historical_temp_from_dataset(lon, lat, year, month, day=None):
    """
    Return a temperature from `cleaned_uhi_data.csv` for the nearest location_code.
    Uses exact day match when provided; otherwise monthly mean.
    """
    code, area = find_nearest_location_code(lon, lat)
    if code is None:
        return None

    df = df_orig[df_orig['location_code'] == code]
    df = df[(df['Year'] == int(year)) & (df['Month'] == int(month))]

    if day is not None:
        date = pd.Timestamp(f"{int(year)}-{int(month):02d}-{int(day):02d}")
        df_day = df[df['Date'] == date]
        if not df_day.empty:
            return float(df_day['Temperature_C'].mean()), area, code

    if df.empty:
        return None

    return float(df['Temperature_C'].mean()), area, code

def _climatology_temp_from_dataset(lon, lat, month):
    """
    Long-term monthly mean (2020–2025) from the dataset for a location.
    Ignores year; used for future-period predictions.
    """
    code, area = find_nearest_location_code(lon, lat)
    if code is None:
        return None
    df = df_orig[(df_orig['location_code'] == code) & (df_orig['Month'] == int(month))]
    if df.empty:
        return None
    return float(df['Temperature_C'].mean()), area, code

def _slope_per_year(values):
    """Simple linear trend slope per year index (0..n-1)."""
    n = len(values)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=float)
    y = np.asarray(values, dtype=float)
    x_mean = float(x.mean())
    y_mean = float(y.mean())
    denom = float(np.sum((x - x_mean) ** 2))
    if denom == 0.0:
        return 0.0
    return float(np.sum((x - x_mean) * (y - y_mean)) / denom)

def build_location_suggestions(lon, lat, year, month, predicted_temp, rural_temp=None, uhi_intensity=None):
    """
    Build non-random suggestions from nearest location's last 5 years of data.
    Uses month-specific historical values + trend and heat-risk context.
    """
    code, area = find_nearest_location_code(lon, lat)
    if code is None:
        return {
            'title': "No location history available",
            'analysis': {},
            'suggestions': ["Historical records are unavailable for this location."]
        }

    loc_df = df_orig[df_orig['location_code'] == code].copy()
    # Monthly series for the selected month at this location.
    month_df = loc_df[loc_df['Month'] == int(month)].sort_values('Year')
    years = sorted(month_df['Year'].dropna().astype(int).unique().tolist())
    selected_year = int(year)
    years_upto_target = [y for y in years if y <= selected_year]
    if not years_upto_target:
        years_upto_target = years
    selected_years = years_upto_target[-5:]

    if selected_years:
        last5_df = month_df[month_df['Year'].isin(selected_years)]
    else:
        # fallback: if month-specific data is empty, use full location history
        all_years = sorted(loc_df['Year'].dropna().astype(int).unique().tolist())
        selected_years = all_years[-5:]
        last5_df = loc_df[loc_df['Year'].isin(selected_years)]

    yearly_means = (
        last5_df.groupby('Year')['Temperature_C']
        .mean()
        .sort_index()
    )
    yearly_vals = yearly_means.tolist()
    hist_avg = float(np.mean(yearly_vals)) if yearly_vals else float(predicted_temp)
    hist_max = float(np.max(yearly_vals)) if yearly_vals else float(predicted_temp)
    hist_min = float(np.min(yearly_vals)) if yearly_vals else float(predicted_temp)
    trend_per_year = _slope_per_year(yearly_vals)
    delta_vs_hist = float(predicted_temp) - hist_avg

    # Hot month frequency for this location over all years.
    month_hot_ratio = float((month_df['Temperature_C'] > 34).mean()) if not month_df.empty else 0.0

    effective_uhi = float(uhi_intensity) if uhi_intensity is not None else None
    if effective_uhi is None and rural_temp is not None:
        effective_uhi = float(predicted_temp) - float(rural_temp)

    # Build score from this selected location's history + current UHI context.
    uhi_component = max(0.0, effective_uhi) if effective_uhi is not None else 0.0
    risk_score = (
        (max(0.0, float(predicted_temp) - 32.0) * 1.2) +
        (max(0.0, delta_vs_hist) * 1.7) +
        (max(0.0, trend_per_year) * 8.0) +
        (month_hot_ratio * 3.0) +
        (uhi_component * 1.4)
    )

    # First line always contains local numbers so report text differs by location.
    summary_line = (
        f"For {area}, predicted {float(predicted_temp):.2f} C. "
        f"Last-5-year {month_name(int(month))} average is {hist_avg:.2f} C "
        f"(difference {delta_vs_hist:+.2f} C), trend {trend_per_year:+.2f} C/year."
    )
    if effective_uhi is not None:
        summary_line += f" Current UHI is {effective_uhi:+.2f} C versus rural baseline."

    action_pool = [
        {
            'key': 'trees',
            'score': (2.4 + max(0.0, delta_vs_hist) + max(0.0, trend_per_year * 4.0) + (month_hot_ratio * 1.1)),
            'text': "Plant more native shade trees near roads, schools and bus stops in this location."
        },
        {
            'key': 'cool_roof',
            'score': (2.0 + max(0.0, float(predicted_temp) - 34.0) + (uhi_component * 0.9)),
            'text': "Use cool-roof paint on terrace and large roof buildings to cut heat gain."
        },
        {
            'key': 'water_shade',
            'score': (1.6 + max(0.0, float(predicted_temp) - 35.0) + (month_hot_ratio * 1.3)),
            'text': "Create shaded waiting spots and drinking-water points for afternoon hot hours."
        },
        {
            'key': 'surface',
            'score': (1.5 + max(0.0, delta_vs_hist * 1.8) + max(0.0, trend_per_year * 3.0)),
            'text': "Use light-color or reflective roads/walkways in hotter pockets."
        },
        {
            'key': 'green_maint',
            'score': (1.2 + max(0.0, month_hot_ratio - 0.3)),
            'text': "Water existing parks and trees regularly in dry weeks to keep cooling effect."
        },
        {
            'key': 'airflow',
            'score': (1.1 + max(0.0, trend_per_year * 5.0) + (uhi_component * 0.5)),
            'text': "Keep airflow paths open between buildings; avoid blocking natural wind flow."
        },
        {
            'key': 'monitor',
            'score': (1.0 + abs(delta_vs_hist) * 0.7),
            'text': "Track this location month by month and trigger heat actions early before peak summer."
        },
    ]

    # Choose top actions by score (location-dependent), then add seasonal line.
    action_pool.sort(key=lambda x: x['score'], reverse=True)
    top_actions = [a['text'] for a in action_pool[:3]]

    if month_hot_ratio >= 0.6:
        seasonal_line = "This month is frequently hot here in past records, so start heat steps earlier."
    elif month_hot_ratio <= 0.2 and risk_score < 5:
        seasonal_line = "This month is usually milder here; keep preventive cooling steps active."
    else:
        seasonal_line = "Heat level is moderate for this month; continue local cooling and monitoring."

    suggestions = [summary_line] + top_actions + [seasonal_line]

    return {
        'title': f"Data-based suggestions for {area}",
        'analysis': {
            'location_code': int(code),
            'location_name': area,
            'month': int(month),
            'years_used': [int(y) for y in selected_years],
            'historical_month_avg_last5': round(hist_avg, 2),
            'historical_month_min_last5': round(hist_min, 2),
            'historical_month_max_last5': round(hist_max, 2),
            'trend_c_per_year_last5': round(trend_per_year, 3),
            'difference_vs_last5_avg': round(delta_vs_hist, 2),
            'hot_month_frequency_gt34': round(month_hot_ratio, 3),
            'rural_temperature': round(float(rural_temp), 2) if rural_temp is not None else None,
            'uhi_intensity': round(float(effective_uhi), 2) if effective_uhi is not None else None,
        },
        'suggestions': suggestions
    }

def _monthly_history_last5_for_location(code, month, selected_year):
    """
    Return up to last 5 yearly averages for the given month at one location_code.
    Uses only years <= selected_year when available.
    """
    month_df = df_orig[
        (df_orig['location_code'] == code) &
        (df_orig['Month'] == int(month))
    ].copy()
    if month_df.empty:
        return []

    yearly = month_df.groupby('Year')['Temperature_C'].mean().sort_index()
    valid_years = [int(y) for y in yearly.index.tolist() if int(y) <= int(selected_year)]
    if not valid_years:
        valid_years = [int(y) for y in yearly.index.tolist()]
    valid_years = valid_years[-5:]

    out = []
    for y in valid_years:
        out.append({
            'year': int(y),
            'temperature': round(float(yearly.loc[y]), 2)
        })
    return out

def get_temperature(lon, lat, year, month, day=None):
    """Predict temperature for a given date (or average if day=None)."""
    year = int(year)
    month = int(month)

    # 1) Within dataset range → use actual historical temps
    if DATASET_YEAR_MIN is not None and DATASET_YEAR_MAX is not None:
        if DATASET_YEAR_MIN <= year <= DATASET_YEAR_MAX:
            hist = _historical_temp_from_dataset(lon, lat, year, month, day)
            if hist is not None:
                temp_val, area, _code = hist
                return {
                    'temperature': round(float(temp_val), 2),
                    'area': area,
                    'season': season_for_month(month),
                    'month_name': month_name(month),
                    'year': year,
                    'is_average': day is None,
                    'hot': int(float(temp_val) > 30),
                    'source': 'dataset'
                }

    # 2) Future years (> DATASET_YEAR_MAX) → use 2020–2025 climatology
    if DATASET_YEAR_MAX is not None and year > DATASET_YEAR_MAX:
        clim = _climatology_temp_from_dataset(lon, lat, month)
        if clim is not None:
            temp_val, area, _code = clim
            return {
                'temperature': round(float(temp_val), 2),
                'area': area,
                'season': season_for_month(month),
                'month_name': month_name(month),
                'year': year,
                'is_average': True,
                'num_days': None,
                'hot': int(float(temp_val) > 30),
                'source': 'climatology'
            }

    # Compute features for a single day
    if day is None:
        # For future years, approximate monthly mean by averaging model predictions
        # over all days in the month.
        days_in_month = pd.Timestamp(f"{int(year)}-{int(month):02d}-01").days_in_month
        temps = []
        for d in range(1, days_in_month + 1):
            temps.append(get_temperature(lon, lat, year, month, d)['temperature'])
        code, area = find_nearest_location_code(lon, lat)
        return {
            'temperature': round(float(np.mean(temps)), 2),
            'area': area,
            'season': season_for_month(int(month)),
            'month_name': month_name(int(month)),
            'year': int(year),
            'is_average': True,
            'num_days': days_in_month,
            'hot': int(float(np.mean(temps)) > 30),
            'source': 'model'
        }

    date = pd.Timestamp(f"{year}-{month:02d}-{day:02d}")
    doy = date.dayofyear
    dow = date.dayofweek        # Monday=0 .. Sunday=6
    week = date.isocalendar()[1]

    code, area = find_nearest_location_code(lon, lat)
    cyc = compute_cyclical_features(month, doy, dow)

    features = np.array([[
        month, doy, week, dow,
        lon, lat, code,
        cyc['month_sin'], cyc['month_cos'],
        cyc['doy_sin'], cyc['doy_cos'],
        cyc['dow_sin'], cyc['dow_cos']
    ]], dtype=float)

    # Scale and predict
    features_scaled = scaler.transform(features)
    if MODEL_EXPECTS_SEQUENCE:
        if MODEL_SEQUENCE_LENGTH > 1:
            model_input = _sequence_features_from_history(code, date, MODEL_SEQUENCE_LENGTH)
            if model_input is None:
                # Fallback: repeat current feature vector to fill the sequence.
                base_input = features_scaled.reshape((1, 1, features_scaled.shape[1]))
                model_input = np.repeat(base_input, MODEL_SEQUENCE_LENGTH, axis=1)
        else:
            model_input = features_scaled.reshape((features_scaled.shape[0], 1, features_scaled.shape[1]))
    else:
        model_input = features_scaled
    pred = temp_model.predict(model_input)
    pred = np.asarray(pred)
    if pred.ndim == 2:
        temp_pred = float(pred[0, 0])
    else:
        temp_pred = float(pred[0])
    if xgb_clf is not None:
        hot_pred = int(xgb_clf.predict(features)[0])
    else:
        # Fallback when `xgb_clf.json` is missing: classify using the same threshold
        # used during training label creation.
        hot_pred = int(temp_pred > 30)

    return {
        'temperature': round(temp_pred, 2),
        'area': area,
        'season': season_for_month(month),
        'month_name': month_name(month),
        'year': year,
        'is_average': False,
        'hot': hot_pred,
        'source': 'model'
    }

def month_name(month):
    return ['January','February','March','April','May','June',
            'July','August','September','October','November','December'][month-1]

def season_for_month(month):
    if month in [12,1,2]: return 'Winter'
    if month in [3,4,5]: return 'Summer'
    if month in [6,7,8,9]: return 'Monsoon'
    return 'Post-Monsoon'

def rural_baseline(urban_lon, urban_lat, year, month, day=None):
    """Mean temperature at the four nearest peripheral reference stations for this point."""
    year = int(year)
    month = int(month)
    codes = nearest_rural_reference_codes(urban_lon, urban_lat, 4)

    # Use dataset / climatology for rural as well, to keep UHI consistent.
    if DATASET_YEAR_MIN is not None and DATASET_YEAR_MAX is not None:
        temps = []
        for code in codes:
            lat, lon = location_map[code]
            if DATASET_YEAR_MIN <= year <= DATASET_YEAR_MAX:
                hist = _historical_temp_from_dataset(lon, lat, year, month, day)
            elif year > DATASET_YEAR_MAX:
                hist = _climatology_temp_from_dataset(lon, lat, month)
            else:
                hist = None

            if hist is not None:
                temp_val, _area, _code = hist
                temps.append(float(temp_val))

        if temps:
            return round(sum(temps) / len(temps), 2)

    temps = []
    for code in codes:
        lat, lon = location_map[code]
        res = get_temperature(lon, lat, year, month, day)
        temps.append(res['temperature'] if isinstance(res, dict) else res)
    return round(sum(temps) / len(temps), 2)

# ------------------------------------------------------------------
# 3. Flask endpoints
# ------------------------------------------------------------------
def _chennai_coords_error(lon, lat):
    """Study area bounds (Chennai grid). Same rules as /api/predict."""
    if not (80.00 <= lon <= 80.30):
        return 'Longitude must be between 80.00 and 80.30'
    if not (12.80 <= lat <= 13.30):
        return 'Latitude must be between 12.80 and 13.30'
    return None


def _predict_tab_bounds_error(lon, lat, year, month):
    err = _chennai_coords_error(lon, lat)
    if err:
        return err
    if not (1 <= month <= 12):
        return 'Month must be 1-12'
    if not (2020 <= year <= 2050):
        return 'Year must be 2020-2050'
    return None


@app.route('/')
def index():
    # Serve the frontend (same-origin integration with the backend).
    return send_from_directory(BASE_DIR, 'index.html')

@app.route('/api/status')
def status():
    model_loaded = temp_model_path is not None and not isinstance(temp_model, Ridge)
    return jsonify({
        'model_loaded': model_loaded,
        'model_type': MODEL_TYPE_LABEL,
        'dataset': f"cleaned_uhi_data.csv ({METRICS['split']['date_min']} to {METRICS['split']['date_max']})",
        'metrics': {
            'mae': METRICS['mae'],
            'rmse': METRICS['rmse'],
            'r2': METRICS['r2'],
            'hot_accuracy': METRICS['hot_accuracy'],
        },
        'grid_size': f"{len(location_map)} locations",
        'areas': list(loc_name.values()),
        'year_range': [DATASET_YEAR_MIN, DATASET_YEAR_MAX]
    })

@app.route('/api/metrics')
def metrics():
    return jsonify(METRICS)

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json()
    try:
        lon = float(data['longitude'])
        lat = float(data['latitude'])
        year = int(data.get('year', datetime.now().year))
        month = int(data.get('month', datetime.now().month))
        day = data.get('day')   # optional

        berr = _predict_tab_bounds_error(lon, lat, year, month)
        if berr:
            return jsonify({'error': berr}), 400

        result = get_temperature(lon, lat, year, month, day)

        # Add heat level
        temp = result['temperature']
        if temp > 36: heat_level = 'extreme'
        elif temp > 34: heat_level = 'high'
        elif temp > 32: heat_level = 'moderate'
        else: heat_level = 'mild'

        # Local MAE/RMSE (simulated, because we don't have true values for future)
        # Use dataset-referenced test metrics as a stable baseline.
        local_mae = METRICS.get('mae')
        local_rmse = METRICS.get('rmse')

        return jsonify({
            'temperature': temp,
            'area': result['area'],
            'season': result['season'],
            'month': result['month_name'],
            'year': result['year'],
            'heat_level': heat_level,
            'local_mae': local_mae,
            'local_rmse': local_rmse
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/uhi_intensity', methods=['POST'])
def uhi_intensity():
    data = request.get_json()
    try:
        lon = float(data['longitude'])
        lat = float(data['latitude'])
        year = int(data.get('year', datetime.now().year))
        month = int(data.get('month', datetime.now().month))
        day = data.get('day')

        berr = _predict_tab_bounds_error(lon, lat, year, month)
        if berr:
            return jsonify({'error': berr}), 400

        urban = get_temperature(lon, lat, year, month, day)
        rural = rural_baseline(lon, lat, year, month, day)
        uhi = round(urban['temperature'] - rural, 2)

        # Classify
        if uhi < 1.0: cat, desc = 'Negligible', 'UHI effect minimal.'
        elif uhi < 2.0: cat, desc = 'Low', 'Mild urban warming.'
        elif uhi < 3.0: cat, desc = 'Moderate', 'Noticeable urban heat.'
        elif uhi < 4.5: cat, desc = 'High', 'Significant UHI.'
        else: cat, desc = 'Severe', 'Extreme UHI; dense concrete core.'

        anchor_list = []
        for code in nearest_rural_reference_codes(lon, lat, 4):
            alat, alon = location_map[code]
            t = get_temperature(alon, alat, year, month, day)
            anchor_list.append({
                'location_code': int(code),
                'latitude': alat,
                'longitude': alon,
                'area': t['area'],
                'temperature': t['temperature']
            })

        return jsonify({
            'urban_temp': urban['temperature'],
            'rural_baseline': rural,
            'uhi_intensity': uhi,
            'category': cat,
            'description': desc,
            'severity': cat.lower(),
            'area': urban['area'],
            'season': urban['season'],
            'month': urban['month_name'],
            'year': urban['year'],
            'latitude': lat,
            'longitude': lon,
            'rural_anchors': anchor_list,
            'suggestion_block': build_location_suggestions(
                lon, lat, year, month, urban['temperature'], rural_temp=rural, uhi_intensity=uhi
            )
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/forecast', methods=['POST'])
def forecast():
    data = request.get_json()
    try:
        lon = float(data['longitude'])
        lat = float(data['latitude'])
        start_year = int(data.get('start_year', 2026))
        end_year = int(data.get('end_year', 2030))

        cerr = _chennai_coords_error(lon, lat)
        if cerr:
            return jsonify({'error': cerr}), 400

        area = find_nearest_location_code(lon, lat)[1]
        forecast_years = []
        for year in range(start_year, end_year+1):
            months = []
            for m in range(1,13):
                t = get_temperature(lon, lat, year, m)
                months.append({
                    'month': m,
                    'month_name': month_name(m),
                    'season': t['season'],
                    'temperature': t['temperature'],
                    'heat_level': 'extreme' if t['temperature']>36 else 'high' if t['temperature']>34 else 'moderate' if t['temperature']>32 else 'mild'
                })
            temps = [m['temperature'] for m in months]
            forecast_years.append({
                'year': year,
                'months': months,
                'annual_avg': round(sum(temps)/12, 2),
                'peak': round(max(temps), 2),
                'coolest': round(min(temps), 2)
            })
        return jsonify({'area': area, 'latitude': lat, 'longitude': lon, 'forecast': forecast_years})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/uhi_forecast', methods=['POST'])
def uhi_forecast():
    data = request.get_json()
    try:
        lon = float(data['longitude'])
        lat = float(data['latitude'])
        start_year = int(data.get('start_year', 2026))
        end_year = int(data.get('end_year', 2030))

        cerr = _chennai_coords_error(lon, lat)
        if cerr:
            return jsonify({'error': cerr}), 400

        area = find_nearest_location_code(lon, lat)[1]
        forecast = []
        for year in range(start_year, end_year+1):
            months = []
            for m in range(1,13):
                urban = get_temperature(lon, lat, year, m)
                rural = rural_baseline(lon, lat, year, m)
                uhi = round(urban['temperature'] - rural, 2)
                if uhi < 1.0: cat, sev = 'Negligible', 'negligible'
                elif uhi < 2.0: cat, sev = 'Low', 'low'
                elif uhi < 3.0: cat, sev = 'Moderate', 'moderate'
                elif uhi < 4.5: cat, sev = 'High', 'high'
                else: cat, sev = 'Severe', 'severe'
                months.append({
                    'month': m,
                    'month_name': month_name(m),
                    'season': urban['season'],
                    'urban_temp': urban['temperature'],
                    'rural_baseline': rural,
                    'uhi_intensity': uhi,
                    'category': cat,
                    'severity': sev
                })
            intens = [m['uhi_intensity'] for m in months]
            forecast.append({
                'year': year,
                'months': months,
                'avg_uhi': round(sum(intens)/12, 2),
                'peak_uhi': round(max(intens), 2),
                'min_uhi': round(min(intens), 2),
                'peak_uhi_month': month_name(intens.index(max(intens))+1)
            })
        return jsonify({'area': area, 'latitude': lat, 'longitude': lon, 'uhi_forecast': forecast})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/historical', methods=['POST'])
def historical():
    data = request.get_json()
    try:
        lon = float(data['longitude'])
        lat = float(data['latitude'])
        cerr = _chennai_coords_error(lon, lat)
        if cerr:
            return jsonify({'error': cerr}), 400

        code, area = find_nearest_location_code(lon, lat)

        # Filter dataset for this location
        loc_df = df_orig[df_orig['location_code'] == code]
        if loc_df.empty:
            return jsonify({'error': 'No historical data for this location'}), 400

        # Group by year and average temperature
        hist = loc_df.groupby('Year')['Temperature_C'].mean().reset_index()
        hist['Temperature_C'] = hist['Temperature_C'].round(2)
        records = hist.to_dict('records')
        records = [{'year': int(r['Year']), 'temperature': r['Temperature_C']} for r in records]

        return jsonify({
            'area': area,
            'latitude': lat,
            'longitude': lon,
            'historical': records
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/areas')
def areas():
    # Return all areas with current temperature and today's date.
    today = datetime.now()
    year = today.year
    month = today.month
    day = today.day
    area_list = []
    for code, (lat_cent, lon_cent) in location_map.items():
        t = get_temperature(lon_cent, lat_cent, year, month, day)
        try:
            live_temp, observed_at, source = _get_live_temp_for_location(code, lat_cent, lon_cent)
            temp_val = round(float(live_temp), 2)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError):
            temp_val = t['temperature']
            observed_at = today.strftime('%Y-%m-%d %H:%M')
            source = 'model'
        area_list.append({
            'name': loc_name[code],
            'lat': round(lat_cent, 4),
            'lon': round(lon_cent, 4),
            'current_temp': temp_val,
            'season': t['season'],
            'observed_at': observed_at,
            'date': today.strftime('%Y-%m-%d'),
            'source': source
        })
    return jsonify({'areas': area_list})

@app.route('/api/predict_trend', methods=['POST'])
def predict_trend():
    """
    Mini chart data: past 5 years (same month, selected location) + current prediction.
    """
    data = request.get_json()
    try:
        lon = float(data['longitude'])
        lat = float(data['latitude'])
        year = int(data.get('year', datetime.now().year))
        month = int(data.get('month', datetime.now().month))

        berr = _predict_tab_bounds_error(lon, lat, year, month)
        if berr:
            return jsonify({'error': berr}), 400

        code, area = find_nearest_location_code(lon, lat)
        hist = _monthly_history_last5_for_location(code, month, year)
        pred = get_temperature(lon, lat, year, month)
        pred_point = {'year': int(year), 'temperature': round(float(pred['temperature']), 2)}

        return jsonify({
            'area': area,
            'month': month_name(month),
            'historical_last5': hist,
            'prediction_point': pred_point
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/report_data', methods=['POST'])
def report_data():
    """
    One-call report payload for CSV/PDF download.
    Includes selected area, predicted temp, UHI intensity, and suggestions.
    """
    data = request.get_json()
    try:
        lon = float(data['longitude'])
        lat = float(data['latitude'])
        year = int(data.get('year', datetime.now().year))
        month = int(data.get('month', datetime.now().month))
        day = data.get('day')

        berr = _predict_tab_bounds_error(lon, lat, year, month)
        if berr:
            return jsonify({'error': berr}), 400

        pred = get_temperature(lon, lat, year, month, day)
        rural = rural_baseline(lon, lat, year, month, day)
        uhi = round(float(pred['temperature']) - float(rural), 2)
        if uhi < 1.0:
            cat = 'Negligible'
        elif uhi < 2.0:
            cat = 'Low'
        elif uhi < 3.0:
            cat = 'Moderate'
        elif uhi < 4.5:
            cat = 'High'
        else:
            cat = 'Severe'

        code, _area = find_nearest_location_code(lon, lat)
        past_last5 = _monthly_history_last5_for_location(code, month, year)
        # Future projection for report: use location-specific recent trend so
        # years are not flat when climatology fallback returns same monthly value.
        hist_vals = [float(r['temperature']) for r in past_last5]
        trend_per_year = _slope_per_year(hist_vals) if len(hist_vals) >= 2 else 0.0
        # Keep trend realistic and stable for a short 5-year projection.
        trend_per_year = float(np.clip(trend_per_year, -0.8, 0.8))
        base_temp = float(pred['temperature'])
        future_next5 = []
        for i, fy in enumerate(range(int(year) + 1, int(year) + 6), start=1):
            projected = base_temp + (trend_per_year * i)
            future_next5.append({
                'year': int(fy),
                'temperature': round(float(projected), 2)
            })

        suggestion_block = build_location_suggestions(
            lon, lat, year, month, pred['temperature'], rural_temp=rural, uhi_intensity=uhi
        )
        simple_heat_tips = [
            "Drink enough water in hot hours (11 AM to 4 PM).",
            "Use light-color cotton clothes and carry cap/umbrella.",
            "Plant local shade trees near roads, schools and bus stops.",
            "Use cool roof paint on terrace to reduce indoor heat.",
            "Keep small plants on terrace/balcony for extra cooling."
        ]

        return jsonify({
            'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M'),
            'area': pred['area'],
            'latitude': round(float(lat), 4),
            'longitude': round(float(lon), 4),
            'year': int(year),
            'month': pred['month_name'],
            'season': pred['season'],
            'predicted_temperature': round(float(pred['temperature']), 2),
            'rural_baseline': round(float(rural), 2),
            'uhi_intensity': uhi,
            'uhi_category': cat,
            'suggestions': suggestion_block.get('suggestions', []),
            'analysis': suggestion_block.get('analysis', {}),
            'past_last5_same_month': past_last5,
            'future_next5_same_month': future_next5,
            'simple_heat_tips': simple_heat_tips
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/areas_live_urls')
def areas_live_urls():
    """Debug endpoint: shows dedicated Open-Meteo URL for each location."""
    rows = []
    for code, (lat_cent, lon_cent) in location_map.items():
        rows.append({
            'location_code': int(code),
            'area': loc_name.get(code, "Unknown"),
            'lat': round(float(lat_cent), 4),
            'lon': round(float(lon_cent), 4),
            'live_api_url': LIVE_TEMPERATURE_URLS.get(int(code))
        })
    return jsonify({'count': len(rows), 'locations': rows})

if __name__ == '__main__':
    app.run(debug=True, port=5000)