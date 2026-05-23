# UHI Prediction System

An interactive Urban Heat Island (UHI) prediction dashboard for estimating temperature, UHI intensity, seasonal heat trends, and location-wise heat risk using historical weather data and machine learning models.

## Project Snapshot

The system combines a Flask API, a browser-based dashboard, trained deep learning assets, and historical location data to help analyze urban heat patterns. It is designed around Chennai-area coordinates and supports both prediction and exploratory analysis workflows.

## What It Can Do

- Predict temperature for a selected longitude, latitude, year, and month
- Estimate Urban Heat Island intensity against nearby rural reference locations
- Forecast month-wise temperature and UHI trends
- Show historical temperature patterns for a selected location
- Display area-wise live temperature information using Open-Meteo
- Generate downloadable CSV and PDF report data from the dashboard
- Visualize model evaluation through accuracy, confusion matrix, and ROC dashboard images

## Tech Stack

| Layer | Tools |
| --- | --- |
| Backend | Flask, Flask-CORS |
| Machine Learning | TensorFlow / Keras, scikit-learn, optional XGBoost |
| Data Processing | Pandas, NumPy, joblib, pickle |
| Frontend | HTML, CSS, JavaScript |
| Visualization | Chart.js, Leaflet, Matplotlib, Seaborn |
| External Data | Open-Meteo API |

## Project Structure

```text
.
├── app.py                         # Flask API and dashboard server
├── index.html                     # Interactive frontend dashboard
├── trainmodel.py                  # Model training pipeline
├── generate_report_graphs.py      # Evaluation chart generator
├── cleaned_uhi_data.csv           # Cleaned historical UHI dataset
├── requirements.txt               # Python dependencies
├── backend/
│   └── models/
│       ├── temp_model.keras       # Runtime temperature model
│       ├── scaler.pkl             # Feature scaler
│       └── location_map.pkl       # Location centroid mapping
├── Accuracy_vs_Epoch_Report.png
├── Final_Evaluation_Dashboard.png
└── DOWNLOAD_FEATURES.md
```

## How The System Works

1. The user selects a location and time period in the dashboard.
2. The Flask API converts date and coordinate values into engineered model features.
3. The trained model estimates temperature for the selected point.
4. Nearby rural reference locations are used to calculate UHI intensity.
5. The frontend displays results, trends, severity labels, maps, and downloadable reports.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Khamlesh/UHI-Predection-System-.git
cd UHI-Predection-System-
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:5000
```

## Main API Endpoints

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/` | GET | Opens the dashboard |
| `/api/status` | GET | Checks model and service status |
| `/api/predict` | POST | Predicts temperature |
| `/api/uhi_intensity` | POST | Calculates UHI intensity |
| `/api/forecast` | POST | Generates temperature forecast |
| `/api/uhi_forecast` | POST | Generates UHI forecast |
| `/api/historical` | POST | Returns historical data |
| `/api/areas` | GET | Returns area-wise current heat information |
| `/api/report_data` | POST | Builds report-ready data |

## Model And Data Notes

- The prediction model uses temporal, geographic, and cyclical date features.
- Runtime model files are stored in `backend/models/`.
- The application can use the provided scaler and location map, and can rebuild location mapping from the dataset when needed.
- Live temperature values are fetched from Open-Meteo and cached briefly by the backend.

## Evaluation Artifacts

The repository includes visual evaluation assets:

- `Accuracy_vs_Epoch_Report.png`
- `Final_Evaluation_Dashboard.png`

These help communicate training behavior and classification performance in a report-friendly format.

## Future Improvements

- Add automated tests for API endpoints
- Store large model artifacts with Git LFS for cleaner repository management
- Add a configuration file for coordinate bounds and model paths
- Improve deployment setup with Docker or a cloud-ready start command
- Expand the dataset to support more cities and longer forecast horizons

## Author

Created by **Khamlesh** as a machine learning based Urban Heat Island prediction and visualization system.
