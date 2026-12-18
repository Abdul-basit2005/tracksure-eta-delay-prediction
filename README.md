# TrackSure AU: AI Server (ETA & Delay Prediction)

AI module of **TrackSure AU**, a smart university bus tracking system (Final Year Project, Department of Computer Science, Air University Islamabad).

This repository contains the machine learning model that predicts **when a university bus will reach each stop (ETA)** and **whether it will be late**, plus the **FastAPI server** that the TrackSure backend calls in real time.

> Team: Hassan Zameer (232381) · Abdul Basit (232459) · Burhan Ali Kiyani (232519)
> Supervisor: Mr Daniyal Haider

---

## What it does

The driver app sends the bus GPS position. The AI server returns, for **every stop ahead**:

| Output | Example |
|---|---|
| ETA | 21.5 minutes |
| Predicted arrival time | 01:29 PM |
| Scheduled time (timetable) | 01:30 PM |
| Delay | −0.8 min (on time) |
| Delayed? (5+ minutes late) | false |

These power the app's **"Bus arriving in 5 min"** and **"Bus delayed"** notifications for students and parents, the admin **delay-trend** charts, and **late-attendance verification**.

```
Driver app ──GPS──► Node backend ──► AI server (this repo) ──► ETA + delay for each stop
                                                          └──► notifications, dashboards
```

---

## Model

| Item | Details |
|---|---|
| Algorithm | **XGBoost regressor** (gradient boosted decision trees) |
| Predicts | Minutes until the bus reaches each upcoming stop |
| Delay | Predicted arrival − scheduled time; late if ≥ 5 minutes |
| Features (15) | Distance remaining, stops remaining, time of day, day of week, rush hour, Friday, rain, current speed, 5-minute average speed, delay so far, timetable remaining time, historical segment time, route, shift |
| Data | 3 real university routes (40 stops, real timetable); trips simulated on them for 90 days (rush hours, rain, Friday prayer traffic, stop dwell times, late starts, incidents, GPS noise) |
| Split | By day: 70% train · 15% validation · 15% test (unseen days) |
| Training | Early stopping on validation → 124 trees, about 4 seconds |

### Results (unseen test days)

| Model | Average error (MAE) | Within ±2 min | Delay F1 |
|---|---|---|---|
| Timetable only (current system) | 12.22 min | 12.2% | 0.16 |
| Distance ÷ speed | 22.81 min | 18.9% | 0.67 |
| Linear Regression | 5.71 min | 32.4% | 0.85 |
| Random Forest | 4.55 min | 42.6% | 0.87 |
| **XGBoost (selected)** | **4.28 min** | **43.7%** | **0.88** |

The full table, including the LSTM (RNN) comparison and RMSE, is in [`results.csv`](results.csv).

**Delay detection (XGBoost):** accuracy **91.9%**, precision **91.7%**, recall **85.0%**, F1 **0.88**.

XGBoost is about **3× more accurate than the timetable**. Error is smallest for nearby stops and grows for stops far ahead.

Charts are in [`plots/`](plots): simulated delays, model comparison, predicted vs actual, error by distance, feature importance, delay confusion matrix, example trip.

---

## Repository contents

| File / folder | What it is |
|---|---|
| `TrackSure_ETA_Model.ipynb` | Training notebook (Google Colab): data, simulation, features, 6 models compared, evaluation, saving |
| `stops.csv` | 3 routes, 40 stops with coordinates |
| `schedule.csv` | Timetable (morning and evening shifts) |
| `main.py` | FastAPI AI server |
| `model/` | Trained model and files the server loads (`eta_xgb.json`, `eta_config.json`, `route_data.json`, `segment_stats.json`, `eta_features.py`) |
| `results.csv`, `plots/` | Evaluation results and charts |
| `HOW_TO_RUN.md` | How to run the server (Windows, VS Code, ngrok) |
| `API_GUIDE_for_backend.md` | API reference and Node.js integration code for the backend |
| `requirements.txt` | Python libraries |

---

## Run the server

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```
Open **http://localhost:8000/docs** to try the API in the browser. Details: [`HOW_TO_RUN.md`](HOW_TO_RUN.md).

### API

| Endpoint | Purpose |
|---|---|
| `POST /predict/eta` | Bus position → ETA, predicted time and delay for every stop ahead |
| `GET /routes` | Routes, stops and timetables |
| `GET /health` | Server status and model test metrics |

Example request:
```json
{ "route_id": "R1", "trip_type": "evening_shift", "lat": 33.6128, "lng": 73.1254,
  "speed_kmh": 20, "timestamp": "2026-12-15T13:07:00+05:00" }
```
Full reference and backend code: [`API_GUIDE_for_backend.md`](API_GUIDE_for_backend.md).

---

## Retrain the model

1. Upload `stops.csv` and `schedule.csv` to Google Drive: `MyDrive/TrackSure/eta/data/`
2. Open `TrackSure_ETA_Model.ipynb` in Google Colab → Runtime → Run all
3. Copy the files from `MyDrive/TrackSure/eta/output/` into `model/` and restart the server

When the app has collected real GPS trips, replace the simulation step with the real trips and retrain.

---

## Limitations and future work
- Trained on simulated trips built on the real routes; real accuracy will be confirmed with real GPS data
- Errors are larger for stops far ahead
- Rain is a manual input (future: weather API); no live traffic data (future: traffic API)
- Return trips (university → home) not yet included

## Coming next
- **Face verification** (selfie vs registration photo, with liveness detection) will be added to the same server
