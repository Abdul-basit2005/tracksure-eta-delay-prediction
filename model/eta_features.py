"""
TrackSure AU - ETA + delay prediction: shared feature code.

This one file is used in two places:
  1. the training notebook (to build features for training), and
  2. the FastAPI server (to build the same features for live predictions).
Keeping it in one file guarantees training and live predictions use identical features.
"""
import json
import os
import re

import numpy as np
import pandas as pd

ROAD_FACTOR = 1.3  # straight-line distance x 1.3 ~ road distance in Islamabad/Rawalpindi

DEFAULT_SETTINGS = {
    "morning_peak_start": 7 * 60,     # minutes after midnight
    "morning_peak_end": 9 * 60,
    "afternoon_peak_start": 13 * 60,
    "afternoon_peak_end": 15 * 60,
    "delay_threshold_min": 5.0,
    "normal_speed_kmh": 30.0,
    "peak_slowdown_pct": 40.0,
    "dwell_min_sec": 30.0,
    "dwell_max_sec": 90.0,
    "bus_days": "Mon-Fri",
    "simulate_days": 90,
}

TRIP_CODES = {"morning_shift": 0, "evening_shift": 1}

FEATURES = [
    "route_code",           # which route
    "trip_code",            # morning (0) or evening (1) shift
    "target_order",         # position of the target stop in the route
    "stops_remaining",      # stops between bus and target
    "dist_remaining_km",    # road distance to the target stop
    "minute_of_day",        # time now
    "dow",                  # day of week (0 = Monday)
    "is_peak",              # rush hour flag
    "is_friday",            # Friday prayer traffic
    "rain",                 # rain flag (0/1)
    "speed_kmh",            # current GPS speed
    "avg_speed_5min",       # average speed over the last 5 minutes
    "delay_so_far_min",     # how late the bus already is
    "sched_remaining_min",  # what the timetable says the rest should take
    "hist_eta_min",         # what this stretch usually takes at this hour
]


# ---------------------------------------------------------------- time helpers
def parse_time_to_min(value):
    """'12:00 PM', '07:05 AM', '13:30' or '7:05' -> minutes after midnight."""
    s = str(value).strip().upper().replace(".", "").lstrip("'")
    m = re.match(r"^(\d{1,2}):(\d{2})(?::\d{2})?\s*(AM|PM)?$", s)
    if not m:
        raise ValueError(f"Cannot read time {value!r}. Use e.g. 07:05 AM or 13:30")
    h, mi, ampm = int(m.group(1)), int(m.group(2)), m.group(3)
    if ampm == "PM" and h != 12:
        h += 12
    if ampm == "AM" and h == 12:
        h = 0
    return h * 60 + mi


def fmt_min(minutes):
    """minutes after midnight -> '01:38 PM'"""
    minutes = int(round(minutes)) % (24 * 60)
    h, m = divmod(minutes, 60)
    ampm = "AM" if h < 12 else "PM"
    h12 = h % 12 or 12
    return f"{h12:02d}:{m:02d} {ampm}"


# ---------------------------------------------------------------- settings
def load_settings(path=None):
    s = dict(DEFAULT_SETTINGS)
    if path and os.path.exists(path):
        df = pd.read_csv(path, dtype=str)
        for _, row in df.iterrows():
            key, val = str(row["setting"]).strip(), str(row["value"]).strip()
            if key not in s:
                continue
            if key.endswith(("_start", "_end")):
                s[key] = parse_time_to_min(val)
            elif key == "bus_days":
                s[key] = val
            else:
                s[key] = float(val)
    return s


def bus_day_numbers(bus_days):
    """'Mon-Fri' -> {0,1,2,3,4}; 'Mon-Sat' -> {0..5}"""
    return set(range(6)) if "sat" in str(bus_days).lower() else set(range(5))


def is_peak(minute_of_day, settings):
    m = np.asarray(minute_of_day)
    morning = (m >= settings["morning_peak_start"]) & (m < settings["morning_peak_end"])
    afternoon = (m >= settings["afternoon_peak_start"]) & (m < settings["afternoon_peak_end"])
    return (morning | afternoon).astype(int)


# ---------------------------------------------------------------- geometry
def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def load_route_data(stops_csv, schedule_csv):
    """Read the two CSV files into routes (stops + distances) and trips (timetables)."""
    stops = pd.read_csv(stops_csv, dtype={"route_id": str, "stop_id": str})
    sched = pd.read_csv(schedule_csv, dtype=str)
    for col in ["route_id", "stop_order", "stop_id", "stop_name", "lat", "lng"]:
        if col not in stops.columns:
            raise ValueError(f"stops.csv is missing the column '{col}'")
    for col in ["route_id", "trip_type", "stop_id", "scheduled_time"]:
        if col not in sched.columns:
            raise ValueError(f"schedule.csv is missing the column '{col}'")
    stops["route_id"] = stops["route_id"].str.strip()
    stops["stop_id"] = stops["stop_id"].str.strip()
    sched = sched.apply(lambda c: c.str.strip())

    routes = {}
    for rid, g in stops.sort_values(["route_id", "stop_order"]).groupby("route_id"):
        lat, lng = g["lat"].to_numpy(float), g["lng"].to_numpy(float)
        seg_km = haversine_km(lat[:-1], lng[:-1], lat[1:], lng[1:]) * ROAD_FACTOR
        routes[rid] = {
            "stop_ids": g["stop_id"].tolist(),
            "stop_names": g["stop_name"].tolist(),
            "lat": lat.tolist(),
            "lng": lng.tolist(),
            "cum_km": np.concatenate([[0.0], np.cumsum(seg_km)]).tolist(),
        }

    trips = {}
    for (rid, tt), g in sched.groupby(["route_id", "trip_type"]):
        if rid not in routes:
            raise ValueError(f"schedule.csv has route {rid} but stops.csv does not")
        if tt not in TRIP_CODES:
            raise ValueError(f"trip_type must be morning_shift or evening_shift, got {tt!r}")
        r = routes[rid]
        cum = np.array(r["cum_km"])
        known_idx, known_t = [], []
        for _, row in g.iterrows():
            if row["stop_id"] not in r["stop_ids"]:
                raise ValueError(f"schedule stop {row['stop_id']} is not on route {rid} in stops.csv")
            known_idx.append(r["stop_ids"].index(row["stop_id"]))
            known_t.append(parse_time_to_min(row["scheduled_time"]))
        order = np.argsort(known_idx)
        known_idx, known_t = np.array(known_idx)[order], np.array(known_t, float)[order]
        if len(known_idx) < 2 or known_idx[0] != 0 or known_idx[-1] != len(cum) - 1:
            raise ValueError(f"{rid} {tt}: the schedule needs at least the first and the last stop")
        # stops without a time get one by distance (interpolation)
        sched_min = np.interp(cum, cum[known_idx], known_t)
        if np.any(np.diff(sched_min) <= 0):
            raise ValueError(f"{rid} {tt}: times must increase from stop to stop")
        trips[f"{rid}|{tt}"] = {"route_id": rid, "trip_type": tt, "sched_min": sched_min.tolist()}
    return {"routes": routes, "trips": trips}


def _xy(route, lat, lng):
    lat0 = np.mean(route["lat"])
    kx, ky = 111.32 * np.cos(np.radians(lat0)), 110.57
    return np.asarray(lng) * kx, np.asarray(lat) * ky


def project_to_route(route, lat, lng):
    """GPS point -> (km travelled along the route, km away from the route line)."""
    sx, sy = _xy(route, route["lat"], route["lng"])
    px, py = _xy(route, lat, lng)
    ax, ay, bx, by = sx[:-1], sy[:-1], sx[1:], sy[1:]
    dx, dy = bx - ax, by - ay
    t = np.clip(((px - ax) * dx + (py - ay) * dy) / np.maximum(dx * dx + dy * dy, 1e-12), 0, 1)
    dist = np.hypot(ax + t * dx - px, ay + t * dy - py)
    i = int(np.argmin(dist))
    cum = route["cum_km"]
    return cum[i] + t[i] * (cum[i + 1] - cum[i]), float(dist[i])


def pos_to_latlng(route, pos_km):
    """km along the route -> (lat, lng). Used to make GPS points for testing."""
    cum = np.array(route["cum_km"])
    return float(np.interp(pos_km, cum, route["lat"])), float(np.interp(pos_km, cum, route["lng"]))


# ---------------------------------------------------------------- historical segment times
def build_segment_stats(seg_df):
    """seg_df: route_id, seg_idx, depart_hour, minutes  ->  cumulative typical minutes per route and hour."""
    stats = {}
    for rid, g in seg_df.groupby("route_id"):
        n_seg = int(g["seg_idx"].max()) + 1
        overall = g.groupby("seg_idx")["minutes"].mean().reindex(range(n_seg)).to_numpy()
        table = {"all": np.concatenate([[0.0], np.cumsum(overall)]).tolist()}
        for h, gh in g.groupby("depart_hour"):
            means = gh.groupby("seg_idx")["minutes"].mean().reindex(range(n_seg))
            means = means.fillna(pd.Series(overall, index=range(n_seg))).to_numpy()
            table[str(int(h))] = np.concatenate([[0.0], np.cumsum(means)]).tolist()
        stats[rid] = table
    return stats


# ---------------------------------------------------------------- features
def make_features(df, route_data, seg_stats, settings, route_codes):
    """
    df needs: route_id, trip_type, target_idx, pos_km, now_min, dow, speed_kmh, avg_speed_5min, rain
    Returns a copy with all FEATURES plus helper columns (sched_arrival_min, timetable_eta_min).
    """
    out = df.copy()
    n = len(out)
    cols = {c: np.zeros(n) for c in ["target_order", "stops_remaining", "dist_remaining_km",
                                       "delay_so_far_min", "sched_remaining_min", "hist_eta_min",
                                       "sched_arrival_min", "timetable_eta_min"]}
    pos_index = {k: i for i, k in enumerate(out.index)}
    for (rid, tt), idx in out.groupby(["route_id", "trip_type"]).groups.items():
        rows = np.array([pos_index[i] for i in idx])
        r = route_data["routes"][rid]
        cum = np.array(r["cum_km"])
        sched = np.array(route_data["trips"][f"{rid}|{tt}"]["sched_min"])
        sub = out.loc[idx]
        tgt = sub["target_idx"].to_numpy(int)
        pos = sub["pos_km"].to_numpy(float)
        now = sub["now_min"].to_numpy(float)
        passed = np.searchsorted(cum, pos + 1e-6, side="right") - 1
        sched_now = np.interp(pos, cum, sched)
        table = seg_stats.get(rid, {})
        hist = np.zeros(len(rows))
        hours = (now // 60).astype(int)
        for h in np.unique(hours):
            m = hours == h
            hc = np.array(table.get(str(int(h)), table.get("all", [0.0] * len(cum))))
            hist[m] = hc[tgt[m]] - np.interp(pos[m], cum, hc)
        cols["target_order"][rows] = tgt + 1
        cols["stops_remaining"][rows] = tgt - passed
        cols["dist_remaining_km"][rows] = np.maximum(cum[tgt] - pos, 0)
        cols["delay_so_far_min"][rows] = now - sched_now
        cols["sched_remaining_min"][rows] = sched[tgt] - sched_now
        cols["hist_eta_min"][rows] = np.maximum(hist, 0)
        cols["sched_arrival_min"][rows] = sched[tgt]
        cols["timetable_eta_min"][rows] = np.maximum(sched[tgt] - now, 0)
    for c, v in cols.items():
        out[c] = v
    out["route_code"] = out["route_id"].map(route_codes).fillna(-1).astype(int)
    out["trip_code"] = out["trip_type"].map(TRIP_CODES).astype(int)
    out["minute_of_day"] = out["now_min"].astype(float)
    out["is_peak"] = is_peak(out["now_min"].to_numpy(), settings)
    out["is_friday"] = (out["dow"] == 4).astype(int)
    out["rain"] = out["rain"].astype(int)
    return out


# ---------------------------------------------------------------- live predictor (used by the API)
class ETAPredictor:
    """Loads the saved model files and predicts ETA + delay for every stop ahead of a bus."""

    def __init__(self, model_dir):
        import xgboost as xgb
        with open(os.path.join(model_dir, "eta_config.json")) as f:
            self.config = json.load(f)
        with open(os.path.join(model_dir, "route_data.json")) as f:
            self.route_data = json.load(f)
        with open(os.path.join(model_dir, "segment_stats.json")) as f:
            self.seg_stats = json.load(f)
        self.model = xgb.XGBRegressor()
        self.model.load_model(os.path.join(model_dir, "eta_xgb.json"))
        self.settings = self.config["settings"]
        self.threshold = float(self.settings["delay_threshold_min"])

    def predict(self, route_id, trip_type, lat, lng, speed_kmh, avg_speed_5min, when, rain=0):
        """when: a datetime in local time (Asia/Karachi)."""
        r = self.route_data["routes"][route_id]
        pos_km, off_km = project_to_route(r, lat, lng)
        cum = np.array(r["cum_km"])
        targets = [i for i in range(len(cum)) if cum[i] > pos_km + 0.05]
        if not targets:
            return {"route_id": route_id, "off_route_km": round(off_km, 2), "stops": []}
        now_min = when.hour * 60 + when.minute + when.second / 60
        df = pd.DataFrame({
            "route_id": route_id, "trip_type": trip_type, "target_idx": targets,
            "pos_km": pos_km, "now_min": now_min, "dow": when.weekday(),
            "speed_kmh": float(speed_kmh), "avg_speed_5min": float(avg_speed_5min), "rain": int(rain),
        })
        feats = make_features(df, self.route_data, self.seg_stats, self.settings, self.config["route_codes"])
        eta = np.clip(self.model.predict(feats[FEATURES]), 0, None)
        stops = []
        for i, t_idx in enumerate(targets):
            pred_arr = now_min + eta[i]
            sched_arr = feats["sched_arrival_min"].iloc[i]
            delay = pred_arr - sched_arr
            stops.append({
                "stop_id": r["stop_ids"][t_idx],
                "stop_name": r["stop_names"][t_idx],
                "eta_min": round(float(eta[i]), 1),
                "predicted_time": fmt_min(pred_arr),
                "scheduled_time": fmt_min(sched_arr),
                "delay_min": round(float(delay), 1),
                "delayed": bool(delay >= self.threshold),
            })
        return {"route_id": route_id, "trip_type": trip_type,
                "off_route_km": round(off_km, 2), "stops": stops}
