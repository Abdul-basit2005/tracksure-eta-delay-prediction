"""
TrackSure AU - AI server
Run:   uvicorn main:app --host 0.0.0.0 --port 8000
Test:  open http://localhost:8000/docs in a browser

Model files go in the "model" folder next to this file
(eta_xgb.json, eta_config.json, route_data.json, segment_stats.json, eta_features.py).
"""
import os
import sys
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_DIR = os.environ.get("ETA_MODEL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
PK_TIME = timezone(timedelta(hours=5))  # Pakistan time (no daylight saving)

needed = ["eta_xgb.json", "eta_config.json", "route_data.json", "segment_stats.json", "eta_features.py"]
missing = [f for f in needed if not os.path.exists(os.path.join(MODEL_DIR, f))]
if missing:
    raise SystemExit(f"Missing model files in {MODEL_DIR}: {', '.join(missing)}\n"
                     f"Copy them from Google Drive: TrackSure/eta/output/")

sys.path.insert(0, MODEL_DIR)
import eta_features as ef  # noqa: E402

eta_model = ef.ETAPredictor(MODEL_DIR)

app = FastAPI(
    title="TrackSure AU - AI server",
    description="ETA and delay prediction for university buses. Face verification will be added here too.",
    version="1.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ------------------------------------------------------------------ request / response shapes
class ETARequest(BaseModel):
    route_id: str = Field(..., examples=["R1"], description="R1, R2 or R3")
    trip_type: str = Field(..., examples=["evening_shift"], description="morning_shift or evening_shift")
    lat: float = Field(..., examples=[33.6128])
    lng: float = Field(..., examples=[73.1254])
    speed_kmh: float = Field(0, examples=[20], description="current GPS speed")
    avg_speed_5min: Optional[float] = Field(None, examples=[22], description="average speed over the last 5 minutes (optional)")
    timestamp: Optional[str] = Field(None, examples=["2026-12-15T13:07:00+05:00"],
                                     description="time of the GPS reading (ISO format). Empty = now")
    rain: int = Field(0, examples=[0], description="1 if it is raining, else 0")


class StopETA(BaseModel):
    stop_id: str
    stop_name: str
    eta_min: float
    predicted_time: str
    scheduled_time: str
    delay_min: float
    delayed: bool


class ETAResponse(BaseModel):
    route_id: str
    trip_type: str
    time_used: str
    off_route_km: float
    warning: Optional[str] = None
    next_stop: Optional[StopETA] = None
    final_stop: Optional[StopETA] = None
    stops: List[StopETA]


def parse_time(ts):
    if not ts:
        return datetime.now(PK_TIME).replace(tzinfo=None)
    try:
        t = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        raise HTTPException(400, f"timestamp '{ts}' is not valid. Use e.g. 2026-12-15T13:07:00+05:00")
    if t.tzinfo is not None:
        t = t.astimezone(PK_TIME).replace(tzinfo=None)
    return t


# ------------------------------------------------------------------ endpoints
@app.get("/health")
def health():
    cfg = eta_model.config
    return {"status": "ok", "eta_model": cfg["model"], "trained_at": cfg["trained_at"],
            "test_metrics": cfg["test_metrics"], "routes": sorted(eta_model.route_data["routes"])}


@app.get("/routes")
def routes():
    """All routes, their stops and timetables (useful for the app)."""
    out = []
    for key, trip in eta_model.route_data["trips"].items():
        r = eta_model.route_data["routes"][trip["route_id"]]
        out.append({
            "route_id": trip["route_id"], "trip_type": trip["trip_type"],
            "stops": [{"stop_id": sid, "stop_name": name, "lat": la, "lng": lo, "scheduled_time": ef.fmt_min(t)}
                      for sid, name, la, lo, t in zip(r["stop_ids"], r["stop_names"], r["lat"], r["lng"], trip["sched_min"])],
        })
    return out


@app.post("/predict/eta", response_model=ETAResponse)
def predict_eta(req: ETARequest):
    if req.route_id not in eta_model.route_data["routes"]:
        raise HTTPException(400, f"Unknown route_id '{req.route_id}'. Known: {sorted(eta_model.route_data['routes'])}")
    if f"{req.route_id}|{req.trip_type}" not in eta_model.route_data["trips"]:
        known = [k.split("|")[1] for k in eta_model.route_data["trips"] if k.startswith(req.route_id + "|")]
        raise HTTPException(400, f"Route {req.route_id} has no '{req.trip_type}' trip. Known: {known}")
    when = parse_time(req.timestamp)
    avg5 = req.avg_speed_5min if req.avg_speed_5min is not None else req.speed_kmh
    out = eta_model.predict(req.route_id, req.trip_type, req.lat, req.lng, req.speed_kmh, avg5, when, rain=req.rain)
    warnings = []
    if out["off_route_km"] > 0.5:
        warnings.append(f"Bus is {out['off_route_km']} km away from the route line: check route_id or GPS")
    sched = eta_model.route_data["trips"][f"{req.route_id}|{req.trip_type}"]["sched_min"]
    now_min = when.hour * 60 + when.minute
    if now_min < sched[0] - 60 or now_min > sched[-1] + 120:
        warnings.append(f"Time {when:%I:%M %p} is outside this trip's schedule "
                        f"({ef.fmt_min(sched[0])} to {ef.fmt_min(sched[-1])}): delays will look wrong. "
                        f"Only call this during a running trip, or send the GPS timestamp.")
    warning = " | ".join(warnings) or None
    stops = out["stops"]
    return ETAResponse(route_id=req.route_id, trip_type=req.trip_type, time_used=when.strftime("%Y-%m-%d %I:%M %p"),
                       off_route_km=out["off_route_km"], warning=warning,
                       next_stop=stops[0] if stops else None, final_stop=stops[-1] if stops else None, stops=stops)
