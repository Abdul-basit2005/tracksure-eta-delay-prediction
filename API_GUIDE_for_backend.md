# TrackSure AI server: guide for the app/backend developer

The AI server predicts **when the bus will reach each stop ahead (ETA)** and **whether it is late**.
You send it the bus location; it sends back times and delays. You don't need any AI knowledge to use it.

**Base URL:** `https://YOUR-LINK.ngrok-free.app` (the AI member sends you the real link)
**Try it in a browser:** `BASE_URL/docs`

---

## 1. Endpoints

### `POST /predict/eta`: call this on every driver GPS update while a trip is running

**Request**
```json
{
  "route_id": "R1",
  "trip_type": "evening_shift",
  "lat": 33.6128,
  "lng": 73.1254,
  "speed_kmh": 20,
  "avg_speed_5min": 22,
  "timestamp": "2026-12-15T13:07:00+05:00",
  "rain": 0
}
```
| Field | Required | Notes |
|---|---|---|
| `route_id` | yes | `R1`, `R2` or `R3` (map your own route IDs to these) |
| `trip_type` | yes | `morning_shift` or `evening_shift`. R1 has both; R2 only evening; R3 only morning |
| `lat`, `lng` | yes | from the driver phone |
| `speed_kmh` | recommended | GPS speed (m/s × 3.6) |
| `avg_speed_5min` | optional | average speed over the last 5 minutes; if missing, `speed_kmh` is used |
| `timestamp` | recommended | time of the GPS reading, ISO format. If missing, the server uses "now" (Pakistan time) |
| `rain` | optional | 1 if raining, else 0 |

**Response**
```json
{
  "route_id": "R1",
  "trip_type": "evening_shift",
  "time_used": "2026-12-15 01:07 PM",
  "off_route_km": 0.0,
  "warning": null,
  "next_stop":  { "stop_id": "FAZAIA", "stop_name": "Fazaia Colony", "eta_min": 9.5,
                  "predicted_time": "01:16 PM", "scheduled_time": "01:20 PM", "delay_min": -3.5, "delayed": false },
  "final_stop": { "stop_id": "AU", "stop_name": "Air University", "eta_min": 113.4,
                  "predicted_time": "03:00 PM", "scheduled_time": "02:55 PM", "delay_min": 5.4, "delayed": true },
  "stops": [ ...one entry like the above for EVERY stop ahead... ]
}
```
| Field | Meaning |
|---|---|
| `eta_min` | minutes until the bus reaches that stop |
| `predicted_time` | expected arrival time |
| `scheduled_time` | timetable time |
| `delay_min` | predicted − scheduled (negative = early) |
| `delayed` | `true` if 5 or more minutes late |
| `warning` | not null if something looks wrong (bus far from the route, or time outside the trip's schedule) |

**Errors:** HTTP 400 with `{"detail": "..."}` for a wrong `route_id` / `trip_type` / `timestamp`.

### `GET /routes`
All routes with their stops (id, name, lat, lng) and timetable. Useful to show stops on the map and to know each student's `stop_id`.

### `GET /health`
Checks that the server is up and shows the model's test accuracy.

---

## 2. Where it fits in your backend

```
Driver app ──GPS──► YOUR Node backend ──POST /predict/eta──► AI server
                         │  ◄────────── ETA + delay ──────────┘
                         ├─ save latest ETA for the trip (MongoDB)
                         ├─ push notifications (Firebase)
                         └─ student / parent screens read the latest ETA
```
The student and parent apps should **not** call the AI server directly: your backend calls it once per GPS update
and saves the answer, and the apps read it from your backend.

---

## 3. Node.js code (copy and adapt)

```javascript
// npm install axios
const axios = require("axios");
const AI_URL = process.env.AI_URL; // e.g. https://abc123.ngrok-free.app

async function getEta(trip, ping) {
  try {
    const res = await axios.post(`${AI_URL}/predict/eta`, {
      route_id: trip.routeId,            // "R1" / "R2" / "R3"
      trip_type: trip.tripType,          // "morning_shift" / "evening_shift"
      lat: ping.lat,
      lng: ping.lng,
      speed_kmh: ping.speedKmh,
      avg_speed_5min: ping.avgSpeed5min, // optional
      timestamp: ping.timestamp,         // ISO string, e.g. new Date().toISOString()
      rain: 0,
    }, { timeout: 10000, headers: { "ngrok-skip-browser-warning": "true" } });
    return res.data;
  } catch (err) {
    console.error("AI server error:", err.response?.data || err.message);
    return null; // app keeps working without ETA if the AI server is down
  }
}

// Call this wherever you receive the driver's GPS ping
async function onDriverLocation(trip, ping) {
  // ...your existing code that saves the location...
  const eta = await getEta(trip, ping);
  if (!eta) return;
  if (eta.warning) console.warn("ETA warning:", eta.warning);

  // save latest ETA so student/parent screens can read it
  await Trips.updateOne({ _id: trip._id }, { $set: { latestEta: eta.stops, etaUpdatedAt: new Date() } });

  for (const s of eta.stops) {
    // "arriving soon": once per stop per trip
    if (s.eta_min <= 5 && !trip.notifiedArriving?.includes(s.stop_id)) {
      await notifyStop(trip, s.stop_id, `Bus ${trip.routeId} arriving at ${s.stop_name} in about ${Math.round(s.eta_min)} min`);
      await Trips.updateOne({ _id: trip._id }, { $addToSet: { notifiedArriving: s.stop_id } });
    }
    // "delayed": once per stop per trip (send again only if it gets 10+ min worse)
    const last = trip.notifiedDelay?.[s.stop_id] ?? -Infinity;
    if (s.delayed && s.delay_min >= last + 10) {
      await notifyStop(trip, s.stop_id, `Bus ${trip.routeId} is delayed by about ${Math.round(s.delay_min)} min (expected ${s.predicted_time})`);
      await Trips.updateOne({ _id: trip._id }, { $set: { [`notifiedDelay.${s.stop_id}`]: s.delay_min } });
    }
  }
}

// notifyStop: send a push to students (and their parents) who board at this stop.
// Example with Firebase topics: subscribe each student's device to "R1_KHANNA" style topics.
async function notifyStop(trip, stopId, text) {
  // await admin.messaging().send({ topic: `${trip.routeId}_${stopId}`, notification: { title: "TrackSure", body: text } });
}
```
Replace `Trips` with your own trip model. `notifiedArriving` and `notifiedDelay` are new fields on the trip
document that stop the same notification being sent again.

---

## 4. Record real arrival times (needed to retrain the model with real data)

On every GPS ping, check whether the bus has reached its next stop, and save the real arrival time:
```javascript
function haversineMeters(lat1, lon1, lat2, lon2) {
  const R = 6371000, r = (d) => (d * Math.PI) / 180;
  const a = Math.sin(r(lat2 - lat1) / 2) ** 2 +
            Math.cos(r(lat1)) * Math.cos(r(lat2)) * Math.sin(r(lon2 - lon1) / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(a));
}

async function checkStopArrival(trip, ping, routeStops) {   // routeStops from GET /routes
  const next = routeStops[trip.nextStopIndex ?? 0];
  if (!next) return;
  if (haversineMeters(ping.lat, ping.lng, next.lat, next.lng) <= 50) {
    await StopArrivals.create({
      tripId: trip._id, routeId: trip.routeId, tripType: trip.tripType, stopId: next.stop_id,
      scheduledTime: next.scheduled_time, actualTime: ping.timestamp,
    });
    await Trips.updateOne({ _id: trip._id }, { $set: { nextStopIndex: (trip.nextStopIndex ?? 0) + 1 } });
  }
}
```
Also keep saving every GPS ping (trip id, lat, lng, speed, timestamp). The AI member exports these later to retrain the model.
The `StopArrivals` records also give the admin delay charts and the late-attendance verification (scope 6.8).

---

## 5. Checklist
- [ ] Get the AI server link and put it in `.env` as `AI_URL`
- [ ] Open `AI_URL/docs` to confirm it works
- [ ] Map your routes to `R1` / `R2` / `R3` and the shift to `morning_shift` / `evening_shift`
- [ ] Call `getEta` on each driver GPS update during a running trip
- [ ] Save `latestEta` on the trip; show it on the student/parent screens
- [ ] Arriving-soon and delay notifications
- [ ] Save GPS pings and stop arrivals for retraining
