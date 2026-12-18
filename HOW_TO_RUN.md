# TrackSure AI server: how to run it (for the AI/ML member)

## 1. Put the model files in place
Copy these 5 files from Google Drive `TrackSure/eta/output/` into the `model` folder:
`eta_xgb.json`, `eta_config.json`, `route_data.json`, `segment_stats.json`, `eta_features.py`

## 2. Install Python (once)
Download Python 3.11 or newer from python.org. During setup, tick **"Add Python to PATH"**.

## 3. Install the libraries (once)
Open a terminal **in this folder** (in File Explorer, click the address bar, type `cmd`, press Enter):
```
pip install -r requirements.txt
```

## 4. Start the server
```
uvicorn main:app --host 0.0.0.0 --port 8000
```
You should see `Uvicorn running on http://0.0.0.0:8000`. Keep this window open: closing it stops the server.

## 5. Test it in the browser
Open **http://localhost:8000/docs**
- Click **POST /predict/eta** → **Try it out** → **Execute**. The example request is already filled in.
- Click **GET /health** to see the model's test metrics.

This page is also a good live demo for the panel.

## 6. Give your friend a public link (ngrok)
Your friend's backend cannot reach `localhost` on your laptop, so make a public link:
1. Sign up free at ngrok.com and download ngrok.
2. Run the command ngrok shows on its setup page to add your auth token (once).
3. In a **second** terminal (keep the server running in the first):
   ```
   ngrok http 8000
   ```
4. Copy the `https://....ngrok-free.app` link it shows and send it to your friend.

The link stays the same only while ngrok keeps running. If you restart ngrok, send your friend the new link
(or use the free static domain ngrok offers on its dashboard, so the link never changes).

## 7. Updating the model later
Retrain in Colab, copy the new files from Drive into `model`, and restart the server (Ctrl+C, then the start command again).

## Common problems
| Problem | Fix |
|---|---|
| `Missing model files in ...model` | Copy the 5 files into the `model` folder (step 1) |
| `'uvicorn' is not recognized` | Run `python -m uvicorn main:app --host 0.0.0.0 --port 8000` instead |
| `pip` is not recognized | Reinstall Python with "Add Python to PATH" ticked |
| Port already in use | Use another port, e.g. `--port 8001`, and `ngrok http 8001` |
