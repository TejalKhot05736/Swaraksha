# 🛡️ Swaraksha Dashboard

India-focused Streamlit community safety dashboard.

## Files

- `app.py` — dashboard application
- `crime_data.csv` — crime dataset
- `requirements.txt` — required Python packages

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Cloud

Upload `app.py`, `requirements.txt`, and `crime_data.csv` to the same GitHub repository.

Then deploy `app.py` as the Main file.

The dashboard can use OpenStreetMap/Overpass for nearby facility information. If those services are unavailable, the app uses a local fallback so the dashboard does not crash.

The LOW/MODERATE/HIGH indicator is a historical pattern indicator and is not a live guarantee of safety.
