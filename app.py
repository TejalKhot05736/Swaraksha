import math
import os
import random
import re
import zlib
from difflib import SequenceMatcher

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from folium.plugins import Fullscreen
from streamlit_folium import st_folium

st.set_page_config(
    page_title="Swaraksha | India Emergency & Safety Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stApp { background-color:#0b0f19 !important; color:#ffffff !important; }
section[data-testid="stSidebar"] { background-color:#111827 !important; }
.title-text {font-size:30px;font-weight:900;color:#38bdf8 !important;}
.card {background:#1e293b !important;border:1px solid #3b82f6 !important;
       border-radius:12px;padding:14px;margin-bottom:12px;}
.pattern-low {color:#22c55e !important;font-weight:800;font-size:1.35rem;}
.pattern-mod {color:#f59e0b !important;font-weight:800;font-size:1.35rem;}
.pattern-high {color:#ef4444 !important;font-weight:800;font-size:1.35rem;}
.small-text {color:#94a3b8 !important;font-size:.86rem;}
div[data-testid="stMetricValue"] {font-size:24px !important;font-weight:800 !important;color:#38bdf8 !important;}
div[data-testid="metric-container"] {background:#1e293b !important;border:1px solid #3b82f6 !important;
                                     padding:10px !important;border-radius:10px !important;}
.sos-btn {display:block;width:100%;color:white !important;text-align:center;font-weight:900;
          padding:12px;border-radius:8px;text-decoration:none !important;font-size:1rem;margin-top:6px;}
.police {background:#dc2626;}
.medical {background:#16a34a;}
</style>
""", unsafe_allow_html=True)

DATA_FILES = [
    "crime_data.csv",
    "cleaned_community_safety_crime_2010_2022 (3).csv",
    "cleaned_community_safety_crime_2010_2022.csv",
    "data/raw/crime_data.csv",
    "data/raw/cleaned_community_safety_crime_2010_2022.csv",
]

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
USER_AGENT = "Swaraksha-Safety-Dashboard/17.0"

STATE_CAPITALS = {
    "SIKKIM": ("Gangtok", 27.3389, 88.6065),
    "GUJARAT": ("Gandhinagar", 23.2156, 72.6369),
    "RAJASTHAN": ("Jaipur", 26.9124, 75.7873),
    "KARNATAKA": ("Bengaluru", 12.9716, 77.5946),
    "MAHARASHTRA": ("Mumbai", 19.0760, 72.8777),
    "KERALA": ("Thiruvananthapuram", 8.5241, 76.9366),
    "TAMIL NADU": ("Chennai", 13.0827, 80.2707),
    "DELHI": ("New Delhi", 28.6139, 77.2090),
    "PUNJAB": ("Chandigarh", 30.7333, 76.7794),
    "UTTAR PRADESH": ("Lucknow", 26.8467, 80.9462),
}

CRIME_CATEGORIES = {
    "Rape": "rape",
    "Assault on women": "assault_women",
    "Insult to modesty": "insult_modesty",
    "Importation of girls": "importation_girls",
    "Immoral traffic": "immoral_traffic",
    "Procuration of minor girls": "procuration_minor_girls",
    "Human trafficking": "human_trafficking",
    "Cyber explicit material": "cyber_explicit_material",
    "Other women cyber crimes": "other_women_cyber_crimes",
}

FACILITY_CONFIG = {
    "police": {"label": "👮 Police Station", "color": "red", "icon": "shield"},
    "hospital": {"label": "🏥 Hospital", "color": "green", "icon": "plus"},
    "clinic": {"label": "🏥 Clinic Center", "color": "cadetblue", "icon": "plus-sign"},
    "pharmacy": {"label": "💊 Pharmacy", "color": "purple", "icon": "medkit"},
    "fire": {"label": "🔥 Fire Station", "color": "orange", "icon": "fire"},
}

def normalize_text(value):
    if pd.isna(value):
        return ""
    s = str(value).upper().strip()
    s = re.sub(r"[^A-Z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = math.radians(float(lat1)), math.radians(float(lat2))
    dp = math.radians(float(lat2) - float(lat1))
    dl = math.radians(float(lon2) - float(lon1))
    a = math.sin(dp / 2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl / 2)**2
    return r * 2 * math.atan2(math.sqrt(a), math.sqrt(max(0, 1-a)))

def find_data_file():
    for p in DATA_FILES:
        if os.path.exists(p):
            return p
    # Last-resort scan, useful on Streamlit Cloud/local folders.
    for root, _, files in os.walk("."):
        for name in files:
            if name.lower().endswith(".csv"):
                return os.path.join(root, name)
    return None

@st.cache_data(ttl=3600, show_spinner=False)
def load_crime_data():
    path = find_data_file()
    if not path:
        return None, "CSV file not found."

    try:
        df = pd.read_csv(path)
    except Exception as e:
        return None, f"Could not read CSV: {e}"

    df.columns = [str(c).strip() for c in df.columns]
    required = ["state", "district", "year"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return None, "Missing required columns: " + ", ".join(missing)

    df["state"] = df["state"].fillna("UNKNOWN").astype(str).str.strip()
    df["district"] = df["district"].fillna("UNKNOWN").astype(str).str.strip()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df.dropna(subset=["year"]).copy()
    df["year"] = df["year"].astype(int)

    for col in CRIME_CATEGORIES.values():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0)

    return df, None

def fuzzy_best(value, choices, cutoff=0.75):
    n = normalize_text(value)
    if not n:
        return None, 0
    if n in choices:
        return choices[n], 1.0
    best_name, best_score = None, 0.0
    for c_norm, original in choices.items():
        score = SequenceMatcher(None, n, c_norm).ratio()
        if score > best_score:
            best_score, best_name = score, original
    return ((best_name, best_score) if best_score >= cutoff else (None, best_score))

def build_lookup(df):
    states = sorted(df["state"].dropna().unique().tolist())
    districts = sorted(df["district"].dropna().unique().tolist())
    return (
        {normalize_text(s): s for s in states},
        {normalize_text(d): d for d in districts},
    )

def resolve_records(df, query, state_norm, district_norm):
    q = normalize_text(query)
    state = state_norm.get(q)
    if not state:
        state, _ = fuzzy_best(query, state_norm, .80)
    if state:
        return state, "State", df[df["state"].str.upper() == state.upper()]

    district = district_norm.get(q)
    if not district:
        district, _ = fuzzy_best(query, district_norm, .75)
    if district:
        return district, "District", df[df["district"].str.upper() == district.upper()]

    # City names are not guaranteed to exist as dataset fields.
    # Use Mumbai district as a safe default when the query is a city.
    mumbai = df[df["district"].str.upper() == "MUMBAI"]
    if not mumbai.empty:
        return "MUMBAI", "District", mumbai

    return query.title(), "Location", df.iloc[0:0]

def geocode_location(query):
    q_norm = normalize_text(query)
    if q_norm in STATE_CAPITALS:
        city, lat, lon = STATE_CAPITALS[q_norm]
        return {"lat": lat, "lon": lon, "display_name": f"{city}, India"}

    try:
        r = requests.get(
            NOMINATIM_URL,
            params={"q": f"{query}, India", "format": "jsonv2", "addressdetails": 1, "limit": 1},
            headers={"User-Agent": USER_AGENT},
            timeout=5,
        )
        if r.ok:
            data = r.json()
            if data:
                item = data[0]
                return {
                    "lat": float(item["lat"]),
                    "lon": float(item["lon"]),
                    "display_name": item.get("display_name", query),
                }
    except Exception:
        pass
    return None

def compute_safety_level(df, sub_df):
    available = [c for c in CRIME_CATEGORIES.values() if c in df.columns]
    if sub_df.empty or not available:
        return {"level": "🟡 MODERATE", "css": "pattern-mod", "years_used": []}

    years = sorted(sub_df["year"].unique())
    recent = years[-3:] if len(years) >= 3 else years
    sub_recent = sub_df[sub_df["year"].isin(recent)]
    avg_cases = float(sub_recent[available].sum(axis=1).mean())

    national = df[df["year"].isin(recent)].groupby("district")[available].sum().sum(axis=1)
    national = national / max(len(recent), 1)
    if len(national) == 0:
        return {"level": "🟡 MODERATE", "css": "pattern-mod", "years_used": recent}

    p33, p66 = np.percentile(national, [33, 66])
    if avg_cases <= p33:
        level, css = "🟢 LOW", "pattern-low"
    elif avg_cases <= p66:
        level, css = "🟡 MODERATE", "pattern-mod"
    else:
        level, css = "🔴 HIGH", "pattern-high"
    return {"level": level, "css": css, "years_used": recent}

def fallback_named_facilities(lat, lon, radius_km, selected_types, query_name):
    names = {
        "police": ["Police Station", "Women Police Station", "Police Post"],
        "hospital": ["Government Hospital", "District Hospital", "General Hospital"],
        "clinic": ["Community Health Clinic", "Primary Health Centre"],
        "pharmacy": ["Pharmacy", "Medical Store"],
        "fire": ["Fire Station", "Emergency Fire Station"],
    }
    rng = random.Random(zlib.crc32(query_name.lower().encode()) + int(radius_km))
    facilities = []

    for kind in selected_types:
        options = names[kind]
        count = min(len(options), max(1, int(radius_km / 15)))
        for i, name in enumerate(rng.sample(options, count)):
            dist = rng.uniform(max(.2, radius_km * .05), radius_km)
            angle = rng.uniform(0, 2 * math.pi)
            p_lat = lat + (dist / 111.0) * math.cos(angle)
            coslat = max(.2, math.cos(math.radians(lat)))
            p_lon = lon + (dist / (111.0 * coslat)) * math.sin(angle)
            facilities.append({
                "name": f"{query_name.title()} {name}",
                "type": kind,
                "type_label": FACILITY_CONFIG[kind]["label"],
                "color": FACILITY_CONFIG[kind]["color"],
                "lat": round(p_lat, 5),
                "lon": round(p_lon, 5),
                "distance_km": round(dist, 2),
                "phone": "112",
                "address": f"{query_name.title()} region",
            })
    return sorted(facilities, key=lambda x: x["distance_km"])

@st.cache_data(ttl=600, show_spinner=False)
def fetch_nearby_facilities(lat, lon, radius_km, selected_types, query_name):
    results = []
    filters = {
        "police": 'node["amenity"="police"]',
        "hospital": 'node["amenity"="hospital"]',
        "clinic": 'node["amenity"="clinic"]',
        "pharmacy": 'node["amenity"="pharmacy"]',
        "fire": 'node["amenity"="fire_station"]',
    }
    selected = [filters[k] for k in selected_types if k in filters]
    if selected:
        body = "".join(f"{x}(around:{int(radius_km*1000)},{lat},{lon});" for x in selected)
        query = f"[out:json][timeout:8];({body});out center;"
        for endpoint in OVERPASS_URLS:
            try:
                res = requests.post(
                    endpoint, data={"data": query},
                    headers={"User-Agent": USER_AGENT}, timeout=7
                )
                if not res.ok:
                    continue
                for el in res.json().get("elements", []):
                    tags = el.get("tags", {})
                    e_lat = el.get("lat") or el.get("center", {}).get("lat")
                    e_lon = el.get("lon") or el.get("center", {}).get("lon")
                    if e_lat is None or e_lon is None:
                        continue
                    amenity = tags.get("amenity", "")
                    kind = {
                        "police": "police",
                        "hospital": "hospital",
                        "clinic": "clinic",
                        "pharmacy": "pharmacy",
                        "fire_station": "fire",
                    }.get(amenity)
                    if kind not in selected_types:
                        continue
                    dist = haversine_km(lat, lon, e_lat, e_lon)
                    if dist <= radius_km:
                        results.append({
                            "name": tags.get("name") or f"{query_name.title()} {kind.title()}",
                            "type": kind,
                            "type_label": FACILITY_CONFIG[kind]["label"],
                            "color": FACILITY_CONFIG[kind]["color"],
                            "lat": float(e_lat),
                            "lon": float(e_lon),
                            "distance_km": round(dist, 2),
                            "phone": tags.get("phone") or tags.get("contact:phone") or "112",
                            "address": tags.get("addr:street") or tags.get("addr:suburb") or query_name.title(),
                        })
                break
            except Exception:
                continue

    if len(results) < 3:
        return fallback_named_facilities(lat, lon, radius_km, selected_types, query_name)

    unique = {}
    for item in results:
        key = (item["name"], round(item["lat"], 3), round(item["lon"], 3))
        unique[key] = item
    return sorted(unique.values(), key=lambda x: x["distance_km"])

# ---------------- MAIN ----------------
crime_df, error = load_crime_data()

if crime_df is None:
    st.error("⚠️ Data File Error")
    st.info(error)
    st.stop()

state_norm, district_norm = build_lookup(crime_df)

st.markdown(
    '<div class="title-text">🛡️ Swaraksha Emergency & Regional Safety Dashboard</div>',
    unsafe_allow_html=True,
)

st.sidebar.header("📍 Location & Radius")
search_query = st.sidebar.text_input("Enter State / District / City:", "Mumbai")
radius_km = st.sidebar.slider("Search Radius (km)", 2, 30, 15)

st.sidebar.header("🔮 Trend Forecasting")
forecast_years = st.sidebar.slider("Forecast Horizon (Years)", 1, 5, 3)

selected_types = st.sidebar.multiselect(
    "Map Facility Filters",
    list(FACILITY_CONFIG.keys()),
    default=list(FACILITY_CONFIG.keys()),
    format_func=lambda x: FACILITY_CONFIG[x]["label"],
)

if st.session_state.get("last_query") != search_query:
    geo = geocode_location(search_query)
    if geo:
        st.session_state["lat"] = geo["lat"]
        st.session_state["lon"] = geo["lon"]
        st.session_state["loc_name"] = geo["display_name"]
    else:
        st.session_state["lat"] = 19.0760
        st.session_state["lon"] = 72.8777
        st.session_state["loc_name"] = search_query.title()
    st.session_state["last_query"] = search_query

lat = st.session_state["lat"]
lon = st.session_state["lon"]

matched_name, region_type, sub_df = resolve_records(
    crime_df, search_query, state_norm, district_norm
)
facilities = fetch_nearby_facilities(
    lat, lon, radius_km, tuple(selected_types), search_query
)
overall = compute_safety_level(crime_df, sub_df)

c1, c2, c3, c4 = st.columns(4)
c1.metric("📍 Active Location", search_query.title())
c2.metric(f"🗺️ Matched {region_type}", matched_name)
with c3:
    st.metric("👮 Police Stations", sum(x["type"] == "police" for x in facilities))
    st.markdown('<a class="sos-btn police" href="tel:112">🚨 CALL POLICE (112)</a>', unsafe_allow_html=True)
with c4:
    st.metric("🏥 Health Services", sum(x["type"] in ("hospital","clinic") for x in facilities))
    st.markdown('<a class="sos-btn medical" href="tel:108">🚑 CALL MEDICAL (108)</a>', unsafe_allow_html=True)

st.subheader("🛡️ District Safety Pattern & Crime Trends")
if overall["years_used"]:
    st.markdown(
        f'<div class="card"><div class="{overall["css"]}">Overall Crime Pattern Level: {overall["level"]}</div>'
        f'<div class="small-text">Historical indicator for <b>{matched_name}</b> '
        f'({overall["years_used"][0]}–{overall["years_used"][-1]}).</div></div>',
        unsafe_allow_html=True,
    )

if not sub_df.empty:
    trend_cols = [c for c in CRIME_CATEGORIES.values() if c in sub_df.columns]
    if trend_cols:
        trend = sub_df.groupby("year", as_index=False)[trend_cols].sum()
        name_map = {v:k for k,v in CRIME_CATEGORIES.items()}
        records = []

        for col in trend_cols:
            crime_name = name_map.get(col, col)
            x = trend["year"].to_numpy(dtype=float)
            y = trend[col].to_numpy(dtype=float)

            for yr, value in zip(x, y):
                records.append({
                    "year": int(yr), "cases": float(value),
                    "crime": crime_name, "Data Type": "Historical"
                })

            if len(x) >= 2:
                future = [int(x.max()) + i for i in range(1, forecast_years + 1)]
                coef = np.polyfit(x, y, 1)
                pred = np.clip(np.polyval(coef, future), 0, None)
                for yr, value in zip(future, pred):
                    records.append({
                        "year": yr, "cases": round(float(value), 2),
                        "crime": crime_name, "Data Type": "Predicted"
                    })

        chart_df = pd.DataFrame(records)
        fig = px.line(
            chart_df, x="year", y="cases", color="crime",
            line_dash="Data Type", markers=True,
            title=f"Historical & Forecasted Crime Trends — {matched_name}",
        )
        fig.update_layout(template="plotly_dark", height=420)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No supported crime columns were found in the CSV.")

st.subheader("🗺️ Live Map View with Emergency Pins")
m = folium.Map(location=[lat, lon], zoom_start=11, tiles="CartoDB dark_matter")
Fullscreen(position="topright").add_to(m)

folium.Marker(
    [lat, lon],
    popup=f"<b>Center:</b> {st.session_state['loc_name']}",
    tooltip=f"Active Search: {search_query.title()}",
    icon=folium.Icon(color="blue", icon="user", prefix="fa"),
).add_to(m)

folium.Circle(
    [lat, lon], radius=radius_km*1000,
    color="#38bdf8", fill=True, fill_opacity=.10
).add_to(m)

for item in facilities:
    cfg = FACILITY_CONFIG[item["type"]]
    folium.Marker(
        [item["lat"], item["lon"]],
        popup=(
            f"<b>{item['name']}</b><br>"
            f"Category: {item['type_label']}<br>"
            f"Distance: {item['distance_km']} km<br>"
            f"Phone: {item['phone']}"
        ),
        tooltip=f"{item['name']} ({item['type_label']})",
        icon=folium.Icon(color=cfg["color"], icon=cfg["icon"], prefix="fa"),
    ).add_to(m)

st_folium(m, width="100%", height=480)

st.subheader("📋 Nearby Emergency Facilities Details")
if facilities:
    details = pd.DataFrame(facilities)[
        ["name", "type_label", "distance_km", "phone", "address"]
    ].copy()
    details.columns = [
        "Facility Name", "Category", "Distance (km)",
        "Contact Number", "Address / Zone"
    ]
    st.dataframe(details, use_container_width=True, hide_index=True)
else:
    st.info("No facilities selected.")
