"""
AgroCloud AI – Smart Agriculture Monitoring and Crop Prediction System
Software-only Flask web application using Random Forest ML, SQLite,
simulated agricultural sensors, and Chart.js visualizations.
"""

import csv
from functools import wraps
import io
import json
import os
import sqlite3
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import pandas as pd
from flask import (
    Flask,
    Response,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from simulator import SCENARIO_BASELINES, evaluate_irrigation, generate_sensor_reading
from train_model import FEATURE_COLUMNS, METRICS_PATH, MODEL_PATH, train_and_evaluate

BASE_DIR = Path(__file__).resolve().parent
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "agrocloud.db"

app = Flask(__name__)
app.secret_key = "agrocloud-ai-local-dev-secret-key"

DEMO_USERS = {
    "admin": "admin123",
    "farmer": "agro2026",
}

SENSOR_API_KEY = os.environ.get("AGRI_SENSOR_API_KEY", "agro-demo-key-2026")


def login_required(view_func):
    @wraps(view_func)
    def wrapped_view(*args, **kwargs):
        if "user" not in session:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required"}), 401
            flash("Please sign in to access AgroCloud AI.", "warning")
            return redirect(url_for("login", next=request.path))
        return view_func(*args, **kwargs)

    return wrapped_view

# Crop agronomic metadata for rich prediction result cards
CROP_INFO = {
    "rice": {"season": "Kharif / Monsoon", "water": "High", "tip": "Thrives in warm, humid climates with standing water or high rainfall."},
    "maize": {"season": "Kharif / Zaid", "water": "Moderate", "tip": "Requires well-drained fertile soil and balanced nitrogen."},
    "chickpea": {"season": "Rabi / Winter", "water": "Low", "tip": "Drought-tolerant pulse; prefers cool, dry weather and neutral pH."},
    "kidneybeans": {"season": "Kharif / Cool", "water": "Moderate", "tip": "Best in well-drained loam with moderate rainfall."},
    "pigeonpeas": {"season": "Kharif", "water": "Low–Moderate", "tip": "Deep-rooted legume suited to semi-arid regions."},
    "mothbeans": {"season": "Kharif", "water": "Low", "tip": "Hardy arid-zone legume tolerant of high heat and low rainfall."},
    "mungbean": {"season": "Kharif / Summer", "water": "Low–Moderate", "tip": "Short-duration pulse ideal for warm, humid conditions."},
    "blackgram": {"season": "Kharif / Rabi", "water": "Moderate", "tip": "Prefers warm temperatures and moisture-retentive loamy soil."},
    "lentil": {"season": "Rabi", "water": "Low", "tip": "Cool-season pulse; avoid waterlogging during flowering."},
    "pomegranate": {"season": "Perennial", "water": "Low–Moderate", "tip": "Tolerates dry heat well; thrives in well-drained soils."},
    "banana": {"season": "Perennial", "water": "High", "tip": "Needs rich organic soil, high potassium, and consistent moisture."},
    "mango": {"season": "Perennial / Summer", "water": "Moderate", "tip": "Deep roots prefer warm tropical climate with distinct dry season."},
    "grapes": {"season": "Perennial", "water": "Moderate", "tip": "Requires high phosphorus & potassium and good air circulation."},
    "watermelon": {"season": "Zaid / Summer", "water": "Moderate", "tip": "Warm-season vine crop needing sandy loam and steady watering."},
    "muskmelon": {"season": "Zaid / Summer", "water": "Moderate", "tip": "Prefers warm, sunny weather and high humidity during growth."},
    "apple": {"season": "Temperate", "water": "Moderate", "tip": "Requires cool temperatures, rich P/K, and well-drained soil."},
    "orange": {"season": "Perennial", "water": "Moderate", "tip": "Citrus crop suited to slightly acidic to neutral well-drained soil."},
    "papaya": {"season": "Perennial", "water": "Moderate–High", "tip": "Fast-growing tropical fruit; sensitive to frost and waterlogging."},
    "coconut": {"season": "Perennial / Coastal", "water": "High", "tip": "Thrives in humid coastal climates with abundant rainfall."},
    "cotton": {"season": "Kharif", "water": "Moderate", "tip": "Requires warm climate, high nitrogen, and moderate rainfall."},
    "jute": {"season": "Kharif / Monsoon", "water": "High", "tip": "Bast fiber crop suited to warm, humid alluvial plains."},
    "coffee": {"season": "Perennial / Shade", "water": "Moderate–High", "tip": "Grows best in humid highlands with rich organic matter."},
}

VALIDATION_RANGES = {
    "N": (0.0, 200.0, "Nitrogen (N)"),
    "P": (0.0, 200.0, "Phosphorus (P)"),
    "K": (0.0, 250.0, "Potassium (K)"),
    "temperature": (-10.0, 60.0, "Temperature (°C)"),
    "humidity": (0.0, 100.0, "Humidity (%)"),
    "ph": (0.0, 14.0, "Soil pH"),
    "rainfall": (0.0, 500.0, "Rainfall (mm)"),
}


def load_ml_artifacts():
    """Load trained Random Forest model and real evaluation metrics."""
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        train_and_evaluate()
    model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return model, metrics


ML_MODEL, MODEL_METRICS = load_ml_artifacts()


def get_db() -> sqlite3.Connection:
    """Get per-request SQLite connection."""
    if "db" not in g:
        DATABASE_DIR.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(DATABASE_PATH)
        conn.row_factory = sqlite3.Row
        g.db = conn
    return g.db


@app.teardown_appcontext
def close_db(exception=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    """Initialize SQLite schema and seed initial simulated sensor readings if empty."""
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS crop_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nitrogen REAL NOT NULL,
            phosphorus REAL NOT NULL,
            potassium REAL NOT NULL,
            temperature REAL NOT NULL,
            humidity REAL NOT NULL,
            ph REAL NOT NULL,
            rainfall REAL NOT NULL,
            predicted_crop TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS sensor_readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            soil_moisture REAL NOT NULL,
            temperature REAL NOT NULL,
            humidity REAL NOT NULL,
            rainfall REAL NOT NULL,
            scenario TEXT NOT NULL,
            is_simulated INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS irrigation_settings (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            low_threshold REAL NOT NULL DEFAULT 35.0,
            high_threshold REAL NOT NULL DEFAULT 70.0,
            updated_at TEXT NOT NULL
        )
        """
    )

    # Ensure default irrigation thresholds exist
    cur.execute("SELECT COUNT(*) AS cnt FROM irrigation_settings WHERE id = 1")
    if cur.fetchone()["cnt"] == 0:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        cur.execute(
            "INSERT INTO irrigation_settings (id, low_threshold, high_threshold, updated_at) VALUES (1, 35.0, 70.0, ?)",
            (now,),
        )

    # Seed initial simulated sensor readings on first launch so charts have data
    cur.execute("SELECT COUNT(*) AS cnt FROM sensor_readings")
    if cur.fetchone()["cnt"] == 0:
        prev = None
        for _ in range(8):
            reading = generate_sensor_reading("normal", prev)
            prev = reading
            cur.execute(
                """
                INSERT INTO sensor_readings (soil_moisture, temperature, humidity, rainfall, scenario, is_simulated, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    reading["soil_moisture"],
                    reading["temperature"],
                    reading["humidity"],
                    reading["rainfall"],
                    reading["scenario"],
                    1,
                    reading["timestamp"],
                ),
            )

    conn.commit()
    conn.close()


init_db()


def get_irrigation_settings(db: sqlite3.Connection) -> dict:
    row = db.execute("SELECT low_threshold, high_threshold, updated_at FROM irrigation_settings WHERE id = 1").fetchone()
    if row:
        return dict(row)
    return {"low_threshold": 35.0, "high_threshold": 70.0, "updated_at": ""}


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user" in session:
        return redirect(url_for("dashboard"))

    next_url = request.args.get("next") or request.form.get("next") or ""
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if DEMO_USERS.get(username) == password:
            session["user"] = username
            flash(f"Welcome back, {username}!", "success")
            if next_url.startswith("/"):
                return redirect(next_url)
            return redirect(url_for("dashboard"))
        flash("Invalid username or password.", "danger")

    return render_template("login.html", next_url=next_url)


@app.route("/logout")
def logout():
    session.pop("user", None)
    flash("You have been signed out.", "info")
    return redirect(url_for("login"))


@app.route("/")
@login_required
def dashboard():
    db = get_db()
    total_predictions = db.execute("SELECT COUNT(*) AS cnt FROM crop_predictions").fetchone()["cnt"]
    total_readings = db.execute("SELECT COUNT(*) AS cnt FROM sensor_readings").fetchone()["cnt"]

    latest_sensor = db.execute(
        "SELECT * FROM sensor_readings ORDER BY id DESC LIMIT 1"
    ).fetchone()

    recent_predictions = db.execute(
        "SELECT * FROM crop_predictions ORDER BY id DESC LIMIT 6"
    ).fetchall()

    recent_sensors = db.execute(
        "SELECT * FROM sensor_readings ORDER BY id DESC LIMIT 12"
    ).fetchall()
    recent_sensors_asc = list(reversed(recent_sensors))

    crop_dist_rows = db.execute(
        """
        SELECT predicted_crop, COUNT(*) AS count
        FROM crop_predictions
        GROUP BY predicted_crop
        ORDER BY count DESC
        LIMIT 8
        """
    ).fetchall()

    settings = get_irrigation_settings(db)
    advisory = None
    if latest_sensor:
        advisory = evaluate_irrigation(
            soil_moisture=latest_sensor["soil_moisture"],
            low_threshold=settings["low_threshold"],
            high_threshold=settings["high_threshold"],
            temperature=latest_sensor["temperature"],
            rainfall=latest_sensor["rainfall"],
        )

    chart_data = {
        "timestamps": [r["created_at"].replace(" UTC", "")[-8:] for r in recent_sensors_asc],
        "soil_moisture": [r["soil_moisture"] for r in recent_sensors_asc],
        "temperature": [r["temperature"] for r in recent_sensors_asc],
        "humidity": [r["humidity"] for r in recent_sensors_asc],
        "rainfall": [r["rainfall"] for r in recent_sensors_asc],
        "crop_labels": [r["predicted_crop"].title() for r in crop_dist_rows],
        "crop_counts": [r["count"] for r in crop_dist_rows],
    }

    return render_template(
        "dashboard.html",
        active_page="dashboard",
        total_predictions=total_predictions,
        total_readings=total_readings,
        latest_sensor=latest_sensor,
        recent_predictions=recent_predictions,
        advisory=advisory,
        metrics=MODEL_METRICS,
        chart_data=chart_data,
    )


@app.route("/api/latest-sensor")
@login_required
def api_latest_sensor():
    db = get_db()
    row = db.execute("SELECT * FROM sensor_readings ORDER BY id DESC LIMIT 1").fetchone()
    if not row:
        return jsonify({"error": "No sensor readings available yet."}), 404
    return jsonify({
        "N": 60,
        "P": 45,
        "K": 40,
        "ph": 6.5,
        "temperature": round(row["temperature"], 2),
        "humidity": round(row["humidity"], 2),
        "rainfall": round(row["rainfall"], 2),
    })


INDIA_CROPS_PATH = BASE_DIR / "dataset" / "india_crops.json"
with open(INDIA_CROPS_PATH, "r", encoding="utf-8") as _f:
    INDIA_CROPS = json.load(_f)

STATE_TO_REGION = {
    "Punjab": "north",
    "Haryana": "north",
    "Uttar Pradesh": "north",
    "Rajasthan": "north",
    "Bihar": "east",
    "West Bengal": "east",
    "Odisha": "east",
    "Maharashtra": "west",
    "Gujarat": "west",
    "Madhya Pradesh": "central",
    "Chhattisgarh": "central",
    "Karnataka": "south",
    "Tamil Nadu": "south",
    "Andhra Pradesh": "south",
    "Telangana": "south",
    "Kerala": "south",
}

MONTH_NAMES = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def evaluate_crop_rule(crop, region, month, soil, irrigation, temp):
    reasons = []
    score = 0
    allowed_months = crop["sowing_months"].get(region, [])
    if month in allowed_months:
        score += 45
        reasons.append(f"Season/Timing: {MONTH_NAMES[month]} is a recommended sowing month for {crop['name']} in {region.title()} India.")
    else:
        best_m = ", ".join(MONTH_NAMES[m] for m in allowed_months) if allowed_months else "Not verified"
        reasons.append(f"Season/Timing: {MONTH_NAMES[month]} is outside the normal sowing window ({best_m}).")

    if soil in crop["soils"]:
        score += 25
        reasons.append(f"Soil: {soil.title()} soil suits {crop['name']}.")
    else:
        reasons.append(f"Soil: {soil.title()} soil is less ideal (prefers {', '.join(crop['soils'])}).")

    if crop["water_need"] == "high" and irrigation == "low":
        reasons.append("Water: High water crop, but irrigation is low/rainfed.")
    elif crop["water_need"] == "low" or irrigation in ("high", "moderate"):
        score += 20
        reasons.append(f"Water: {irrigation.title()} irrigation meets the {crop['water_need']} water need.")
    else:
        score += 10
        reasons.append("Water: Moderate water need; monitor moisture closely.")

    t_min, t_max = crop["temp_range"]
    if t_min <= temp <= t_max:
        score += 10
        reasons.append(f"Temperature: {temp}°C is within the ideal {t_min}–{t_max}°C range.")
    else:
        reasons.append(f"Temperature: {temp}°C is outside the ideal {t_min}–{t_max}°C range.")

    if score >= 80:
        verdict = "Good"
    elif score >= 50:
        verdict = "Risky"
    else:
        verdict = "Not recommended"

    return verdict, score, reasons


@app.route("/api/crop-advice", methods=["POST"])
@login_required
def api_crop_advice():
    data = request.get_json(silent=True) or {}
    crop_id = data.get("crop_id", "").strip()
    state = data.get("state", "Karnataka").strip()
    region = STATE_TO_REGION.get(state, "south")
    sowing_str = data.get("sowing_date") or datetime.now().strftime("%Y-%m-%d")
    soil = data.get("soil", "loamy")
    irrigation = data.get("irrigation", "moderate")
    temp = float(data.get("temperature", 27.0))

    try:
        sow_dt = datetime.strptime(sowing_str, "%Y-%m-%d")
    except ValueError:
        return jsonify({"error": "Invalid sowing date format (use YYYY-MM-DD)."}), 400

    crop = next((c for c in INDIA_CROPS if c["id"] == crop_id), None)
    if not crop:
        return jsonify({"error": "Please select a valid crop."}), 400

    verdict, score, reasons = evaluate_crop_rule(crop, region, sow_dt.month, soil, irrigation, temp)
    d_min, d_max = crop["duration_days"]
    harv_start = (sow_dt + timedelta(days=d_min)).strftime("%d %b %Y")
    harv_end = (sow_dt + timedelta(days=d_max)).strftime("%d %b %Y")

    better_crops = []
    if verdict != "Good":
        candidates = []
        for c in INDIA_CROPS:
            if c["id"] == crop_id:
                continue
            v, sc, _ = evaluate_crop_rule(c, region, sow_dt.month, soil, irrigation, temp)
            candidates.append({"id": c["id"], "name": c["name"], "name_kn": c["name_kn"], "verdict": v, "score": sc})
        candidates.sort(key=lambda x: x["score"], reverse=True)
        better_crops = candidates[:3]

    best_months = crop["sowing_months"].get(region, [])
    better_sowing_time = ", ".join(MONTH_NAMES[m] for m in best_months) if best_months else "Not verified"

    return jsonify({
        "crop": crop,
        "verdict": verdict,
        "score": score,
        "days_to_harvest": f"{d_min}–{d_max} days",
        "estimated_harvest": f"{harv_start} to {harv_end}",
        "reasons": reasons,
        "better_crops": better_crops,
        "better_sowing_time": better_sowing_time,
    })


@app.route("/api/weather")
@login_required
def api_weather():
    city = request.args.get("city", "").strip()
    lat = request.args.get("lat")
    lon = request.args.get("lon")

    def _fetch_json(url):
        req = urllib.request.Request(url, headers={"User-Agent": "AgroCloudAI/1.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        if lat and lon:
            w_url = (
                f"https://api.open-meteo.com/v1/forecast?latitude={float(lat)}&longitude={float(lon)}"
                "&current=temperature_2m,relative_humidity_2m,precipitation"
            )
            w = _fetch_json(w_url).get("current", {})
            return jsonify({
                "location": f"GPS ({float(lat):.2f}, {float(lon):.2f})",
                "temperature": round(w.get("temperature_2m", 26.0), 1),
                "humidity": round(w.get("relative_humidity_2m", 60.0), 1),
                "rainfall": round(w.get("precipitation", 0.0), 1),
            })

        if not city:
            return jsonify({"error": "Please enter a city or village name."}), 400

        geo_url = (
            "https://geocoding-api.open-meteo.com/v1/search?name="
            + urllib.parse.quote(city)
            + "&count=1&language=en&format=json"
        )
        results = _fetch_json(geo_url).get("results") or []
        if not results:
            return jsonify({"error": f"Location '{city}' not found."}), 404

        place = results[0]
        w_url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={place['latitude']}&longitude={place['longitude']}"
            "&current=temperature_2m,relative_humidity_2m,precipitation"
        )
        w = _fetch_json(w_url).get("current", {})
        loc_name = f"{place['name']}, {place.get('admin1', place.get('country', ''))}".strip(", ")
        return jsonify({
            "location": loc_name,
            "temperature": round(w.get("temperature_2m", 26.0), 1),
            "humidity": round(w.get("relative_humidity_2m", 60.0), 1),
            "rainfall": round(w.get("precipitation", 0.0), 1),
        })
    except Exception as exc:
        return jsonify({"error": f"Weather fetch failed: {exc}"}), 502


@app.route("/api/soil-recommend", methods=["POST"])
@login_required
def api_soil_recommend():
    data = request.get_json(silent=True) or {}
    soil = data.get("soil", "loamy")
    season = data.get("season", "kharif")
    water = data.get("water", "moderate")
    temp = float(data.get("temperature", 27.0))

    catalog = [
        {"name": "Rice", "soils": ["clay", "loamy", "black"], "seasons": ["kharif"], "water": "high", "temp": (20, 38), "tip": "Thrives in warm, humid weather with standing water."},
        {"name": "Wheat", "soils": ["loamy", "black", "clay"], "seasons": ["rabi"], "water": "moderate", "temp": (10, 26), "tip": "Cool winter crop; avoid waterlogging."},
        {"name": "Maize", "soils": ["loamy", "red", "sandy"], "seasons": ["kharif", "zaid"], "water": "moderate", "temp": (18, 35), "tip": "Needs well-drained fertile soil."},
        {"name": "Cotton", "soils": ["black", "loamy"], "seasons": ["kharif"], "water": "moderate", "temp": (21, 40), "tip": "Ideal for black cotton soil and warm climate."},
        {"name": "Chickpea", "soils": ["loamy", "black", "sandy", "red"], "seasons": ["rabi"], "water": "low", "temp": (12, 28), "tip": "Drought-tolerant winter pulse."},
        {"name": "Groundnut", "soils": ["sandy", "red", "loamy"], "seasons": ["kharif", "zaid"], "water": "low", "temp": (20, 36), "tip": "Light sandy/red soil helps pod development."},
        {"name": "Soybean", "soils": ["black", "loamy"], "seasons": ["kharif"], "water": "moderate", "temp": (20, 34), "tip": "Well suited to monsoon rains."},
        {"name": "Mustard", "soils": ["loamy", "sandy", "red"], "seasons": ["rabi"], "water": "low", "temp": (10, 25), "tip": "Low-water winter oilseed crop."},
        {"name": "Sugarcane", "soils": ["loamy", "black", "clay"], "seasons": ["kharif", "rabi"], "water": "high", "temp": (20, 38), "tip": "Long-duration crop needing steady irrigation."},
        {"name": "Potato", "soils": ["loamy", "sandy"], "seasons": ["rabi"], "water": "moderate", "temp": (12, 24), "tip": "Prefers loose, well-drained sandy loam."},
        {"name": "Tomato", "soils": ["loamy", "red", "sandy"], "seasons": ["rabi", "zaid", "kharif"], "water": "moderate", "temp": (18, 32), "tip": "Needs regular watering and good drainage."},
        {"name": "Millets (Bajra/Jowar)", "soils": ["sandy", "red", "black"], "seasons": ["kharif", "rabi"], "water": "low", "temp": (20, 42), "tip": "Hardy crop for dry, rainfed regions."},
        {"name": "Watermelon", "soils": ["sandy", "loamy"], "seasons": ["zaid"], "water": "moderate", "temp": (24, 42), "tip": "Warm-season crop for sandy loam."},
        {"name": "Banana", "soils": ["loamy", "clay", "black"], "seasons": ["kharif", "zaid"], "water": "high", "temp": (22, 36), "tip": "Needs rich organic soil and consistent moisture."},
    ]

    scored = []
    for c in catalog:
        score = 0
        if season in c["seasons"]:
            score += 40
        if soil in c["soils"]:
            score += 30
        if water == c["water"]:
            score += 20
        elif (water == "high" and c["water"] == "moderate") or (water == "moderate" and c["water"] == "low"):
            score += 10
        if c["temp"][0] <= temp <= c["temp"][1]:
            score += 10
        scored.append({**c, "score": score})

    scored.sort(key=lambda x: x["score"], reverse=True)
    return jsonify({"crops": scored[:4]})


@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    db = get_db()
    prediction_result = None
    form_values = {
        "N": "",
        "P": "",
        "K": "",
        "temperature": "",
        "humidity": "",
        "ph": "",
        "rainfall": "",
    }
    errors = []

    if request.method == "POST":
        parsed = {}
        for field in FEATURE_COLUMNS:
            raw = request.form.get(field, "").strip()
            form_values[field] = raw
            low, high, label = VALIDATION_RANGES[field]
            if not raw:
                errors.append(f"{label} is required.")
                continue
            try:
                val = float(raw)
            except ValueError:
                errors.append(f"{label} must be a valid number.")
                continue
            if val < low or val > high:
                errors.append(f"{label} must be between {low} and {high}.")
                continue
            parsed[field] = val

        if not errors:
            input_df = pd.DataFrame([parsed], columns=FEATURE_COLUMNS)
            predicted_crop = str(ML_MODEL.predict(input_df)[0])
            probabilities = ML_MODEL.predict_proba(input_df)[0]
            classes = ML_MODEL.classes_

            top_indices = probabilities.argsort()[::-1][:3]
            top_matches = [
                {
                    "crop": str(classes[idx]),
                    "confidence": round(float(probabilities[idx]) * 100, 2),
                }
                for idx in top_indices
            ]
            top_confidence = top_matches[0]["confidence"]
            now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

            db.execute(
                """
                INSERT INTO crop_predictions
                (nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall, predicted_crop, confidence, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    parsed["N"],
                    parsed["P"],
                    parsed["K"],
                    parsed["temperature"],
                    parsed["humidity"],
                    parsed["ph"],
                    parsed["rainfall"],
                    predicted_crop,
                    top_confidence,
                    now,
                ),
            )
            db.commit()

            crop_meta = CROP_INFO.get(
                predicted_crop.lower(),
                {"season": "Seasonal", "water": "Moderate", "tip": "Follow local soil management practices."},
            )
            prediction_result = {
                "crop": predicted_crop,
                "confidence": top_confidence,
                "top_matches": top_matches,
                "meta": crop_meta,
                "inputs": parsed,
                "timestamp": now,
            }
            flash(f"Prediction saved: {predicted_crop.title()} ({top_confidence:.1f}% confidence).", "success")
        else:
            for err in errors:
                flash(err, "danger")

    recent_predictions = db.execute(
        "SELECT * FROM crop_predictions ORDER BY id DESC LIMIT 5"
    ).fetchall()

    return render_template(
        "predict.html",
        active_page="predict",
        form_values=form_values,
        prediction_result=prediction_result,
        metrics=MODEL_METRICS,
        recent_predictions=recent_predictions,
        india_crops=INDIA_CROPS,
        india_states=list(STATE_TO_REGION.keys()),
        today_date=datetime.now().strftime("%Y-%m-%d"),
    )


@app.route("/monitoring")
@login_required
def monitoring():
    db = get_db()
    readings = db.execute(
        "SELECT * FROM sensor_readings ORDER BY id DESC LIMIT 20"
    ).fetchall()
    readings_asc = list(reversed(readings))
    latest = readings[0] if readings else None

    chart_data = {
        "labels": [r["created_at"].replace(" UTC", "")[-8:] for r in readings_asc],
        "soil_moisture": [r["soil_moisture"] for r in readings_asc],
        "temperature": [r["temperature"] for r in readings_asc],
        "humidity": [r["humidity"] for r in readings_asc],
        "rainfall": [r["rainfall"] for r in readings_asc],
    }

    return render_template(
        "monitoring.html",
        active_page="monitoring",
        readings=readings,
        latest=latest,
        scenarios=SCENARIO_BASELINES,
        chart_data=chart_data,
    )


@app.route("/api/manual-sensor", methods=["POST"])
@login_required
def api_manual_sensor():
    data = request.get_json(silent=True) or {}
    try:
        soil_moisture = float(data.get("soil_moisture", 45.0))
        temperature = float(data.get("temperature", 26.0))
        humidity = float(data.get("humidity", 60.0))
        rainfall = float(data.get("rainfall", 0.0))
    except (TypeError, ValueError):
        return jsonify({"error": "All values must be valid numbers."}), 400

    db = get_db()
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    source_label = str(data.get("source", "manual")).strip() or "manual"
    db.execute(
        """
        INSERT INTO sensor_readings (soil_moisture, temperature, humidity, rainfall, scenario, is_simulated, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (soil_moisture, temperature, humidity, rainfall, source_label, 0, ts),
    )
    db.commit()
    return jsonify({"status": "saved", "created_at": ts, "source": source_label})


@app.route("/api/sensor-data", methods=["POST"])
def api_sensor_data():
    api_key = request.headers.get("X-API-Key", "")
    if api_key != SENSOR_API_KEY:
        return jsonify({"error": "Invalid or missing X-API-Key header."}), 401

    data = request.get_json(silent=True) or {}
    try:
        soil_moisture = float(data["soil_moisture"])
        temperature = float(data["temperature"])
        humidity = float(data["humidity"])
        rainfall = float(data.get("rainfall", 0.0))
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Provide numeric soil_moisture, temperature, humidity (and optional rainfall)."}), 400

    db = get_db()
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    db.execute(
        """
        INSERT INTO sensor_readings (soil_moisture, temperature, humidity, rainfall, scenario, is_simulated, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (soil_moisture, temperature, humidity, rainfall, "iot_sensor", 0, ts),
    )
    db.commit()
    return jsonify({"status": "ingested", "created_at": ts})


@app.route("/api/simulate", methods=["POST"])
@login_required
def api_simulate():
    """Generate 1 or more simulated sensor readings and store them in SQLite."""
    db = get_db()
    payload = request.get_json(silent=True) or {}
    scenario = payload.get("scenario", "normal")
    count = int(payload.get("count", 1))
    count = max(1, min(10, count))

    last_row = db.execute("SELECT * FROM sensor_readings ORDER BY id DESC LIMIT 1").fetchone()
    prev = dict(last_row) if last_row else None

    generated = []
    for _ in range(count):
        reading = generate_sensor_reading(scenario=scenario, previous=prev)
        prev = reading
        cur = db.execute(
            """
            INSERT INTO sensor_readings (soil_moisture, temperature, humidity, rainfall, scenario, is_simulated, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                reading["soil_moisture"],
                reading["temperature"],
                reading["humidity"],
                reading["rainfall"],
                reading["scenario"],
                1,
                reading["timestamp"],
            ),
        )
        reading["id"] = cur.lastrowid
        generated.append(reading)

    db.commit()

    recent_rows = db.execute(
        "SELECT * FROM sensor_readings ORDER BY id DESC LIMIT 20"
    ).fetchall()
    recent_asc = list(reversed(recent_rows))

    return jsonify(
        {
            "status": "ok",
            "generated": generated,
            "latest": generated[-1],
            "chart": {
                "labels": [r["created_at"].replace(" UTC", "")[-8:] for r in recent_asc],
                "soil_moisture": [r["soil_moisture"] for r in recent_asc],
                "temperature": [r["temperature"] for r in recent_asc],
                "humidity": [r["humidity"] for r in recent_asc],
                "rainfall": [r["rainfall"] for r in recent_asc],
            },
        }
    )


@app.route("/irrigation", methods=["GET", "POST"])
@login_required
def irrigation():
    db = get_db()

    if request.method == "POST":
        action = request.form.get("action", "update_thresholds")
        if action == "simulate_now":
            scenario = request.form.get("scenario", "normal")
            last_row = db.execute("SELECT * FROM sensor_readings ORDER BY id DESC LIMIT 1").fetchone()
            prev = dict(last_row) if last_row else None
            reading = generate_sensor_reading(scenario=scenario, previous=prev)
            db.execute(
                """
                INSERT INTO sensor_readings (soil_moisture, temperature, humidity, rainfall, scenario, is_simulated, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    reading["soil_moisture"],
                    reading["temperature"],
                    reading["humidity"],
                    reading["rainfall"],
                    reading["scenario"],
                    1,
                    reading["timestamp"],
                ),
            )
            db.commit()
            flash("Generated a new simulated sensor reading for irrigation analysis.", "info")
            return redirect(url_for("irrigation"))

        try:
            low_t = float(request.form.get("low_threshold", 35.0))
            high_t = float(request.form.get("high_threshold", 70.0))
            if low_t < 5 or low_t > 60:
                raise ValueError("Low threshold must be between 5% and 60%.")
            if high_t <= low_t + 5 or high_t > 95:
                raise ValueError("High threshold must be at least 5% above low threshold and at most 95%.")

            now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            db.execute(
                "UPDATE irrigation_settings SET low_threshold = ?, high_threshold = ?, updated_at = ? WHERE id = 1",
                (round(low_t, 1), round(high_t, 1), now),
            )
            db.commit()
            flash("Irrigation moisture thresholds updated.", "success")
        except ValueError as exc:
            flash(str(exc), "danger")
        return redirect(url_for("irrigation"))

    settings = get_irrigation_settings(db)
    latest_sensor = db.execute("SELECT * FROM sensor_readings ORDER BY id DESC LIMIT 1").fetchone()
    recent_sensors = db.execute("SELECT * FROM sensor_readings ORDER BY id DESC LIMIT 8").fetchall()

    advisory = None
    if latest_sensor:
        advisory = evaluate_irrigation(
            soil_moisture=latest_sensor["soil_moisture"],
            low_threshold=settings["low_threshold"],
            high_threshold=settings["high_threshold"],
            temperature=latest_sensor["temperature"],
            rainfall=latest_sensor["rainfall"],
        )

    history_advisories = [
        {
            "reading": r,
            "advisory": evaluate_irrigation(
                soil_moisture=r["soil_moisture"],
                low_threshold=settings["low_threshold"],
                high_threshold=settings["high_threshold"],
                temperature=r["temperature"],
                rainfall=r["rainfall"],
            ),
        }
        for r in recent_sensors
    ]

    return render_template(
        "irrigation.html",
        active_page="irrigation",
        settings=settings,
        latest_sensor=latest_sensor,
        advisory=advisory,
        history_advisories=history_advisories,
        scenarios=SCENARIO_BASELINES,
    )


@app.route("/history")
@login_required
def history():
    db = get_db()
    predictions = db.execute(
        "SELECT * FROM crop_predictions ORDER BY id DESC LIMIT 100"
    ).fetchall()
    sensors = db.execute(
        "SELECT * FROM sensor_readings ORDER BY id DESC LIMIT 100"
    ).fetchall()

    return render_template(
        "history.html",
        active_page="history",
        predictions=predictions,
        sensors=sensors,
    )


@app.route("/export/predictions.csv")
@login_required
def export_predictions_csv():
    db = get_db()
    rows = db.execute("SELECT * FROM crop_predictions ORDER BY id DESC").fetchall()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        ["ID", "Nitrogen", "Phosphorus", "Potassium", "Temperature_C", "Humidity_Pct", "pH", "Rainfall_mm", "Predicted_Crop", "Confidence_Pct", "Timestamp"]
    )
    for r in rows:
        writer.writerow(
            [
                r["id"],
                r["nitrogen"],
                r["phosphorus"],
                r["potassium"],
                r["temperature"],
                r["humidity"],
                r["ph"],
                r["rainfall"],
                r["predicted_crop"],
                r["confidence"],
                r["created_at"],
            ]
        )

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=agrocloud_crop_predictions.csv"},
    )


@app.route("/export/sensors.csv")
@login_required
def export_sensors_csv():
    db = get_db()
    rows = db.execute("SELECT * FROM sensor_readings ORDER BY id DESC").fetchall()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        ["ID", "Soil_Moisture_Pct", "Temperature_C", "Humidity_Pct", "Rainfall_mm", "Scenario", "Simulated", "Timestamp"]
    )
    for r in rows:
        writer.writerow(
            [
                r["id"],
                r["soil_moisture"],
                r["temperature"],
                r["humidity"],
                r["rainfall"],
                r["scenario"],
                "Yes" if r["is_simulated"] else "No",
                r["created_at"],
            ]
        )

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=agrocloud_simulated_sensors.csv"},
    )


@app.errorhandler(404)
def page_not_found(_err):
    return (
        "<div style='font-family:sans-serif;max-width:520px;margin:4rem auto;text-align:center;'>"
        "<h2>Page Not Found (404)</h2>"
        "<p>The page you requested does not exist.</p>"
        "<a href='/'>Return to Dashboard</a></div>"
    ), 404


@app.errorhandler(500)
def internal_server_error(_err):
    return (
        "<div style='font-family:sans-serif;max-width:520px;margin:4rem auto;text-align:center;'>"
        "<h2>Something Went Wrong (500)</h2>"
        "<p>An unexpected error occurred. Please try again.</p>"
        "<a href='/'>Return to Dashboard</a></div>"
    ), 500


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=5000, debug=debug_mode)
