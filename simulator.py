"""
Simulated Agricultural Sensor Generator & Irrigation Advisory Engine.
Software-only module: generates realistic simulated soil moisture,
temperature, humidity, and rainfall readings without physical hardware.
"""

import random
from datetime import datetime, timezone


SCENARIO_BASELINES = {
    "normal": {
        "label": "Normal Field Conditions",
        "soil_moisture": (42.0, 62.0),
        "temperature": (22.0, 30.0),
        "humidity": (55.0, 78.0),
        "rainfall": (0.0, 12.0),
    },
    "dry": {
        "label": "Dry / Drought Stress",
        "soil_moisture": (14.0, 29.0),
        "temperature": (30.0, 39.0),
        "humidity": (22.0, 42.0),
        "rainfall": (0.0, 1.5),
    },
    "rainy": {
        "label": "Rainy / High Moisture",
        "soil_moisture": (68.0, 88.0),
        "temperature": (19.0, 25.0),
        "humidity": (80.0, 96.0),
        "rainfall": (15.0, 65.0),
    },
    "cool": {
        "label": "Cool / Morning Dew",
        "soil_moisture": (48.0, 65.0),
        "temperature": (14.0, 21.0),
        "humidity": (65.0, 85.0),
        "rainfall": (0.0, 5.0),
    },
}


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def generate_sensor_reading(scenario: str = "normal", previous: dict | None = None) -> dict:
    """
    Generate a single simulated agricultural sensor reading.
    Uses smooth drift from previous reading when scenario matches, otherwise samples
    from the scenario's realistic agronomic range.
    """
    if scenario not in SCENARIO_BASELINES:
        scenario = "normal"

    bounds = SCENARIO_BASELINES[scenario]

    if previous and previous.get("scenario") == scenario:
        sm_low, sm_high = bounds["soil_moisture"]
        t_low, t_high = bounds["temperature"]
        h_low, h_high = bounds["humidity"]
        r_low, r_high = bounds["rainfall"]

        soil_moisture = _clamp(previous["soil_moisture"] + random.uniform(-3.5, 3.5), sm_low, sm_high)
        temperature = _clamp(previous["temperature"] + random.uniform(-1.5, 1.5), t_low, t_high)
        humidity = _clamp(previous["humidity"] + random.uniform(-4.0, 4.0), h_low, h_high)
        rainfall = _clamp(previous["rainfall"] + random.uniform(-2.5, 3.0), r_low, r_high)
    else:
        soil_moisture = random.uniform(*bounds["soil_moisture"])
        temperature = random.uniform(*bounds["temperature"])
        humidity = random.uniform(*bounds["humidity"])
        rainfall = random.uniform(*bounds["rainfall"])

    return {
        "soil_moisture": round(soil_moisture, 2),
        "temperature": round(temperature, 2),
        "humidity": round(humidity, 2),
        "rainfall": round(rainfall, 2),
        "scenario": scenario,
        "scenario_label": bounds["label"],
        "is_simulated": True,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }


def evaluate_irrigation(
    soil_moisture: float,
    low_threshold: float = 35.0,
    high_threshold: float = 70.0,
    temperature: float | None = None,
    rainfall: float | None = None,
) -> dict:
    """
    Analyze simulated soil moisture against configurable thresholds
    and return an illustrative irrigation advisory.
    """
    low_threshold = max(5.0, min(60.0, float(low_threshold)))
    high_threshold = max(low_threshold + 10.0, min(95.0, float(high_threshold)))
    critical_threshold = max(5.0, low_threshold - 12.0)

    if soil_moisture < critical_threshold:
        status = "CRITICAL_DRY"
        badge = "danger"
        action = "Immediate Irrigation Required"
        water_mm = 25
        detail = (
            f"Simulated soil moisture ({soil_moisture:.1f}%) is critically below the "
            f"configured low threshold ({low_threshold:.1f}%). Illustrative advisory: "
            f"initiate drip or sprinkler irrigation (~{water_mm} mm) to prevent crop wilting."
        )
    elif soil_moisture < low_threshold:
        status = "NEEDS_IRRIGATION"
        badge = "warning"
        action = "Schedule Irrigation Soon"
        water_mm = 15
        detail = (
            f"Simulated soil moisture ({soil_moisture:.1f}%) is below the configured "
            f"minimum threshold ({low_threshold:.1f}%). Illustrative advisory: "
            f"schedule moderate watering (~{water_mm} mm) during cooler hours."
        )
    elif soil_moisture <= high_threshold:
        status = "OPTIMAL"
        badge = "success"
        action = "No Irrigation Needed (Optimal)"
        water_mm = 0
        detail = (
            f"Simulated soil moisture ({soil_moisture:.1f}%) is within the optimal target "
            f"band ({low_threshold:.1f}% – {high_threshold:.1f}%). Maintain current schedule."
        )
    else:
        status = "EXCESS_MOISTURE"
        badge = "info"
        action = "Pause Irrigation & Check Drainage"
        water_mm = 0
        detail = (
            f"Simulated soil moisture ({soil_moisture:.1f}%) exceeds the upper threshold "
            f"({high_threshold:.1f}%). Pause irrigation to avoid root waterlogging."
        )

    if temperature is not None and temperature >= 34.0 and status in ("CRITICAL_DRY", "NEEDS_IRRIGATION"):
        detail += f" High simulated temperature ({temperature:.1f}°C) increases evapotranspiration."
    if rainfall is not None and rainfall >= 15.0 and status in ("OPTIMAL", "EXCESS_MOISTURE"):
        detail += f" Recent simulated rainfall ({rainfall:.1f} mm) is contributing to soil saturation."

    return {
        "soil_moisture": round(soil_moisture, 2),
        "low_threshold": round(low_threshold, 1),
        "high_threshold": round(high_threshold, 1),
        "status": status,
        "badge": badge,
        "action": action,
        "recommended_water_mm": water_mm,
        "detail": detail,
        "disclaimer": (
            "Illustrative Advisory Only: Recommendations are computed from simulated "
            "software sensor values and configurable thresholds—not physical field hardware."
        ),
    }
