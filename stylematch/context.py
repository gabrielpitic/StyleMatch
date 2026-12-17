from datetime import date

import numpy as np
import requests

import config

WEATHER_TAGS = {
    "cold": ["coat", "jacket", "sweater", "cardigan", "hoodie", "boots", "bootie", "scarf", "gloves",
             "beanie", "outdoor", "leg warmers", "blazer"],
    "rain": ["coat", "jacket", "outdoor", "boots", "umbrella"],
    "warm": ["shorts", "sandals", "flip flop", "vest top", "bikini", "swim", "sarong", "sunglasses",
             "straw hat", "hat/brim", "espadrilles", "wedge"],
    "open_shoes": ["sandals", "flip flop", "espadrilles", "wedge", "slippers"],
}
SEASON_TEMP = {"winter": 2.0, "spring": 14.0, "summer": 26.0, "autumn": 11.0}


def tags_of(product_type: str) -> set[str]:
    t = product_type.lower()
    return {tag for tag, words in WEATHER_TAGS.items() if any(w in t for w in words)}


def season(d: date | None = None) -> str:
    m = (d or date.today()).month
    return ["winter", "winter", "spring", "spring", "spring", "summer",
            "summer", "summer", "autumn", "autumn", "autumn", "winter"][m - 1]


def live_weather(city: str) -> dict:
    lat, lon = config.CITIES[city]
    try:
        r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=3,
                         params={"latitude": lat, "longitude": lon, "current": "temperature_2m,precipitation"})
        cur = r.json()["current"]
        return {"temp": cur["temperature_2m"], "rain": cur["precipitation"] > 0, "city": city, "source": "Open-Meteo"}
    except (requests.RequestException, KeyError, ValueError):
        return {"temp": SEASON_TEMP[season()], "rain": False, "city": city, "source": f"fallback ({season()})"}


def describe(weather: dict | None) -> str:
    if not weather:
        return "fara context"
    return f"{round(weather['temp']) + 0} grade{', ploaie' if weather['rain'] else ''} in {weather['city']}"


def multipliers(item_tags: list[set[str]], weather: dict | None) -> tuple[np.ndarray, str]:
    mult = np.ones(len(item_tags))
    if not weather:
        return mult, ""
    t, rain = weather["temp"], weather["rain"]
    for j, tags in enumerate(item_tags):
        if t < 10:
            mult[j] *= 1.3 if "cold" in tags else 0.6 if "warm" in tags else 1.0
        elif t > 22:
            mult[j] *= 1.3 if "warm" in tags else 0.6 if "cold" in tags else 1.0
        if rain:
            mult[j] *= 1.25 if "rain" in tags else 0.5 if "open_shoes" in tags else 1.0
    return mult, describe(weather)
