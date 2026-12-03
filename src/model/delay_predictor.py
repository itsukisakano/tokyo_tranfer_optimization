import json
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Optional
import joblib
import pandas as pd

JST = timezone(timedelta(hours=9))
MODEL_PATH = Path("models/delay_model.joblib")
METADATA_PATH = Path("models/model_metadata.json")


@dataclass(frozen=True)
class LineVulnerability:
    elevated_ratio: float
    river_bridge_flag: int
    wind_sensitivity: float
    rain_sensitivity: float


LINE_PROFILES: Dict[str, LineVulnerability] = {
    "JR-East.ChuoRapid": LineVulnerability(0.85, 1, 1.3, 1.2),
    "JR-East.Yamanote": LineVulnerability(0.75, 0, 1.0, 1.0),
    "JR-East.KeihinTohokuNegishi": LineVulnerability(0.80, 1, 1.3, 1.2),
    "JR-East.SobuRapid": LineVulnerability(0.70, 1, 1.4, 1.2),
    "JR-East.SaikyoKawagoe": LineVulnerability(0.85, 1, 1.4, 1.2),
    "TokyoMetro.Ginza": LineVulnerability(0.05, 0, 0.1, 0.1),
    "TokyoMetro.Marunouchi": LineVulnerability(0.10, 0, 0.2, 0.2),
    "TokyoMetro.Hibiya": LineVulnerability(0.15, 0, 0.2, 0.2),
    "TokyoMetro.Tozai": LineVulnerability(0.35, 1, 1.5, 1.1),
    "TokyoMetro.Chiyoda": LineVulnerability(0.10, 0, 0.2, 0.2),
    "TokyoMetro.Yurakucho": LineVulnerability(0.15, 0, 0.2, 0.2),
    "TokyoMetro.Hanzomon": LineVulnerability(0.05, 0, 0.1, 0.1),
    "TokyoMetro.Namboku": LineVulnerability(0.05, 0, 0.1, 0.1),
    "TokyoMetro.Fukutoshin": LineVulnerability(0.05, 0, 0.1, 0.1),
    "Toei.Asakusa": LineVulnerability(0.05, 0, 0.1, 0.1),
    "Toei.Mita": LineVulnerability(0.20, 0, 0.3, 0.2),
    "Toei.Shinjuku": LineVulnerability(0.25, 1, 0.8, 0.4),
    "Toei.Oedo": LineVulnerability(0.00, 0, 0.0, 0.0),
}

DEFAULT_PROFILE = LineVulnerability(0.50, 0, 0.8, 0.8)


class TransitDelayPredictor:
    """学習済みMLモデルとドメイン知見ベースラインを自動切り替えするハイブリッド遅延予測器"""

    def __init__(self, force_ml: bool = False):
        self.model = None
        self.is_ml_ready = False
        self.feature_cols = [
            "precipitation",
            "wind_gusts_10m",
            "weather_code",
            "hour",
            "dayofweek",
            "elevated_ratio",
            "river_bridge_flag",
        ]

        if MODEL_PATH.exists() and METADATA_PATH.exists():
            try:
                meta = json.loads(METADATA_PATH.read_text())
                self.is_ml_ready = bool(meta.get("is_ml_ready", False)) or force_ml
                self.feature_cols = meta.get("feature_cols", self.feature_cols)
                self.model = joblib.load(MODEL_PATH)
            except Exception:
                self.model = None
                self.is_ml_ready = False

    def _heuristic_delay(
        self,
        profile: LineVulnerability,
        precipitation_mm: Optional[float],
        wind_gusts_kmh: Optional[float],
        weather_code: Optional[int],
    ) -> float:
        precip = float(precipitation_mm) if precipitation_mm is not None else 0.0
        gust = float(wind_gusts_kmh) if wind_gusts_kmh is not None else 0.0
        if precipitation_mm is None and weather_code is not None:
            if weather_code >= 51 or (200 <= weather_code < 400):
                precip = 3.0

        rain_delay = 0.0
        if precip > 0.5:
            rain_delay = (precip ** 1.15) * 0.8 * profile.rain_sensitivity * profile.elevated_ratio

        wind_delay = 0.0
        if gust >= 45.0:
            excess_gust = (gust - 45.0) / 10.0
            bridge_multiplier = 1.6 if profile.river_bridge_flag == 1 else 1.0
            wind_delay = (excess_gust ** 1.5) * 3.5 * profile.wind_sensitivity * bridge_multiplier

        return rain_delay + wind_delay

    def predict_line_delay(
        self,
        railway: str,
        precipitation_mm: Optional[float] = 0.0,
        wind_gusts_kmh: Optional[float] = 0.0,
        weather_code: Optional[int] = 0,
        realtime_status_text: str = "",
        target_dt: Optional[datetime] = None,
    ) -> float:
        profile = LINE_PROFILES.get(railway, DEFAULT_PROFILE)

        # 1. 確定済みの運行見合わせ・運休は最優先でペナルティ付与
        if any(k in realtime_status_text for k in ["見合わせ", "運休", "不通"]):
            return 60.0
        base_realtime_delay = 15.0 if "遅延" in realtime_status_text else 0.0

        # 2. MLモデルが有効な場合は学習済みRandomForestで予測、未達ならベースラインへフォールバック
        if self.is_ml_ready and self.model is not None:
            now = target_dt or datetime.now(JST)
            row = pd.DataFrame([{
                "precipitation": float(precipitation_mm or 0.0),
                "wind_gusts_10m": float(wind_gusts_kmh or 0.0),
                "weather_code": int(weather_code or 0),
                "hour": now.hour,
                "dayofweek": now.weekday(),
                "elevated_ratio": profile.elevated_ratio,
                "river_bridge_flag": profile.river_bridge_flag,
            }])[self.feature_cols]
            weather_delay = float(self.model.predict(row)[0])
        else:
            weather_delay = self._heuristic_delay(
                profile, precipitation_mm, wind_gusts_kmh, weather_code
            )

        total_delay = max(base_realtime_delay, weather_delay) if base_realtime_delay > 0 else weather_delay
        return round(min(max(total_delay, 0.0), 90.0), 1)

    def predict_all_lines(
        self,
        weather: dict,
        realtime_statuses: Optional[Dict[str, str]] = None,
    ) -> Dict[str, float]:
        realtime_statuses = realtime_statuses or {}
        all_lines = set(LINE_PROFILES.keys()) | set(realtime_statuses.keys())
        return {
            line: self.predict_line_delay(
                railway=line,
                precipitation_mm=weather.get("precipitation"),
                wind_gusts_kmh=weather.get("wind_gusts_10m"),
                weather_code=weather.get("weather_code"),
                realtime_status_text=realtime_statuses.get(line, ""),
            )
            for line in sorted(all_lines)
        }
