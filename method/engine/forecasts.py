"""Build the weather field from forecasts and rainfall available at dispatch."""

from __future__ import annotations

from bisect import bisect_right
from datetime import datetime, timedelta
from functools import lru_cache

import numpy as np
from runtime import DATA, read
from scipy.ndimage import map_coordinates, maximum_filter

INPUTS = DATA
FRAME_DIR = DATA / "goes"
RAIN = "precipitation_rate_mm_h"
STEP_M = 600.0
POSITION_MARGIN_M = 1200.0
MAX_SPEED_MPS = 12.0
MAX_LATEST_AGE_S = 1200.0
MAX_OLDER_AGE_S = 1800.0
HORIZON = 21600.0


def estimate_motion(older, newer, delta, log_transform=np.log1p):
    radius = int(MAX_SPEED_MPS * delta / STEP_M)
    if not radius:
        return 0.0, 0.0, 0.0, "persistence"
    old = log_transform(np.clip(np.nan_to_num(older, nan=0.0), 0.0, 40.0))
    new = log_transform(np.clip(np.nan_to_num(newer, nan=0.0), 0.0, 40.0))
    height, width = new.shape
    half = min(height // 2 - radius - 2, width // 2 - radius - 2, 43)
    row, col = height // 2, width // 2
    ys, xs = slice(row - half, row + half), slice(col - half, col + half)
    probe = new[ys, xs]
    rows, cols = np.indices(probe.shape)
    weights = np.exp(-((rows - half) ** 2 + (cols - half) ** 2) / (2.0 * (half * 0.61) ** 2))
    norm_new = np.sqrt(np.sum(weights * probe * probe))
    if norm_new < 0.01:
        return 0.0, 0.0, 0.0, "persistence"

    def agreement(dy, dx):
        reference = old[row - half - dy : row + half - dy, col - half - dx : col + half - dx]
        norm_old = np.sqrt(np.sum(weights * reference * reference))
        return (
            float(np.sum(weights * probe * reference) / (norm_old * norm_new))
            if norm_old > 0.01
            else 0.0
        )

    same = agreement(0, 0)
    shifts = [
        (agreement(dy, dx), -dy * dy - dx * dx, dy, dx)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if dy * dy + dx * dx <= radius * radius
    ]
    best, _, dy, dx = max(shifts)
    if best < 0.45 or best - same < 0.015:
        return 0.0, 0.0, same, "persistence"
    return float(dx * STEP_M / delta), float(dy * STEP_M / delta), best, "translation"


class RainArchive:
    def __init__(self):
        meta = read(FRAME_DIR / "catalog.json")
        self.origin = datetime.fromisoformat(meta["task_utc"])
        self.frames = meta["frames"]
        self.available = [f["available_s"] for f in self.frames]
        self.step = meta["regrid"]["step_m"]
        self.origin_xy = (meta["regrid"]["x0"], meta["regrid"]["y0"])
        with np.load(INPUTS / "terrain/EMSR870.npz") as terrain:
            self.bounds = terrain["bounds_wsen_m"]
            spacing = float(terrain["resolution_m"][0])
            rows, cols = np.indices(terrain["elevation_m"].shape)
        west, south, east, north = self.bounds
        self.x = west + (cols + 0.5) * spacing
        self.y = north - (rows + 0.5) * spacing
        self.reads = []

    def utc(self, t):
        return (self.origin + timedelta(seconds=float(t))).isoformat()

    def as_of(self, t):
        stop = bisect_right(self.available, t)
        return list(range(max(0, stop - 2), stop))

    def next_delivery(self, t):
        n = bisect_right(self.available, t)
        return self.available[n] if n < len(self.available) else float("inf")

    @lru_cache(maxsize=10)
    def _body(self, i):
        f = self.frames[i]
        return np.load(FRAME_DIR / f["file"], allow_pickle=False)

    def read_frame(self, i, cutoff):
        f = self.frames[i]
        if f["available_s"] > cutoff:
            raise ValueError("An unavailable GOES observation was requested")
        self.reads.append(
            dict(
                index=i,
                available_s=f["available_s"],
                cutoff_s=cutoff,
            )
        )
        return self._body(i)

    @lru_cache(maxsize=6)
    def _motion(self, older, newer):
        a, b = self.frames[older], self.frames[newer]
        return estimate_motion(
            self._body(older), self._body(newer), b["midpoint_s"] - a["midpoint_s"]
        )

    def snapshot(self, cutoff):
        indices = self.as_of(cutoff)
        if (
            len(indices) != 2
            or cutoff - self.frames[indices[-1]]["midpoint_s"] > MAX_LATEST_AGE_S
            or cutoff - self.frames[indices[0]]["midpoint_s"] > MAX_OLDER_AGE_S
        ):
            return None
        before, latest = indices
        self.read_frame(before, cutoff)
        field = self.read_frame(latest, cutoff)
        vx, vy, match, mode = self._motion(before, latest)
        risk = np.nan_to_num(field, nan=100.0)
        radius = int(np.ceil(POSITION_MARGIN_M / self.step))
        yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
        buffered = maximum_filter(
            risk,
            footprint=xx * xx + yy * yy <= (POSITION_MARGIN_M / self.step) ** 2,
            mode="constant",
            cval=100.0,
        )
        return dict(
            cutoff_s=cutoff,
            indices=indices,
            latest_s=self.frames[latest]["midpoint_s"],
            vx=vx,
            vy=vy,
            match=match,
            mode=mode,
            observed=field,
            guarded=buffered,
        )

    def predict(self, snapshot, t, guarded=True):
        delay = max(0.0, t - snapshot["latest_s"])
        source = snapshot["guarded" if guarded else "observed"]
        x0, y0 = self.origin_xy
        coord = np.array(
            [
                (self.y - y0 - snapshot["vy"] * delay) / self.step,
                (self.x - x0 - snapshot["vx"] * delay) / self.step,
            ]
        )
        return map_coordinates(
            source, coord, order=1, mode="constant", cval=100.0 if guarded else np.nan
        )

    @staticmethod
    def record(snapshot):
        if snapshot is None:
            return None
        return {k: v for k, v in snapshot.items() if k not in ("observed", "guarded")}


def field_at(times, values, t):
    hi = int(np.clip(np.searchsorted(times, t, side="right"), 1, len(times) - 1))
    fraction = (t - times[hi - 1]) / (times[hi] - times[hi - 1])
    return values[hi - 1] * (1.0 - fraction) + values[hi] * fraction


def evaluator(forecast, archive, snapshot, begin, end):
    first = max(0.0, 60.0 * np.floor(begin / 60.0))
    last = min(HORIZON, 60.0 * np.ceil(end / 60.0))
    times = np.array(
        sorted(
            {
                0.0,
                first,
                last,
                *(float(t) for t in forecast.valid_times_s if first < t < last),
                *(float(t) for t in np.arange(first + 60.0, last, 60.0)),
            }
        )
    )
    fields = {
        k: np.stack([field_at(forecast.valid_times_s, array, t) for t in times])
        for k, array in forecast.fields.items()
    }
    for i, t in enumerate(times):
        if t >= first:
            fields[RAIN][i] = np.maximum(fields[RAIN][i], archive.predict(snapshot, t))
    return type(forecast)(
        terrain_elevation_m=forecast.terrain,
        forecast_valid_times_s=times,
        spacing_m=forecast.spacing_m,
        performance=forecast.performance,
        operating=forecast.operating,
        **fields,
    )


def configure(spec, weather):
    if spec["region"] != "EMSR870":
        origin = datetime.fromisoformat(weather["clock_origin_utc"])
        available = (
            datetime.fromisoformat(weather["assumed_available_by_utc"]) - origin
        ).total_seconds()

        class HistoricForecast:
            def __init__(self):
                self.origin = origin
                self.reads = []
                self.frames = [dict(available_s=available)]

            def utc(self, stamp):
                return (self.origin + timedelta(seconds=float(stamp))).isoformat()

            def as_of(self, stamp):
                return [0] if stamp >= available else []

            def next_delivery(self, stamp):
                # Between forecast cycles the fleet can wait for a later departure.
                return available if stamp < available else 900.0 * (np.floor(stamp / 900.0) + 1.0)

            def snapshot(self, cutoff):
                indices = self.as_of(cutoff)
                if not indices:
                    return None
                self.reads.append(dict(index=0, cutoff_s=cutoff, **self.frames[0]))
                return dict(
                    indices=indices,
                    cutoff_s=cutoff,
                    cycle_utc=weather["ifs_cycle_utc"],
                )

            @staticmethod
            def record(snapshot):
                return snapshot

        def wet_weather(forecast, archive, snapshot, cutoff, end):
            from flight_weather import RainAwareEvaluator

            if snapshot is None or archive.as_of(cutoff) != snapshot["indices"]:
                raise ValueError("Forecast initialization is unavailable at the historical cutoff")
            return RainAwareEvaluator.from_reference(forecast)

        return HistoricForecast, wet_weather
    else:

        def wet_weather(forecast, archive, snapshot, cutoff, end):
            from flight_weather import RainAwareEvaluator

            return RainAwareEvaluator.from_reference(
                evaluator(forecast, archive, snapshot, cutoff, end)
            )

        return RainArchive, wet_weather
