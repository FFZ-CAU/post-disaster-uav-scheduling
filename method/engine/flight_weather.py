"""Evaluate a flight path at its actual traversal times."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
from physics import (
    AtmosphericState,
    RainResponse,
    TerrainWeatherEdgeResult,
    UAVPerformanceContract,
    WeatherOperatingContract,
    _infeasible,
    effective_airspeed,
    evaluate_coupled_terrain_weather_edge,
)

Point = tuple[int, int]


@dataclass(frozen=True)
class TerrainWeatherPathEvaluation:
    feasible: bool
    duration_s: float | None
    energy_j: float | None
    evaluated_edge_count: int
    maximum_sustained_wind_mps: float
    maximum_gust_wind_mps: float
    maximum_precipitation_rate_mm_h: float
    minimum_visibility_m: float | None
    minimum_air_density_kg_m3: float | None
    maximum_smoke_fraction: float
    forecast_horizon_clamped: bool
    failure_reason: str | None
    impedance_time_integral_s: float | None = None
    minimum_ground_speed_mps: float | None = None


@dataclass(frozen=True)
class TimedTerrainWeatherEdgeEvaluation:
    result: TerrainWeatherEdgeResult
    forecast_horizon_clamped: bool


class TimeIndexedTerrainWeatherPathEvaluator:
    def __init__(
        self,
        *,
        terrain_elevation_m: np.ndarray,
        wind_u_route_height_mps: np.ndarray,
        wind_v_route_height_mps: np.ndarray,
        gust_u_route_height_mps: np.ndarray,
        gust_v_route_height_mps: np.ndarray,
        air_temperature_k: np.ndarray,
        air_pressure_pa: np.ndarray,
        relative_humidity_fraction: np.ndarray,
        precipitation_rate_mm_h: np.ndarray,
        visibility_m: np.ndarray,
        smoke_fraction: np.ndarray,
        forecast_valid_times_s: Sequence[float],
        spacing_m: Sequence[float],
        performance: UAVPerformanceContract,
        operating: WeatherOperatingContract,
    ) -> None:
        terrain = np.asarray(terrain_elevation_m, dtype=np.float64)
        if terrain.ndim != 2 or not np.isfinite(terrain).all():
            raise ValueError("Terrain must be a finite two-dimensional elevation raster")
        fields = {
            "wind_u_route_height_mps": wind_u_route_height_mps,
            "wind_v_route_height_mps": wind_v_route_height_mps,
            "gust_u_route_height_mps": gust_u_route_height_mps,
            "gust_v_route_height_mps": gust_v_route_height_mps,
            "air_temperature_k": air_temperature_k,
            "air_pressure_pa": air_pressure_pa,
            "relative_humidity_fraction": relative_humidity_fraction,
            "precipitation_rate_mm_h": precipitation_rate_mm_h,
            "visibility_m": visibility_m,
            "smoke_fraction": smoke_fraction,
        }
        converted = {name: np.asarray(value, dtype=np.float64) for name, value in fields.items()}
        first_shape = converted["wind_u_route_height_mps"].shape
        if len(first_shape) != 3 or first_shape[0] < 2 or first_shape[1:] != terrain.shape:
            raise ValueError("Weather arrays must use time, row, and column axes")
        if any(array.shape != first_shape for array in converted.values()):
            raise ValueError("All terrain-weather arrays must share one grid and time axis")
        if any(not np.isfinite(array).all() for array in converted.values()):
            raise ValueError("All terrain-weather arrays must be finite")
        if np.any(
            (converted["relative_humidity_fraction"] < 0.0)
            | (converted["relative_humidity_fraction"] > 1.0)
        ):
            raise ValueError("Relative humidity must lie in [0, 1]")
        if np.any(converted["precipitation_rate_mm_h"] < 0.0):
            raise ValueError("Precipitation rate must be nonnegative")
        if np.any(converted["visibility_m"] <= 0.0):
            raise ValueError("Visibility must be positive")
        if np.any((converted["smoke_fraction"] < 0.0) | (converted["smoke_fraction"] > 1.0)):
            raise ValueError("Smoke fraction must lie in [0, 1]")

        valid_times = np.asarray(forecast_valid_times_s, dtype=np.float64)
        if (
            valid_times.shape != (first_shape[0],)
            or not np.isfinite(valid_times).all()
            or np.any(np.diff(valid_times) <= 0.0)
            or valid_times[0] > 0.0
            or valid_times[-1] <= 0.0
        ):
            raise ValueError("Forecast valid times must increase and bracket takeoff")
        spacing = tuple(float(value) for value in spacing_m)
        if len(spacing) != 2 or any(not math.isfinite(value) or value <= 0.0 for value in spacing):
            raise ValueError("Spacing must contain two finite positive values")

        self.terrain = terrain
        self.fields = converted
        self.valid_times_s = valid_times
        self.spacing_m = spacing
        self.performance = performance
        self.operating = operating

    @property
    def grid_shape(self) -> tuple[int, int]:
        return tuple(int(value) for value in self.terrain.shape)

    def _point(self, value: Sequence[int]) -> Point:
        point = tuple(int(item) for item in value)
        if len(point) != 2 or any(
            item < 0 or item >= self.grid_shape[axis] for axis, item in enumerate(point)
        ):
            raise ValueError(f"Path point lies outside the terrain-weather grid: {point}")
        return point

    def _field_at(self, field: np.ndarray, mission_time_s: float, point: Point) -> float:
        time_s = max(0.0, float(mission_time_s))
        if time_s <= self.valid_times_s[0]:
            return float(field[(0, *point)])
        if time_s >= self.valid_times_s[-1]:
            return float(field[(-1, *point)])
        upper = int(np.searchsorted(self.valid_times_s, time_s, side="right"))
        lower = upper - 1
        alpha = (time_s - self.valid_times_s[lower]) / (
            self.valid_times_s[upper] - self.valid_times_s[lower]
        )
        return float((1.0 - alpha) * field[(lower, *point)] + alpha * field[(upper, *point)])

    def _endpoint_mean(
        self,
        field_name: str,
        first: Point,
        second: Point,
        mission_time_s: float,
    ) -> float:
        field = self.fields[field_name]
        return 0.5 * (
            self._field_at(field, mission_time_s, first)
            + self._field_at(field, mission_time_s, second)
        )

    def _endpoint_extreme(
        self,
        field_name: str,
        first: Point,
        second: Point,
        mission_time_s: float,
        *,
        choose_minimum: bool = False,
    ) -> float:
        field = self.fields[field_name]
        values = (
            self._field_at(field, mission_time_s, first),
            self._field_at(field, mission_time_s, second),
        )
        return float(min(values) if choose_minimum else max(values))

    def _endpoint_wind_vector(
        self,
        u_name: str,
        v_name: str,
        first: Point,
        second: Point,
        mission_time_s: float,
    ) -> tuple[float, float]:

        candidates = tuple(
            (
                self._field_at(self.fields[u_name], mission_time_s, point),
                self._field_at(self.fields[v_name], mission_time_s, point),
            )
            for point in (first, second)
        )
        return max(candidates, key=lambda vector: math.hypot(*vector))

    def _state(
        self,
        first: Point,
        second: Point,
        mission_time_s: float,
    ) -> AtmosphericState:
        mean_value = lambda name: self._endpoint_mean(name, first, second, mission_time_s)
        return AtmosphericState(
            sustained_wind_axis_mps=self._endpoint_wind_vector(
                "wind_u_route_height_mps",
                "wind_v_route_height_mps",
                first,
                second,
                mission_time_s,
            ),
            gust_wind_axis_mps=self._endpoint_wind_vector(
                "gust_u_route_height_mps",
                "gust_v_route_height_mps",
                first,
                second,
                mission_time_s,
            ),
            air_temperature_k=mean_value("air_temperature_k"),
            air_pressure_pa=mean_value("air_pressure_pa"),
            relative_humidity_fraction=mean_value("relative_humidity_fraction"),
            precipitation_rate_mm_h=self._endpoint_extreme(
                "precipitation_rate_mm_h", first, second, mission_time_s
            ),
            visibility_m=self._endpoint_extreme(
                "visibility_m",
                first,
                second,
                mission_time_s,
                choose_minimum=True,
            ),
            smoke_fraction=self._endpoint_extreme("smoke_fraction", first, second, mission_time_s),
        )

    def evaluate_edge(
        self,
        first_value: Sequence[int],
        second_value: Sequence[int],
        *,
        departure_time_s: float,
    ) -> TimedTerrainWeatherEdgeEvaluation:

        if not math.isfinite(departure_time_s) or departure_time_s < 0.0:
            raise ValueError("Edge departure time must be finite and nonnegative")
        first = self._point(first_value)
        second = self._point(second_value)
        row_delta = second[0] - first[0]
        column_delta = second[1] - first[1]
        if row_delta == column_delta == 0 or abs(row_delta) > 1 or abs(column_delta) > 1:
            raise ValueError("Path edges must join adjacent 8-neighbour cells")
        displacement = (
            column_delta * self.spacing_m[1],
            -row_delta * self.spacing_m[0],
        )
        delta_z = float(self.terrain[second] - self.terrain[first])
        duration = math.hypot(*displacement) / self.performance.horizontal_airspeed_mps
        horizon_clamped = departure_time_s > self.valid_times_s[-1]
        result = None
        for _ in range(3):
            midpoint_time = departure_time_s + 0.5 * duration
            horizon_clamped = bool(horizon_clamped or midpoint_time > self.valid_times_s[-1])
            state = self._state(first, second, midpoint_time)
            result = evaluate_coupled_terrain_weather_edge(
                displacement,
                delta_z,
                state,
                self.performance,
                self.operating,
            )
            if not result.feasible:
                break
            duration = result.travel_time_s
        if result is None:
            raise RuntimeError("Terrain-weather edge evaluation did not run")
        return TimedTerrainWeatherEdgeEvaluation(
            result=result,
            forecast_horizon_clamped=horizon_clamped,
        )

    def evaluate_path(
        self,
        path: Sequence[Sequence[int]],
        *,
        departure_time_s: float = 0.0,
    ) -> TerrainWeatherPathEvaluation:
        if not math.isfinite(departure_time_s) or departure_time_s < 0.0:
            raise ValueError("Path departure time must be finite and nonnegative")
        points = tuple(self._point(value) for value in path)
        if not points:
            raise ValueError("A physical path must contain at least one grid cell")

        elapsed = 0.0
        energy = 0.0
        maximum_sustained = 0.0
        maximum_gust = 0.0
        maximum_precipitation = 0.0
        minimum_visibility = math.inf
        minimum_density = math.inf
        maximum_smoke = 0.0
        minimum_ground_speed = math.inf
        horizon_clamped = departure_time_s > self.valid_times_s[-1]

        for edge_index, (first, second) in enumerate(zip(points, points[1:]), 1):
            timed = self.evaluate_edge(
                first,
                second,
                departure_time_s=departure_time_s + elapsed,
            )
            result = timed.result
            horizon_clamped = bool(horizon_clamped or timed.forecast_horizon_clamped)
            if not result.feasible:
                return TerrainWeatherPathEvaluation(
                    feasible=False,
                    duration_s=None,
                    energy_j=None,
                    evaluated_edge_count=edge_index,
                    maximum_sustained_wind_mps=max(maximum_sustained, result.sustained_wind_mps),
                    maximum_gust_wind_mps=max(maximum_gust, result.gust_wind_mps),
                    maximum_precipitation_rate_mm_h=max(
                        maximum_precipitation, result.precipitation_rate_mm_h
                    ),
                    minimum_visibility_m=min(minimum_visibility, result.visibility_m),
                    minimum_air_density_kg_m3=(
                        None
                        if math.isnan(result.air_density_kg_m3)
                        else min(minimum_density, result.air_density_kg_m3)
                    ),
                    maximum_smoke_fraction=max(maximum_smoke, result.smoke_fraction),
                    forecast_horizon_clamped=horizon_clamped,
                    failure_reason=result.reason,
                    impedance_time_integral_s=None,
                    minimum_ground_speed_mps=(
                        None if math.isinf(minimum_ground_speed) else float(minimum_ground_speed)
                    ),
                )
            elapsed += result.travel_time_s
            energy += result.energy_j
            maximum_sustained = max(maximum_sustained, result.sustained_wind_mps)
            maximum_gust = max(maximum_gust, result.gust_wind_mps)
            maximum_precipitation = max(maximum_precipitation, result.precipitation_rate_mm_h)
            minimum_visibility = min(minimum_visibility, result.visibility_m)
            minimum_density = min(minimum_density, result.air_density_kg_m3)
            maximum_smoke = max(maximum_smoke, result.smoke_fraction)
            if result.kinematic_result is not None:
                minimum_ground_speed = min(
                    minimum_ground_speed,
                    result.kinematic_result.along_track_ground_speed_mps,
                )

        return TerrainWeatherPathEvaluation(
            feasible=True,
            duration_s=float(elapsed),
            energy_j=float(energy),
            evaluated_edge_count=max(0, len(points) - 1),
            maximum_sustained_wind_mps=float(maximum_sustained),
            maximum_gust_wind_mps=float(maximum_gust),
            maximum_precipitation_rate_mm_h=float(maximum_precipitation),
            minimum_visibility_m=(
                None if math.isinf(minimum_visibility) else float(minimum_visibility)
            ),
            minimum_air_density_kg_m3=(
                None if math.isinf(minimum_density) else float(minimum_density)
            ),
            maximum_smoke_fraction=float(maximum_smoke),
            forecast_horizon_clamped=horizon_clamped,
            failure_reason=None,
            impedance_time_integral_s=float(energy / self.performance.level_flight_power_w),
            minimum_ground_speed_mps=(
                None if math.isinf(minimum_ground_speed) else float(minimum_ground_speed)
            ),
        )


class RainAwareEvaluator(TimeIndexedTerrainWeatherPathEvaluator):
    @classmethod
    def from_reference(cls, reference, response=RainResponse()):
        operating = reference.operating
        result = cls(
            terrain_elevation_m=reference.terrain,
            forecast_valid_times_s=reference.valid_times_s,
            spacing_m=reference.spacing_m,
            performance=reference.performance,
            operating=replace(
                operating,
                rain_power_penalty_per_mm_h=(
                    response.extra_power_at_limit / operating.maximum_precipitation_rate_mm_h
                ),
                maximum_rain_power_multiplier=1.0 + response.extra_power_at_limit,
            ),
            **reference.fields,
        )
        result.response = response
        minimum_airspeed = result.performance.horizontal_airspeed_mps * (
            1.0 - response.airspeed_loss_at_limit
        )
        if minimum_airspeed <= max(
            result.performance.maximum_track_hold_crosswind_mps,
            result.performance.minimum_usable_ground_speed_mps,
        ):
            raise ValueError("Rain derating is incompatible with this aircraft contract")
        return result

    def evaluate_edge(self, first_value, second_value, *, departure_time_s):
        if not math.isfinite(departure_time_s) or departure_time_s < 0:
            raise ValueError("Edge departure time must be finite and nonnegative")
        first = self._point(first_value)
        second = self._point(second_value)
        dr = second[0] - first[0]
        dc = second[1] - first[1]
        if not (0 < max(abs(dr), abs(dc)) <= 1):
            raise ValueError("Path edges must join adjacent 8-neighbour cells")
        displacement = (dc * self.spacing_m[1], -dr * self.spacing_m[0])
        climb = float(self.terrain[second] - self.terrain[first])
        duration = math.hypot(*displacement) / self.performance.horizontal_airspeed_mps
        end_of_forecast = self.valid_times_s[-1]

        def check(time_s):
            weather = self._state(first, second, time_s)
            if time_s > end_of_forecast:
                return _infeasible("outside_weather_horizon", weather)
            airspeed = effective_airspeed.py_func(
                self.performance.horizontal_airspeed_mps,
                weather.precipitation_rate_mm_h,
                self.operating.maximum_precipitation_rate_mm_h,
                self.response.airspeed_loss_at_limit,
            )
            performance = replace(self.performance, horizontal_airspeed_mps=airspeed)
            return evaluate_coupled_terrain_weather_edge(
                displacement, climb, weather, performance, self.operating
            )

        for _ in range(3):
            result = check(departure_time_s + 0.5 * duration)
            if not result.feasible:
                return TimedTerrainWeatherEdgeEvaluation(
                    result, result.reason == "outside_weather_horizon"
                )
            duration = result.travel_time_s
        arrival = departure_time_s + duration
        first_knot = np.searchsorted(self.valid_times_s, departure_time_s, side="right")
        last_knot = np.searchsorted(self.valid_times_s, arrival, side="left")
        for stamp in (departure_time_s, arrival, *self.valid_times_s[first_knot:last_knot]):
            gate = check(float(stamp))
            if not gate.feasible:
                return TimedTerrainWeatherEdgeEvaluation(
                    gate, gate.reason == "outside_weather_horizon"
                )
        return TimedTerrainWeatherEdgeEvaluation(result, False)
