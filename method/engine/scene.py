"""Load terrain and forecasts and check each leg and intervening wait."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import runtime as core
from flight_weather import TimeIndexedTerrainWeatherPathEvaluator
from mission_state import (
    BaseState,
    LegEstimate,
    MissionContract,
    PlannerState,
    Point,
    TargetState,
    TemporalEdgeSample,
    UavState,
)
from mission_state import dwell_safe as dwell_safe
from physics import UAVPerformanceContract, WeatherOperatingContract
from routing import RainAwareTerrainRouter
from runtime import DATA as INPUTS
from runtime import load_case

RouteSolver = Callable[[Point, Point, float], Any]


def _finite_or_none(value: Any) -> float | None:
    if value is None:
        return None
    converted = float(value)
    return converted if math.isfinite(converted) else None


class TerrainWeatherPhysicalAdapter:
    """Evaluate arrivals and legal waiting intervals in mission seconds."""

    def __init__(
        self,
        evaluator: Any,
        route_solver: RouteSolver,
        *,
        wait_step_s: float = 5.0 * 60.0,
        base_point: Point | None = None,
        off_base_holding_power_w: float = 0.0,
    ) -> None:
        self.evaluator = evaluator
        self.route_solver = route_solver
        self.wait_step_s = float(wait_step_s)
        self.base_point = tuple(base_point) if base_point is not None else None
        self.off_base_holding_power_w = float(off_base_holding_power_w)
        if not math.isfinite(self.wait_step_s) or self.wait_step_s <= 0.0:
            raise ValueError("wait_step_s must be finite and positive")
        if not math.isfinite(self.off_base_holding_power_w) or self.off_base_holding_power_w < 0.0:
            raise ValueError("off_base_holding_power_w must be finite and nonnegative")
        self._leg_cache: dict[tuple[Point, Point, float, float], LegEstimate | None] = {}
        self.route_call_count = 0

    @staticmethod
    def _key_time(value: float) -> float:
        return round(float(value), 6)

    def _departure_times(
        self,
        earliest_departure_s: float,
        latest_arrival_s: float,
    ) -> Iterator[float]:
        earliest = float(earliest_departure_s)
        latest = float(latest_arrival_s)
        if not math.isfinite(earliest) or not math.isfinite(latest):
            raise ValueError("Departure and arrival bounds must be finite")
        if earliest < 0.0 or latest < earliest:
            return
        yield earliest
        first_grid = math.ceil((earliest - 1e-9) / self.wait_step_s) * self.wait_step_s
        if first_grid <= earliest + 1e-9:
            first_grid += self.wait_step_s
        departure = first_grid
        while departure <= latest + 1e-9:
            yield float(departure)
            departure += self.wait_step_s

    def _holding_energy_j(
        self,
        start: Point,
        earliest_departure_s: float,
        actual_departure_s: float,
    ) -> float:
        if self.base_point is not None and tuple(start) == self.base_point:
            return 0.0
        waiting_s = max(0.0, float(actual_departure_s - earliest_departure_s))
        return float(waiting_s * self.off_base_holding_power_w)

    def _evaluate_at(
        self,
        start: Point,
        goal: Point,
        departure_time_s: float,
        latest_arrival_s: float,
        *,
        earliest_departure_s: float,
    ) -> tuple[LegEstimate | None, TemporalEdgeSample]:
        self.route_call_count += 1
        result = self.route_solver(start, goal, float(departure_time_s))
        if not bool(getattr(result, "feasible", False)):
            return None, TemporalEdgeSample(float(departure_time_s), False, None, None)
        path = tuple(tuple(int(item) for item in point) for point in result.path)
        if not path:
            return None, TemporalEdgeSample(float(departure_time_s), False, None, None)
        replay = self.evaluator.evaluate_path(
            path,
            departure_time_s=float(departure_time_s),
        )
        duration_s = _finite_or_none(getattr(replay, "duration_s", None))
        energy_j = _finite_or_none(getattr(replay, "energy_j", None))
        if not bool(getattr(replay, "feasible", False)) or duration_s is None or energy_j is None:
            return None, TemporalEdgeSample(float(departure_time_s), False, None, None)
        arrival_time_s = float(departure_time_s + duration_s)
        sample = TemporalEdgeSample(
            departure_time_s=float(departure_time_s),
            feasible=arrival_time_s <= latest_arrival_s + 1e-9,
            travel_time_s=duration_s,
            energy_j=energy_j,
            maximum_sustained_wind_mps=_finite_or_none(
                getattr(replay, "maximum_sustained_wind_mps", None)
            ),
            maximum_gust_wind_mps=_finite_or_none(getattr(replay, "maximum_gust_wind_mps", None)),
            maximum_precipitation_rate_mm_h=_finite_or_none(
                getattr(replay, "maximum_precipitation_rate_mm_h", None)
            ),
            minimum_visibility_m=_finite_or_none(getattr(replay, "minimum_visibility_m", None)),
            minimum_air_density_kg_m3=_finite_or_none(
                getattr(replay, "minimum_air_density_kg_m3", None)
            ),
            minimum_ground_speed_mps=_finite_or_none(
                getattr(replay, "minimum_ground_speed_mps", None)
            ),
        )
        if not sample.feasible:
            return None, sample
        temporal_row = (
            float(sample.feasible),
            float(duration_s),
            float(energy_j),
            float(sample.maximum_sustained_wind_mps or 0.0),
            float(sample.maximum_gust_wind_mps or 0.0),
            float(sample.maximum_precipitation_rate_mm_h or 0.0),
            float(sample.minimum_visibility_m or 0.0),
            float(sample.minimum_air_density_kg_m3 or 0.0),
            float(sample.minimum_ground_speed_mps or 0.0),
        )
        leg = LegEstimate(
            departure_time_s=float(departure_time_s),
            arrival_time_s=arrival_time_s,
            travel_time_s=duration_s,
            energy_j=energy_j,
            holding_energy_j=self._holding_energy_j(start, earliest_departure_s, departure_time_s),
            path=path,
            temporal_features=(temporal_row,),
        )
        return leg, sample

    def earliest_safe_leg(
        self,
        start: Point,
        goal: Point,
        *,
        earliest_departure_s: float,
        latest_arrival_s: float,
    ) -> LegEstimate | None:
        start_point = tuple(start)
        goal_point = tuple(goal)
        key = (
            start_point,
            goal_point,
            self._key_time(earliest_departure_s),
            self._key_time(latest_arrival_s),
        )
        if key in self._leg_cache:
            return self._leg_cache[key]
        for departure_time_s in self._departure_times(earliest_departure_s, latest_arrival_s):
            leg, _ = self._evaluate_at(
                start_point,
                goal_point,
                departure_time_s,
                latest_arrival_s,
                earliest_departure_s=float(earliest_departure_s),
            )
            if leg is not None:
                self._leg_cache[key] = leg
                return leg
        self._leg_cache[key] = None
        return None


FIELDS = (
    "wind_u_route_height_mps",
    "wind_v_route_height_mps",
    "gust_u_route_height_mps",
    "gust_v_route_height_mps",
    "air_temperature_k",
    "air_pressure_pa",
    "relative_humidity_fraction",
    "precipitation_rate_mm_h",
    "visibility_m",
    "smoke_fraction",
)


def resolve_input(relative):
    relative = str(relative)
    clean = relative.replace("\\", "/")
    if clean.startswith("/") or ".." in Path(clean).parts:
        raise ValueError("Input path escapes package")
    p = INPUTS / clean
    return p


@dataclass(frozen=True)
class LoadedPhysicalScene:
    state: PlannerState
    router: TerrainWeatherPhysicalAdapter


class SafeRouter(TerrainWeatherPhysicalAdapter):
    @staticmethod
    def _key_time(value):
        return float(value)

    def __init__(self, evaluator, base):
        solver = RainAwareTerrainRouter(evaluator)
        self.raw_route_cache = {}

        def route(start, goal, departure):
            key = (tuple(start), tuple(goal), float(departure))
            if key not in self.raw_route_cache:
                self.raw_route_cache[key] = solver.route(start, goal, departure)
            return self.raw_route_cache[key]

        super().__init__(
            evaluator,
            route,
            wait_step_s=60.0,
            base_point=base,
            off_base_holding_power_w=evaluator.performance.level_flight_power_w,
        )
        self.owner = None

    def _evaluate_at(
        self, start, goal, departure_time_s, latest_arrival_s, *, earliest_departure_s
    ):
        if self.owner is not None:
            self.owner.check()
        if not dwell_safe(self.evaluator, start, departure_time_s, departure_time_s):
            leg = None
            sample = TemporalEdgeSample(float(departure_time_s), False, None, None)
        elif tuple(start) != tuple(self.base_point) and not dwell_safe(
            self.evaluator, start, earliest_departure_s, departure_time_s
        ):
            leg = None
            sample = TemporalEdgeSample(float(departure_time_s), False, None, None)
        else:
            leg, sample = super()._evaluate_at(
                start,
                goal,
                departure_time_s,
                latest_arrival_s,
                earliest_departure_s=earliest_departure_s,
            )
            if leg is not None and not dwell_safe(
                self.evaluator, goal, leg.arrival_time_s, leg.arrival_time_s
            ):
                leg = None
                sample = TemporalEdgeSample(float(departure_time_s), False, None, None)
        if self.owner is not None:
            self.owner.check()
        return leg, sample


def fresh_router(scene):
    return SafeRouter(scene.router.evaluator, scene.state.base.point)


def load_scene(case_id):
    spec, _ = load_case(case_id)
    terrain_file = resolve_input(spec["terrain_file"])
    weather_file = resolve_input(spec["weather_file"])
    physical = core.cfg()
    with np.load(terrain_file) as z:
        terrain = {k: z[k].copy() for k in z.files}
    with np.load(weather_file) as z:
        weather = {k: z[k].copy() for k in z.files}
    evaluator = TimeIndexedTerrainWeatherPathEvaluator(
        terrain_elevation_m=terrain["elevation_m"],
        **{k: weather[k] for k in FIELDS},
        forecast_valid_times_s=weather["mission_time_s_relative_to_takeoff"],
        spacing_m=weather["spacing_m"],
        performance=UAVPerformanceContract(**physical["performance"]),
        operating=WeatherOperatingContract(**physical["weather_operating_limits"]),
    )
    contract = MissionContract(**core.cfg()["mission_contract"])
    b = spec["base"]
    base = BaseState(
        (int(b["row"]), int(b["column"])), float(b["elevation_m"]), float(b["slope_degree"])
    )
    targets = []
    for t in spec["targets"]:
        r, c = int(t["row"]), int(t["column"])
        window = terrain["elevation_m"][max(0, r - 2) : r + 3, max(0, c - 2) : c + 3]
        targets.append(
            TargetState(
                t["target_id"],
                (r, c),
                float(t["elevation_m"]),
                float(t["slope_degree"]),
                float(window.max() - window.min()),
            )
        )
    state = PlannerState(
        contract,
        base,
        tuple(UavState(f"uav-{i:02d}", base.point) for i in range(1, 5)),
        tuple(targets),
    )
    scene = LoadedPhysicalScene(state, SafeRouter(evaluator, base.point))
    if (
        len(state.remaining_targets) != 20
        or len(state.uavs) != 4
        or contract.maximum_sortie_duration_s != 2400
    ):
        raise ValueError("Mission dimensions changed")
    return scene
