"""Evaluate terrain clearance, wind, precipitation, flight time and energy."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numba import njit

GRAVITY_MPS2 = 9.80665


@dataclass(frozen=True)
class UAVPerformanceContract:
    horizontal_airspeed_mps: float
    maximum_climb_rate_mps: float
    maximum_descent_rate_mps: float
    level_flight_power_w: float
    mass_kg: float
    climb_efficiency: float
    minimum_agl_m: float
    minimum_usable_ground_speed_mps: float
    maximum_track_hold_crosswind_mps: float

    def __post_init__(self) -> None:
        positive = {
            "horizontal_airspeed_mps": self.horizontal_airspeed_mps,
            "maximum_climb_rate_mps": self.maximum_climb_rate_mps,
            "maximum_descent_rate_mps": self.maximum_descent_rate_mps,
            "level_flight_power_w": self.level_flight_power_w,
            "mass_kg": self.mass_kg,
            "minimum_usable_ground_speed_mps": (self.minimum_usable_ground_speed_mps),
            "maximum_track_hold_crosswind_mps": (self.maximum_track_hold_crosswind_mps),
        }
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.climb_efficiency) or not 0.0 < self.climb_efficiency <= 1.0:
            raise ValueError("climb_efficiency must lie in (0, 1]")
        if not math.isfinite(self.minimum_agl_m) or self.minimum_agl_m < 0.0:
            raise ValueError("minimum_agl_m must be finite and nonnegative")
        if self.minimum_usable_ground_speed_mps >= self.horizontal_airspeed_mps:
            raise ValueError("minimum usable ground speed must be below horizontal airspeed")
        if self.maximum_track_hold_crosswind_mps >= self.horizontal_airspeed_mps:
            raise ValueError("maximum track-hold crosswind must be below horizontal airspeed")


@dataclass(frozen=True)
class CoupledTerrainEdgeResult:
    feasible: bool
    reason: str
    travel_time_s: float
    energy_lower_bound_j: float
    horizontal_distance_m: float
    terrain_elevation_change_m: float
    along_track_ground_speed_mps: float
    required_horizontal_airspeed_mps: float
    required_vertical_speed_mps: float
    crosswind_mps: float
    normalized_velocity_envelope_usage: float
    time_role: str
    eligible_as_stress_test_route_cost: bool
    eligible_as_certified_flight_time: bool


def _terrain_infeasible(
    reason: str,
    *,
    horizontal_distance_m: float,
    terrain_elevation_change_m: float,
    crosswind_mps: float,
) -> CoupledTerrainEdgeResult:
    return CoupledTerrainEdgeResult(
        feasible=False,
        reason=reason,
        travel_time_s=math.inf,
        energy_lower_bound_j=math.inf,
        horizontal_distance_m=float(horizontal_distance_m),
        terrain_elevation_change_m=float(terrain_elevation_change_m),
        along_track_ground_speed_mps=math.nan,
        required_horizontal_airspeed_mps=math.nan,
        required_vertical_speed_mps=math.nan,
        crosswind_mps=float(crosswind_mps),
        normalized_velocity_envelope_usage=math.inf,
        time_role="idealized_coupled_kinematic_screen",
        eligible_as_stress_test_route_cost=False,
        eligible_as_certified_flight_time=False,
    )


def evaluate_coupled_terrain_following_edge(
    horizontal_displacement_m: Sequence[float],
    terrain_elevation_change_m: float,
    wind_axis_mps: Sequence[float],
    performance: UAVPerformanceContract,
) -> CoupledTerrainEdgeResult:

    displacement = np.asarray(horizontal_displacement_m, dtype=np.float64)
    wind = np.asarray(wind_axis_mps, dtype=np.float64)
    if displacement.shape != (2,):
        raise ValueError("horizontal_displacement_m must contain two map axes")
    if wind.shape != displacement.shape:
        raise ValueError("wind_axis_mps must match the displacement axes")
    if not np.isfinite(displacement).all() or not np.isfinite(wind).all():
        raise ValueError("Displacement and wind must be finite")

    delta_z = float(terrain_elevation_change_m)
    if not math.isfinite(delta_z):
        return _terrain_infeasible(
            "nonfinite_terrain_elevation",
            horizontal_distance_m=float(np.linalg.norm(displacement)),
            terrain_elevation_change_m=delta_z,
            crosswind_mps=math.nan,
        )

    distance = float(np.linalg.norm(displacement))
    if distance == 0.0 and delta_z == 0.0:
        return CoupledTerrainEdgeResult(
            feasible=True,
            reason="zero_length_edge",
            travel_time_s=0.0,
            energy_lower_bound_j=0.0,
            horizontal_distance_m=0.0,
            terrain_elevation_change_m=0.0,
            along_track_ground_speed_mps=math.nan,
            required_horizontal_airspeed_mps=0.0,
            required_vertical_speed_mps=0.0,
            crosswind_mps=0.0,
            normalized_velocity_envelope_usage=0.0,
            time_role="idealized_coupled_kinematic_screen",
            eligible_as_stress_test_route_cost=True,
            eligible_as_certified_flight_time=False,
        )

    if distance > 0.0:
        track = displacement / distance
        wind_along = float(np.dot(wind, track))
        wind_cross = wind - wind_along * track
        crosswind = float(np.linalg.norm(wind_cross))
    else:
        wind_along = 0.0
        crosswind = float(np.linalg.norm(wind))

    airspeed = float(performance.horizontal_airspeed_mps)
    if crosswind >= airspeed:
        return _terrain_infeasible(
            "crosswind_exceeds_track_hold_capability",
            horizontal_distance_m=distance,
            terrain_elevation_change_m=delta_z,
            crosswind_mps=crosswind,
        )
    if crosswind > performance.maximum_track_hold_crosswind_mps:
        return _terrain_infeasible(
            "crosswind_exceeds_frozen_operating_limit",
            horizontal_distance_m=distance,
            terrain_elevation_change_m=delta_z,
            crosswind_mps=crosswind,
        )

    vertical_limit = (
        performance.maximum_climb_rate_mps
        if delta_z >= 0.0
        else performance.maximum_descent_rate_mps
    )
    coefficient_a = (distance / airspeed) ** 2 + (delta_z / vertical_limit) ** 2
    coefficient_b = -2.0 * distance * wind_along / (airspeed**2)
    coefficient_c = float(np.dot(wind, wind)) / (airspeed**2) - 1.0
    discriminant = coefficient_b**2 - 4.0 * coefficient_a * coefficient_c
    if coefficient_a <= 0.0 or discriminant < -1e-12:
        return _terrain_infeasible(
            "coupled_velocity_envelope_unreachable",
            horizontal_distance_m=distance,
            terrain_elevation_change_m=delta_z,
            crosswind_mps=crosswind,
        )

    root_term = math.sqrt(max(discriminant, 0.0))
    inverse_time_candidates = (
        (-coefficient_b - root_term) / (2.0 * coefficient_a),
        (-coefficient_b + root_term) / (2.0 * coefficient_a),
    )
    positive_inverse_times = [value for value in inverse_time_candidates if value > 1e-12]
    if not positive_inverse_times:
        return _terrain_infeasible(
            "coupled_velocity_envelope_has_no_forward_solution",
            horizontal_distance_m=distance,
            terrain_elevation_change_m=delta_z,
            crosswind_mps=crosswind,
        )

    inverse_time = max(positive_inverse_times)
    travel_time = 1.0 / inverse_time
    ground_speed = distance * inverse_time if distance > 0.0 else math.nan
    if distance > 0.0 and ground_speed < performance.minimum_usable_ground_speed_mps - 1e-9:
        return _terrain_infeasible(
            "headwind_reduces_ground_speed_below_contract",
            horizontal_distance_m=distance,
            terrain_elevation_change_m=delta_z,
            crosswind_mps=crosswind,
        )

    required_along_airspeed = distance * inverse_time - wind_along
    required_horizontal_airspeed = math.hypot(required_along_airspeed, crosswind)
    required_vertical_speed = delta_z * inverse_time
    envelope_usage = (required_horizontal_airspeed / airspeed) ** 2 + (
        required_vertical_speed / vertical_limit
    ) ** 2
    if envelope_usage > 1.0 + 1e-9:
        return _terrain_infeasible(
            "numerical_velocity_envelope_violation",
            horizontal_distance_m=distance,
            terrain_elevation_change_m=delta_z,
            crosswind_mps=crosswind,
        )

    climb_energy = (
        performance.mass_kg * GRAVITY_MPS2 * max(delta_z, 0.0) / performance.climb_efficiency
    )
    energy_lower_bound = performance.level_flight_power_w * travel_time + climb_energy
    return CoupledTerrainEdgeResult(
        feasible=True,
        reason="feasible",
        travel_time_s=float(travel_time),
        energy_lower_bound_j=float(energy_lower_bound),
        horizontal_distance_m=distance,
        terrain_elevation_change_m=delta_z,
        along_track_ground_speed_mps=float(ground_speed),
        required_horizontal_airspeed_mps=float(required_horizontal_airspeed),
        required_vertical_speed_mps=float(required_vertical_speed),
        crosswind_mps=crosswind,
        normalized_velocity_envelope_usage=float(envelope_usage),
        time_role="idealized_coupled_kinematic_screen",
        eligible_as_stress_test_route_cost=True,
        eligible_as_certified_flight_time=False,
    )


DRY_AIR_GAS_CONSTANT_J_KG_K = 287.05
WATER_VAPOUR_GAS_CONSTANT_J_KG_K = 461.495


@dataclass(frozen=True)
class AtmosphericState:
    sustained_wind_axis_mps: tuple[float, float]
    gust_wind_axis_mps: tuple[float, float]
    air_temperature_k: float
    air_pressure_pa: float
    relative_humidity_fraction: float
    precipitation_rate_mm_h: float
    visibility_m: float
    smoke_fraction: float = 0.0

    def __post_init__(self) -> None:
        for name, vector in (
            ("sustained_wind_axis_mps", self.sustained_wind_axis_mps),
            ("gust_wind_axis_mps", self.gust_wind_axis_mps),
        ):
            values = tuple(float(value) for value in vector)
            if len(values) != 2 or not all(math.isfinite(value) for value in values):
                raise ValueError(f"{name} must contain two finite map-axis values")
        positive = {
            "air_temperature_k": self.air_temperature_k,
            "air_pressure_pa": self.air_pressure_pa,
            "visibility_m": self.visibility_m,
        }
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0.0 <= self.relative_humidity_fraction <= 1.0:
            raise ValueError("relative_humidity_fraction must lie in [0, 1]")
        if not math.isfinite(self.precipitation_rate_mm_h) or self.precipitation_rate_mm_h < 0.0:
            raise ValueError("precipitation_rate_mm_h must be finite and nonnegative")
        if not math.isfinite(self.smoke_fraction) or not 0.0 <= self.smoke_fraction <= 1.0:
            raise ValueError("smoke_fraction must lie in [0, 1]")


@dataclass(frozen=True)
class WeatherOperatingContract:
    reference_air_density_kg_m3: float
    maximum_sustained_wind_mps: float
    maximum_gust_wind_mps: float
    maximum_precipitation_rate_mm_h: float
    minimum_visibility_m: float
    maximum_smoke_fraction: float
    parasitic_power_fraction_at_reference: float
    rain_power_penalty_per_mm_h: float
    maximum_rain_power_multiplier: float

    def __post_init__(self) -> None:
        positive = {
            "reference_air_density_kg_m3": self.reference_air_density_kg_m3,
            "maximum_sustained_wind_mps": self.maximum_sustained_wind_mps,
            "maximum_gust_wind_mps": self.maximum_gust_wind_mps,
            "maximum_precipitation_rate_mm_h": self.maximum_precipitation_rate_mm_h,
            "minimum_visibility_m": self.minimum_visibility_m,
            "maximum_rain_power_multiplier": self.maximum_rain_power_multiplier,
        }
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.maximum_gust_wind_mps < self.maximum_sustained_wind_mps:
            raise ValueError("maximum gust wind must not be below sustained-wind limit")
        if not 0.0 <= self.maximum_smoke_fraction <= 1.0:
            raise ValueError("maximum_smoke_fraction must lie in [0, 1]")
        if not 0.0 <= self.parasitic_power_fraction_at_reference <= 1.0:
            raise ValueError("parasitic_power_fraction_at_reference must lie in [0, 1]")
        if (
            not math.isfinite(self.rain_power_penalty_per_mm_h)
            or self.rain_power_penalty_per_mm_h < 0.0
        ):
            raise ValueError("rain_power_penalty_per_mm_h must be finite and nonnegative")
        if self.maximum_rain_power_multiplier < 1.0:
            raise ValueError("maximum_rain_power_multiplier must be at least 1")


@dataclass(frozen=True)
class TerrainWeatherEdgeResult:
    feasible: bool
    reason: str
    travel_time_s: float
    energy_j: float
    air_density_kg_m3: float
    density_power_multiplier: float
    rain_power_multiplier: float
    adjusted_level_flight_power_w: float
    sustained_wind_mps: float
    gust_wind_mps: float
    precipitation_rate_mm_h: float
    visibility_m: float
    smoke_fraction: float
    kinematic_result: CoupledTerrainEdgeResult | None


def moist_air_density_kg_m3(
    air_temperature_k: float,
    air_pressure_pa: float,
    relative_humidity_fraction: float,
) -> float:

    temperature = float(air_temperature_k)
    pressure = float(air_pressure_pa)
    humidity = float(relative_humidity_fraction)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("air_temperature_k must be finite and positive")
    if not math.isfinite(pressure) or pressure <= 0.0:
        raise ValueError("air_pressure_pa must be finite and positive")
    if not math.isfinite(humidity) or not 0.0 <= humidity <= 1.0:
        raise ValueError("relative_humidity_fraction must lie in [0, 1]")

    temperature_c = temperature - 273.15
    saturation_vapour_pressure_pa = 610.94 * math.exp(
        17.625 * temperature_c / (temperature_c + 243.04)
    )
    vapour_pressure_pa = humidity * saturation_vapour_pressure_pa
    if vapour_pressure_pa >= pressure:
        raise ValueError("Water-vapour pressure must remain below total air pressure")
    dry_air_pressure_pa = pressure - vapour_pressure_pa
    density = dry_air_pressure_pa / (
        DRY_AIR_GAS_CONSTANT_J_KG_K * temperature
    ) + vapour_pressure_pa / (WATER_VAPOUR_GAS_CONSTANT_J_KG_K * temperature)
    if not math.isfinite(density) or density <= 0.0:
        raise ValueError("Computed moist-air density must be finite and positive")
    return float(density)


def _infeasible(
    reason: str,
    state: AtmosphericState,
    *,
    density: float = math.nan,
    kinematic_result: CoupledTerrainEdgeResult | None = None,
) -> TerrainWeatherEdgeResult:
    sustained = float(np.linalg.norm(np.asarray(state.sustained_wind_axis_mps)))
    gust = float(np.linalg.norm(np.asarray(state.gust_wind_axis_mps)))
    return TerrainWeatherEdgeResult(
        feasible=False,
        reason=reason,
        travel_time_s=math.inf,
        energy_j=math.inf,
        air_density_kg_m3=float(density),
        density_power_multiplier=math.nan,
        rain_power_multiplier=math.nan,
        adjusted_level_flight_power_w=math.nan,
        sustained_wind_mps=sustained,
        gust_wind_mps=gust,
        precipitation_rate_mm_h=float(state.precipitation_rate_mm_h),
        visibility_m=float(state.visibility_m),
        smoke_fraction=float(state.smoke_fraction),
        kinematic_result=kinematic_result,
    )


def evaluate_coupled_terrain_weather_edge(
    horizontal_displacement_m: Sequence[float],
    terrain_elevation_change_m: float,
    state: AtmosphericState,
    performance: UAVPerformanceContract,
    operating: WeatherOperatingContract,
) -> TerrainWeatherEdgeResult:

    sustained = np.asarray(state.sustained_wind_axis_mps, dtype=np.float64)
    gust = np.asarray(state.gust_wind_axis_mps, dtype=np.float64)
    sustained_speed = float(np.linalg.norm(sustained))
    gust_speed = float(np.linalg.norm(gust))
    if sustained_speed > operating.maximum_sustained_wind_mps:
        return _infeasible("sustained_wind_screen_exceeded", state)
    if gust_speed > operating.maximum_gust_wind_mps:
        return _infeasible("gust_wind_screen_exceeded", state)
    if state.precipitation_rate_mm_h > operating.maximum_precipitation_rate_mm_h:
        return _infeasible("precipitation_screen_exceeded", state)
    if state.visibility_m < operating.minimum_visibility_m:
        return _infeasible("visibility_below_operating_minimum", state)
    if state.smoke_fraction > operating.maximum_smoke_fraction:
        return _infeasible("smoke_screen_exceeded", state)

    gust_screen = evaluate_coupled_terrain_following_edge(
        horizontal_displacement_m,
        terrain_elevation_change_m,
        gust,
        performance,
    )
    if not gust_screen.feasible:
        return _infeasible(
            f"gust_{gust_screen.reason}",
            state,
            kinematic_result=gust_screen,
        )

    kinematic = evaluate_coupled_terrain_following_edge(
        horizontal_displacement_m,
        terrain_elevation_change_m,
        sustained,
        performance,
    )
    if not kinematic.feasible:
        return _infeasible(kinematic.reason, state, kinematic_result=kinematic)

    density = moist_air_density_kg_m3(
        state.air_temperature_k,
        state.air_pressure_pa,
        state.relative_humidity_fraction,
    )
    density_ratio = density / operating.reference_air_density_kg_m3
    parasitic_fraction = operating.parasitic_power_fraction_at_reference
    density_power_multiplier = (1.0 - parasitic_fraction) / math.sqrt(
        density_ratio
    ) + parasitic_fraction * density_ratio
    rain_power_multiplier = min(
        operating.maximum_rain_power_multiplier,
        1.0 + operating.rain_power_penalty_per_mm_h * state.precipitation_rate_mm_h,
    )
    adjusted_power = (
        performance.level_flight_power_w * density_power_multiplier * rain_power_multiplier
    )
    climb_energy = (
        performance.mass_kg
        * GRAVITY_MPS2
        * max(float(terrain_elevation_change_m), 0.0)
        / performance.climb_efficiency
    )
    energy = adjusted_power * kinematic.travel_time_s + climb_energy
    return TerrainWeatherEdgeResult(
        feasible=True,
        reason="feasible",
        travel_time_s=float(kinematic.travel_time_s),
        energy_j=float(energy),
        air_density_kg_m3=density,
        density_power_multiplier=float(density_power_multiplier),
        rain_power_multiplier=float(rain_power_multiplier),
        adjusted_level_flight_power_w=float(adjusted_power),
        sustained_wind_mps=sustained_speed,
        gust_wind_mps=gust_speed,
        precipitation_rate_mm_h=float(state.precipitation_rate_mm_h),
        visibility_m=float(state.visibility_m),
        smoke_fraction=float(state.smoke_fraction),
        kinematic_result=kinematic,
    )


@dataclass(frozen=True)
class RainResponse:
    airspeed_loss_at_limit: float = 0.10
    extra_power_at_limit: float = 0.10

    def __post_init__(self):
        if not (
            math.isfinite(self.airspeed_loss_at_limit) and 0 <= self.airspeed_loss_at_limit < 1
        ):
            raise ValueError("Rain airspeed loss must be a fraction in [0, 1)")
        if not (math.isfinite(self.extra_power_at_limit) and self.extra_power_at_limit >= 0):
            raise ValueError("Rain power increment must be finite and nonnegative")


@njit(cache=True)
def effective_airspeed(dry_airspeed, rain_mm_h, rain_limit_mm_h, loss_at_limit):
    return dry_airspeed * (1.0 - loss_at_limit * min(rain_mm_h / rain_limit_mm_h, 1.0))
