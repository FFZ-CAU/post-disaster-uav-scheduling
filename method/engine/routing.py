"""Find a time-dependent path across the terrain grid."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numba import njit
from physics import effective_airspeed

Point = tuple[int, int]


@njit(cache=True)
def _field_at(
    field: np.ndarray,
    valid_times_s: np.ndarray,
    mission_time_s: float,
    row: int,
    column: int,
) -> float:
    time_s = max(0.0, mission_time_s)
    if time_s <= valid_times_s[0]:
        return field[0, row, column]
    if time_s >= valid_times_s[-1]:
        return field[-1, row, column]
    upper = int(np.searchsorted(valid_times_s, time_s, side="right"))
    lower = upper - 1
    alpha = (time_s - valid_times_s[lower]) / (valid_times_s[upper] - valid_times_s[lower])
    return (1.0 - alpha) * field[lower, row, column] + alpha * field[upper, row, column]


@njit(cache=True)
def _stronger_endpoint_vector(
    u_field: np.ndarray,
    v_field: np.ndarray,
    valid_times_s: np.ndarray,
    mission_time_s: float,
    first_row: int,
    first_column: int,
    second_row: int,
    second_column: int,
) -> tuple[float, float]:
    first_u = _field_at(u_field, valid_times_s, mission_time_s, first_row, first_column)
    first_v = _field_at(v_field, valid_times_s, mission_time_s, first_row, first_column)
    second_u = _field_at(u_field, valid_times_s, mission_time_s, second_row, second_column)
    second_v = _field_at(v_field, valid_times_s, mission_time_s, second_row, second_column)
    if first_u * first_u + first_v * first_v >= second_u * second_u + second_v * second_v:
        return first_u, first_v
    return second_u, second_v


@njit(cache=True)
def _coupled_duration_s(
    displacement_x_m: float,
    displacement_y_m: float,
    terrain_delta_m: float,
    wind_x_mps: float,
    wind_y_mps: float,
    horizontal_airspeed_mps: float,
    maximum_climb_rate_mps: float,
    maximum_descent_rate_mps: float,
    minimum_usable_ground_speed_mps: float,
    maximum_track_hold_crosswind_mps: float,
) -> float:
    distance_m = math.hypot(displacement_x_m, displacement_y_m)
    if distance_m <= 0.0:
        return 0.0 if terrain_delta_m == 0.0 else math.inf
    track_x = displacement_x_m / distance_m
    track_y = displacement_y_m / distance_m
    wind_along = wind_x_mps * track_x + wind_y_mps * track_y
    cross_x = wind_x_mps - wind_along * track_x
    cross_y = wind_y_mps - wind_along * track_y
    crosswind = math.hypot(cross_x, cross_y)
    if crosswind >= horizontal_airspeed_mps or crosswind > maximum_track_hold_crosswind_mps:
        return math.inf
    vertical_limit = maximum_climb_rate_mps if terrain_delta_m >= 0.0 else maximum_descent_rate_mps
    coefficient_a = (distance_m / horizontal_airspeed_mps) ** 2 + (
        terrain_delta_m / vertical_limit
    ) ** 2
    coefficient_b = -2.0 * distance_m * wind_along / (horizontal_airspeed_mps**2)
    coefficient_c = (wind_x_mps * wind_x_mps + wind_y_mps * wind_y_mps) / (
        horizontal_airspeed_mps**2
    ) - 1.0
    discriminant = coefficient_b * coefficient_b - 4.0 * coefficient_a * coefficient_c
    if coefficient_a <= 0.0 or discriminant < -1e-12:
        return math.inf
    root_term = math.sqrt(max(discriminant, 0.0))
    inverse_time_first = (-coefficient_b - root_term) / (2.0 * coefficient_a)
    inverse_time_second = (-coefficient_b + root_term) / (2.0 * coefficient_a)
    inverse_time = max(inverse_time_first, inverse_time_second)
    if inverse_time <= 1e-12:
        return math.inf
    travel_time_s = 1.0 / inverse_time
    ground_speed_mps = distance_m * inverse_time
    if ground_speed_mps < minimum_usable_ground_speed_mps - 1e-9:
        return math.inf
    required_along_airspeed = distance_m * inverse_time - wind_along
    required_horizontal_airspeed = math.hypot(required_along_airspeed, crosswind)
    required_vertical_speed = terrain_delta_m * inverse_time
    envelope_usage = (required_horizontal_airspeed / horizontal_airspeed_mps) ** 2 + (
        required_vertical_speed / vertical_limit
    ) ** 2
    if envelope_usage > 1.0 + 1e-9:
        return math.inf
    return travel_time_s


@dataclass(frozen=True)
class FastRouteResult:
    feasible: bool
    path: tuple[Point, ...]
    travel_time_s: float
    expanded_node_count: int


def weather_arrays(evaluator):
    fields = evaluator.fields
    return (
        np.ascontiguousarray(evaluator.terrain, dtype=np.float64),
        np.ascontiguousarray(fields["wind_u_route_height_mps"], dtype=np.float64),
        np.ascontiguousarray(fields["wind_v_route_height_mps"], dtype=np.float64),
        np.ascontiguousarray(fields["gust_u_route_height_mps"], dtype=np.float64),
        np.ascontiguousarray(fields["gust_v_route_height_mps"], dtype=np.float64),
        np.ascontiguousarray(fields["precipitation_rate_mm_h"], dtype=np.float64),
        np.ascontiguousarray(fields["visibility_m"], dtype=np.float64),
        np.ascontiguousarray(fields["smoke_fraction"], dtype=np.float64),
        np.ascontiguousarray(evaluator.valid_times_s, dtype=np.float64),
    )


@njit(cache=True)
def _weather_duration_at(
    terrain: np.ndarray,
    sustained_u: np.ndarray,
    sustained_v: np.ndarray,
    gust_u: np.ndarray,
    gust_v: np.ndarray,
    precipitation: np.ndarray,
    visibility: np.ndarray,
    smoke: np.ndarray,
    valid_times_s: np.ndarray,
    spacing_row_m: float,
    spacing_column_m: float,
    first_row: int,
    first_column: int,
    second_row: int,
    second_column: int,
    sample_time_s: float,
    horizontal_airspeed_mps: float,
    maximum_climb_rate_mps: float,
    maximum_descent_rate_mps: float,
    minimum_usable_ground_speed_mps: float,
    maximum_track_hold_crosswind_mps: float,
    maximum_sustained_wind_mps: float,
    maximum_gust_wind_mps: float,
    maximum_precipitation_rate_mm_h: float,
    minimum_visibility_m: float,
    maximum_smoke_fraction: float,
    rain_speed_loss_at_limit: float,
) -> float:
    row_delta = second_row - first_row
    column_delta = second_column - first_column
    displacement_x_m = column_delta * spacing_column_m
    displacement_y_m = -row_delta * spacing_row_m
    terrain_delta_m = terrain[second_row, second_column] - terrain[first_row, first_column]
    sustained_x, sustained_y = _stronger_endpoint_vector(
        sustained_u,
        sustained_v,
        valid_times_s,
        sample_time_s,
        first_row,
        first_column,
        second_row,
        second_column,
    )
    gust_x, gust_y = _stronger_endpoint_vector(
        gust_u,
        gust_v,
        valid_times_s,
        sample_time_s,
        first_row,
        first_column,
        second_row,
        second_column,
    )
    if math.hypot(sustained_x, sustained_y) > maximum_sustained_wind_mps:
        return math.inf
    if math.hypot(gust_x, gust_y) > maximum_gust_wind_mps:
        return math.inf
    precipitation_rate = max(
        _field_at(
            precipitation,
            valid_times_s,
            sample_time_s,
            first_row,
            first_column,
        ),
        _field_at(
            precipitation,
            valid_times_s,
            sample_time_s,
            second_row,
            second_column,
        ),
    )
    if precipitation_rate > maximum_precipitation_rate_mm_h:
        return math.inf
    visibility_value = min(
        _field_at(
            visibility,
            valid_times_s,
            sample_time_s,
            first_row,
            first_column,
        ),
        _field_at(
            visibility,
            valid_times_s,
            sample_time_s,
            second_row,
            second_column,
        ),
    )
    if visibility_value < minimum_visibility_m:
        return math.inf
    smoke_value = max(
        _field_at(
            smoke,
            valid_times_s,
            sample_time_s,
            first_row,
            first_column,
        ),
        _field_at(
            smoke,
            valid_times_s,
            sample_time_s,
            second_row,
            second_column,
        ),
    )
    if smoke_value > maximum_smoke_fraction:
        return math.inf
    available_airspeed_mps = effective_airspeed(
        horizontal_airspeed_mps,
        precipitation_rate,
        maximum_precipitation_rate_mm_h,
        rain_speed_loss_at_limit,
    )
    gust_duration_s = _coupled_duration_s(
        displacement_x_m,
        displacement_y_m,
        terrain_delta_m,
        gust_x,
        gust_y,
        available_airspeed_mps,
        maximum_climb_rate_mps,
        maximum_descent_rate_mps,
        minimum_usable_ground_speed_mps,
        maximum_track_hold_crosswind_mps,
    )
    if not math.isfinite(gust_duration_s):
        return math.inf
    duration_s = _coupled_duration_s(
        displacement_x_m,
        displacement_y_m,
        terrain_delta_m,
        sustained_x,
        sustained_y,
        available_airspeed_mps,
        maximum_climb_rate_mps,
        maximum_descent_rate_mps,
        minimum_usable_ground_speed_mps,
        maximum_track_hold_crosswind_mps,
    )
    if not math.isfinite(duration_s):
        return math.inf
    return duration_s


@njit(cache=True)
def _edge_duration_s(
    terrain: np.ndarray,
    sustained_u: np.ndarray,
    sustained_v: np.ndarray,
    gust_u: np.ndarray,
    gust_v: np.ndarray,
    precipitation: np.ndarray,
    visibility: np.ndarray,
    smoke: np.ndarray,
    valid_times_s: np.ndarray,
    spacing_row_m: float,
    spacing_column_m: float,
    first_row: int,
    first_column: int,
    second_row: int,
    second_column: int,
    departure_time_s: float,
    horizontal_airspeed_mps: float,
    maximum_climb_rate_mps: float,
    maximum_descent_rate_mps: float,
    minimum_usable_ground_speed_mps: float,
    maximum_track_hold_crosswind_mps: float,
    maximum_sustained_wind_mps: float,
    maximum_gust_wind_mps: float,
    maximum_precipitation_rate_mm_h: float,
    minimum_visibility_m: float,
    maximum_smoke_fraction: float,
    rain_speed_loss_at_limit: float,
) -> float:
    if departure_time_s < valid_times_s[0] or departure_time_s > valid_times_s[-1]:
        return math.inf
    args = (
        horizontal_airspeed_mps,
        maximum_climb_rate_mps,
        maximum_descent_rate_mps,
        minimum_usable_ground_speed_mps,
        maximum_track_hold_crosswind_mps,
        maximum_sustained_wind_mps,
        maximum_gust_wind_mps,
        maximum_precipitation_rate_mm_h,
        minimum_visibility_m,
        maximum_smoke_fraction,
        rain_speed_loss_at_limit,
    )
    grid = (
        terrain,
        sustained_u,
        sustained_v,
        gust_u,
        gust_v,
        precipitation,
        visibility,
        smoke,
        valid_times_s,
        spacing_row_m,
        spacing_column_m,
        first_row,
        first_column,
        second_row,
        second_column,
    )
    duration = (
        math.hypot(
            (second_row - first_row) * spacing_row_m,
            (second_column - first_column) * spacing_column_m,
        )
        / horizontal_airspeed_mps
    )
    for _ in range(3):
        duration = _weather_duration_at(*grid, departure_time_s + 0.5 * duration, *args)
        if not math.isfinite(duration):
            return math.inf
    arrival = departure_time_s + duration
    if arrival > valid_times_s[-1]:
        return math.inf
    for sample_time in (departure_time_s, arrival):
        if not math.isfinite(_weather_duration_at(*grid, sample_time, *args)):
            return math.inf
    first_knot = np.searchsorted(valid_times_s, departure_time_s, side="right")
    for knot in range(first_knot, len(valid_times_s)):
        sample_time = valid_times_s[knot]
        if sample_time >= arrival:
            break
        if not math.isfinite(_weather_duration_at(*grid, sample_time, *args)):
            return math.inf
    return duration


@njit(cache=True)
def _a_star(
    terrain: np.ndarray,
    sustained_u: np.ndarray,
    sustained_v: np.ndarray,
    gust_u: np.ndarray,
    gust_v: np.ndarray,
    precipitation: np.ndarray,
    visibility: np.ndarray,
    smoke: np.ndarray,
    valid_times_s: np.ndarray,
    spacing_row_m: float,
    spacing_column_m: float,
    source_row: int,
    source_column: int,
    target_row: int,
    target_column: int,
    departure_time_s: float,
    horizontal_airspeed_mps: float,
    maximum_climb_rate_mps: float,
    maximum_descent_rate_mps: float,
    minimum_usable_ground_speed_mps: float,
    maximum_track_hold_crosswind_mps: float,
    maximum_sustained_wind_mps: float,
    maximum_gust_wind_mps: float,
    maximum_precipitation_rate_mm_h: float,
    minimum_visibility_m: float,
    maximum_smoke_fraction: float,
    rain_speed_loss_at_limit: float,
) -> tuple[np.ndarray, float, int]:
    row_count, column_count = terrain.shape
    node_count = row_count * column_count
    source_index = source_row * column_count + source_column
    target_index = target_row * column_count + target_column
    best_arrival = np.full(node_count, math.inf, dtype=np.float64)
    predecessor = np.full(node_count, -1, dtype=np.int64)
    best_arrival[source_index] = departure_time_s
    maximum_ground_speed_mps = horizontal_airspeed_mps + maximum_sustained_wind_mps

    initial_row_distance = (target_row - source_row) * spacing_row_m
    initial_column_distance = (target_column - source_column) * spacing_column_m
    initial_heuristic = (
        math.hypot(initial_row_distance, initial_column_distance) / maximum_ground_speed_mps
    )
    heap = [(departure_time_s + initial_heuristic, departure_time_s, source_index)]
    expanded_node_count = 0
    tolerance = 1e-9

    while heap:
        _, arrival_time_s, current_index = heapq.heappop(heap)
        if arrival_time_s > best_arrival[current_index] + tolerance:
            continue
        expanded_node_count += 1
        if current_index == target_index:
            break
        current_row = current_index // column_count
        current_column = current_index - current_row * column_count
        for row_delta in range(-1, 2):
            for column_delta in range(-1, 2):
                if row_delta == 0 and column_delta == 0:
                    continue
                neighbour_row = current_row + row_delta
                neighbour_column = current_column + column_delta
                if (
                    neighbour_row < 0
                    or neighbour_row >= row_count
                    or neighbour_column < 0
                    or neighbour_column >= column_count
                ):
                    continue
                duration_s = _edge_duration_s(
                    terrain,
                    sustained_u,
                    sustained_v,
                    gust_u,
                    gust_v,
                    precipitation,
                    visibility,
                    smoke,
                    valid_times_s,
                    spacing_row_m,
                    spacing_column_m,
                    current_row,
                    current_column,
                    neighbour_row,
                    neighbour_column,
                    arrival_time_s,
                    horizontal_airspeed_mps,
                    maximum_climb_rate_mps,
                    maximum_descent_rate_mps,
                    minimum_usable_ground_speed_mps,
                    maximum_track_hold_crosswind_mps,
                    maximum_sustained_wind_mps,
                    maximum_gust_wind_mps,
                    maximum_precipitation_rate_mm_h,
                    minimum_visibility_m,
                    maximum_smoke_fraction,
                    rain_speed_loss_at_limit,
                )
                if not math.isfinite(duration_s):
                    continue
                neighbour_index = neighbour_row * column_count + neighbour_column
                candidate_arrival_s = arrival_time_s + duration_s
                if candidate_arrival_s >= best_arrival[neighbour_index] - tolerance:
                    continue
                best_arrival[neighbour_index] = candidate_arrival_s
                predecessor[neighbour_index] = current_index
                row_distance = (target_row - neighbour_row) * spacing_row_m
                column_distance = (target_column - neighbour_column) * spacing_column_m
                heuristic_s = math.hypot(row_distance, column_distance) / maximum_ground_speed_mps
                heapq.heappush(
                    heap,
                    (
                        candidate_arrival_s + heuristic_s,
                        candidate_arrival_s,
                        neighbour_index,
                    ),
                )
    return predecessor, best_arrival[target_index], expanded_node_count


class RainAwareTerrainRouter:
    def __init__(self, evaluator: object) -> None:
        self.evaluator = evaluator
        self.arrays = weather_arrays(evaluator)

    def route(
        self,
        start: Sequence[int],
        goal: Sequence[int],
        departure_time_s: float,
    ) -> FastRouteResult:
        source = (int(start[0]), int(start[1]))
        target = (int(goal[0]), int(goal[1]))
        if source == target:
            return FastRouteResult(True, (source,), 0.0, 0)
        performance = self.evaluator.performance
        operating = self.evaluator.operating
        predecessor, arrival_time_s, expanded_node_count = _a_star(
            *self.arrays,
            float(self.evaluator.spacing_m[0]),
            float(self.evaluator.spacing_m[1]),
            source[0],
            source[1],
            target[0],
            target[1],
            float(departure_time_s),
            float(performance.horizontal_airspeed_mps),
            float(performance.maximum_climb_rate_mps),
            float(performance.maximum_descent_rate_mps),
            float(performance.minimum_usable_ground_speed_mps),
            float(performance.maximum_track_hold_crosswind_mps),
            float(operating.maximum_sustained_wind_mps),
            float(operating.maximum_gust_wind_mps),
            float(operating.maximum_precipitation_rate_mm_h),
            float(operating.minimum_visibility_m),
            float(operating.maximum_smoke_fraction),
            self.evaluator.response.airspeed_loss_at_limit,
        )
        if not math.isfinite(float(arrival_time_s)):
            return FastRouteResult(False, (), math.inf, int(expanded_node_count))
        column_count = int(self.evaluator.grid_shape[1])
        source_index = source[0] * column_count + source[1]
        current_index = target[0] * column_count + target[1]
        reversed_path: list[Point] = []
        while True:
            row = current_index // column_count
            column = current_index - row * column_count
            reversed_path.append((int(row), int(column)))
            if current_index == source_index:
                break
            current_index = int(predecessor[current_index])
            if current_index < 0:
                raise RuntimeError("Compiled A* predecessor chain is incomplete")
        reversed_path.reverse()
        return FastRouteResult(
            True,
            tuple(reversed_path),
            float(arrival_time_s - departure_time_s),
            int(expanded_node_count),
        )
