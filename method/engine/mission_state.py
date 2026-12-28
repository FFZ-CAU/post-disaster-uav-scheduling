"""Track service, flight limits and the earliest feasible return to base."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum
from typing import Protocol

Point = tuple[int, int]


def _finite_nonnegative(name: str, value: float) -> float:
    converted = float(value)
    if not math.isfinite(converted) or converted < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return converted


@dataclass(frozen=True)
class MissionContract:
    horizon_s: float = 6.0 * 60.0 * 60.0
    service_time_s: float = 2.0 * 60.0
    turnaround_time_s: float = 5.0 * 60.0
    maximum_sortie_duration_s: float = 40.0 * 60.0
    base_separation_s: float = 30.0
    maximum_sortie_energy_j: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "horizon_s",
            "service_time_s",
            "turnaround_time_s",
            "maximum_sortie_duration_s",
            "base_separation_s",
        ):
            value = _finite_nonnegative(name, getattr(self, name))
            if name in {"horizon_s", "maximum_sortie_duration_s"} and value == 0.0:
                raise ValueError(f"{name} must be positive")
        if self.maximum_sortie_energy_j is not None:
            energy = _finite_nonnegative("maximum_sortie_energy_j", self.maximum_sortie_energy_j)
            if energy == 0.0:
                raise ValueError("maximum_sortie_energy_j must be positive when set")


@dataclass(frozen=True)
class BaseState:
    point: Point
    elevation_m: float = 0.0
    slope_deg: float = 0.0

    def __post_init__(self) -> None:
        if len(self.point) != 2:
            raise ValueError("Base point must contain row and column")
        if not math.isfinite(float(self.elevation_m)):
            raise ValueError("Base elevation must be finite")
        slope = float(self.slope_deg)
        if not math.isfinite(slope) or slope < 0.0:
            raise ValueError("Base slope must be finite and nonnegative")


@dataclass(frozen=True)
class TargetState:
    target_id: str
    point: Point
    elevation_m: float = 0.0
    slope_deg: float = 0.0
    local_relief_m: float = 0.0

    def __post_init__(self) -> None:
        if not self.target_id:
            raise ValueError("Target identifier cannot be empty")
        if len(self.point) != 2:
            raise ValueError("Target point must contain row and column")
        for name in ("elevation_m", "slope_deg", "local_relief_m"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"Target {name} must be finite")
            if name != "elevation_m" and value < 0.0:
                raise ValueError(f"Target {name} must be nonnegative")


@dataclass(frozen=True)
class UavState:
    uav_id: str
    point: Point
    available_time_s: float = 0.0
    at_base: bool = True
    sortie_start_time_s: float | None = None
    sortie_energy_j: float = 0.0
    sortie_target_count: int = 0
    completed_sortie_count: int = 0

    def __post_init__(self) -> None:
        if not self.uav_id:
            raise ValueError("UAV identifier cannot be empty")
        if len(self.point) != 2:
            raise ValueError("UAV point must contain row and column")
        _finite_nonnegative("available_time_s", self.available_time_s)
        _finite_nonnegative("sortie_energy_j", self.sortie_energy_j)
        if self.sortie_target_count < 0 or self.completed_sortie_count < 0:
            raise ValueError("Sortie counts must be nonnegative")
        if self.at_base:
            if self.sortie_start_time_s is not None:
                raise ValueError("A UAV at base cannot have an open sortie")
            if self.sortie_energy_j != 0.0 or self.sortie_target_count != 0:
                raise ValueError("A UAV at base must have reset sortie state")
        else:
            if self.sortie_start_time_s is None:
                raise ValueError("A UAV away from base must have an open sortie")
            start = _finite_nonnegative("sortie_start_time_s", self.sortie_start_time_s)
            if start > self.available_time_s + 1e-9:
                raise ValueError("Sortie start cannot be later than UAV availability")


@dataclass(frozen=True)
class LegEstimate:
    departure_time_s: float
    arrival_time_s: float
    travel_time_s: float
    energy_j: float
    holding_energy_j: float = 0.0
    path: tuple[Point, ...] = ()
    temporal_features: tuple[tuple[float, ...], ...] = ()

    def __post_init__(self) -> None:
        departure = _finite_nonnegative("departure_time_s", self.departure_time_s)
        arrival = _finite_nonnegative("arrival_time_s", self.arrival_time_s)
        travel = _finite_nonnegative("travel_time_s", self.travel_time_s)
        _finite_nonnegative("energy_j", self.energy_j)
        _finite_nonnegative("holding_energy_j", self.holding_energy_j)
        if arrival + 1e-9 < departure:
            raise ValueError("Leg arrival cannot precede departure")
        if not math.isclose(arrival - departure, travel, rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError("Leg travel time must equal arrival minus departure")

    @property
    def total_energy_j(self) -> float:
        return float(self.energy_j + self.holding_energy_j)


@dataclass(frozen=True)
class TemporalEdgeSample:
    departure_time_s: float
    feasible: bool
    travel_time_s: float | None
    energy_j: float | None
    maximum_sustained_wind_mps: float | None = None
    maximum_gust_wind_mps: float | None = None
    maximum_precipitation_rate_mm_h: float | None = None
    minimum_visibility_m: float | None = None
    minimum_air_density_kg_m3: float | None = None
    minimum_ground_speed_mps: float | None = None

    def __post_init__(self) -> None:
        _finite_nonnegative("departure_time_s", self.departure_time_s)
        for name in ("travel_time_s", "energy_j"):
            value = getattr(self, name)
            if self.feasible and value is None:
                raise ValueError(f"Feasible temporal edge requires {name}")
            if value is not None:
                _finite_nonnegative(name, value)


class PhysicalRouter(Protocol):
    def earliest_safe_leg(
        self,
        start: Point,
        goal: Point,
        *,
        earliest_departure_s: float,
        latest_arrival_s: float,
    ) -> LegEstimate | None:
        pass


class ActionKind(str, Enum):
    VISIT = "visit"
    RETURN = "return"


@dataclass(frozen=True)
class PlanningAction:
    kind: ActionKind
    uav_id: str
    target_id: str | None = None

    def __post_init__(self) -> None:
        if not self.uav_id:
            raise ValueError("Action UAV identifier cannot be empty")
        if self.kind is ActionKind.VISIT and not self.target_id:
            raise ValueError("Visit action requires a target")
        if self.kind is ActionKind.RETURN and self.target_id is not None:
            raise ValueError("Return action cannot contain a target")

    @property
    def action_id(self) -> str:
        if self.kind is ActionKind.VISIT:
            return f"visit:{self.uav_id}:{self.target_id}"
        return f"return:{self.uav_id}"


@dataclass(frozen=True)
class ActionEvaluation:
    action: PlanningAction
    feasible: bool
    reason: str
    leg: LegEstimate | None = None
    return_probe: LegEstimate | None = None
    target_completion_time_s: float | None = None
    predicted_sortie_end_time_s: float | None = None

    def __post_init__(self) -> None:
        if self.feasible and self.leg is None:
            raise ValueError("Feasible action requires a physical leg")
        if self.feasible and self.reason != "feasible":
            raise ValueError("Feasible action must use the canonical reason")
        if not self.feasible and self.reason == "feasible":
            raise ValueError("Infeasible action requires a mask reason")


@dataclass(frozen=True)
class PlannerState:
    contract: MissionContract
    base: BaseState
    uavs: tuple[UavState, ...]
    remaining_targets: tuple[TargetState, ...]
    completion_times_s: tuple[tuple[str, float], ...] = ()
    total_energy_j: float = 0.0
    decision_count: int = 0
    base_operation_times_s: tuple[float, ...] = ()
    last_base_operation_time_s: float | None = None

    def __post_init__(self) -> None:
        if not self.uavs:
            raise ValueError("Planner state requires at least one UAV")
        uav_ids = [uav.uav_id for uav in self.uavs]
        if len(uav_ids) != len(set(uav_ids)):
            raise ValueError("UAV identifiers must be unique")
        target_ids = [target.target_id for target in self.remaining_targets]
        completed_ids = [target_id for target_id, _ in self.completion_times_s]
        if len(target_ids) != len(set(target_ids)):
            raise ValueError("Remaining target identifiers must be unique")
        if len(completed_ids) != len(set(completed_ids)):
            raise ValueError("Completed target identifiers must be unique")
        if set(target_ids) & set(completed_ids):
            raise ValueError("A target cannot be both remaining and completed")
        for _, completion_time_s in self.completion_times_s:
            _finite_nonnegative("target completion time", completion_time_s)
        _finite_nonnegative("total_energy_j", self.total_energy_j)
        if self.decision_count < 0:
            raise ValueError("Decision count must be nonnegative")
        operation_times = [float(value) for value in self.base_operation_times_s]
        if self.last_base_operation_time_s is not None:
            operation_times.append(float(self.last_base_operation_time_s))
        for value in operation_times:
            _finite_nonnegative("base operation time", value)
        normalized_operation_times = tuple(sorted(set(operation_times)))
        object.__setattr__(
            self,
            "base_operation_times_s",
            normalized_operation_times,
        )
        object.__setattr__(
            self,
            "last_base_operation_time_s",
            (normalized_operation_times[-1] if normalized_operation_times else None),
        )
        for uav in self.uavs:
            if uav.at_base and uav.point != self.base.point:
                raise ValueError("A UAV marked at base must occupy the base point")

    @property
    def terminal(self) -> bool:
        return not self.remaining_targets and all(uav.at_base for uav in self.uavs)


EPSILON = 1e-9


def _decision_uav_groups(state: PlannerState) -> tuple[tuple[UavState, ...], ...]:
    pool = (
        state.uavs
        if state.remaining_targets
        else tuple(uav for uav in state.uavs if not uav.at_base)
    )
    groups = []
    for event_time_s in sorted({uav.available_time_s for uav in pool}):
        groups.append(
            tuple(uav for uav in pool if abs(uav.available_time_s - event_time_s) <= EPSILON)
        )
    return tuple(groups)


def _sortie_start(uav: UavState, leg: LegEstimate) -> float:
    if uav.at_base:
        return float(leg.departure_time_s)
    assert uav.sortie_start_time_s is not None
    return float(uav.sortie_start_time_s)


def _energy_is_feasible(
    state: PlannerState,
    uav: UavState,
    *legs: LegEstimate,
) -> bool:
    limit = state.contract.maximum_sortie_energy_j
    if limit is None:
        return True
    energy = float(uav.sortie_energy_j + sum(leg.total_energy_j for leg in legs))
    return energy <= limit + EPSILON


def _base_departure_time(state: PlannerState, uav: UavState) -> float:
    earliest = float(uav.available_time_s)
    if uav.at_base:
        earliest = _earliest_base_operation_time(state, earliest)
    return earliest


def _earliest_base_operation_time(
    state: PlannerState,
    earliest_time_s: float,
    *,
    additional_operation_times_s: tuple[float, ...] = (),
) -> float:

    separation_s = float(state.contract.base_separation_s)
    candidate = float(earliest_time_s)
    if separation_s <= EPSILON:
        return candidate
    operation_times = sorted((*state.base_operation_times_s, *additional_operation_times_s))
    for operation_time_s in operation_times:
        if abs(candidate - operation_time_s) + EPSILON < separation_s:
            candidate = operation_time_s + separation_s
    return candidate


def _safe_return_leg(
    state: PlannerState,
    router: PhysicalRouter,
    start,
    earliest_departure_s: float,
    additional_operation_times_s: tuple[float, ...] = (),
) -> LegEstimate | None:
    original_earliest = float(earliest_departure_s)
    earliest = original_earliest
    operation_times = tuple(sorted((*state.base_operation_times_s, *additional_operation_times_s)))
    separation_s = float(state.contract.base_separation_s)
    for _ in range(max(4, len(operation_times) + 2)):
        leg = router.earliest_safe_leg(
            start,
            state.base.point,
            earliest_departure_s=earliest,
            latest_arrival_s=state.contract.horizon_s,
        )
        if leg is None:
            return leg
        conflicting_operation = next(
            (
                operation_time_s
                for operation_time_s in operation_times
                if abs(leg.arrival_time_s - operation_time_s) + EPSILON < separation_s
            ),
            None,
        )
        if conflicting_operation is None:
            deferred_wait_s = max(0.0, earliest - original_earliest)
            holding_power_w = float(getattr(router, "off_base_holding_power_w", 0.0))
            if deferred_wait_s > 0.0 and holding_power_w > 0.0:
                leg = replace(
                    leg,
                    holding_energy_j=(leg.holding_energy_j + deferred_wait_s * holding_power_w),
                )
            return leg
        earliest += conflicting_operation + separation_s - leg.arrival_time_s
    return None


def _safe_outbound_leg(
    state: PlannerState,
    router: PhysicalRouter,
    uav: UavState,
    target: TargetState,
) -> LegEstimate | None:
    earliest = _base_departure_time(state, uav)
    for _ in range(len(state.base_operation_times_s) + 2):
        leg = router.earliest_safe_leg(
            uav.point,
            target.point,
            earliest_departure_s=earliest,
            latest_arrival_s=state.contract.horizon_s,
        )
        if leg is None or not uav.at_base:
            return leg
        slot = _earliest_base_operation_time(state, leg.departure_time_s)
        if slot <= leg.departure_time_s + EPSILON:
            return leg
        earliest = slot
        if earliest > state.contract.horizon_s:
            return None
    return None


def _evaluate_visit(
    state: PlannerState,
    router: PhysicalRouter,
    uav: UavState,
    target: TargetState,
) -> ActionEvaluation:
    action = PlanningAction(ActionKind.VISIT, uav.uav_id, target.target_id)
    leg = _safe_outbound_leg(state, router, uav, target)
    if leg is None:
        return ActionEvaluation(action, False, "no_safe_outbound_leg")

    completion_time_s = float(leg.arrival_time_s + state.contract.service_time_s)
    if completion_time_s > state.contract.horizon_s + EPSILON:
        return ActionEvaluation(action, False, "service_exceeds_horizon", leg=leg)

    return_probe = _safe_return_leg(
        state,
        router,
        target.point,
        completion_time_s,
        additional_operation_times_s=((float(leg.departure_time_s),) if uav.at_base else ()),
    )
    if return_probe is None:
        return ActionEvaluation(
            action,
            False,
            "no_safe_return",
            leg=leg,
            target_completion_time_s=completion_time_s,
        )

    sortie_start_time_s = _sortie_start(uav, leg)
    sortie_end_time_s = float(return_probe.arrival_time_s)
    if sortie_end_time_s - sortie_start_time_s > state.contract.maximum_sortie_duration_s + EPSILON:
        return ActionEvaluation(
            action,
            False,
            "sortie_duration_exceeded",
            leg=leg,
            return_probe=return_probe,
            target_completion_time_s=completion_time_s,
            predicted_sortie_end_time_s=sortie_end_time_s,
        )
    if not _energy_is_feasible(state, uav, leg, return_probe):
        return ActionEvaluation(
            action,
            False,
            "sortie_energy_exceeded",
            leg=leg,
            return_probe=return_probe,
            target_completion_time_s=completion_time_s,
            predicted_sortie_end_time_s=sortie_end_time_s,
        )
    return ActionEvaluation(
        action,
        True,
        "feasible",
        leg=leg,
        return_probe=return_probe,
        target_completion_time_s=completion_time_s,
        predicted_sortie_end_time_s=sortie_end_time_s,
    )


def _lookup_uav(state: PlannerState, uav_id: str) -> tuple[int, UavState]:
    for index, uav in enumerate(state.uavs):
        if uav.uav_id == uav_id:
            return index, uav
    raise KeyError(f"Unknown UAV: {uav_id}")


def _lookup_target(state: PlannerState, target_id: str) -> TargetState:
    for target in state.remaining_targets:
        if target.target_id == target_id:
            return target
    raise KeyError(f"Unknown or completed target: {target_id}")


def apply_action(
    state: PlannerState,
    evaluation: ActionEvaluation,
) -> PlannerState:

    if not evaluation.feasible or evaluation.leg is None:
        raise ValueError("Only a feasible evaluated action can be applied")
    uav_index, uav = _lookup_uav(state, evaluation.action.uav_id)
    eligible_ids = {
        item.uav_id
        for item in (
            state.uavs
            if state.remaining_targets
            else tuple(candidate for candidate in state.uavs if not candidate.at_base)
        )
    }
    if uav.uav_id not in eligible_ids:
        raise ValueError("Action does not belong to the current planning pool")

    updated_uavs = list(state.uavs)
    leg = evaluation.leg
    operation_time = (
        leg.arrival_time_s
        if evaluation.action.kind is ActionKind.RETURN
        else leg.departure_time_s
        if uav.at_base
        else None
    )
    if operation_time is not None and (
        _earliest_base_operation_time(state, operation_time) > operation_time + EPSILON
    ):
        raise ValueError("Evaluated action conflicts with a scheduled base operation")
    total_energy_j = float(state.total_energy_j + leg.total_energy_j)

    if evaluation.action.kind is ActionKind.VISIT:
        assert evaluation.action.target_id is not None
        target = _lookup_target(state, evaluation.action.target_id)
        if evaluation.target_completion_time_s is None:
            raise ValueError("Visit action has no target completion time")
        sortie_start_time_s = _sortie_start(uav, leg)
        updated_uavs[uav_index] = replace(
            uav,
            point=target.point,
            available_time_s=float(evaluation.target_completion_time_s),
            at_base=False,
            sortie_start_time_s=sortie_start_time_s,
            sortie_energy_j=float(uav.sortie_energy_j + leg.total_energy_j),
            sortie_target_count=uav.sortie_target_count + 1,
        )
        remaining_targets = tuple(
            item for item in state.remaining_targets if item.target_id != target.target_id
        )
        completion_times_s = state.completion_times_s + (
            (target.target_id, float(evaluation.target_completion_time_s)),
        )
        return PlannerState(
            contract=state.contract,
            base=state.base,
            uavs=tuple(updated_uavs),
            remaining_targets=remaining_targets,
            completion_times_s=completion_times_s,
            total_energy_j=total_energy_j,
            decision_count=state.decision_count + 1,
            base_operation_times_s=(
                tuple(sorted(state.base_operation_times_s + (float(leg.departure_time_s),)))
                if uav.at_base
                else state.base_operation_times_s
            ),
        )

    if evaluation.action.kind is ActionKind.RETURN:
        updated_uavs[uav_index] = UavState(
            uav_id=uav.uav_id,
            point=state.base.point,
            available_time_s=float(leg.arrival_time_s + state.contract.turnaround_time_s),
            at_base=True,
            completed_sortie_count=uav.completed_sortie_count + 1,
        )
        return PlannerState(
            contract=state.contract,
            base=state.base,
            uavs=tuple(updated_uavs),
            remaining_targets=state.remaining_targets,
            completion_times_s=state.completion_times_s,
            total_energy_j=total_energy_j,
            decision_count=state.decision_count + 1,
            base_operation_times_s=tuple(
                sorted(state.base_operation_times_s + (float(leg.arrival_time_s),))
            ),
        )

    raise ValueError(f"Unsupported action kind: {evaluation.action.kind}")


def dwell_safe(evaluator, point, start, end):
    if start < 0 or end < start or end > evaluator.valid_times_s[-1] + 1e-6:
        return False
    op = evaluator.operating
    times = [float(start), float(end)] + [
        float(t) for t in evaluator.valid_times_s if start < t < end
    ]
    for t in times:
        f = {k: evaluator._field_at(v, t, point) for k, v in evaluator.fields.items()}
        if (
            math.hypot(f["wind_u_route_height_mps"], f["wind_v_route_height_mps"])
            > op.maximum_sustained_wind_mps
            or math.hypot(f["gust_u_route_height_mps"], f["gust_v_route_height_mps"])
            > op.maximum_gust_wind_mps
            or f["precipitation_rate_mm_h"] > op.maximum_precipitation_rate_mm_h
            or f["visibility_m"] < op.minimum_visibility_m
            or f["smoke_fraction"] > op.maximum_smoke_fraction
        ):
            return False
    return True


def _visit_evaluation(state, router, uav, target):
    def checked(vehicle):
        value = _evaluate_visit(state, router, vehicle, target)
        if value.feasible:
            service_end = value.target_completion_time_s
            if not dwell_safe(
                router.evaluator, target.point, value.leg.arrival_time_s, service_end
            ):
                return replace(
                    value, feasible=False, reason="service_weather_exceeds_existing_limits"
                )
            # Holding starts at service completion, including a wait for the base to clear.
            if not dwell_safe(
                router.evaluator, target.point, service_end, value.return_probe.departure_time_s
            ):
                return replace(value, feasible=False, reason="unsafe_holding_for_return_slot")
        return value

    first = checked(uav)
    if first.feasible or not uav.at_base or first.reason == "no_safe_outbound_leg":
        return first
    for future in router.evaluator.valid_times_s:
        if future <= uav.available_time_s + 1e-6 or future >= state.contract.horizon_s:
            continue
        if hasattr(router, "check"):
            router.check()
        value = checked(replace(uav, available_time_s=float(future)))
        if value.feasible:
            return value
    return first
