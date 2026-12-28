"""Manage the fleet clock, reserved landings and initial greedy dispatch."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, replace

import mission_state as transition
import runtime
import scene
from mission_state import (
    ActionEvaluation,
    ActionKind,
    PlanningAction,
    _decision_uav_groups,
    apply_action,
)


class ReturnSlots:
    def __init__(self, legs=None):
        self.legs = {} if legs is None else legs

    def visit(self, state, router, uav, target):
        evaluator = router.evaluator
        speed_limit = (
            evaluator.performance.horizontal_airspeed_mps
            + evaluator.operating.maximum_sustained_wind_mps
        )
        row_m, col_m = evaluator.spacing_m

        def distance(start, end):
            return math.hypot((start[0] - end[0]) * row_m, (start[1] - end[1]) * col_m)

        elapsed = 0.0 if uav.at_base else uav.available_time_s - uav.sortie_start_time_s
        lower_bound = (
            elapsed
            + state.contract.service_time_s
            + (distance(uav.point, target.point) + distance(target.point, state.base.point))
            / speed_limit
        )
        if lower_bound > state.contract.maximum_sortie_duration_s + transition.EPSILON:
            action = PlanningAction(ActionKind.VISIT, uav.uav_id, target.target_id)
            return ActionEvaluation(action, False, "sortie_duration_lower_bound_exceeded")

        other_landings = tuple(
            leg.arrival_time_s for uid, leg in self.legs.items() if uid != uav.uav_id
        )
        protected = replace(
            state, base_operation_times_s=state.base_operation_times_s + other_landings
        )
        return transition._visit_evaluation(protected, router, uav, target)

    def land(self, uav):
        action = PlanningAction(ActionKind.RETURN, uav.uav_id)
        if uav.at_base:
            return ActionEvaluation(action, False, "already_at_base")
        leg = self.legs[uav.uav_id]
        return ActionEvaluation(
            action,
            True,
            "feasible",
            leg=leg,
            predicted_sortie_end_time_s=leg.arrival_time_s,
        )

    def commit(self, state, evaluation):
        uid = evaluation.action.uav_id
        legs = self.legs.copy()
        if evaluation.action.kind is ActionKind.VISIT:
            if evaluation.return_probe is None:
                raise ValueError("Visit has no certified return")
            legs[uid] = evaluation.return_probe
        elif legs.pop(uid) != evaluation.leg:
            raise ValueError("Landing differs from the protected return")

        after = apply_action(state, evaluation)
        if set(legs) != {uav.uav_id for uav in after.uavs if not uav.at_base}:
            raise ValueError("Open sorties and reserved returns differ")
        times = sorted(
            (*after.base_operation_times_s, *(leg.arrival_time_s for leg in legs.values()))
        )
        if any(
            right - left + transition.EPSILON < after.contract.base_separation_s
            for left, right in zip(times, times[1:])
        ):
            raise ValueError("Base operations overlap a reserved return")
        return after, ReturnSlots(legs)


class Clock:
    def __init__(self, started):
        self.wall = time.perf_counter()
        self.now = self.wall - started
        self.compute = [dict(kind="startup", from_s=0.0, to_s=self.now, wall_s=self.now)]
        self.waits = []

    def _spend(self, kind, end):
        elapsed = end - self.wall
        if elapsed > 0.0:
            self.compute.append(
                dict(kind=kind, from_s=self.now, to_s=self.now + elapsed, wall_s=elapsed)
            )
            self.now += elapsed
        self.wall = end
        return elapsed

    def begin(self):
        wall = time.perf_counter()
        self._spend("controller", wall)
        return wall

    def charge(self, kind, start_wall):
        if start_wall != self.wall:
            raise ValueError("Unbalanced timing operation")
        return self._spend(kind, time.perf_counter())

    def advance(self, t, kind):
        self.begin()
        if t > self.now:
            self.waits.append(dict(kind=kind, from_s=self.now, to_s=t, elapsed_s=t - self.now))
            self.now = t


def possible_departure(ev, base, start, end):
    knots = (start, end, *(float(t) for t in ev.valid_times_s if start < t < end))
    return any(scene.dwell_safe(ev, base, t, t) for t in knots)


def choose_action(state, done, slots, router, cfg, launch_close):
    speed = router.evaluator.performance.horizontal_airspeed_mps
    spacing = router.evaluator.spacing_m
    for group in _decision_uav_groups(state):
        fleet = tuple(u for u in group if u.uav_id not in done)
        if not fleet:
            continue
        ranked = []
        for u in fleet:
            for target in state.remaining_targets:
                distance = math.hypot(
                    (target.point[0] - u.point[0]) * spacing[0],
                    (target.point[1] - u.point[1]) * spacing[1],
                )
                estimate = (
                    u.available_time_s + distance / speed + state.contract.service_time_s,
                    distance,
                    target.target_id,
                    u.uav_id,
                )
                ranked.append((estimate, u, target))
        ranked.sort(key=lambda r: r[0])
        widths = cfg["expansion"] if any(u.at_base for u in fleet) else cfg["expansion"][:1]
        checked = 0
        for width in widths:
            upto = min(len(ranked), width * len(fleet))
            options = []
            for _, u, target in ranked[checked:upto]:
                candidate = slots.visit(state, router, u, target)
                if candidate.feasible and (
                    not u.at_base or candidate.leg.departure_time_s <= launch_close
                ):
                    options.append(candidate)
            if options:
                return min(
                    options,
                    key=lambda a: (
                        a.target_completion_time_s,
                        a.predicted_sortie_end_time_s,
                        a.action.action_id,
                    ),
                )
            if upto == len(ranked):
                break
            checked = upto
        landings = [slots.land(u) for u in fleet if not u.at_base]
        if landings:
            return min(landings, key=lambda a: (a.leg.arrival_time_s, a.action.action_id))
    return None


EPS = 1.0e-6


def launch_lanes(fleet, ready, opened, closed, separation, reserved):
    lanes = []
    cursor = opened - separation
    operations = sorted(reserved)
    for uav in sorted(fleet, key=lambda u: (ready[u.uav_id], u.uav_id)):
        takeoff = max(opened, ready[uav.uav_id], cursor + separation)
        for event in operations:
            if event - separation + EPS < takeoff < event + separation - EPS:
                takeoff = event + separation
        if takeoff > closed + EPS:
            break
        lanes.append((uav, takeoff))
        cursor = takeoff
    return tuple(lanes)


def greedy_wave(site, template, guarded, targets, dispatch, close, end, deadline, settings):
    state = replace(
        template.state,
        contract=replace(template.state.contract, horizon_s=end),
        remaining_targets=tuple(
            t for t in template.state.remaining_targets if t.target_id in targets
        ),
        uavs=tuple(replace(u, available_time_s=dispatch) for u in template.state.uavs),
    )
    constrained = replace(
        template, state=state, router=site.scene.SafeRouter(guarded, state.base.point)
    )
    router = runtime.QueryRouter(constrained, deadline)
    slots = site.ReturnSlots()
    done, sorties = set(), []
    flying = {u.uav_id: [] for u in state.uavs}
    stopped = False

    def commit(action):
        nonlocal state, slots
        state, slots = slots.commit(state, action)
        uid = action.action.uav_id
        flying[uid].append(asdict(action))
        if action.action.kind is ActionKind.RETURN:
            done.add(uid)
            events = flying.pop(uid)
            sorties.append(
                dict(
                    uav=uid,
                    events=events,
                    takeoff_s=events[0]["leg"]["departure_time_s"],
                    return_s=events[-1]["leg"]["arrival_time_s"],
                    targets=[e["action"]["target_id"] for e in events[:-1]],
                )
            )

    try:
        while not state.terminal and len(done) < len(state.uavs):
            router.check()
            action = site.choose_action(state, done, slots, router, settings, close)
            if action is None:
                break
            router.check()
            commit(action)
    except runtime.Deadline:
        stopped = True
    for uav in state.uavs:
        if uav.uav_id in slots.legs:
            commit(slots.land(uav))
    times = sorted(t for sortie in sorties for t in (sortie["takeoff_s"], sortie["return_s"]))
    if (
        any(flying.values())
        or slots.legs
        or any(b - a < state.contract.base_separation_s - 1.0e-6 for a, b in zip(times, times[1:]))
    ):
        raise ValueError("The greedy plan did not close its protected returns")
    return sorted(sorties, key=lambda sortie: sortie["takeoff_s"]), router.calls, stopped
