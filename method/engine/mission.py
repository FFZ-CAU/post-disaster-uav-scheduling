"""Replan as aircraft become ready and verify every sortie before launch."""

from __future__ import annotations

import os
import random
from dataclasses import replace
from datetime import datetime

import numpy as np
import runtime
from dispatch import launch_lanes
from runtime import OUTPUT as ROOT
from runtime import protect as enforce_online_inputs
from runtime import read, save
from runtime import start as STARTED
from windows import WeatherProfileProxy

EPS = 1.0e-6
PREFLIGHT_LEAD_S = 8.0
PUBLICATION_MARGIN_S = 1.0
CASE = os.environ["FLOOD_CASE"]


def load_scene():
    import dispatch as site

    random.seed(1)
    np.random.seed(1)
    scene = site.scene.load_scene(CASE)
    contract = scene.state.contract
    assert (
        len(scene.state.remaining_targets),
        len(scene.state.uavs),
        contract.maximum_sortie_duration_s,
        contract.horizon_s,
        contract.service_time_s,
        contract.base_separation_s,
        contract.turnaround_time_s,
    ) == (20, 4, 2400, 21600, 120, 30, 300)
    return site, scene


def itinerary(sortie):
    ready = sortie["takeoff_s"]
    route = []
    for event in sortie["events"]:
        leg = event["leg"]
        hold = leg["departure_time_s"] - ready
        if hold < -EPS:
            raise ValueError("Candidate starts a leg before the preceding service ends")
        route.append(
            dict(target=event["action"]["target_id"], path=leg["path"], hold_s=max(0.0, hold))
        )
        ready = event["target_completion_time_s"] or leg["arrival_time_s"]
    return route


def check_itinerary(site, scene, weather, route, takeoff, landing_not_before=None):
    contract = scene.state.contract
    base = scene.state.base.point
    targets = {t.target_id: t.point for t in scene.state.remaining_targets}
    keys = [leg["target"] for leg in route]
    if not keys or keys[-1] is not None or any(k not in targets for k in keys[:-1]):
        raise ValueError("A sortie must use registered targets and end at its original base")
    if len(keys[:-1]) != len(set(keys[:-1])) or route[0]["hold_s"] > EPS:
        raise ValueError("Invalid target sequence or first takeoff")
    out = dict(
        takeoff_s=takeoff,
        targets=keys[:-1],
        itinerary=route,
        legs=[],
        completed=[],
        flight_j=0.0,
        off_base_hold_j=0.0,
        service_equivalent_j=0.0,
        landing_hold_j=0.0,
        off_base_hold_s=0.0,
        landing_hold_s=0.0,
    )
    dwell_safe = site.scene.dwell_safe
    hold_power = weather.performance.level_flight_power_w
    if not dwell_safe(weather, base, takeoff, takeoff):
        return dict(out, passed=False, launched=False, phase="takeoff", reason="base_weather")

    point, stamp = base, takeoff
    for leg in route:
        target = leg["target"]
        end = base if target is None else targets[target]
        phase = "return" if target is None else "visit"
        path = leg["path"]
        if tuple(path[0]) != point or tuple(path[-1]) != end:
            raise ValueError("A leg changed its registered origin or destination")
        hold = leg["hold_s"]
        depart = stamp + hold
        if not dwell_safe(weather, point, stamp, depart):
            return dict(
                out,
                passed=False,
                launched=True,
                phase="hold",
                target=target,
                reason="holding_weather",
                failure_s=stamp,
            )
        out["off_base_hold_s"] += hold
        out["off_base_hold_j"] += hold * hold_power
        travel = weather.evaluate_path(path, departure_time_s=depart)
        if not travel.feasible or travel.forecast_horizon_clamped:
            i = travel.evaluated_edge_count
            return dict(
                out,
                passed=False,
                launched=True,
                phase=phase,
                target=target,
                reason=travel.failure_reason or "forecast_horizon",
                failure_s=depart,
                rejected_edge=path[max(0, i - 1) : i + 1],
            )
        arrive = depart + travel.duration_s
        out["flight_j"] += travel.energy_j
        out["legs"].append(
            dict(
                target=target,
                departure_s=depart,
                arrival_s=arrive,
                hold_s=hold,
                energy_j=travel.energy_j,
            )
        )
        ready = arrive if target is None else arrive + contract.service_time_s
        if ready - takeoff > contract.maximum_sortie_duration_s + EPS:
            return dict(
                out,
                passed=False,
                launched=True,
                phase=phase,
                target=target,
                reason="sortie_duration",
                failure_s=ready,
            )
        if target is not None:
            if not dwell_safe(weather, end, arrive, ready):
                return dict(
                    out,
                    passed=False,
                    launched=True,
                    phase="service",
                    target=target,
                    reason="service_weather",
                    failure_s=arrive,
                )
            out["completed"].append(dict(id=target, completion_s=ready))
            out["service_equivalent_j"] += contract.service_time_s * hold_power
        point, stamp = end, ready

    landing = stamp if landing_not_before is None else max(stamp, landing_not_before)
    if landing - takeoff > contract.maximum_sortie_duration_s + EPS:
        return dict(
            out,
            passed=False,
            launched=True,
            phase="landing",
            reason="sortie_duration",
            failure_s=landing,
        )
    if not dwell_safe(weather, base, stamp, landing):
        return dict(
            out,
            passed=False,
            launched=True,
            phase="landing",
            reason="landing_or_hold_weather",
            failure_s=stamp,
        )
    out["landing_hold_s"] = landing - stamp
    out["landing_hold_j"] = (landing - stamp) * hold_power
    out["modeled_energy_j"] = sum(
        out[k] for k in ("flight_j", "off_base_hold_j", "landing_hold_j", "service_equivalent_j")
    )
    return dict(out, passed=True, launched=True, return_s=landing, duration_s=landing - takeoff)


def base_separation(flights, separation):
    stamps = sorted(t for row in flights for t in (row["takeoff_s"], row["return_s"]))
    return all(right - left >= separation - EPS for left, right in zip(stamps, stamps[1:]))


def preflight(site, scene, clock, archive, forecast, candidate, committed, end, wet_weather):
    takeoff = candidate["takeoff_s"]
    clock.advance(takeoff - PREFLIGHT_LEAD_S, "wait_for_preflight")
    trail = []
    while clock.now + PUBLICATION_MARGIN_S < takeoff:
        began = clock.begin()
        cutoff = clock.now
        snapshot = archive.snapshot(cutoff)
        if snapshot is None:
            check = dict(passed=False, reason="no_released_weather")
        else:
            weather = wet_weather(forecast, archive, snapshot, cutoff, min(end, takeoff + 2400.0))
            check = check_itinerary(site, scene, weather, itinerary(candidate), takeoff)
            if check["passed"] and not base_separation(
                (*committed, check), scene.state.contract.base_separation_s
            ):
                check.update(passed=False, reason="base_operation_spacing")
        spent = clock.charge("preflight", began)
        row = dict(
            cutoff_s=cutoff,
            checked_s=clock.now,
            weather=archive.record(snapshot),
            compute_s=spent,
            passed=check["passed"],
            reason=check.get("reason"),
        )
        trail.append(row)
        next_frame = archive.next_delivery(cutoff)
        if next_frame <= takeoff:
            clock.advance(next_frame, "wait_for_published_weather")
            row["outcome"] = "refresh"
            continue
        if not check["passed"]:
            row["outcome"] = "withheld"
            return None, trail
        if clock.now + PUBLICATION_MARGIN_S >= takeoff:
            break
        clock.advance(takeoff, "wait_for_takeoff_slot")
        if clock.now <= takeoff + EPS:
            row["outcome"] = "released"
            return dict(check, uav=candidate["uav"], preflight=row), trail
        break
    trail.append(dict(outcome="publication_deadline", checked_s=clock.now))
    return None, trail


PROTOCOL = ROOT / "protocol.json"


def mission(method, archive_factory, wet_weather, build_wave, optimize_wave=None):
    protocol = read(PROTOCOL)
    out = ROOT / method
    if (out / "plan.json").exists():
        raise FileExistsError("Mission output already exists")
    out.mkdir(exist_ok=True)
    site, scene = load_scene()
    enforce_online_inputs()
    settings = protocol["joint_search"]
    archive = archive_factory()
    start = (datetime.fromisoformat(protocol["task_utc"]) - archive.origin).total_seconds()
    forecast = scene.router.evaluator
    contract = scene.state.contract
    if (len(scene.state.remaining_targets), len(scene.state.uavs)) != (
        protocol["targets"],
        protocol["aircraft"],
    ):
        raise ValueError("Unexpected number of sites or aircraft")
    supported_end = float(forecast.valid_times_s[-1])
    end = min(start + 21600.0, supported_end)
    timing = protocol["schedule"]
    lead = timing["earliest_launch_offset_s"]
    planning_credit = lead
    ready_span = timing["launch_span_s"]
    config = runtime.cfg()
    clock = site.Clock(STARTED)
    clock.now += start
    for row in clock.compute:
        row["from_s"] += start
        row["to_s"] += start
    ready = {u.uav_id: start for u in scene.state.uavs}
    registered = sorted(t.target_id for t in scene.state.remaining_targets)
    pending = set(registered)
    committed, decisions, carry = [], [], []

    initial_context_pending = True
    while pending and clock.now + timing["earliest_launch_offset_s"] < end:
        began = clock.begin()
        cutoff = (
            start
            if not decisions
            else (clock.waits[-1]["to_s"] if initial_context_pending and clock.waits else clock.now)
        )
        if cutoff > clock.now + 1e-6:
            raise ValueError("Information cutoff exceeds paid clock")
        early = tuple(
            u for u in scene.state.uavs if ready[u.uav_id] <= cutoff + planning_credit + EPS
        )
        if not early:
            clock.advance(
                min(end, min(ready.values()) - planning_credit), "wait_for_next_planning_window"
            )
            continue
        dispatch = cutoff + lead
        close = min(end, dispatch + timing["launch_span_s"])
        wave_end = min(end, close + contract.maximum_sortie_duration_s)
        reserved = tuple(
            t
            for row in committed
            for t in (row["takeoff_s"], row["return_s"])
            if t >= cutoff - contract.base_separation_s
        )
        departures = None
        available = early
        if ready_span and decisions:
            lanes = launch_lanes(
                scene.state.uavs, ready, dispatch, close, contract.base_separation_s, reserved
            )
            available = tuple(u for u, _ in lanes)
            departures = tuple(stamp for _, stamp in lanes)
        snapshot = archive.snapshot(cutoff)
        picked, next_draft = [], []
        if snapshot is not None and available:
            weather = wet_weather(forecast, archive, snapshot, cutoff, wave_end)
            if site.possible_departure(weather, scene.state.base.point, dispatch, close):
                state = replace(scene.state, uavs=available, base_operation_times_s=reserved)
                template = replace(
                    scene,
                    state=state,
                    router=site.scene.SafeRouter(weather, state.base.point),
                )
                greedy_template = replace(
                    template, state=replace(state, uavs=tuple(u for u in available if u in early))
                )

                def relocate(baseline, pool, deadline):
                    projection_end = min(
                        end,
                        wave_end
                        + contract.turnaround_time_s
                        + timing["earliest_launch_offset_s"]
                        + timing["launch_span_s"]
                        + contract.maximum_sortie_duration_s,
                    )
                    issued = wet_weather(forecast, archive, snapshot, cutoff, projection_end)
                    extended = replace(
                        template,
                        state=replace(
                            template.state, contract=replace(contract, horizon_s=projection_end)
                        ),
                        router=site.scene.SafeRouter(issued, state.base.point),
                    )
                    proxy = WeatherProfileProxy(extended, pending, dispatch, baseline, deadline)
                    selected, later, record = optimize_wave(
                        site,
                        extended,
                        issued,
                        proxy,
                        scene.state.uavs,
                        projection_end,
                        began,
                        ready,
                        committed,
                        timing,
                        close,
                        baseline,
                        carry,
                        pool,
                        settings["beam_width"],
                        planning_credit,
                        ready_span,
                    )
                    return selected, later, record

                initial_context_pending = False
                picked, _, next_draft = build_wave(
                    site,
                    template,
                    weather,
                    pending,
                    dispatch,
                    close,
                    wave_end,
                    began,
                    clock,
                    cutoff,
                    timing,
                    config,
                    settings,
                    relocate,
                    greedy_template,
                    departures,
                    carry,
                )
        clock.charge("planning", began)
        if clock.now > dispatch - timing["preflight_lead_s"]:
            picked = []
        released = []
        for candidate in picked:
            verified, _ = preflight(
                site, scene, clock, archive, forecast, candidate, committed, end, wet_weather
            )
            if verified is None:
                continue
            uid = verified["uav"]
            if not set(verified["targets"]) <= pending or ready[uid] > verified["takeoff_s"] + EPS:
                raise ValueError("Published sortie violates task or aircraft readiness")
            committed.append(dict(verified, epoch=len(decisions) + 1))
            ready[uid] = verified["return_s"] + contract.turnaround_time_s
            pending.difference_update(verified["targets"])
            released.extend(verified["targets"])
        carry = (
            next_draft
            if len(released) == sum(len(candidate["targets"]) for candidate in picked)
            else []
        )
        decisions.append(dict(cutoff_s=cutoff, released_targets=released))
        if pending:
            next_ready = min(
                (
                    t - planning_credit
                    for t in ready.values()
                    if t - planning_credit > clock.now + EPS
                ),
                default=end,
            )
            refresh = archive.as_of(clock.now) != archive.as_of(cutoff)
            if not (
                (refresh or released)
                and any(t <= clock.now + planning_credit + EPS for t in ready.values())
            ):
                clock.advance(
                    min(end, next_ready, archive.next_delivery(clock.now)),
                    "wait_for_weather_or_aircraft",
                )

    clock.advance(
        max(row["return_s"] for row in committed) if not pending else end, "wait_for_final_return"
    )
    plan = dict(
        case=CASE,
        method=method,
        task_utc=protocol["task_utc"],
        start_s=start,
        mission_horizon_s=21600.0,
        weather_support_end_utc=archive.utc(supported_end),
        effective_end_s=end,
        registered_targets=registered,
        uavs=list(ready),
        unassigned=sorted(pending),
        dispatches=committed,
        compute=clock.compute,
        waits=clock.waits,
        clock_end_s=clock.now,
    )
    save(out / "plan.json", plan)
    print(
        method,
        "sealed",
        len(committed),
        "sorties",
        len(registered) - len(pending),
        "scheduled targets",
        flush=True,
    )
