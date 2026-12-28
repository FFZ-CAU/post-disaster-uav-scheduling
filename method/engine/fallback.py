"""Construct a feasible fallback and charge the initial planning time."""

from __future__ import annotations

import json
import math
import time
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

import runtime
from dispatch import greedy_wave
from windows import ForecastDeadline, WindowProxy


class FleetSearch:
    def __init__(self, site, scene, guarded, proxy, greedy, close, end, breadth, began, method):
        self.site, self.proxy, self.close = site, proxy, close
        self.breadth, self.began = breadth, began
        self.state = replace(
            scene.state,
            contract=replace(scene.state.contract, horizon_s=end),
            remaining_targets=proxy.targets,
            uavs=tuple(replace(u, available_time_s=proxy.dispatch) for u in scene.state.uavs),
        )
        self.uids = tuple(u.uav_id for u in self.state.uavs)
        self.empty = tuple(() for _ in self.uids)
        self.router = runtime.QueryRouter(
            replace(
                scene,
                state=self.state,
                router=site.scene.SafeRouter(guarded, self.state.base.point),
            ),
            proxy.deadline,
        )
        routes = {s["uav"]: tuple(proxy.index[k] for k in s["targets"]) for s in greedy}
        self.initial = tuple(routes.get(uid, ()) for uid in self.uids)
        self.best_routes, self.best = self.initial, greedy
        self.best_key = None
        self.checked = {}
        self.stats = dict(
            strategy=method,
            iterations=0,
            checks=0,
            feasible=0,
            improvements=0,
            candidates=[],
        )

    def key(self, plan, routes):
        finishes = [
            event["target_completion_time_s"] for sortie in plan for event in sortie["events"][:-1]
        ]
        return self.proxy.score(routes, finishes, [sortie["return_s"] for sortie in plan])

    def certify(self, proposal):
        current, slots = self.state, self.site.ReturnSlots()
        flights = []
        for uid, route in zip(self.uids, proposal, strict=True):
            if not route:
                continue
            events = []
            for point in route:
                self.router.check()
                uav = next(u for u in current.uavs if u.uav_id == uid)
                visit = slots.visit(current, self.router, uav, self.proxy.targets[point - 1])
                if not visit.feasible:
                    return None, visit.reason
                if uav.at_base and visit.leg.departure_time_s > self.close:
                    return None, "departure_outside_wave"
                current, slots = slots.commit(current, visit)
                events.append(asdict(visit))
            land = slots.land(next(u for u in current.uavs if u.uav_id == uid))
            current, slots = slots.commit(current, land)
            events.append(asdict(land))
            flights.append(
                dict(
                    uav=uid,
                    events=events,
                    takeoff_s=events[0]["leg"]["departure_time_s"],
                    return_s=events[-1]["leg"]["arrival_time_s"],
                    targets=[self.proxy.targets[k - 1].target_id for k in route],
                )
            )
        return sorted(flights, key=lambda flight: flight["takeoff_s"]), "feasible"

    def measure(self, routes, operation):
        if routes in self.checked or not any(routes):
            return self.checked.get(routes)
        self.router.check()
        self.stats["checks"] += 1
        row = dict(
            check=self.stats["checks"],
            operation=operation,
            routes=[[self.proxy.targets[k - 1].target_id for k in route] for route in routes],
            started_s=time.perf_counter() - self.began,
            leg_queries_before=self.router.calls,
            status="started",
        )
        self.stats["candidates"].append(row)
        plan, reason = self.certify(routes)
        if plan is not None:
            row["certified_flights"] = plan
            row["certificate_completed_s"] = time.perf_counter() - self.began
        self.router.check()
        row.update(
            status="feasible" if plan is not None else "rejected",
            reason=reason,
            completed_s=time.perf_counter() - self.began,
            leg_queries=self.router.calls,
        )
        key = None
        if plan is not None:
            self.stats["feasible"] += 1
            key = self.key(plan, routes)
            self.router.check()
            row["score"] = list(key)
            if key < self.best_key:
                self.best, self.best_routes, self.best_key = plan, routes, key
                self.stats["selected_check"] = row["check"]
                self.stats["improvements"] += 1
        self.checked[routes] = key
        return key


def regret_repair(proxy, routes):
    remaining = set(proxy.ids).difference(k for route in routes for k in route)
    work = list(routes)
    while remaining:
        choices = []
        for point in sorted(remaining):
            proxy.check()
            insertions = []
            for lane, route in enumerate(work):
                depart = proxy.dispatch + lane * proxy.slot
                _, old_end, old_times = proxy.fit(route, depart)
                lane_options = []
                for j in range(len(route) + 1):
                    modified = route[:j] + (point,) + route[j:]
                    fits, end, times = proxy.fit(modified, depart)
                    if fits:
                        cost = sum(times) - sum(old_times) + 0.25 * (end - old_end)
                        lane_options.append((cost, end, lane, modified))
                if lane_options:
                    insertions.append(min(lane_options))
            if insertions:
                insertions.sort()
                one_lane = len(insertions) == 1
                regret = 0.0 if one_lane else insertions[1][0] - insertions[0][0]
                choices.append((not one_lane, -regret, proxy.urgency(point), insertions[0], point))
        if not choices:
            break
        _, _, _, (_, _, lane, route), point = min(choices)
        work[lane] = route
        remaining.remove(point)
    return tuple(work)


def improve(
    site,
    template,
    weather,
    pending,
    greedy,
    dispatch,
    close,
    end,
    began,
    deadline,
    config,
):
    search = None
    stop = "candidates_exhausted"
    try:
        proxy = WindowProxy(template, pending, dispatch, greedy, deadline)
        search = FleetSearch(
            site,
            template,
            weather,
            proxy,
            greedy,
            close,
            end,
            config["mechanism"]["quality_filter"],
            began,
            "window_repair",
        )
        next_dispatch = (
            min((s["return_s"] for s in greedy), default=dispatch) + proxy.turnaround + 90.0
        )
        risks = sorted(
            proxy.ids,
            key=lambda k: (
                sum(stamp >= next_dispatch for stamp in proxy.future_options[k]),
                proxy.urgency(k),
            ),
        )
        eligible = [
            k
            for k in risks
            if any(
                proxy.fit((k,), dispatch + lane * proxy.slot)[0]
                for lane in range(len(search.empty))
            )
        ]
        protected = {
            k for k in eligible if not any(t >= next_dispatch for t in proxy.future_options[k])
        }
        original_key = search.key

        def score(plan, routes):
            covered = {k for route in routes for k in route}
            return (-len(protected.intersection(covered)), *original_key(plan, routes))

        search.key = score
        search.best_key = score(greedy, search.initial)
        search.checked[search.initial] = search.best_key
        search.stats.update(
            seed_key=list(search.best_key),
            forecast_next_dispatch_s=next_dispatch,
            protected_targets=[proxy.targets[k - 1].target_id for k in sorted(protected)],
        )
        for n in range(1, min(len(search.empty), len(eligible)) + 1):
            proxy.check()
            routes = tuple((k,) for k in eligible[:n]) + search.empty[n:]
            search.measure(routes, "protected_singletons")
            search.measure(regret_repair(proxy, routes), "protected_regret_repair")
        while time.perf_counter() < deadline:
            candidates = proxy.pool(search.best_routes, set(search.checked), search.breadth)
            if not candidates:
                break
            for routes in candidates:
                proxy.check()
                search.stats["iterations"] += 1
                search.measure(routes, "forecast_window_regroup")
    except (runtime.Deadline, ForecastDeadline):
        stop = "deadline"
    if search is None:
        return greedy, dict(strategy="window_repair", candidates=[], checks=0, stop_reason=stop)
    search.stats.update(
        physical_requests=search.router.calls,
        stop_reason=stop,
        end_key=list(search.best_key) if search.best_key is not None else None,
    )
    return search.best, search.stats


def _finite(value):
    if isinstance(value, dict):
        return {str(k): _finite(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        return _finite(value.item())
    return value


def _wave_key(rows):
    finishes = [e["target_completion_time_s"] for s in rows for e in s["events"][:-1]]
    return (
        -len(finishes),
        sum(finishes) / max(1, len(finishes)),
        max(finishes, default=math.inf),
        max((s["return_s"] for s in rows), default=math.inf),
    )


def _receipt(logs, source, end):
    for row in logs:
        row.setdefault("source", source)
        row.setdefault("weather_end_s", end)
    return logs


def _number_logs(logs):
    for number, row in enumerate(logs, 1):
        row.setdefault("source_check", row.get("check"))
        row["check"] = number
    return logs


class PrefixCaptured(RuntimeError):
    pass


def _fallback(
    site,
    template,
    weather,
    pending,
    dispatch,
    close,
    end,
    began,
    final,
    config,
    options,
):
    from windows import ForecastDeadline

    greedy, repaired, logs = [], [], []
    requests = 0
    greedy_end = min(final, time.perf_counter() + options["greedy_budget_s"])
    if template.state.uavs and time.perf_counter() < greedy_end:
        started = time.perf_counter() - began
        greedy, requests, stopped = greedy_wave(
            site,
            template,
            weather,
            pending,
            dispatch,
            close,
            end,
            greedy_end,
            config["construction"],
        )
        logs.append(
            dict(
                check=1,
                source="greedy_fallback",
                status="feasible" if greedy else "empty",
                started_s=started,
                completed_s=time.perf_counter() - began,
                certified_flights=greedy,
                weather_end_s=end,
                stopped_at_deadline=stopped,
            )
        )
    pool = list(greedy)
    window_end = min(final, time.perf_counter() + options["window_budget_s"])
    if template.state.uavs and time.perf_counter() < window_end:
        try:
            repaired, trace = improve(
                site,
                template,
                weather,
                pending,
                greedy,
                dispatch,
                close,
                end,
                began,
                window_end,
                config,
            )
            logs.extend(_receipt(trace.get("candidates", []), "window_fallback", end))
            requests += trace.get("physical_requests", 0)
            pool.extend(
                f for row in trace.get("candidates", []) for f in row.get("certified_flights", [])
            )
            pool.extend(repaired)
        except (runtime.Deadline, ForecastDeadline):
            pass
    baseline = min((greedy, repaired), key=_wave_key)
    return dict(
        greedy=greedy,
        repaired=repaired,
        baseline=baseline,
        pool=pool,
        logs=_number_logs(logs),
        physical_requests=requests,
    )


def _json_bytes(value):
    return json.dumps(
        _finite(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    ).encode("utf-8")


def _prefix_context(template, weather, pending, dispatch, close, end, cutoff, config, options):
    return _finite(
        dict(
            state=asdict(template.state),
            pending=sorted(pending),
            dispatch=dispatch,
            close=close,
            end=end,
            cutoff=cutoff,
            valid_times=weather.valid_times_s.tolist(),
        )
    )


def capture_prefix(started, output_path, settings, metadata=None):
    options = settings
    output = Path(output_path)
    if output.exists():
        raise FileExistsError("Common prefix already exists")

    def build(
        site,
        template,
        weather,
        pending,
        dispatch,
        close,
        end,
        began,
        clock,
        cutoff,
        timing,
        config,
        settings,
        relocate,
        greedy_template,
        departures=None,
        carried=(),
    ):
        document = _prefix_context(
            greedy_template, weather, pending, dispatch, close, end, cutoff, config, options
        )
        final = (
            began
            + dispatch
            - timing["preflight_lead_s"]
            - timing["search_finalization_reserve_s"]
            - clock.now
        )
        evidence = _fallback(
            site,
            greedy_template,
            weather,
            pending,
            dispatch,
            close,
            end,
            began,
            final,
            config,
            options,
        )
        payload = dict(
            schema="shared_prefix_v1",
            metadata=metadata or {},
            context=document,
            evidence=evidence,
            source_planning_start_elapsed_s=began - started,
            source_cutoff_s=cutoff,
            source_clock_now_s=clock.now,
            source_elapsed_s=time.perf_counter() - started,
            source_cpu_s=time.process_time(),
        )
        # Charge prefix serialization to the mission clock.
        _json_bytes(payload)
        payload["source_elapsed_s"] = time.perf_counter() - started
        payload["source_cpu_s"] = time.process_time()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(_json_bytes(payload) + b"\n")
        raise PrefixCaptured(str(output))

    return build


def _replay_prefix(path, document, clock, began):
    data = Path(path).read_bytes()
    payload = json.loads(data)
    if payload["context"] != json.loads(_json_bytes(document)):
        raise ValueError("Common prefix does not match this exact physical context")
    charge = float(payload["source_elapsed_s"])
    if not math.isfinite(charge) or charge < 0:
        raise ValueError("Invalid common prefix charge")
    origin = clock.now
    clock.now += charge
    clock.compute.append(
        dict(
            kind="common_prefix_charge",
            from_s=origin,
            to_s=clock.now,
            wall_s=charge,
            source_cpu_s=payload["source_cpu_s"],
        )
    )
    original = clock.charge

    def charged(kind, start_wall):
        result = original(kind, start_wall)
        clock.charge = original
        return result + charge

    clock.charge = charged
    evidence = deepcopy(payload["evidence"])
    replay_at = time.perf_counter() - began
    stamp_offset = replay_at + payload["source_planning_start_elapsed_s"]
    for row in evidence["logs"]:
        row["common_prefix_replay"] = True
        for key in ("started_s", "completed_s", "certificate_completed_s"):
            if key in row:
                row["source_" + key] = row[key]
                row[key] += stamp_offset
    receipt = dict(
        charged_s=charge,
        source_elapsed_s=charge,
        source_cpu_s=payload["source_cpu_s"],
        replayed=True,
        clock_from_s=origin,
        clock_to_s=clock.now,
        log_stamp_offset_s=stamp_offset,
        replay_at_planning_s=replay_at,
        source_planning_start_elapsed_s=payload["source_planning_start_elapsed_s"],
    )
    return evidence, receipt
