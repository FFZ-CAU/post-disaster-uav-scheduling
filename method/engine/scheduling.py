"""Compare fleet assignments over the current and following dispatch waves."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from heapq import nsmallest

import fallback
import runtime
from fallback import _receipt

EPS = 1.0e-6


@dataclass(frozen=True, order=True)
class Action:
    wave: int
    launch: float
    route: tuple


@dataclass(frozen=True)
class Sortie:
    action: Action
    flight: dict
    check: int | None
    mask: int
    land: float
    finishes: tuple

    @classmethod
    def certified(cls, action, flight, check):
        return cls(
            action,
            flight,
            check,
            sum(1 << point for point in action.route),
            float(flight["return_s"]),
            tuple(float(e["target_completion_time_s"]) for e in flight["events"][:-1]),
        )

    def assigned(self, uid):
        events = [dict(e, action=dict(e["action"], uav_id=uid)) for e in self.flight["events"]]
        return dict(self.flight, uav=uid, events=events)


class Certifier:
    def __init__(self, site, template, weather, proxy, fleet, end, deadline, began):
        profiles = []
        for aircraft in fleet:
            profile = asdict(aircraft)
            for name in ("uav_id", "available_time_s"):
                profile.pop(name)
            profiles.append(profile)
        if not all(u.at_base for u in fleet) or any(p != profiles[0] for p in profiles):
            raise ValueError("Timing certificates require identical aircraft at the base")
        self.site, self.proxy, self.aircraft = site, proxy, fleet[0]
        self.state = replace(
            template.state,
            uavs=(self.aircraft,),
            remaining_targets=proxy.targets,
            contract=replace(template.state.contract, horizon_s=end),
        )
        scene = replace(
            template,
            state=self.state,
            router=site.scene.SafeRouter(weather, self.state.base.point),
        )
        self.router = runtime.QueryRouter(scene, deadline)
        self.began = began
        self.prefix = {}
        self.reuses = 0
        self.log = []

    def fly(self, action):
        initial = replace(self.aircraft, available_time_s=action.launch)
        state = replace(self.state, uavs=(initial,))
        slots, events = self.site.ReturnSlots(), []
        for i, point in enumerate(action.route, 1):
            self.router.check()
            key = (action.launch, action.route[:i])
            if key in self.prefix:
                self.reuses += 1
                state, slots, event, reason = self.prefix[key]
                if event is None:
                    return None, reason
            else:
                visit = slots.visit(
                    state, self.router, state.uavs[0], self.proxy.targets[point - 1]
                )
                reason = visit.reason
                if (
                    visit.feasible
                    and i == 1
                    and abs(visit.leg.departure_time_s - action.launch) > EPS
                ):
                    reason = "departure_outside_requested_slot"
                if not visit.feasible or reason == "departure_outside_requested_slot":
                    self.prefix[key] = (None, None, None, reason)
                    return None, reason
                state, slots = slots.commit(state, visit)
                event = asdict(visit)
                self.prefix[key] = (state, slots, event, reason)
            events.append(event)
        land = slots.land(state.uavs[0])
        _, closed = slots.commit(state, land)
        events.append(asdict(land))
        arrival = float(land.leg.arrival_time_s)
        if closed.legs or arrival - action.launch > self.proxy.limit + EPS:
            raise ValueError("Timed candidate violated the protected return")
        return dict(
            uav=self.aircraft.uav_id,
            events=events,
            takeoff_s=action.launch,
            return_s=arrival,
            targets=[self.proxy.targets[p - 1].target_id for p in action.route],
        ), "feasible"

    def measure(self, action, phase, operation, selection=None):
        self.router.check()
        row = dict(
            check=len(self.log) + 1,
            wave=action.wave,
            phase=phase,
            operation=operation,
            route=[self.proxy.targets[p - 1].target_id for p in action.route],
            requested_takeoff_s=action.launch,
            started_s=time.perf_counter() - self.began,
            queries_before=self.router.calls,
            status="started",
        )
        if selection is not None:
            row["selection"] = selection
        self.log.append(row)
        try:
            flight, reason = self.fly(action)
            self.router.check()
        except runtime.Deadline:
            row.update(status="deadline", leg_queries=self.router.calls)
            raise
        row.update(
            status="feasible" if flight is not None else "rejected",
            reason=reason,
            completed_s=time.perf_counter() - self.began,
            leg_queries=self.router.calls,
        )
        if flight is None:
            return None
        trip = Sortie.certified(action, flight, row["check"])
        row.update(certified_return_s=trip.land, service_completed_s=list(trip.finishes))
        return trip


def _record_certifier(certifier, source, end):
    original = certifier.measure

    def measure(*args, **kwargs):
        before = len(certifier.log)
        try:
            trip = original(*args, **kwargs)
            if trip is not None:
                certifier.log[-1]["certified_flights"] = [trip.flight]
            return trip
        finally:
            _receipt(certifier.log[before:], source, end)

    certifier.measure = measure


class ExactAdapter:
    def __init__(
        self,
        site,
        template,
        weather,
        proxy,
        fleet,
        end,
        began,
        ready,
        occupied,
        dispatch,
        close,
        deadline,
        planning_credit=90.0,
        ready_span=120.0,
        lead=90.0,
        span=120.0,
    ):

        self.site, self.proxy = site, proxy
        self.template, self.weather, self.fleet = template, weather, fleet
        self.uids = tuple(ready)
        self.ready, self.occupied = dict(ready), tuple(occupied)
        self.dispatch, self.close, self.end = dispatch, close, end
        self.deadline, self.began = deadline, began
        self.planning_credit, self.ready_span = planning_credit, ready_span
        self.lead, self.span = lead, span
        self.certifier = Certifier(site, template, weather, proxy, fleet, end, deadline, began)
        _record_certifier(self.certifier, "shared_projection", end)
        self.cache = {}
        self.carry = ()

    def check(self):
        self.certifier.router.check()

    def route(self, flight):
        return tuple(flight.get("route") or (self.proxy.index[t] for t in flight["targets"]))

    def certify(self, uid, route, launch, wave, state_id):

        self.check()
        key = (uid, float(launch), tuple(route))
        if key in self.cache:
            return self.cache[key]
        trip = self.certifier.measure(
            Action(wave, float(launch), tuple(route)),
            "continuation",
            "continuation_route",
            selection=dict(state_id=state_id, uav=uid, wave=wave),
        )
        flight = trip.assigned(uid) if trip is not None else None
        if flight is not None:
            self.certifier.log[-1]["certified_flights"] = [flight]
        self.cache[key] = flight
        return flight


def continuation_routes(states, proxy, carry):
    routes = {tuple(proxy.index[t] for t in f["targets"] if t in proxy.index) for f in carry}
    for state in states:
        left = set(proxy.ids) - {proxy.index[t] for f in state["flights"] for t in f["targets"]}
        for start in sorted(left):
            path, free = [start], left - {start}
            while free and len(path) < 4:
                nxt = min(free, key=lambda t: (proxy.travel[path[-1], t], t))
                path.append(nxt)
                free.remove(nxt)
                if len(path) > 2:
                    routes.add(tuple(path))
    return tuple(sorted(r for r in routes if r))


def signature(flights):
    return tuple(sorted((s["uav"], float(s["takeoff_s"]), tuple(s["targets"])) for s in flights))


def completion_times(flight):
    if "completed" in flight:
        completed = flight["completed"]
        if [row["id"] for row in completed] != list(flight["targets"]):
            raise ValueError("Published completion IDs differ from flight targets")
        result = [float(row["completion_s"]) for row in completed]
    elif "events" in flight:
        result = [float(e["target_completion_time_s"]) for e in flight["events"][:-1]]
    else:
        result = list(
            map(float, flight.get("completions_s", flight.get("proxy_completions_s", ())))
        )
    if len(result) != len(flight["targets"]) or not all(math.isfinite(t) for t in result):
        raise ValueError(
            "Flight completion times are missing, nonfinite or differ from target count"
        )
    return result


def score(current, future=()):
    rows = [*current, *future]
    times = [t for row in rows for t in completion_times(row)]
    targets = {t for row in rows for t in row["targets"]}
    return (
        -len(targets),
        sum(times) / max(1, len(times)) if times else math.inf,
        max(times, default=math.inf),
        max((s["return_s"] for s in rows), default=math.inf),
        -sum(len(s["targets"]) for s in current),
    )


def compatible(events, occupied, separation):
    return all(abs(a - b) >= separation - EPS for a in events for b in occupied)


def validate_wave(flights, adapter):
    used, targets, calendar = set(), set(), list(adapter.occupied)
    for flight in sorted(flights, key=lambda s: s["takeoff_s"]):
        uid, launch, land = flight["uav"], flight["takeoff_s"], flight["return_s"]
        route = tuple(adapter.route(flight))
        if uid not in adapter.ready or uid in used:
            return False, "unknown_or_duplicate_uav"
        if not route or len(set(route)) != len(route) or targets.intersection(route):
            return False, "empty_or_overlapping_targets"
        if not set(route) <= set(adapter.proxy.ids):
            return False, "target_not_pending"
        if (
            not all(math.isfinite(t) for t in (launch, land))
            or land < launch
            or land > adapter.end + EPS
            or land - launch > adapter.proxy.limit + EPS
        ):
            return False, "return_or_duration_outside_contract"
        if launch < max(adapter.dispatch, adapter.ready[uid]) - EPS or launch > adapter.close + EPS:
            return False, "launch_or_readiness_violation"
        if not compatible((launch, land), calendar, adapter.proxy.slot):
            return False, "base_operation_conflict"
        used.add(uid)
        targets.update(route)
        calendar.extend((launch, land))
    return bool(flights), "compatible" if flights else "empty_wave"


def _urgency(proxy, point):
    if hasattr(proxy, "urgency"):
        return proxy.urgency(point)
    return (proxy.last.get(point, proxy.horizon), point)


class RuleContinuation:
    def __init__(self, state, adapter, neighbor_pairs, future_beam_width):
        self.adapter, self.current = adapter, list(state["flights"])
        self.state_id, self.width = state["id"], future_beam_width
        self.ready, self.occupied = dict(adapter.ready), list(adapter.occupied)
        self.left = set(adapter.proxy.ids)
        for flight in self.current:
            self.ready[flight["uav"]] = flight["return_s"] + adapter.proxy.turnaround
            self.occupied.extend((flight["takeoff_s"], flight["return_s"]))
            self.left.difference_update(adapter.route(flight))
        self.cutoff = max(
            max((s["takeoff_s"] for s in self.current), default=adapter.dispatch - adapter.lead),
            min(self.ready.values()) - adapter.planning_credit,
        )
        self.opened = self.cutoff + adapter.lead
        self.close = min(adapter.end, self.opened + adapter.span)
        routes = {(k,) for k in self.left}
        proxy = adapter.proxy
        for k in sorted(self.left):
            nearby = nsmallest(
                neighbor_pairs, self.left - {k}, key=lambda p: (proxy.travel[k, p], p)
            )
            routes.update((k, p) for p in nearby)
            routes.update((p, k) for p in nearby)
        routes.update(tuple(r) for r in getattr(adapter, "carry", ()) if r and set(r) <= self.left)
        candidates = []
        for uid in adapter.uids:
            if self.ready[uid] > self.cutoff + adapter.planning_credit + adapter.ready_span + EPS:
                continue
            launch, slot = max(self.opened, self.ready[uid]), 0
            while launch <= self.close + EPS and launch + proxy.service < adapter.end:
                if compatible((launch,), self.occupied, proxy.slot):
                    for route in sorted(routes):
                        adapter.check()
                        fits, land, _ = proxy.fit(route, launch)
                        if len(route) > 1 and (
                            land > adapter.end or land - launch > proxy.limit + EPS
                        ):
                            continue
                        rank = (
                            not fits,
                            slot,
                            min(_urgency(proxy, k) for k in route),
                            -len(route),
                            land,
                            uid,
                            route,
                        )
                        candidates.append((rank, uid, launch, route))
                launch += proxy.slot
                slot += 1
        self.iterator = iter(sorted(candidates))
        self.options = defaultdict(list)
        self.future = []
        self.probes = self.accepted = 0
        self.exhausted = False

    def probe(self):
        candidate = next(self.iterator, None)
        if candidate is None:
            self.exhausted = True
            return False
        _, uid, launch, route = candidate
        self.probes += 1
        flight = self.adapter.certify(uid, route, launch, 1, self.state_id)
        if flight is not None and compatible(
            (flight["takeoff_s"], flight["return_s"]), self.occupied, self.adapter.proxy.slot
        ):
            self.options[uid].append(dict(flight, forecast_cutoff_s=self.cutoff))
            self.accepted += 1
            self.pack()
        return True

    def pack(self):
        proxy = self.adapter.proxy
        beam = [([], set(), tuple(self.occupied))]
        for uid in self.adapter.uids:
            self.adapter.check()
            choices = {
                signature(rows): (rows, covered, calendar) for rows, covered, calendar in beam
            }
            for rows, covered, calendar in beam:
                for flight in self.options[uid]:
                    route = set(self.adapter.route(flight))
                    events = (flight["takeoff_s"], flight["return_s"])
                    if covered.intersection(route) or not compatible(events, calendar, proxy.slot):
                        continue
                    combined = [*rows, flight]
                    choices[signature(combined)] = (combined, covered | route, (*calendar, *events))
            beam = nsmallest(self.width, choices.values(), key=lambda s: score(self.current, s[0]))
        best = min(beam, key=lambda s: score(self.current, s[0]))[0]
        if score(self.current, best) < score(self.current, self.future):
            self.future = sorted(best, key=lambda s: s["takeoff_s"])


def select_and_continue(
    states,
    adapter,
    *,
    reference_id="baseline",
    projection_limit=4,
    probe_limit=24,
    future_beam_width=16,
    neighbor_pairs=2,
    stop_exceptions=(),
):
    if projection_limit < 1 or probe_limit < 0 or future_beam_width < 1:
        raise ValueError("Invalid shared continuation budget")
    unique = {}
    models = {}
    for state in states:
        okay, reason = validate_wave(state["flights"], adapter)
        row = dict(
            state_id=state["id"],
            origin=state.get("origin", "unknown"),
            candidate_ids=list(state.get("candidate_ids", [])),
            current=list(state["flights"]),
            future=[],
            rank=None,
            projected=False,
            score=list(score(state["flights"])),
            current_targets=sum(len(s["targets"]) for s in state["flights"]),
            projected_targets=sum(len(s["targets"]) for s in state["flights"]),
            probes=0,
            certified=0,
            gate_reason="rank_budget" if okay else reason,
        )
        if not okay:
            continue
        key = signature(state["flights"])
        if key in unique:
            row["duplicate_of"] = unique[key][0]["id"]
            row["gate_reason"] = "duplicate_state"
            continue
        unique[key] = (state, row)
    valid = list(unique.values())
    reference = next((pair for pair in valid if pair[0]["id"] == reference_id), None)
    if reference is None and valid:
        reference = min(valid, key=lambda pair: (tuple(pair[1]["score"]), pair[0]["id"]))
    for pair in valid:
        pair[1]["is_reference"] = pair is reference
    try:
        for state, row in valid:
            adapter.check()
        order = sorted(
            valid,
            key=lambda pair: (
                tuple(pair[1]["score"]),
                pair[0]["id"],
            ),
        )
        if reference is not None:
            order = [reference, *[pair for pair in order if pair is not reference]]
        for rank, (state, row) in enumerate(order):
            row["rank"] = rank
            if rank >= projection_limit:
                continue
            adapter.check()
            continuation = RuleContinuation(state, adapter, neighbor_pairs, future_beam_width)
            models[state["id"]] = continuation
            row["projected"] = True
            row["gate_reason"] = "objective_not_best"
        active = list(models.items())
        for _ in range(probe_limit):
            following = []
            for state_id, continuation in active:
                adapter.check()
                if continuation.probe():
                    following.append((state_id, continuation))
            active = following
            if not active:
                break
    except tuple(stop_exceptions):
        pass
    for _, row in valid:
        continuation = models.get(row["state_id"])
        if continuation is not None:
            row.update(
                future=continuation.future,
                score=list(score(continuation.current, continuation.future)),
                probes=continuation.probes,
                certified=continuation.accepted,
                projected_targets=-score(continuation.current, continuation.future)[0],
                continuation_exhausted=continuation.exhausted,
            )
        elif row["gate_reason"] == "rank_budget" and (
            row["rank"] is None or row["rank"] < projection_limit
        ):
            row["gate_reason"] = "deadline"
    ref = reference[1] if reference is not None else None
    eligible = []
    for _, row in valid:
        if not row["projected"] and row is not ref:
            continue
        s = row["score"]
        if ref is not None and s[0] > ref["score"][0]:
            row["gate_reason"] = "coverage_below_reference"
        else:
            eligible.append(row)
            row["gate_reason"] = "objective_not_best"
    chosen = min(eligible, key=lambda r: (tuple(r["score"]), r["state_id"])) if eligible else None
    if chosen is not None:
        chosen["gate_reason"] = "selected"
    current = chosen["current"] if chosen else []
    future = chosen["future"] if chosen else []
    return dict(
        current=current,
        future=future,
        joint_complete=bool(chosen and -chosen["score"][0] == len(adapter.proxy.ids)),
    )


def route_key(flight):
    return flight["uav"], tuple(flight["targets"]), float(flight["takeoff_s"])


def evaluate_moves(adapter, baseline, proposals, until, stop_errors, attempts=None):
    by_aircraft = {f["uav"]: f for f in baseline}
    states = [dict(id="baseline", origin="baseline", flights=baseline)]
    seen = {signature(baseline)}
    if attempts is None:
        attempts = []
    required_count = sum(len(f["targets"]) for f in baseline)
    stream = iter(proposals)
    while time.perf_counter() < until:
        try:
            offer = next(stream)
        except (StopIteration,) + stop_errors:
            break
        trial = dict(offer, checks=[], outcome="offered", joint_check=None)
        attempts.append(trial)
        edits = {e["uav"]: e for e in offer["edits"]}
        if not edits or len(edits) != len(offer["edits"]) or not set(edits) <= set(adapter.ready):
            raise ValueError("Unregistered or duplicate edited aircraft")
        wave = [f for uid, f in by_aircraft.items() if uid not in edits]
        for uid, edit in edits.items():
            if not edit["targets"]:
                continue
            proof = edit["proof"]
            if type(proof) is not int or not 1 <= proof <= len(adapter.certifier.log):
                raise ValueError("New route lacks its completed single-edit return certificate")
            row = adapter.certifier.log[proof - 1]
            certified = row.get("certified_flights", [])
            if (
                row.get("source") != "incremental_insert"
                or row.get("insertion_proof") != proof
                or row.get("status") != "feasible"
                or len(certified) != 1
                or route_key(edit) != route_key(certified[0])
            ):
                raise ValueError("Offered route and its exact return certificate differ")
            trial["checks"].append(
                dict(
                    uav=uid,
                    targets=list(edit["targets"]),
                    takeoff_s=edit["takeoff_s"],
                    proof=proof,
                    insertion_id=edit["insertion_id"],
                )
            )
            wave.extend(certified)
        wave.sort(key=lambda row: row["takeoff_s"])
        okay, reason = validate_wave(wave, adapter)
        trial["joint_check"] = reason
        trial["outcome"] = reason
        if not okay:
            continue
        if time.perf_counter() >= until:
            trial["outcome"] = "generation_deadline"
            continue
        if sum(len(f["targets"]) for f in wave) < required_count:
            trial["outcome"] = "below_window_coverage"
            continue
        sig = signature(wave)
        if sig in seen:
            trial["outcome"] = "duplicate"
            continue
        seen.add(sig)
        states.append(dict(id=offer["id"], origin="contention_construct", flights=wave))
    return states, attempts


GENERATION_FRACTION = 0.75


def count_targets(flights):
    return sum(len(flight["targets"]) for flight in flights)


def keep_maximum_current_coverage(states):
    counts = {s["id"]: count_targets(s["flights"]) for s in states}
    maximum = max(counts.values())
    retained = [s for s in states if counts[s["id"]] == maximum]
    ref = min(retained, key=lambda s: (score(s["flights"]), s["id"] != "baseline", s["id"]))
    return retained, dict(
        counts=counts, maximum=maximum, retained=[s["id"] for s in retained], reference_id=ref["id"]
    )


def generation_timing(reserved_from, final):
    available = max(0.0, final - reserved_from)
    return dict(
        fraction=GENERATION_FRACTION,
        reserved_from_s=reserved_from,
        deadline_s=reserved_from + GENERATION_FRACTION * available,
        attempted_s=None,
        finished_s=None,
        selection_started_s=None,
        status="window_closed" if not available else "proxy_incomplete",
    )


def plan_waves(settings, *, prefix_path, seed):
    from windows import ForecastDeadline

    options = settings
    prefix_pending = True
    context = {}

    def package(current, future, end, joint):
        return dict(
            checks=len(context["logs"]),
            physical_requests=context["requests"],
            joint_complete=joint.get("joint_complete", False),
        )

    def optimize(
        site,
        template,
        weather,
        proxy,
        fleet,
        end,
        began,
        ready,
        committed,
        schedule,
        close,
        baseline,
        carry,
        pool,
        beam_width,
        planning_credit=0.0,
        ready_span=0.0,
    ):
        receipt = context["receipt"]
        timing = receipt["generation_timing"]
        charge = (context["prefix"] or {}).get("charged_s", 0.0)
        elapsed = lambda: time.perf_counter() - began + charge
        timing["attempted_s"] = elapsed()
        end_generation = began + timing["deadline_s"] - charge

        from construction import generate_proposals

        adapter = ExactAdapter(
            site,
            template,
            weather,
            proxy,
            fleet,
            end,
            began,
            ready,
            template.state.base_operation_times_s,
            proxy.dispatch,
            close,
            proxy.deadline,
            planning_credit,
            ready_span,
            schedule["earliest_launch_offset_s"],
            schedule["launch_span_s"],
        )
        stop_errors = (runtime.Deadline, ForecastDeadline)
        states = [dict(id="baseline", origin="baseline", flights=baseline)]
        nominal_deadline = adapter.certifier.router.deadline
        try:
            if time.perf_counter() < end_generation:
                adapter.certifier.router.deadline = end_generation
                try:
                    offers, model = generate_proposals(adapter, baseline, seed, end_generation)
                    receipt["model"] = model
                    states, _ = evaluate_moves(
                        adapter, baseline, offers, end_generation, stop_errors, receipt["attempts"]
                    )
                finally:
                    adapter.certifier.router.deadline = nominal_deadline
                    timing["finished_s"] = elapsed()
                timing["status"] = "generator_finished"
            else:
                timing.update(finished_s=elapsed(), status="no_generation_time_after_proxy")
            retained, gate = keep_maximum_current_coverage(states)
            receipt["coverage_gate"] = gate
            timing["selection_started_s"] = elapsed()
            adapter.carry = continuation_routes(retained, proxy, carry)
            shared = select_and_continue(
                retained,
                adapter,
                reference_id=gate["reference_id"],
                projection_limit=options["projection_limit"],
                probe_limit=options["probe_limit"],
                future_beam_width=options["future_beam_width"],
                neighbor_pairs=options["neighbor_pairs"],
                stop_exceptions=stop_errors,
            )
        finally:
            context["logs"].extend(adapter.certifier.log)
            context["requests"] += adapter.certifier.router.calls
        current, future = shared["current"], shared["future"]
        if count_targets(current) < gate["maximum"]:
            raise ValueError("Selection dropped a certified current-wave coverage improvement")
        return current, future, package(current, future, end, shared)

    def build_wave(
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
        nonlocal prefix_pending
        final = (
            began
            + dispatch
            - timing["preflight_lead_s"]
            - timing["search_finalization_reserve_s"]
            - clock.now
        )
        prefix = None
        if prefix_pending:
            doc = fallback._prefix_context(
                greedy_template, weather, pending, dispatch, close, end, cutoff, config, options
            )
            evidence, prefix = fallback._replay_prefix(prefix_path, doc, clock, began)
            prefix_pending = False
            final -= prefix["charged_s"]
        else:
            evidence = fallback._fallback(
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
        baseline, logs = evidence["baseline"], evidence["logs"]
        charge = (prefix or {}).get("charged_s", 0.0)
        finished = time.perf_counter() - began + charge
        final_elapsed = final - began + charge

        _, initial_gate = keep_maximum_current_coverage([dict(id="baseline", flights=baseline)])
        receipt = dict(
            attempts=[],
            generation_timing=generation_timing(finished, final_elapsed),
            coverage_gate=initial_gate,
        )
        context.update(
            prefix=prefix, logs=logs, requests=evidence["physical_requests"], receipt=receipt
        )
        try:
            if time.perf_counter() >= final:
                raise ForecastDeadline
            picked, later, stats = relocate(baseline, evidence["pool"], final)
        except (runtime.Deadline, ForecastDeadline):
            if len(receipt["coverage_gate"]["counts"]) > 1:
                raise
            picked, later = baseline, []
            stats = package(picked, later, end, {})
        return picked, stats, later

    return build_wave, optimize
