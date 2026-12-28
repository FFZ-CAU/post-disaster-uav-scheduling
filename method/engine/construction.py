"""Construct and regroup sorties with a return check after each insertion."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from time import perf_counter

import numpy as np
from graph import EPS, _Budget, _check, _compatible, opportunity_graph


@dataclass(frozen=True)
class RouteState:
    uav: str
    launch: float
    targets: tuple
    step: int | None = None


def _same_flight(flight, key):
    uid, when, sequence = key
    return (
        flight["uav"] == uid
        and abs(flight["takeoff_s"] - when) <= EPS
        and tuple(flight["targets"]) == sequence
    )


class PhysicalInsertions:
    def __init__(self, adapter, journal):
        self.adapter = adapter
        self.journal = journal
        self.cache = {}

    def extend(self, parent, operation, target, position):
        old = parent.targets
        if operation == "add":
            if target in old or not 0 <= position <= len(old):
                raise ValueError("Invalid addition")
            seq = old[:position] + (target,) + old[position:]
        elif operation == "remove":
            if not 0 <= position < len(old) or old[position] != target:
                raise ValueError("Invalid removal")
            seq = old[:position] + old[position + 1 :]
        else:
            raise ValueError(operation)
        uid, launch = parent.uav, parent.launch
        aid = len(self.journal) + 1
        row = dict(
            id=aid,
            uav=uid,
            takeoff_s=launch,
            parent_step=parent.step,
            parent=list(old),
            operation=operation,
            target=target,
            position=position,
            targets=list(seq),
            proof=None,
            fresh=False,
            outcome="deadline",
        )
        self.journal.append(row)
        if not seq:
            row["outcome"] = "empty"
            return RouteState(uid, launch, seq, aid)
        key = uid, launch, seq
        a = self.adapter
        if key in self.cache:
            proof, result = self.cache[key]
            row.update(proof=proof, outcome=result)
        else:
            ledger = a.certifier.log
            before = len(ledger)
            try:
                idx = tuple(a.proxy.index[t] for t in seq)
                flight = a.certify(uid, idx, launch, 0, f"add_{aid}")
            finally:
                if len(ledger) > before:
                    if len(ledger) != before + 1:
                        raise ValueError("One insertion produced multiple assessment entries")
                    proof = before + 1
                    ledger[-1].update(
                        source="incremental_insert", insertion_attempt=aid, insertion_proof=proof
                    )
                    row.update(proof=proof, fresh=True)
            if not row["fresh"]:
                raise ValueError(
                    "Untracked exact assessment or stale certificate reused across decisions"
                )
            result = "rejected"
            if flight is not None:
                if not _same_flight(flight, key):
                    raise ValueError("Physical flight differs from requested insertion")
                land = float(flight["return_s"])
                if not (
                    math.isfinite(land)
                    and launch <= land <= a.end + EPS
                    and land - launch <= a.proxy.limit + EPS
                ):
                    raise ValueError("Physical certifier accepted a return outside the contract")
                conflict = any(
                    abs(t - other) < a.proxy.slot - EPS
                    for t in (launch, land)
                    for other in a.occupied
                )
                result = "slot_conflict" if conflict else "feasible"
            self.cache[key] = (row["proof"], result)
            row["outcome"] = result
        return RouteState(uid, launch, seq, aid) if row["outcome"] == "feasible" else None


def _subsequence(small, large):
    it = iter(large)
    return all(any(v == target for v in it) for target in small)


def fleet_regroup(
    adapter,
    floor,
    names,
    risk,
    checks,
    clock_check,
    offer,
    usable,
    attempts,
    feedback=None,
    events=None,
    decoder=None,
    decode_log=None,
    deadline=None,
    baseline=None,
):
    if len(floor) < 2 or len(names) < 2:
        return
    proxy = adapter.proxy
    ids = sorted(floor, key=lambda uid: (len(floor[uid].targets), floor[uid].launch, uid))
    original = {u: floor[u].targets for u in ids}
    owners = {point: u for u, seq in original.items() for point in seq}
    n_floor = len(owners)
    missing = set(names) - owners.keys()
    scale = max(1.0, proxy.limit)
    risks = {point: risk(point, names) for point in names}
    bank = {u: {original[u]: floor[u]} for u in ids}
    signatures = set()
    physically_offered = set()
    began = getattr(adapter, "began", perf_counter())

    @lru_cache(maxsize=16384)
    def estimate(u, seq):
        launch = floor[u].launch
        if not seq:
            return True, 0.0, launch
        fit, land, done = proxy.fit(tuple(proxy.index[t] for t in seq), launch)
        good = (
            fit
            and math.isfinite(land)
            and len(done) == len(seq)
            and land - launch <= scale + 1.0e-6
            and land <= adapter.end + 1.0e-6
        )
        if not good:
            return False, math.inf, math.inf
        response = sum(t - adapter.dispatch for t in done) / scale
        return True, response + 0.2 * (land - launch) / scale, float(land)

    def insertions(routes, target, allowed, respect_slots):
        options = []
        returns = {u: estimate(u, seq)[2] for u, seq in routes.items() if seq}
        for u in allowed:
            seq = routes[u]
            _, cost, _ = estimate(u, seq)
            for pos in range(len(seq) + 1):
                trial = seq[:pos] + (target,) + seq[pos:]
                ok, new_cost, land = estimate(u, trial)
                if not ok:
                    continue
                conflict = sum(
                    max(0.0, 1.0 - abs(land - other) / max(1.0, proxy.slot))
                    for uid, other in returns.items()
                    if uid != u
                )
                marginal = new_cost - (cost if math.isfinite(cost) else 0.0)
                marginal += 0.35 * respect_slots * conflict
                options.append((marginal, u, trial))
        return options

    def build(anchor, mode, variant):
        clock_check()
        routes = dict(original)
        evicted = set(routes[anchor])
        if mode == 2:
            routes = dict.fromkeys(ids, ())
        else:
            routes[anchor] = ()
            for u in ids:
                seq = routes[u]
                if not seq or u == anchor or mode == 0:
                    continue
                drops = [(estimate(u, seq[:i] + seq[i + 1 :])[1], i) for i in range(len(seq))]
                drops.sort()
                index = drops[variant % min(2, len(drops))][1]
                routes[u] = seq[:index] + seq[index + 1 :]
        if mode != 2:
            fresh = set(missing)
            while fresh:
                clock_check()
                opts = [
                    (m - 0.75 * risks[t][0], t, seq)
                    for t in sorted(fresh)
                    for m, _, seq in insertions(routes, t, [anchor], variant % 2)
                ]
                if not opts:
                    break
                opts.sort()
                choice = variant % min(2, len(opts)) if not routes[anchor] else 0
                _, t, routes[anchor] = opts[choice]
                fresh.remove(t)

        left = set(names) - {t for seq in routes.values() for t in seq}
        while left:
            clock_check()
            choices = []
            for target in sorted(left):
                allowed = [u for u in ids if mode == 2 or target not in evicted or u != anchor]
                options = sorted(insertions(routes, target, allowed, variant % 2))
                if not options:
                    continue
                value, uid, seq = options[0]
                # Regret uses two distinct aircraft as alternatives.
                second = next((m for m, u, _ in options if u != uid), value + 1.0)
                regret = min(2.0, second - value)
                priority = value - (0.35 + 0.35 * (variant % 2)) * regret - risks[target][0]
                choices.append((priority, target, uid, seq))
            if not choices:
                break
            _, target, uid, routes[uid] = min(choices)
            left.remove(target)
        covered = {t for seq in routes.values() for t in seq}
        landings = [estimate(u, seq)[2] for u, seq in routes.items() if seq]
        clashes = sum(
            max(0.0, 1.0 - abs(a - b) / max(1.0, proxy.slot))
            for a, b in combinations(landings, 2)
            if math.isfinite(a) and math.isfinite(b)
        )
        cost = sum(estimate(u, seq)[1] for u, seq in routes.items())
        score = sum(risks[t][0] for t in sorted(covered)) - min(cost, 1.0e6) - clashes
        return routes, score

    def changed(routes):
        return [u for u in ids if routes[u] != original[u]]

    def signature(routes):
        return tuple(routes[u] for u in ids)

    def transfers(routes):
        return sum(t in owners and owners[t] != u for u, seq in routes.items() for t in seq)

    def new_record(routes, score, origin):
        row = dict(
            id=len(attempts) + 1,
            routes={u: list(routes[u]) for u in ids},
            changed_uids=changed(routes),
            target_count=sum(map(len, routes.values())),
            prediction_score=float(score),
            status="proposed",
            origin=origin,
            transferred_points=transfers(routes),
        )
        attempts.append(row)
        return row

    def assess_lane(uid, seq, check=clock_check):
        if seq in bank[uid]:
            return bank[uid][seq]
        root = floor[uid]
        if not seq:
            for target in reversed(root.targets):
                check()
                root = checks.extend(root, "remove", target, len(root.targets) - 1)
                if root is None:
                    return None
                bank[uid][root.targets] = root
            return root
        starts = [state for old, state in bank[uid].items() if old and _subsequence(old, seq)]
        starts.sort(key=lambda state: (-len(state.targets), state.targets))
        empty = RouteState(uid, root.launch, ())
        for state in [*starts[:1], empty]:
            for idx, target in enumerate(seq):
                if target in state.targets:
                    continue
                check()
                state = checks.extend(state, "add", target, idx)
                if state is None:
                    break
                bank[uid][state.targets] = state
            else:
                return state
        return None

    def release(states, row):
        routes = {u: states[u].targets for u in ids}
        key = signature(routes)
        if key in physically_offered:
            row["status"] = "duplicate"
            return None
        if not usable(states):
            row["status"] = "slot_conflict"
            return None
        focus = [t for u in changed(routes) for t in routes[u] if owners.get(t) != u]
        links = sorted({tuple(link) for t in focus for link in risks[t][1]})
        made = offer(states, "fleet_joint_regroup", row["prediction_score"], focus, links)
        if made is None:
            row["status"] = "duplicate"
            return None
        made["fleet_attempt"] = row["id"]
        physically_offered.add(key)
        row.update(status="emitted", offer_id=made["id"])
        return made

    bits = {t: 1 << i for i, t in enumerate(names)}

    def recombine():
        beam = [(0, 0.0, (), {})]
        for u in ids:
            clock_check()
            lane = sorted(
                bank[u].values(),
                key=lambda s: (-len(s.targets), estimate(u, s.targets)[1], s.targets),
            )
            choices = [
                (s, sum(bits[t] for t in s.targets), estimate(u, s.targets)[1]) for s in lane[:16]
            ]
            partial = []
            for mask, cost, seqs, states in beam:
                for state, smask, addition in choices:
                    if mask & smask:
                        continue
                    trial = {**states, u: state}
                    if usable(trial):
                        partial.append(
                            (
                                mask | smask,
                                cost + min(addition, 1.0e6),
                                seqs + (state.targets,),
                                trial,
                            )
                        )
            partial.sort(key=lambda item: (-item[0].bit_count(), item[1], item[2]))
            beam = partial[:64]
        for mask, cost, _, states in beam:
            if mask.bit_count() < n_floor:
                break
            routes = {u: s.targets for u, s in states.items()}
            if (
                len(changed(routes)) < 2
                or not transfers(routes)
                or signature(routes) in physically_offered
            ):
                continue
            score = sum(risks[t][0] for seq in routes.values() for t in seq) - cost
            row = new_record(routes, score, "certified_route_pool")
            made = release(states, row)
            if made:
                yield made
                return

    if decoder is not None:
        from graph import fallback_parent_cost, generated

        class DecodeShareSpent(Exception):
            pass

        now = perf_counter()
        until = now + 0.4 * max(0.0, deadline - now)

        def decode_clock():
            clock_check()
            if perf_counter() >= until:
                raise DecodeShareSpent

        scale_info = {u: (floor[u].launch, scale, max(1.0, proxy.slot)) for u in ids}
        certificates = {
            (f["uav"], float(f["takeoff_s"]), tuple(f["targets"])): f for f in (baseline or ())
        }

        @lru_cache(maxsize=128)
        def parent_cost(uid, seq):
            launch = floor[uid].launch
            return fallback_parent_cost(
                certificates.get((uid, launch, seq)),
                seq,
                launch,
                adapter.dispatch,
                proxy.service,
                scale,
            )

        try:
            stream = generated(
                decoder,
                original,
                names,
                estimate,
                scale_info,
                decode_log,
                began,
                decode_clock,
                parent_cost,
            )
            for branch, step_ids, routes, score in stream:
                decode_clock()
                sig = signature(routes)
                if sig in physically_offered or len(changed(routes)) < 2 or not transfers(routes):
                    continue
                pid = len(decode_log["proposals"]) + 1
                decode_log["proposals"].append(
                    dict(
                        id=pid,
                        branch=branch,
                        step_ids=step_ids,
                        routes={u: list(seq) for u, seq in routes.items()},
                        score=score,
                    )
                )
                row = new_record(routes, score, "graph_decode")
                row.update(decode_proposal=pid, decode_journal_prefix=len(checks.journal))
                states = dict(floor)
                try:
                    for u in sorted(changed(routes), key=lambda u: (len(routes[u]), u)):
                        state = assess_lane(u, routes[u], decode_clock)
                        if state is None:
                            row.update(status="route_rejected", failed_uid=u)
                            break
                        states[u] = state
                    else:
                        made = release(states, row)
                        if made:
                            yield made
                finally:
                    if row["status"] == "proposed":
                        row["status"] = "deadline"
        except DecodeShareSpent:
            pass
        yield from recombine()

    for variant in range(max(2, len(ids))):
        for offset in range(len(ids)):
            candidates = []
            for mode in (0, 1, 2):
                anchor = ids[offset]
                routes, score = build(anchor, mode, variant)
                key = signature(routes)
                if key in signatures or len(changed(routes)) < 2 or not transfers(routes):
                    continue
                signatures.add(key)
                n = sum(map(len, routes.values()))
                if n >= n_floor:
                    candidates.append((-n, -score, mode, routes))
            candidates.sort(key=lambda item: item[:3])
            while candidates:
                decision = None
                pos = 0
                if feedback is not None:
                    clock_check()
                    options = [
                        dict(
                            routes={u: list(seq) for u, seq in route.items()},
                            mode=op,
                            negative_proxy_score=float(neg),
                        )
                        for _, neg, op, route in candidates
                    ]
                    launches = {u: floor[u].launch for u in ids}
                    starting = {u: list(original[u]) for u in ids}
                    feedback.learn(checks.journal, len(checks.journal))
                    pos, anchor, values = feedback.rank(options, starting, launches)
                    clock_check()
                    decision = len(events) + 1
                    events.append(
                        dict(
                            id=decision,
                            journal_prefix=len(checks.journal),
                            fleet_prefix=len(attempts),
                            options=options,
                            selected=pos,
                            scores=values,
                            anchor=anchor,
                            launches=launches,
                            floor=starting,
                            training_ids=list(feedback.trained),
                            ranked_at_s=perf_counter() - began,
                        )
                    )
                _, neg, mode, routes = candidates.pop(pos)
                row = new_record(
                    routes, -neg, ("evacuate", "evacuate_and_displace", "full_rebuild")[mode]
                )
                if decision is not None:
                    row["feedback_decision"] = decision
                row["anchor"] = ids[offset] if mode != 2 else None
                states = dict(floor)
                try:
                    order = sorted(
                        row["changed_uids"],
                        key=lambda u: (abs(len(routes[u]) - len(original[u])), len(routes[u]), u),
                    )
                    for uid in order:
                        clock_check()
                        state = assess_lane(uid, routes[uid])
                        if state is None:
                            row.update(status="route_rejected", failed_uid=uid)
                            break
                        states[uid] = state
                    else:
                        made = release(states, row)
                        if made:
                            yield made
                finally:
                    if row["status"] == "proposed":
                        row["status"] = "deadline"
                yield from recombine()
                yield None


def generate_proposals(adapter, baseline, seed, deadline):
    receipt = dict(
        proposals_emitted=0,
        insertions=[],
        fleet_attempts=[],
        feedback=[],
        decode=dict(network=None, events=[], proposals=[]),
        stop_reason="not_started",
    )

    def stream():
        try:
            _check(deadline)
            if not adapter.proxy.ids or not adapter.ready:
                receipt["stop_reason"] = "no_available_actions"
                return
            names, labels, record = opportunity_graph(adapter, baseline, deadline)
            from graph import DecodeNetwork, FeedbackGraph

            feedback = FeedbackGraph(
                record, int(seed), float(adapter.dispatch), float(adapter.proxy.limit)
            )
            decoder = DecodeNetwork(record, int(seed))
            for proposal in _construct(
                adapter,
                baseline,
                names,
                labels,
                deadline,
                receipt["insertions"],
                receipt["fleet_attempts"],
                feedback=feedback,
                events=receipt["feedback"],
                decoder=decoder,
                decode_log=receipt["decode"],
            ):
                try:
                    _check(deadline)
                except _Budget:
                    if "fleet_attempt" in proposal:
                        entry = receipt["fleet_attempts"][proposal["fleet_attempt"] - 1]
                        entry.update(status="deadline_before_handoff")
                        entry.pop("offer_id", None)
                    raise
                receipt["proposals_emitted"] += 1
                receipt["stop_reason"] = "yielded_to_certifier"
                yield proposal
            receipt["stop_reason"] = "operators_exhausted"
        except _Budget:
            receipt["stop_reason"] = "generation_deadline"

    return stream(), receipt


def _construct(
    adapter,
    baseline,
    names,
    predictions,
    deadline,
    journal=None,
    fleet_attempts=None,
    feedback=None,
    events=None,
    decoder=None,
    decode_log=None,
):
    from collections import deque

    if journal is None:
        journal = []
    if fleet_attempts is None:
        fleet_attempts = []
    checks = PhysicalInsertions(adapter, journal)
    p = adapter.proxy
    floor = {
        f["uav"]: RouteState(f["uav"], float(f["takeoff_s"]), tuple(f["targets"])) for f in baseline
    }
    occupied = list(adapter.occupied) + [f["takeoff_s"] for f in baseline]
    for uid in sorted(adapter.ready):
        if uid in floor:
            continue
        launch = max(adapter.dispatch, adapter.ready[uid])
        while launch <= adapter.close + EPS:
            if _compatible((launch,), occupied, p.slot):
                floor[uid] = RouteState(uid, float(launch), ())
                occupied.append(launch)
                break
            launch += p.slot
    tids = {name: i for i, name in enumerate(names)}
    pairs = (predictions + predictions.T) * 0.5
    solo = np.diag(pairs).copy()
    np.fill_diagonal(pairs, 0.0)
    costs = {}

    def flight_cost(uid, seq):
        _check(deadline)
        key = uid, seq
        if key not in costs:
            if not seq:
                costs[key] = 0.0
            else:
                origin = floor[uid].launch
                route = tuple(p.index[v] for v in seq)
                fits, land, done = p.fit(route, origin)
                if len(done) != len(seq) or not np.isfinite(land) or not np.isfinite(done).all():
                    stops = [0, *route]
                    stamp = origin
                    done = []
                    for before, after in zip(stops, stops[1:]):
                        stamp += p.service + p.travel[before, after]
                        done.append(stamp)
                    land = stamp + p.travel[route[-1], 0]
                cost = sum(t - adapter.dispatch for t in done) + 0.2 * (land - adapter.dispatch)
                excess = max(0.0, land - origin - p.limit)
                costs[key] = float(
                    np.nan_to_num(
                        (cost + len(seq) * excess) / p.limit, nan=1.0e6, posinf=1.0e6, neginf=1.0e6
                    )
                )
        return costs[key]

    def risk(t, unscheduled):
        relevant = sorted(
            ((float(pairs[tids[t], tids[v]]), v) for v in unscheduled if v != t),
            key=lambda item: (-item[0], item[1]),
        )[:2]
        return float(solo[tids[t]]) + sum(weight for weight, v in relevant), [
            (t, v) for weight, v in relevant if weight > EPS
        ]

    def signature(states):
        return tuple((uid, state.targets) for uid, state in sorted(states.items()))

    def actions(states):
        scheduled = {t for state in states.values() for t in state.targets}
        missing = set(names) - scheduled
        risks = {t: risk(t, missing) for t in names}
        adds, relocations, exchanges = [], [], []
        for uid, state in sorted(states.items()):
            old = state.targets
            before = flight_cost(uid, old)
            for target in sorted(missing):
                value, links = risks[target]
                for pos in range(len(old) + 1):
                    added = old[:pos] + (target,) + old[pos:]
                    delta = flight_cost(uid, added) - before - value
                    adds.append((delta, ((uid, "add", target, pos),), links))
        adds.sort()
        if adds:
            yield adds.pop(0)
        for uid, state in sorted(states.items()):
            old = state.targets
            before = flight_cost(uid, old)
            for i, target in enumerate(old):
                reduced = old[:i] + old[i + 1 :]
                remove = (uid, "remove", target, i)
                for other, dest in sorted(states.items()):
                    receiver = reduced if other == uid else dest.targets
                    for pos in range(len(receiver) + 1):
                        new = receiver[:pos] + (target,) + receiver[pos:]
                        if other == uid and new == old:
                            continue
                        delta = flight_cost(other, new) - before
                        if other != uid:
                            delta += flight_cost(uid, reduced) - flight_cost(other, receiver)
                        delta += risks[target][0] * (pos / max(1, len(new)) - i / max(1, len(old)))
                        ops = (remove, (other, "add", target, pos))
                        relocations.append((delta, ops, risks[target][1]))
                for fresh in sorted(missing):
                    value, links = risks[fresh]
                    for pos in range(len(reduced) + 1):
                        new = reduced[:pos] + (fresh,) + reduced[pos:]
                        delta = flight_cost(uid, new) - before - value + risks[target][0]
                        exchanges.append((delta, (remove, (uid, "add", fresh, pos)), links))
        tables = [deque(sorted(items)) for items in (adds, relocations, exchanges)]
        while any(tables):
            for q in tables:
                if q:
                    yield q.popleft()

    def usable(states):
        targets = [t for state in states.values() for t in state.targets]
        if len(targets) != len(set(targets)):
            return False
        used = list(adapter.occupied)
        floor_flights = {f["uav"]: f for f in baseline}
        for uid, state in states.items():
            if not state.targets:
                continue
            if state.step is None:
                trip = floor_flights[uid]
            else:
                proof = journal[state.step - 1]["proof"]
                trip = adapter.certifier.log[proof - 1]["certified_flights"][0]
            times = (state.launch, trip["return_s"])
            if not _compatible(times, used, p.slot):
                return False
            used.extend(times)
        return True

    visited = {signature(floor)}
    floor_size = sum(len(state.targets) for state in floor.values())

    def offer(trial, operation, score, focus, links):
        key = signature(trial)
        if key in visited or not usable(trial):
            return None
        visited.add(key)
        edits = []
        for uid, state in trial.items():
            if state.targets != floor[uid].targets:
                entry = journal[state.step - 1]
                edits.append(
                    dict(
                        uav=uid,
                        takeoff_s=state.launch,
                        targets=list(state.targets),
                        insertion_id=state.step,
                        proof=entry["proof"],
                    )
                )
        return dict(
            id=f"contention_{len(visited) - 1:03d}",
            operation=operation,
            edits=edits,
            model_score=float(score),
            source_points=list(dict.fromkeys(focus)),
            opportunity_pairs=[list(edge) for edge in links],
        )

    def neighborhood():
        queue = deque([(floor, actions(floor), 0)])
        while queue:
            _check(deadline)
            base, options, level = queue.popleft()
            action = next(options, None)
            if action is None:
                continue
            queue.append((base, options, level))
            cost, ops, links = action
            trial = dict(base)
            for uid, kind, target, pos in ops:
                _check(deadline)
                step = checks.extend(trial[uid], kind, target, pos)
                if step is None:
                    yield None
                    break
                trial[uid] = step
            else:
                operation = (
                    "return_checked_insert"
                    if len(ops) == 1
                    else (
                        "return_checked_exchange"
                        if ops[0][2] != ops[1][2]
                        else "return_checked_relocate"
                    )
                )
                made = offer(trial, operation, -cost, [op[2] for op in ops], links)
                yield made
                if made and level < len(names) and len(queue) < max(2, len(floor)):
                    queue.appendleft((trial, actions(trial), level + 1))

    def rebuild_lane(uid, remaining, alternate_anchor=False):
        root = floor[uid]
        state = RouteState(uid, root.launch, ())
        left = set(remaining)
        focus, used_links, value = [], [], 0.0
        while left:
            before = flight_cost(uid, state.targets)
            options = []
            for target in sorted(left):
                urgency, links = risk(target, left)
                for pos in range(len(state.targets) + 1):
                    seq = state.targets[:pos] + (target,) + state.targets[pos:]
                    marginal = flight_cost(uid, seq) - before - urgency
                    options.append((marginal, target, pos, links))
            options.sort()
            if not state.targets and alternate_anchor and len(options) > 1:
                options = options[1:] + options[:1]
            for marginal, target, pos, links in options:
                _check(deadline)
                extended = checks.extend(state, "add", target, pos)
                if extended is None:
                    yield None
                    continue
                state = extended
                left.remove(target)
                focus.append(target)
                used_links.extend(links)
                value -= marginal
                trial = dict(floor)
                trial[uid] = state
                made = None
                if sum(len(lane.targets) for lane in trial.values()) >= floor_size:
                    made = offer(trial, "return_checked_rebuild", value, focus, used_links)
                yield made
                break
            else:
                return

    def from_empty():
        lanes = sorted(floor, key=lambda uid: (len(floor[uid].targets), floor[uid].launch, uid))
        for alternate in (False, True):
            for uid in lanes:
                reserved = {t for other, s in floor.items() if other != uid for t in s.targets}
                possible = set(names) - reserved
                if possible:
                    yield from rebuild_lane(uid, possible, alternate)

    local = neighborhood()
    first = next(local, None)
    if first is not None:
        yield first
    collective = fleet_regroup(
        adapter,
        floor,
        names,
        risk,
        checks,
        lambda: _check(deadline),
        offer,
        usable,
        fleet_attempts,
        feedback,
        events,
        decoder,
        decode_log,
        deadline,
        baseline=baseline,
    )
    singles = from_empty()
    sources = deque((collective, singles, local))
    while sources:
        _check(deadline)
        source = sources.popleft()
        try:
            proposed = next(source)
        except StopIteration:
            continue
        fleet_id = proposed.get("fleet_attempt") if proposed else None
        if fleet_id and fleet_attempts[fleet_id - 1].get("decode_proposal"):
            sources.appendleft(source)
        else:
            sources.append(source)
        if proposed is not None:
            yield proposed
