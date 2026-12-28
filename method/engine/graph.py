"""Model competition for future slots and score routes using insertion feedback."""

from __future__ import annotations

import math
from itertools import combinations
from time import perf_counter

import numpy as np

EPS = 1.0e-6


class _Budget(Exception):
    pass


def _check(deadline):
    if perf_counter() >= deadline:
        raise _Budget


def _compatible(events, occupied, slot):
    return all(abs(t - u) >= slot - EPS for t in events for u in occupied)


def _approx(proxy, route, launch, end, occupied=()):
    fits, land, done = proxy.fit(tuple(route), float(launch))
    if (
        not fits
        or not np.isfinite(land)
        or land > end + EPS
        or land - launch > proxy.limit + EPS
        or not _compatible((launch, land), occupied, proxy.slot)
    ):
        return None
    return float(land), tuple(done)


def opportunity_graph(a, baseline, deadline):
    """Estimate future aircraft slots, overlap between sites, and paired inspection delays."""
    p = a.proxy
    names = sorted(p.index)
    points = [p.index[t] for t in names]
    flights = {r["uav"]: r for r in baseline}
    occupied = list(a.occupied)
    for f in baseline:
        occupied.extend((f["takeoff_s"], f["return_s"]))
    anchor = max([a.dispatch - a.lead, *[f["takeoff_s"] for f in baseline]])
    ready = {
        uid: (flights[uid]["return_s"] + p.turnaround if uid in flights else a.ready[uid])
        for uid in sorted(a.ready)
    }
    cutoff = max(anchor, min(ready.values()) - a.planning_credit)
    opened = cutoff + a.lead
    slots = []
    for uid, ready_at in ready.items():
        if ready_at > cutoff + a.planning_credit + a.ready_span + EPS:
            continue
        stamp = max(ready_at, opened)
        while stamp <= min(a.end - p.service, opened + a.span) + EPS:
            if _compatible((stamp,), occupied, p.slot):
                slots.append((uid, float(stamp)))
            stamp += p.slot
    n, k = len(points), len(slots)
    valid = np.zeros((n, k), dtype=bool)
    lands = np.zeros((n, k))
    done = np.zeros((n, k))
    now = np.ones(n)
    present = {t for f in baseline for t in f["targets"]}
    for i, point in enumerate(points):
        _check(deadline)
        during = _approx(p, [point], a.dispatch, a.end)
        if during:
            now[i] = (during[1][0] - a.dispatch) / p.limit
        for s, (_, t) in enumerate(slots):
            trip = _approx(p, [point], t, a.end, occupied)
            if trip:
                valid[i, s] = True
                lands[i, s], done[i, s] = trip[0], trip[1][0]
    individual = np.asarray(
        [
            min((done[i, s] for s in np.flatnonzero(valid[i])), default=float("inf"))
            for i in range(n)
        ]
    )
    avail = valid.sum(axis=1)
    future_delay = np.asarray(
        [
            min(2.0, max(0.0, (t - a.dispatch) / p.limit - now[i])) if np.isfinite(t) else 2.0
            for i, t in enumerate(individual)
        ]
    )
    single = future_delay / 2.0
    labels = np.zeros((n, n))
    overlap = np.zeros((n, n))
    ordered = np.asarray(p.travel)[np.ix_(points, points)] / p.limit
    # Slot overlap is an input. The delay target comes from separately scheduling both sites.
    for i, j in combinations(range(n), 2):
        _check(deadline)
        vi, vj = np.flatnonzero(valid[i]), np.flatnonzero(valid[j])
        overlap[i, j] = overlap[j, i] = np.count_nonzero(valid[i] & valid[j]) / max(
            1, min(len(vi), len(vj))
        )
        if not len(vi) or not len(vj):
            continue
        best = float("inf")
        lower = individual[i] + individual[j]
        for s in vi:
            u, t = slots[s]
            for z in vj:
                v, q = slots[z]
                if v != u and _compatible((q, lands[j, z]), (t, lands[i, s]), p.slot):
                    best = min(best, done[i, s] + done[j, z])
        if best > lower + EPS:
            for uid, t in slots:
                for seq in ((points[i], points[j]), (points[j], points[i])):
                    joint = _approx(p, seq, t, a.end, occupied)
                    if joint:
                        best = min(best, sum(joint[1]))
        labels[i, j] = labels[j, i] = min(1.0, max(0.0, (best - lower) / p.limit))
    np.fill_diagonal(labels, single)
    features = []
    for i, point in enumerate(points):
        r = [
            float(names[i] in present),
            now[i],
            avail[i] / max(1, k),
            float(p.travel[0, point]) / p.limit,
            float(p.travel[point, 0]) / p.limit,
        ]
        for s, (uid, t) in enumerate(slots):
            reference = slots[s - 1][0] if s else None
            r.extend(
                [
                    float(uid != reference),
                    (t - a.dispatch) / p.limit,
                    float(valid[i, s]),
                    (lands[i, s] - t) / p.limit if valid[i, s] else 0.0,
                    (done[i, s] - t) / p.limit if valid[i, s] else 0.0,
                ]
            )
        features.append(r)
    x = np.clip(np.nan_to_num(features, nan=0.0, posinf=4.0, neginf=-4.0), -4.0, 4.0)
    ordered = np.clip(np.nan_to_num(ordered, nan=2.0, posinf=2.0), 0.0, 2.0)
    shared = overlap * (1.0 / np.sqrt(1.0 + avail)[:, None]) * (1.0 / np.sqrt(1.0 + avail)[None, :])
    adjacency = shared + np.eye(n)
    adjacency /= adjacency.sum(axis=1, keepdims=True)
    record = dict(
        targets=names,
        target_slot_features=x.tolist(),
        common_slot_overlap=overlap.tolist(),
        normalized_messages=adjacency.tolist(),
        directed_travel=ordered.tolist(),
        proxy_supervision=labels.tolist(),
    )
    return names, labels, record


class DecodeNetwork:
    def __init__(self, graph, seed):
        names = graph["targets"]
        self.index = {t: i for i, t in enumerate(names)}
        x = np.asarray(graph["target_slot_features"], dtype=float)
        travel = np.asarray(graph["directed_travel"], dtype=float)
        overlap = np.asarray(graph["common_slot_overlap"], dtype=float)
        delay = np.asarray(graph["proxy_supervision"], dtype=float)
        positive = travel[travel > 0]
        scale = max(1.0e-3, float(np.median(positive))) if positive.size else 1.0
        adj = np.exp(-travel / scale) * (1.0 + overlap)
        np.fill_diagonal(adj, 0.0)
        adj /= np.maximum(1.0e-9, adj.sum(axis=1, keepdims=True))
        rng = np.random.default_rng(seed)

        def weights(n, m):
            return rng.normal(0, 1.0 / math.sqrt(n), (n, m))

        h0 = x @ weights(x.shape[1], 10)
        hm = adj @ x @ weights(x.shape[1], 10)
        i, j = np.indices(travel.shape).reshape(2, -1)
        pair_w = weights(24, 28)

        def embed(messages):
            h = np.tanh(h0 + messages)
            raw = np.column_stack((h[i], h[j], travel[i, j], travel[j, i], overlap[i, j], i == j))
            return np.column_stack((np.tanh(raw @ pair_w), np.ones(len(i))))

        phi = embed(hm)
        saved = np.maximum(0.0, x[:, 4, None] + x[None, :, 3] - travel)
        y = np.tanh(saved / scale) + 0.5 * delay
        theta = np.linalg.solve(phi.T @ phi + 0.06 * np.eye(phi.shape[1]), phi.T @ y.ravel())
        self.aff = (phi @ theta).reshape(travel.shape)
        self.urgency = np.diag(delay)

    def scores(self, before, remaining, options):
        edge = self.aff
        outputs = []
        for op in options:
            r = before[op["uid"]]
            t, pos = op["target"], op["position"]
            i = self.index[t]
            left = self.index[r[pos - 1]] if pos else None
            right = self.index[r[pos]] if pos < len(r) else None
            link = (edge[left, i] if left is not None else 0.0) + (
                edge[i, right] if right is not None else 0.0
            )
            if left is not None and right is not None:
                link -= edge[left, right]
            next_links = [edge[i, self.index[v]] for v in remaining if v != t]
            lookahead = max(next_links, default=0.0) if right is None else 0.0
            outputs.append(
                float(
                    -op["forecast_cost"] + 0.45 * link + 0.25 * lookahead + 0.25 * self.urgency[i]
                )
            )
        return outputs


def fallback_parent_cost(flight, seq, launch, dispatch, service, limit):
    if flight is not None:
        visits = [e for e in flight["events"] if e["action"]["kind"] == "visit"]
        if [e["action"]["target_id"] for e in visits] != list(seq) or float(
            flight["takeoff_s"]
        ) != launch:
            raise ValueError("Parent certificate does not match the physical route")
        cost = (
            sum(float(e["target_completion_time_s"]) - dispatch for e in visits)
            + 0.2 * (float(flight["return_s"]) - launch)
        ) / limit
        if not math.isfinite(cost):
            raise ValueError("Nonfinite certified parent route")
        return cost, "certified_floor"
    # Unchecked prefixes use service time as a lower bound for scoring.
    n = len(seq)
    return (
        n * max(0.0, launch - dispatch) + service * n * (n + 1) / 2 + 0.2 * service * n
    ) / limit, "service_only"


def choose(
    net,
    routes,
    released,
    targets,
    allowed,
    estimate,
    scale,
    branch,
    phase,
    events,
    began,
    all_names,
    clock_check,
    parent_cost,
):
    options = []
    remaining = sorted(set(all_names) - {t for seq in routes.values() for t in seq})
    for t in sorted(targets):
        clock_check()
        for u in sorted(allowed(t)):
            seq = routes[u]
            _, prior, _ = estimate(u, seq)
            source = "proxy"
            if not math.isfinite(prior):
                prior, source = parent_cost(u, seq)
            for pos in range(len(seq) + 1):
                trial = seq[:pos] + (t,) + seq[pos:]
                ok, cost, land = estimate(u, trial)
                if not ok:
                    continue
                cost = (
                    cost
                    - prior
                    + 0.5 * (max(0.0, (land - scale[u][0]) / scale[u][1] - 0.72) / 0.28) ** 2
                )
                returns = [estimate(v, s)[2] for v, s in routes.items() if s and v != u]
                cost += 0.4 * sum(max(0.0, 1.0 - abs(land - v) / scale[u][2]) for v in returns)
                options.append(
                    dict(
                        uid=u,
                        target=t,
                        position=pos,
                        forecast_cost=float(cost),
                        parent_cost=float(prior),
                        parent_cost_source=source,
                        child_return_s=float(land),
                    )
                )
    if not options:
        return None
    scores = net.scores(routes, remaining, options)
    selected = max(range(len(scores)), key=scores.__getitem__)
    clock_check()
    rec = dict(
        id=len(events) + 1,
        branch=branch,
        phase=phase,
        released=released,
        before={u: list(v) for u, v in routes.items()},
        remaining=remaining,
        options=options,
        scores=scores,
        selected=selected,
        ranked_at_s=perf_counter() - began,
    )
    events.append(rec)
    op = options[selected]
    u, t, p = op["uid"], op["target"], op["position"]
    routes[u] = routes[u][:p] + (t,) + routes[u][p:]
    return rec


def generated(net, original, names, estimate, scale, log, began, check, parent_cost):
    ids = sorted(original, key=lambda u: (len(original[u]), u))
    pending = set(names) - {t for seq in original.values() for t in seq}
    occupied = [u for u in ids if original[u]]
    if len(occupied) < 2:
        return
    if pending:
        splits = [{u: list(original[u])} for u in occupied[:2]]
    else:
        splits = []
        for left, right in zip(occupied, occupied[1:]):
            cut = {}
            for u in (left, right):
                seq = original[u]
                i = min(range(len(seq)), key=lambda i: estimate(u, seq[:i] + seq[i + 1 :])[1])
                cut[u] = [seq[i]]
            splits.append(cut)
        splits = splits[:2]
    for branch, released in enumerate(splits, 1):
        routes = {
            u: tuple(t for t in seq if t not in released.get(u, ())) for u, seq in original.items()
        }
        displaced = {t: u for u, seq in released.items() for t in seq}
        steps = []
        while displaced:
            row = choose(
                net,
                routes,
                released,
                displaced,
                lambda t: [u for u in ids if u != displaced[t]],
                estimate,
                scale,
                branch,
                "relocate",
                log["events"],
                began,
                names,
                check,
                parent_cost,
            )
            if row is None:
                break
            steps.append(row["id"])
            del displaced[row["options"][row["selected"]]["target"]]
        if displaced:
            continue
        unassigned = set(pending)
        while True:
            if unassigned:
                row = choose(
                    net,
                    routes,
                    released,
                    unassigned,
                    lambda t: list(released),
                    estimate,
                    scale,
                    branch,
                    "fill",
                    log["events"],
                    began,
                    names,
                    check,
                    parent_cost,
                )
                if row is None:
                    break
                steps.append(row["id"])
                unassigned.remove(row["options"][row["selected"]]["target"])
            elif pending:
                break
            score = sum(len(r) for r in routes.values()) - sum(
                min(1.0e6, estimate(u, r)[1]) for u, r in routes.items()
            ) / max(1, len(names))
            yield branch, list(steps), dict(routes), float(score)
            if not unassigned:
                break


class FeedbackGraph:
    def __init__(self, graph, seed, launch_base, limit):
        self.base = launch_base
        self.limit = limit
        self.index = {t: i for i, t in enumerate(graph["targets"])}
        self.travel = np.asarray(graph["directed_travel"], dtype=float)
        x = np.asarray(graph["target_slot_features"], dtype=float)
        adjacency = np.asarray(graph["normalized_messages"], dtype=float)
        self.x = np.clip(x, -2.0, 2.0)
        self.messages = adjacency @ self.x
        rng = np.random.default_rng(seed)
        dims = (self.x.shape[1], 8)
        self.ws, self.wn = (rng.normal(0.0, 1.0 / math.sqrt(dims[0]), dims) for _ in range(2))
        self.wout = np.zeros(8 * 3 + 5)
        self.trained = []
        self.resolved = {}
        self.cursor = 0
        self.competitive = 0
        self.classes = set()

    def forward(self, targets, launch):
        ids = np.asarray([self.index[t] for t in targets], dtype=int)
        nodes = np.tanh(self.x[ids] @ self.ws + self.messages[ids] @ self.wn)
        travel = self.travel[ids[:-1], ids[1:]]
        weights = 1.0 / (1.0 + travel)
        edges = np.tanh(nodes[:-1] + 0.5 * nodes[1:])
        pooled = (weights[:, None] * edges).sum(axis=0) / max(1.0, weights.sum())
        z = np.concatenate(
            (
                nodes.mean(axis=0),
                nodes[-1],
                pooled,
                [
                    1.0,
                    len(ids) / 5.0,
                    travel.sum(),
                    travel.max(initial=0.0),
                    np.clip((launch - self.base) / self.limit, -1.0, 1.0),
                ],
            )
        )
        prob = 1.0 / (1.0 + math.exp(-float(np.clip(z @ self.wout, -20.0, 20.0))))
        return prob, (ids, nodes, weights, edges, z)

    def learn(self, journal, upto):
        if not self.cursor <= upto <= len(journal):
            raise ValueError("Physical history must be a growing decision-local prefix")
        for row in journal[self.cursor : upto]:
            if (
                not row["fresh"]
                or row["proof"] is None
                or row["outcome"] not in ("feasible", "rejected", "slot_conflict")
            ):
                continue
            key = (row["uav"], row["takeoff_s"], tuple(row["targets"]))
            y = int(row["outcome"] == "feasible")
            if key in self.resolved:
                raise ValueError("Duplicate fresh label for the same route")
            self.resolved[key] = y
            self.classes.add(y)
            prob, (ids, nodes, weights, edges, z) = self.forward(key[2], key[1])
            grad = np.tile(self.wout[:8] / len(ids), (len(ids), 1))
            grad[-1] += self.wout[8:16]
            if len(ids) > 1:
                back = (
                    (1.0 - edges * edges)
                    * self.wout[16:24]
                    * (weights / max(1.0, weights.sum()))[:, None]
                )
                grad[:-1] += back
                grad[1:] += 0.5 * back
            grad *= 1.0 - nodes * nodes
            step = 0.12 * (y - prob) / math.sqrt(1.0 + len(self.trained) / 24.0)
            self.ws += step * (self.x[ids].T @ grad)
            self.wn += step * (self.messages[ids].T @ grad)
            self.wout += step * z
            self.trained.append(row["id"])
        self.cursor = upto

    def rank(self, options, floor, launches):
        total = sum(len(r) for r in floor.values())
        scores = []
        confidence = len(self.trained) / (len(self.trained) + 6.0)
        for opt in options:
            mass = sum(len(r) for r in opt["routes"].values())
            log_success = 0.0
            for uid, seq in opt["routes"].items():
                if not seq or seq == floor[uid]:
                    continue
                key = (uid, launches[uid], tuple(seq))
                known = self.resolved.get(key)
                if known is None:
                    q, _ = self.forward(seq, key[1])
                    q = (1.0 - confidence) * 0.85 + confidence * q
                else:
                    q = float(known)
                log_success += math.log(max(q, 1.0e-9))
            gain = (
                mass
                - total
                + 1.0
                + 0.3 * (1.0 - math.tanh(opt["negative_proxy_score"] / max(1, mass)))
            )
            scores.append(float(math.exp(log_success) * gain))
        competitive = len(options) > 1 and len(self.classes) == 2
        anchor = not competitive or self.competitive % 2 == 1
        if competitive:
            self.competitive += 1
        choice = 0 if anchor else max(range(len(options)), key=scores.__getitem__)
        return choice, anchor, scores
