"""Estimate departure windows and screen alternative groups and visit orders."""

from __future__ import annotations

import math
import time
from bisect import bisect_right
from functools import lru_cache
from itertools import combinations, permutations
from statistics import median

import numpy as np


class ForecastDeadline(Exception):
    pass


def grouping(routes):
    return tuple(sorted(tuple(sorted(route)) for route in routes if route))


@lru_cache(maxsize=2048)
def pair_partitions(points, count):
    if count == 0:
        return ((),) if not points else ()
    if not count <= len(points) <= 2 * count:
        return ()
    first, rest = points[0], points[1:]
    answer = [((first,), *tail) for tail in pair_partitions(rest, count - 1)]
    for index, second in enumerate(rest):
        for tail in pair_partitions(rest[:index] + rest[index + 1 :], count - 1):
            answer.append(((first, second), *tail))
    return tuple(answer)


def representatives(proposals, cheap_score, limit, deadline):
    best = {}
    for routes in proposals:
        if time.perf_counter() >= deadline:
            raise ForecastDeadline
        key = grouping(routes)
        if not key:
            continue
        item = (cheap_score(routes), routes)
        if key not in best or item < best[key]:
            best[key] = item
    if time.perf_counter() >= deadline:
        raise ForecastDeadline
    return [routes for _, routes in sorted(best.values())[:limit]]


def regroup(seeds, ordered_pair, deadline):
    answer = set()
    for seed in seeds:
        if time.perf_counter() >= deadline:
            raise ForecastDeadline
        occupied = [slot for slot, route in enumerate(seed) if route]
        for a, b in combinations(occupied, 2):
            points = tuple(sorted((*seed[a], *seed[b])))
            for groups in pair_partitions(points, 3):
                for spare in range(len(seed)):
                    if spare in (a, b):
                        continue
                    slots = tuple(sorted((a, b, spare)))
                    for members in permutations(groups):
                        if time.perf_counter() >= deadline:
                            raise ForecastDeadline
                        routes = [
                            ordered_pair(group, slot)
                            for group, slot in zip(members, slots, strict=True)
                        ]
                        if all(routes):
                            candidate = list(seed)
                            for slot, route in zip(slots, routes, strict=True):
                                candidate[slot] = route
                            answer.add(tuple(candidate))
    return answer


def mixed_shortlist(ordinary, regrouped, seen, breadth, cheap_score, rank, deadline):
    lanes = [
        sorted(representatives(options - seen, cheap_score, 4 * breadth, deadline), key=rank)
        for options in (ordinary, regrouped)
    ]
    result = {}
    for lane in (*(lane[: breadth // 2] for lane in lanes), *lanes):
        for candidate in lane:
            result.setdefault(grouping(candidate), candidate)
            if len(result) == breadth:
                return sorted(result.values(), key=rank)
    return sorted(result.values(), key=rank)


class WindowProxy:
    def __init__(self, scene, remaining, dispatch, seed, deadline):
        self.targets = tuple(t for t in scene.state.remaining_targets if t.target_id in remaining)
        self.index = {t.target_id: i for i, t in enumerate(self.targets, 1)}
        self.points = (scene.state.base.point, *(t.point for t in self.targets))
        self.ids = tuple(range(1, len(self.points)))
        self.contract = scene.state.contract
        self.dispatch = dispatch
        self.deadline = deadline
        self.forecast = scene.router.evaluator
        positions = np.asarray(self.points, dtype=int)
        delta = (positions[:, None] - positions[None, :]) * self.forecast.spacing_m
        speed = self.forecast.performance.horizontal_airspeed_mps
        distance = np.linalg.norm(delta, axis=-1)
        ratios = []
        for sortie in seed:
            for row in sortie["events"]:
                leg = row["leg"]
                direct = np.linalg.norm(
                    (np.asarray(leg["path"][0]) - leg["path"][-1]) * self.forecast.spacing_m
                )
                if direct >= 600.0:
                    ratios.append(
                        (leg["arrival_time_s"] - leg["departure_time_s"]) * speed / direct
                    )
        detour = max(1.0, median(ratios)) if ratios else 1.0
        self.travel = distance * detour / speed
        self.service = self.contract.service_time_s
        self.horizon = self.contract.horizon_s
        self.limit = self.contract.maximum_sortie_duration_s
        self.slot = self.contract.base_separation_s
        self.turnaround = self.contract.turnaround_time_s
        self.grid = 60.0
        self.project_step = 300.0
        times = np.arange(0.0, self.horizon + self.grid, self.grid)
        knots = self.forecast.valid_times_s
        upper = np.clip(np.searchsorted(knots, times, side="right"), 1, len(knots) - 1)
        alpha = np.clip((times - knots[upper - 1]) / (knots[upper] - knots[upper - 1]), 0.0, 1.0)[
            :, None
        ]

        def sample(name):
            values = self.forecast.fields[name][:, positions[:, 0], positions[:, 1]]
            return values[upper - 1] * (1.0 - alpha) + values[upper] * alpha

        op = self.forecast.operating
        self.safe = (
            (
                np.hypot(sample("wind_u_route_height_mps"), sample("wind_v_route_height_mps"))
                <= op.maximum_sustained_wind_mps
            )
            & (
                np.hypot(sample("gust_u_route_height_mps"), sample("gust_v_route_height_mps"))
                <= op.maximum_gust_wind_mps
            )
            & (sample("precipitation_rate_mm_h") <= op.maximum_precipitation_rate_mm_h)
            & (sample("visibility_m") >= op.minimum_visibility_m)
            & (sample("smoke_fraction") <= op.maximum_smoke_fraction)
        )
        self.fit = lru_cache(maxsize=25000)(self._fit)
        self.rollout = lru_cache(maxsize=4000)(self._rollout)
        self.cheap_score = lru_cache(maxsize=16000)(self.quick)
        self.order_pair = lru_cache(maxsize=4000)(self._order_pair)
        self.neighborhoods = lru_cache(maxsize=4)(self._neighborhoods)
        options = {k: self.project_slots(k) for k in self.ids}
        self.future_options = options
        self.last = {k: times[-1] if len(times) else dispatch for k, times in options.items()}
        self.scarcity = {
            k: (2.0 * self.travel[0, k] + self.service) / self.limit / (1 + len(options[k]))
            for k in self.ids
        }
        self.slot_support = {}

    def check(self):
        if time.perf_counter() >= self.deadline:
            raise ForecastDeadline

    def project_slots(self, point):
        self.check()
        return [
            float(s)
            for s in np.arange(self.dispatch, self.horizon, self.project_step)
            if self.fit((point,), float(s))[0]
        ]

    def weather_at(self, point, seconds):
        return 0 <= seconds <= self.horizon and bool(
            self.safe[min(round(seconds / self.grid), len(self.safe) - 1), point]
        )

    def _fit(self, route, launch):
        t, point, complete = launch, 0, []
        ok = self.weather_at(0, t)
        for nxt in route:
            t += self.travel[point, nxt]
            ok &= self.weather_at(nxt, t) and self.weather_at(nxt, t + self.service)
            t += self.service
            complete.append(float(t))
            point = nxt
        end = float(t + self.travel[point, 0])
        return ok and end - launch <= self.limit and self.weather_at(0, end), end, tuple(complete)

    def urgency(self, point):
        return self.last[point], -self.scarcity[point], point

    def _rollout(self, pending, launch):
        left = list(sorted(pending, key=self.urgency))
        while left and launch < self.horizon:
            self.check()
            arrivals = []
            for slot in range(4):
                depart = launch + slot * self.slot
                k = next((point for point in left if self.fit((point,), depart)[0]), None)
                if k is None:
                    continue
                route = (k,)
                left.remove(k)
                while left:
                    self.check()
                    options = [point for point in left if self.fit(route + (point,), depart)[0]]
                    if not options:
                        break
                    nxt = min(
                        options,
                        key=lambda point: (self.last[point], self.travel[route[-1], point], point),
                    )
                    route += (nxt,)
                    left.remove(nxt)
                arrivals.append(self.fit(route, depart)[1])
            if arrivals:
                launch = (
                    math.ceil((max(arrivals) + self.turnaround) / self.project_step)
                    * self.project_step
                )
            else:
                launch += self.project_step
        return len(left)

    def predicted(self, routes):
        return [
            self.fit(route, self.dispatch + slot * self.slot)
            for slot, route in enumerate(routes)
            if route
        ]

    def score(self, routes, finishes, returns):
        self.check()
        assigned = {p for route in routes for p in route}
        pending = tuple(k for k in self.ids if k not in assigned)
        next_wave = (
            math.ceil((max(returns, default=self.dispatch) + self.turnaround) / self.project_step)
            * self.project_step
        )
        risk = sum(self.scarcity[k] for k in pending)
        return (
            self.rollout(pending, next_wave),
            round(risk, 9),
            -len(assigned),
            float(np.mean(finishes)) if finishes else self.horizon,
            max(returns, default=self.horizon),
        )

    def quick(self, routes):
        self.check()
        predicted = self.predicted(routes)
        assigned = {p for route in routes for p in route}
        return (
            sum(not p[0] for p in predicted),
            sum(self.scarcity[k] for k in self.ids if k not in assigned),
            -len(assigned),
            sum(p[1] for p in predicted),
        )

    def rank(self, routes):
        info = self.predicted(routes)
        return (
            sum(not a[0] for a in info),
            *self.score(routes, [t for a in info for t in a[2]], [a[1] for a in info]),
            routes,
        )

    def repair(self, routes, order):
        work = list(routes)
        assigned = {p for route in work for p in route}
        for k in order:
            self.check()
            if k in assigned:
                continue
            options = []
            for slot, route in enumerate(work):
                depart = self.dispatch + slot * self.slot
                for j in range(len(route) + 1):
                    new = route[:j] + (k,) + route[j:]
                    ok, end, _ = self.fit(new, depart)
                    if ok:
                        old_end = self.fit(route, depart)[1]
                        options.append((end - old_end, end, slot, new))
            if options:
                _, _, slot, work_route = min(options)
                work[slot] = work_route
                assigned.add(k)
        return tuple(work)

    def _order_pair(self, points, slot):
        departure = self.dispatch + slot * self.slot
        feasible = [
            (self.fit(route, departure)[1], route)
            for route in permutations(points)
            if self.fit(route, departure)[0]
        ]
        return min(feasible)[1] if feasible else None

    def _neighborhoods(self, incumbent):
        due = tuple(sorted(self.ids, key=self.urgency))
        pending = tuple(k for k in due if all(k not in route for route in incumbent))
        proposals = set(permutations(incumbent))
        for count in range(1, 5):
            for destroyed in combinations(range(4), count):
                if time.perf_counter() >= self.deadline:
                    raise ForecastDeadline
                empty = tuple(() if i in destroyed else route for i, route in enumerate(incumbent))
                proposals.add(self.repair(empty, due))
                proposals.add(self.repair(empty, (*pending, *due)))
        for target in pending:
            self.check()
            for i, route in enumerate(incumbent):
                for j in range(len(route) + 1):
                    proposals.add(
                        incumbent[:i] + (route[:j] + (target,) + route[j:],) + incumbent[i + 1 :]
                    )
                proposals.add(incumbent[:i] + ((target,),) + incumbent[i + 1 :])
        for i, route in enumerate(incumbent):
            self.check()
            proposals.add(incumbent[:i] + (route[::-1],) + incumbent[i + 1 :])
            for j, k in enumerate(route):
                residual = incumbent[:i] + (route[:j] + route[j + 1 :],) + incumbent[i + 1 :]
                proposals.add(self.repair(residual, (*pending, k, *due)))
        seeds = representatives(proposals, self.cheap_score, len(incumbent), self.deadline)
        return proposals, regroup(seeds, self.order_pair, self.deadline)

    def pool(self, incumbent, seen, breadth):
        ordinary, regrouped = self.neighborhoods(incumbent)
        return mixed_shortlist(
            ordinary, regrouped, seen, breadth, self.cheap_score, self.rank, self.deadline
        )


class WeatherProfileProxy(WindowProxy):
    def __init__(self, scene, remaining, dispatch, seed, deadline):
        self.distances = None
        super().__init__(scene, remaining, dispatch, seed, deadline)
        self.check()
        forecast = self.forecast
        cells = np.asarray(self.points, dtype=int)
        row, col = cells.T
        midpoint = np.rint((cells[:, None, :] + cells[None, :, :]) / 2).astype(int)
        xy = np.column_stack((col * forecast.spacing_m[1], -row * forecast.spacing_m[0])).astype(
            float
        )
        displacement = xy[None, :, :] - xy[:, None, :]
        direct = np.linalg.norm(displacement, axis=-1)
        direction = np.divide(
            displacement,
            direct[:, :, None],
            out=np.zeros_like(displacement),
            where=direct[:, :, None] > 0,
        )

        def sample(field):
            values = forecast.fields[field]
            at_points = values[:, row, col]
            middle = values[:, midpoint[:, :, 0], midpoint[:, :, 1]]
            return (at_points[:, :, None] + at_points[:, None, :] + middle) / 3

        u = sample("wind_u_route_height_mps")
        v = sample("wind_v_route_height_mps")
        rain = sample("precipitation_rate_mm_h")
        nominal = forecast.performance.horizontal_airspeed_mps
        rain_fraction = np.clip(rain / forecast.operating.maximum_precipitation_rate_mm_h, 0.0, 1.0)
        airspeed = nominal * (1.0 - forecast.response.airspeed_loss_at_limit * rain_fraction)
        along = u * direction[:, :, 0] + v * direction[:, :, 1]
        across = -u * direction[:, :, 1] + v * direction[:, :, 0]
        ground = np.sqrt(np.maximum(airspeed**2 - across**2, 0.0)) + along
        ground = np.maximum(forecast.performance.minimum_usable_ground_speed_mps, ground)
        elevation = forecast.terrain[row, col]
        dz = elevation[None, :] - elevation[:, None]
        vertical = np.where(
            dz >= 0,
            forecast.performance.maximum_climb_rate_mps,
            forecast.performance.maximum_descent_rate_mps,
        )
        slope_speed = np.divide(
            direct * vertical, np.abs(dz), out=np.full_like(direct, np.inf), where=dz != 0
        )
        ground = np.minimum(ground, slope_speed)

        detours = []
        for sortie in seed:
            for event in sortie["events"]:
                path = np.asarray(event["leg"]["path"], dtype=float) * forecast.spacing_m
                chord = float(np.linalg.norm(path[-1] - path[0]))
                if chord > 0:
                    length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
                    detours.append(length / chord)
        detour = max(1.0, median(detours)) if detours else 1.0
        self.distances = (direct * detour).tolist()
        seconds = np.asarray(forecast.valid_times_s, dtype=float)
        speed = (ground[1:] + ground[:-1]) * 0.5
        integrated = np.concatenate(
            (np.zeros_like(speed[:1]), np.cumsum(speed * np.diff(seconds)[:, None, None], axis=0)),
            axis=0,
        )
        self.seconds = seconds.tolist()
        self.speeds = speed.transpose(1, 2, 0).tolist()
        self.cumulative = integrated.transpose(1, 2, 0).tolist()
        self.fit.cache_clear()
        self.travel = np.array(
            [
                [self.arrival(a, b, dispatch) - dispatch for b in range(len(cells))]
                for a in range(len(cells))
            ]
        )
        self.future_options = {point: self.project_slots(point) for point in self.ids}
        self.last = {
            k: slots[-1] if slots else dispatch for k, slots in self.future_options.items()
        }
        self.scarcity = {
            k: (self.travel[0, k] + self.travel[k, 0] + self.service)
            / self.limit
            / (1 + len(self.future_options[k]))
            for k in self.ids
        }

    def arrival(self, a, b, departure):
        distance = self.distances[a][b]
        if not distance:
            return departure
        times = self.seconds
        if not times[0] <= departure < times[-1]:
            return math.inf
        speed, distance_at = self.speeds[a][b], self.cumulative[a][b]
        start = bisect_right(times, departure) - 1
        required = distance_at[start] + speed[start] * (departure - times[start]) + distance
        if required > distance_at[-1]:
            return math.inf
        if required == distance_at[-1]:
            return times[-1]
        end = bisect_right(distance_at, required, lo=start) - 1
        return times[end] + (required - distance_at[end]) / speed[end]

    def _fit(self, route, launch):
        if self.distances is None:
            return super()._fit(route, launch)
        time_s, point, finished = launch, 0, []
        ok = self.weather_at(0, launch)
        for nxt in route:
            at = self.arrival(point, nxt, time_s)
            time_s = at + self.service
            ok &= self.weather_at(nxt, at) and self.weather_at(nxt, time_s)
            finished.append(time_s)
            point = nxt
        end = self.arrival(point, 0, time_s)
        return (
            bool(ok and end - launch <= self.limit and self.weather_at(0, end)),
            end,
            tuple(finished),
        )
