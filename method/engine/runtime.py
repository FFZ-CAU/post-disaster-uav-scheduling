"""Read scenario inputs, isolate archived results and time physical queries."""

from __future__ import annotations

import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

ENGINE = Path(__file__).resolve().parent
CONFIG = ENGINE.parent / "config.json"
DATA = Path(os.environ["FLOOD_INPUTS"]).resolve()
OUTPUT = Path(os.environ["FLOOD_WORK"]).resolve()
start = time.perf_counter()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    scratch = target.with_suffix(target.suffix + ".part")
    scratch.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"
    )
    scratch.replace(target)


@lru_cache(maxsize=1)
def load_case(case):
    spec = read(DATA / "cases" / f"{case}.json")
    weather = next(w for w in read(DATA / "issued_weather.json") if w["id"] == spec["weather_id"])
    return spec, weather


def protect():
    results = (DATA / "results").resolve()

    def check(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            p = Path(os.fsdecode(args[0])).resolve()
            if p.is_relative_to(results):
                raise PermissionError("Archived outputs cannot be used by the planner")

    sys.addaudithook(check)


@lru_cache(maxsize=1)
def cfg():
    return read(CONFIG)


class Deadline(Exception):
    pass


class QueryRouter:
    def __init__(self, scene, deadline):
        from scene import fresh_router

        self.router = fresh_router(scene)
        self.router.owner = self
        self.deadline = deadline
        self.calls = 0

    def __getattr__(self, key):
        return getattr(self.router, key)

    def check(self):
        if time.perf_counter() >= self.deadline:
            raise Deadline("Planning deadline reached")

    def earliest_safe_leg(self, start, goal, *, earliest_departure_s, latest_arrival_s):
        self.check()
        leg = self.router.earliest_safe_leg(
            start,
            goal,
            earliest_departure_s=earliest_departure_s,
            latest_arrival_s=latest_arrival_s,
        )
        self.calls += 1
        self.check()
        return leg
