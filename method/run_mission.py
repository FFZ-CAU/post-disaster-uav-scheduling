"""Plan an inspection mission using weather available at dispatch."""

import time

START = time.perf_counter()
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

HERE = Path(__file__).resolve().parent


def worker(opt):
    import psutil

    proc = psutil.Process()
    proc.cpu_affinity([opt.core])
    if not hasattr(os, "sched_getaffinity"):
        os.sched_getaffinity = lambda pid: set(psutil.Process(pid or None).cpu_affinity())
    sys.path.insert(0, str(HERE / "engine"))
    import runtime as io

    io.start = START
    import fallback
    import forecasts
    import mission
    from scheduling import plan_waves

    spec, weather = io.load_case(opt.case)
    archive, weather_at = forecasts.configure(spec, weather)
    config = io.read(io.CONFIG)
    config.update(case=opt.case, seed=opt.seed, task_utc=spec["task_utc"])
    io.save(mission.PROTOCOL, config)
    prefix = opt.output / "common_prefix.json"
    if opt.phase == "source":
        build = fallback.capture_prefix(
            io.start, prefix, config["constructive"], metadata={"case": opt.case, "seed": opt.seed}
        )
        try:
            mission.mission("forecast_joint", archive, weather_at, build)
        except fallback.PrefixCaptured:
            return
        raise RuntimeError("No active first decision was reached")
    build, optimize = plan_waves(config["constructive"], prefix_path=prefix, seed=opt.seed)
    mission.mission("forecast_joint", archive, weather_at, build, optimize)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=HERE.parent / "data")
    cli.add_argument("--case", required=True, help="Case identifier in scenario_index.csv")
    cli.add_argument("--seed", choices=(1, 2, 3), type=int, default=1)
    cli.add_argument("--core", type=int, help="An available CPU core")
    cli.add_argument("--output", type=Path, required=True, help="New results directory")
    cli.add_argument(
        "--phase",
        choices=("dispatch", "source", "plan"),
        default="dispatch",
        help=argparse.SUPPRESS,
    )
    opt = cli.parse_args()
    opt.data = opt.data.resolve()
    opt.output = opt.output.resolve()
    if opt.phase != "dispatch":
        return worker(opt)
    if opt.output.is_relative_to(opt.data) or opt.output.is_relative_to(HERE):
        cli.error("Choose an output directory outside the method and data folders")
    with (opt.data / "scenario_index.csv").open(encoding="utf-8", newline="") as fd:
        cases = {r["case"]: r for r in csv.DictReader(fd)}
    if opt.case not in cases:
        cli.error("Unknown case, see data/scenario_index.csv")
    import psutil

    permitted = psutil.Process().cpu_affinity()
    if opt.core is None:
        opt.core = permitted[0]
    if opt.core not in permitted:
        cli.error("Selected CPU is unavailable")
    opt.output.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        FLOOD_INPUTS=str(opt.data),
        FLOOD_CASE=opt.case,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="0",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    with TemporaryDirectory(prefix="inspection_") as temporary:
        env.setdefault("NUMBA_CACHE_DIR", str(Path(gettempdir()) / "uav_inspection_numba"))
        work_root = Path(temporary)
        args = [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "--data",
            str(opt.data),
            "--case",
            opt.case,
            "--seed",
            str(opt.seed),
            "--core",
            str(opt.core),
            "--output",
            str(work_root),
        ]
        for phase in ("source", "plan"):
            work = work_root / phase
            work.mkdir()
            began = time.perf_counter()
            subprocess.run(
                args + ["--phase", phase], cwd=work, env=dict(env, FLOOD_WORK=str(work)), check=True
            )
            if phase == "source":
                elapsed = time.perf_counter() - began
                prefix = work_root / "common_prefix.json"
                record = json.loads(prefix.read_bytes())
                if elapsed < record["source_elapsed_s"]:
                    raise RuntimeError("Inconsistent prefix wall time")
                record["source_worker_elapsed_s"] = record["source_elapsed_s"]
                record["source_elapsed_s"] = elapsed
                prefix.write_text(
                    json.dumps(record, allow_nan=False, ensure_ascii=False, indent=2),
                    encoding="utf8",
                )
        plan = json.loads((work_root / "plan/forecast_joint/plan.json").read_bytes())
        start = plan["start_s"]

        def relative(stamp):
            return stamp - start

        sorties = []
        for flight in plan["dispatches"]:
            visits = [
                {"site": item["id"], "completed_s": relative(item["completion_s"])}
                for item in flight["completed"]
            ]
            paths = [dict(target=leg["target"], cells=leg["path"]) for leg in flight["itinerary"]]
            sorties.append(
                dict(
                    aircraft=flight["uav"],
                    wave=flight["epoch"],
                    takeoff_s=relative(flight["takeoff_s"]),
                    visits=visits,
                    return_s=relative(flight["return_s"]),
                    path=paths,
                    preflight_s=relative(flight["preflight"]["checked_s"]),
                    energy_j=flight["modeled_energy_j"],
                )
            )
        completed = [v["completed_s"] for flight in sorties for v in flight["visits"]]
        finish = [f["return_s"] for f in sorties]
        result = dict(
            case=opt.case,
            seed=opt.seed,
            task_utc=plan["task_utc"],
            sites_completed=len(completed),
            unassigned=plan["unassigned"],
            mission_success=not plan["unassigned"] and all(f["passed"] for f in plan["dispatches"]),
            mean_site_s=sum(completed) / len(completed) if completed else None,
            last_site_s=max(completed, default=None),
            final_return_s=max(finish, default=None),
            onsite_compute_s=sum(c["wall_s"] for c in plan["compute"]),
            waits=[
                dict(kind=w["kind"], start_s=relative(w["from_s"]), end_s=relative(w["to_s"]))
                for w in plan["waits"]
            ],
            sorties=sorties,
        )
        (opt.output / "mission.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(opt.output / "mission.json")


if __name__ == "__main__":
    main()
