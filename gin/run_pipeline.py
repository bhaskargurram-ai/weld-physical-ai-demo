#!/usr/bin/env python3
"""GinWorld end-to-end pipeline runner (docs/GIN.md).

    fetch -> ingest -> simulate -> export -> curate -> cosmos

simulate = GinSim (docs/GIN.md section 7): simulated gin sensor streams FOR ILLUSTRATION, paired with the real
archival gin footage; every record is flagged synthetic and the copilot labels it SIMULATED.

Each stage is a gin.* package CLI; this script only sequences them, wires env, times them and prints a
summary (same shape as scripts/run_pipeline.py for the welding demo). Examples::

    python -m gin.run_pipeline                               # everything, mosaicod auto-detected
    python -m gin.run_pipeline --offline --backend lite      # laptop rehearsal, no services, no GPU
    python -m gin.run_pipeline --fetch-images 120            # class-balanced subset of the 6,301 camera images
    python -m gin.run_pipeline --only cosmos --limit-images 40
    python -m gin.run_pipeline --skip cosmos                 # what the GPU pod runs before the model servers are up

Environment: GIN_DATA_DIR (default gin/data), MOSAICO_HOST/PORT, MOSAICO_OFFLINE, CURATE_BACKEND, COSMOS_*.
The repo .env is loaded for variables that are not already set.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
STAGES = ["fetch", "ingest", "simulate", "export", "curate", "cosmos"]
TITLES = {
    "fetch": "Fetch real public data (USDA gin camera, gin trials, films)",
    "ingest": "Ingest into Mosaico (one sequence per day / lot / run / video)",
    "simulate": "GinSim: simulated gin sensors (illustration) on real archival footage, into Mosaico",
    "export": "Export curation inputs (videos + class-balanced camera frames)",
    "curate": "Curate (NVIDIA Cosmos Curator: cut / caption / embed / filter)",
    "cosmos": "NVIDIA Cosmos 3: classify frames, describe clips, what-ifs",
}


def load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.removeprefix("export ").split("=", 1)
        key, val = key.strip(), val.strip()
        if val[:1] in ("'", '"') and val.count(val[0]) >= 2:
            val = val[1:val.index(val[0], 1)]
        elif " #" in val:
            val = val.split(" #", 1)[0].strip()
        if key and val and key not in os.environ:
            os.environ[key] = val


def mosaico_up(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.5):
            return True
    except OSError:
        return False


def data_dir() -> Path:
    sys.path.insert(0, str(REPO))
    from gin import config
    return config.data_dir()


def commands(stage: str, a: argparse.Namespace) -> list[list[str]]:
    one = _command(stage, a)
    if stage == "simulate":   # the new gin_session records go into Mosaico too
        return [one, _command("ingest", a)]
    return [one]


def _command(stage: str, a: argparse.Namespace) -> list[str]:
    py = [sys.executable, "-m"]
    if stage == "fetch":
        cmd = py + ["gin.fetch"]
        if a.fetch_images not in (None, "", "all"):
            cmd += ["--max-images", str(a.fetch_images)]
        return cmd
    if stage == "ingest":
        return py + ["gin.mosaico", "ingest"] + (["--offline"] if a.offline else [])
    if stage == "simulate":
        return py + ["gin.sim", "--sessions", str(a.sim_sessions), "--seconds", str(a.sim_seconds)]
    if stage == "export":
        return py + ["gin.mosaico", "export", "--max-images", str(a.export_images)]
    if stage == "curate":
        return py + ["gin.curate", "--backend", a.backend]
    if stage == "cosmos":
        return py + ["gin.cosmos", "warm", "--limit-images", str(a.limit_images), "--limit-clips", str(a.limit_clips),
                     "--limit-explain", str(a.limit_explain), "--preset", a.preset]
    raise ValueError(stage)


def summary_of(stage: str) -> str:
    d = data_dir()
    try:
        if stage == "fetch":
            rep = d / "raw" / "fetch_report.json"
            return f"{len(list((d / 'raw').glob('*/')))} sources" + (" (see raw/fetch_report.json)" if rep.exists() else "")
        if stage == "ingest":
            kinds: dict[str, int] = {}
            for m in (d / "generated").glob("*/meta.json"):
                k = json.loads(m.read_text()).get("kind", "?")
                kinds[k] = kinds.get(k, 0) + 1
            return ", ".join(f"{v} {k}" for k, v in sorted(kinds.items())) or "no records"
        if stage == "simulate":
            n = ev = 0
            for m in (d / "generated").glob("SIM_*/meta.json"):
                n += 1
                ev += int(json.loads(m.read_text()).get("n_anomalies") or 0)
            return f"{n} simulated sessions, {ev} anomalies (SIMULATED signals, real footage)"
        if stage == "export":
            ex = d / "export"
            return f"{len(list(ex.glob('*.mp4')))} videos, {len(list(ex.glob('*.json'))) - len(list(ex.glob('*.mp4')))} camera frames"
        if stage == "curate":
            rows = [json.loads(x) for x in (d / "curated" / "manifest.jsonl").read_text().splitlines() if x.strip()]
            kept = sum(1 for r in rows if r.get("kept"))
            vids = sum(1 for r in rows if r.get("media_type") == "video")
            return f"{len(rows)} items ({vids} clips, {len(rows) - vids} frames; {kept} kept)"
        if stage == "cosmos":
            rep = json.loads((d / "cache" / "gin" / "warm_report.json").read_text())
            items = rep.get("results") or rep.get("items") or []
            src: dict[str, int] = {}
            for r in items:
                src[str(r.get("source"))] = src.get(str(r.get("source")), 0) + 1
            return f"{len(items)} results: " + ", ".join(f"{v} {k}" for k, v in sorted(src.items()))
    except Exception:  # noqa: BLE001 - a summary must never fail the run
        return ""
    return ""


def run_stage(i: int, n: int, stage: str, a: argparse.Namespace) -> tuple[int, float]:
    cmds = commands(stage, a)
    print(f"\n  [{i}/{n}] {stage.upper():<8} {TITLES[stage]}", flush=True)
    for cmd in cmds:
        print(f"    $ {' '.join(cmd[1:]) if cmd[0] == sys.executable else ' '.join(cmd)}", flush=True)
    if a.dry_run:
        return 0, 0.0
    t0 = time.time()
    rc = 0
    for cmd in cmds:
        proc = subprocess.Popen(cmd, cwd=REPO, env=os.environ.copy(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            print("    │ " + line.rstrip(), flush=True)
        rc = proc.wait()
        if rc:
            break
    dt = time.time() - t0
    mark = "✓" if rc == 0 else "✗"
    print(f"    {mark} {stage}  {dt / 60:4.1f}m  {summary_of(stage) if rc == 0 else f'exit {rc}'}", flush=True)
    return rc, dt


def main(argv: list[str] | None = None) -> int:
    load_dotenv(REPO / ".env")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=STAGES, action="append", help="run only these stages (repeatable)")
    p.add_argument("--skip", choices=STAGES, action="append", default=[], help="skip these stages (repeatable)")
    p.add_argument("--from", dest="from_stage", choices=STAGES, help="start at this stage")
    p.add_argument("--offline", action="store_true", help="no mosaicod: records are read from generated/")
    p.add_argument("--backend", default=os.environ.get("CURATE_BACKEND", "curator-next"),
                   choices=["curator-next", "lite"], help="curation backend")
    p.add_argument("--fetch-images", default=os.environ.get("GIN_FETCH_IMAGES", "all"),
                   help="camera images to download: all (6,301) or a class-balanced N")
    p.add_argument("--export-images", type=int, default=int(os.environ.get("GIN_EXPORT_IMAGES", "400")),
                   help="camera frames sent to curation (class-balanced)")
    p.add_argument("--limit-images", type=int, default=int(os.environ.get("GIN_WARM_IMAGES", "60")),
                   help="frames classified by the Cosmos 3 Reasoner")
    p.add_argument("--limit-clips", type=int, default=int(os.environ.get("GIN_WARM_CLIPS", "24")),
                   help="video clips described by the Cosmos 3 Reasoner")
    p.add_argument("--limit-explain", type=int, default=int(os.environ.get("GIN_WARM_EXPLAIN", "16")),
                   help="GinSim anomaly windows explained by the Cosmos 3 Reasoner")
    p.add_argument("--sim-sessions", type=int, default=int(os.environ.get("GIN_SIM_SESSIONS", "8")),
                   help="GinSim sessions (simulated signals on real footage)")
    p.add_argument("--sim-seconds", type=int, default=int(os.environ.get("GIN_SIM_SECONDS", "90")),
                   help="length of each GinSim session")
    p.add_argument("--preset", default=os.environ.get("COSMOS_GEN_PRESET", "live"), help="Generator preset")
    p.add_argument("--keep-going", action="store_true", help="continue after a failed stage")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)

    stages = a.only or STAGES
    if a.from_stage:
        stages = STAGES[STAGES.index(a.from_stage):]
    stages = [s for s in stages if s not in a.skip]

    host, port = os.environ.get("MOSAICO_HOST", "localhost"), int(os.environ.get("MOSAICO_PORT", "6726"))
    if not a.offline and os.environ.get("MOSAICO_OFFLINE", "") in ("1", "true", "yes"):
        a.offline = True
    if not a.offline and {"ingest", "simulate", "export"} & set(stages) and not mosaico_up(host, port):
        print(f"  mosaicod not reachable at {host}:{port} -> offline mode (records read from generated/)")
        a.offline = True
    if a.offline:
        os.environ["MOSAICO_OFFLINE"] = "1"

    line = "─" * 78
    print(line)
    print("  GinWorld pipeline  · physical AI for cotton ginning (real public data, internal demo)")
    print(f"  data={data_dir()}  mosaico={'offline' if a.offline else f'{host}:{port}'}  curate={a.backend}  "
          f"cosmos={os.environ.get('COSMOS_BACKEND', 'auto')}")
    print(line)

    results: list[tuple[str, int, float]] = []
    for i, st in enumerate(stages, 1):
        rc, dt = run_stage(i, len(stages), st, a)
        results.append((st, rc, dt))
        if rc and not a.keep_going:
            break
    print("\n  Summary")
    for st in STAGES:
        hit = next((r for r in results if r[0] == st), None)
        if hit is None:
            print(f"   · {st:<8} skipped")
        else:
            print(f"   {'✓' if hit[1] == 0 else '✗'} {st:<8} {'ok' if hit[1] == 0 else 'failed':<7} {hit[2] / 60:5.1f}m")
    print(f"   total {sum(r[2] for r in results) / 60:.1f}m")
    return next((rc for _, rc, _ in results if rc), 0)


if __name__ == "__main__":
    sys.exit(main())
