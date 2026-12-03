"""Download every GinWorld source (docs/GIN.md section 1) into ``raw/<source_id>/``.

    python -m gin.fetch [--sources usda_gin_camera,usda_lint_cleaner,...] [--max-images N] [--force]

- Idempotent: a file is skipped when it exists with the expected size (or, size unknown, is non-empty).
- Downloads go to ``<file>.part`` and are renamed when complete; an interrupted ``.part`` is resumed with an
  HTTP Range request when the server allows it.
- The gin-camera archive (2.6 GB tar.xz) is stream-extracted: nothing but the selected members is written.
  ``--max-images N`` keeps the CSV plus a class-balanced subset of N images.
- upload.wikimedia.org rate-limits scripts (HTTP 429): descriptive User-Agent, exponential backoff within a
  per-host time budget, then a warning. A missing NRCS clip never fails the run.
- ``raw/fetch_report.json`` lists what was fetched / skipped / failed, with sizes.

Downloaded files are data only: they are never executed or imported.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import tarfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import urlparse

from gin.config import SOURCES, VIDEO_FILES, raw_dir

log = logging.getLogger("gin.fetch")

USER_AGENT = ("GinWorldDataFetcher/1.0 (internal research demo fetching public-domain USDA media; "
              "polite: sequential, backs off on 429) python-urllib")

GIN_CAMERA_URL = "https://zenodo.org/records/12104349/files/final_dataSet.tar.xz?download=1"
GIN_CAMERA_DIR = "final_dataSet"
GIN_CAMERA_CSV = "image_dataset.csv"

TABLE_FILES: dict[str, list[dict]] = {
    "usda_lint_cleaner": [
        {"name": "LengthUniformity.csv", "url": "https://ndownloader.figshare.com/files/49409836"},
        {"name": "ColumnDescriptions.txt", "url": "https://ndownloader.figshare.com/files/49409839"},
    ],
    "usda_plastic_trials": [
        {"name": "PlasticExtraction_0.csv", "url": "https://ndownloader.figshare.com/files/44541251"},
        {"name": "Column Descriptions.txt", "url": "https://ndownloader.figshare.com/files/44541254"},
    ],
}

RETRY_STATUS = {403, 408, 425, 429, 500, 502, 503, 504}
# total seconds of backoff allowed per host and run (wikimedia 429s must not stall the run for long)
HOST_BUDGET_S = {"upload.wikimedia.org": 240.0}
DEFAULT_BUDGET_S = 120.0
_host_spent: dict[str, float] = {}

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-:. ]*$")


# ------------------------------------------------------------------ HTTP


def _open(url: str, headers: Optional[dict] = None, timeout: float = 60.0):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def _retry_after(err: urllib.error.HTTPError) -> Optional[float]:
    v = err.headers.get("Retry-After") if err.headers else None
    try:
        return float(v) if v else None
    except ValueError:
        return None


def _backoff(host: str, attempt: int, hint: Optional[float]) -> bool:
    """Sleep before the next attempt; False when the host's backoff budget is used up."""
    budget = HOST_BUDGET_S.get(host, DEFAULT_BUDGET_S)
    spent = _host_spent.get(host, 0.0)
    wait = min(hint if hint else 5.0 * 2 ** attempt, 90.0)
    if spent + wait > budget:
        return False
    log.info("  backing off %.0fs (%s, attempt %d)", wait, host, attempt + 1)
    time.sleep(wait)
    _host_spent[host] = spent + wait
    return True


def file_ok(path: Path, expected_size: Optional[int]) -> bool:
    """True when ``path`` is a complete download (expected size, or non-empty when the size is unknown)."""
    if not path.is_file():
        return False
    size = path.stat().st_size
    return size == expected_size if expected_size else size > 0


def download(url: str, dest: Path, expected_size: Optional[int] = None, force: bool = False,
             max_attempts: int = 8, chunk: int = 1 << 20) -> dict:
    """Download ``url`` to ``dest`` via ``dest.part`` (resumed with Range when possible).

    Returns ``{name, path, url, status: skipped|fetched|failed, bytes, error?}``; never raises for HTTP errors."""
    dest = Path(dest)
    rec = {"name": dest.name, "path": str(dest), "url": url}
    if not force and file_ok(dest, expected_size):
        return {**rec, "status": "skipped", "bytes": dest.stat().st_size}
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if force and part.exists():
        part.unlink()
    host = urlparse(url).hostname or ""
    err = None
    for attempt in range(max_attempts):
        have = part.stat().st_size if part.exists() else 0
        if expected_size and have == expected_size:
            break
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with _open(url, headers) as r:
                code = getattr(r, "status", 200)
                mode = "ab" if (have and code == 206) else "wb"
                total = r.headers.get("Content-Length")
                total = int(total) + (have if mode == "ab" else 0) if total else None
                with open(part, mode) as f:
                    while True:
                        b = r.read(chunk)
                        if not b:
                            break
                        f.write(b)
            got = part.stat().st_size
            want = expected_size or total
            if want and got != want:
                err = f"incomplete: {got} of {want} bytes"
                if got > want:
                    part.unlink()
                if not _backoff(host, attempt, None):
                    break
                continue
            err = None
            break
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code} {e.reason}"
            if e.code == 416 and part.exists():        # range not satisfiable: start over
                part.unlink()
                continue
            if e.code not in RETRY_STATUS or not _backoff(host, attempt, _retry_after(e)):
                break
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            err = f"{type(e).__name__}: {e}"
            if not _backoff(host, attempt, None):
                break
    if err is None and part.exists() and part.stat().st_size > 0:
        os.replace(part, dest)
        return {**rec, "status": "fetched", "bytes": dest.stat().st_size}
    return {**rec, "status": "failed", "bytes": part.stat().st_size if part.exists() else 0,
            "error": err or "no data"}


# ------------------------------------------------------------------ class-balanced selection


def class_balanced(rows: list[dict], n: int, class_key: str = "TRUE_CLASS", order_key: str = "DATE_TIME") -> list[dict]:
    """Deterministic class-balanced subset of ``rows``: ~n/k per class (short classes give their quota to the
    others), evenly spread over each class sorted by ``order_key`` (so it covers the whole date range)."""
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(str(r.get(class_key)), []).append(r)
    for v in by.values():
        v.sort(key=lambda r: (str(r.get(order_key) or ""), str(r)))
    n = max(0, min(int(n), len(rows)))
    quota = {c: 0 for c in by}
    left = n
    while left > 0:
        open_ = sorted(c for c in by if quota[c] < len(by[c]))
        if not open_:
            break
        share = max(1, left // len(open_))
        for c in open_:
            if left <= 0:
                break
            add = min(share, len(by[c]) - quota[c], left)
            quota[c] += add
            left -= add
    out = []
    for c in sorted(by):
        k, items = quota[c], by[c]
        if k <= 0:
            continue
        if k >= len(items):
            out += items
            continue
        idx = sorted({int(round(i * (len(items) - 1) / max(1, k - 1))) for i in range(k)}) if k > 1 else [len(items) // 2]
        j = 0
        while len(idx) < k:              # rounding collisions: fill with the first unused indices
            if j not in idx:
                idx.append(j)
            j += 1
        out += [items[i] for i in sorted(idx)]
    return out


def read_camera_csv(path: Path) -> list[dict]:
    import csv
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        return [r for r in csv.DictReader(f) if r.get("IMAGE_NAME")]


# ------------------------------------------------------------------ gin camera (stream-extract)


def _member_dest(root: Path, name: str) -> Optional[Path]:
    """Safe destination for an archive member ``final_dataSet/<folder>/<file>`` (None = ignore it)."""
    parts = name.replace("\\", "/").strip("/").split("/")
    if not parts or parts[0] != GIN_CAMERA_DIR or any(p in ("", ".", "..") for p in parts):
        return None
    if len(parts) == 2 and parts[1] == GIN_CAMERA_CSV:
        return root / GIN_CAMERA_DIR / GIN_CAMERA_CSV
    if len(parts) == 3 and _SAFE_NAME.match(parts[1]) and _SAFE_NAME.match(parts[2]) \
            and parts[2].lower().endswith((".png", ".jpg", ".jpeg")):
        return root / GIN_CAMERA_DIR / parts[1] / parts[2]
    return None


def existing_camera_images(root: Path) -> dict[str, Path]:
    base = root / GIN_CAMERA_DIR
    if not base.is_dir():
        return {}
    return {p.name: p for p in base.glob("*/*") if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")}


def fetch_gin_camera(max_images: Optional[int] = None, force: bool = False, url: str = GIN_CAMERA_URL,
                     root: Optional[Path] = None, max_streams: int = 3) -> dict:
    """Stream ``final_dataSet.tar.xz`` and write the CSV plus the wanted images (all, or a class-balanced
    ``max_images`` subset). Skips the network when everything wanted is already on disk."""
    root = Path(root or raw_dir() / "usda_gin_camera")
    csv_path = root / GIN_CAMERA_DIR / GIN_CAMERA_CSV
    rep = {"url": url, "path": str(root / GIN_CAMERA_DIR), "max_images": max_images, "status": "failed"}
    have = {} if force else existing_camera_images(root)

    def wanted_from_csv() -> Optional[set[str]]:
        if not csv_path.is_file():
            return None
        rows = read_camera_csv(csv_path)
        return {r["IMAGE_NAME"] for r in (class_balanced(rows, max_images) if max_images else rows)}

    wanted = None if force else wanted_from_csv()
    if wanted is not None and wanted <= set(have):
        return {**rep, "status": "skipped", "images": len(wanted), "bytes": _du(root)}
    err = None
    written = 0
    for attempt in range(max_streams):
        try:
            with _open(url, timeout=120) as resp:
                with tarfile.open(fileobj=resp, mode="r|xz") as tar:
                    seen = 0
                    for m in tar:
                        seen += 1
                        if not m.isfile():
                            continue
                        dest = _member_dest(root, m.name)
                        if dest is None:
                            continue
                        is_csv = dest == csv_path
                        if is_csv:
                            if force or not file_ok(dest, m.size):
                                _write_member(tar, m, dest)
                            if wanted is None:
                                wanted = wanted_from_csv()
                            continue
                        if wanted is not None and dest.name not in wanted:
                            continue
                        if wanted is None and max_images:
                            continue        # CSV not seen yet (it comes first in the real archive)
                        if not force and dest.name in have and have[dest.name].stat().st_size == m.size:
                            continue
                        _write_member(tar, m, dest)
                        have[dest.name] = dest
                        written += 1
                        if written % 200 == 0:
                            log.info("  gin camera: %d images written (%d members read)", written, seen)
                        if wanted is not None and wanted <= set(have):
                            break           # everything selected is on disk: stop streaming
            err = None
            break
        except (urllib.error.URLError, tarfile.TarError, EOFError, OSError, TimeoutError) as e:
            err = f"{type(e).__name__}: {e}"
            log.warning("  gin camera stream interrupted (%s); retry %d/%d", err, attempt + 1, max_streams)
            force = False                   # keep what was written
            if not _backoff(urlparse(url).hostname or "", attempt, None):
                break
    images = existing_camera_images(root)
    wanted = wanted_from_csv()
    missing = sorted((wanted or set()) - set(images))
    rep.update({"images": len(images), "written": written, "bytes": _du(root),
                "folders": sorted({p.parent.name for p in images.values()})})
    if not csv_path.is_file():
        rep["error"] = err or "image_dataset.csv not found in archive"
    elif missing:
        rep.update({"status": "partial", "missing": len(missing), "error": err or f"{len(missing)} images not in archive"})
    else:
        rep["status"] = "fetched"
    return rep


def _write_member(tar: tarfile.TarFile, m: tarfile.TarInfo, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    src = tar.extractfile(m)
    if src is None:
        return
    with open(part, "wb") as f:
        while True:
            b = src.read(1 << 20)
            if not b:
                break
            f.write(b)
    os.replace(part, dest)


def _du(p: Path) -> int:
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file()) if Path(p).exists() else 0


# ------------------------------------------------------------------ orchestration


def fetch_files(source_id: str, files: Iterable[dict], force: bool = False) -> list[dict]:
    out = []
    for spec in files:
        dest = raw_dir() / source_id / spec["name"]
        log.info("  %s/%s", source_id, spec["name"])
        r = download(spec["url"], dest, spec.get("size"), force=force)
        if r["status"] == "failed":
            log.warning("  ! %s/%s not downloaded: %s (continuing)", source_id, spec["name"], r.get("error"))
        else:
            log.info("    %s (%.1f MB)", r["status"], r["bytes"] / 1e6)
        out.append(r)
    return out


def fetch_all(sources: Optional[list[str]] = None, max_images: Optional[int] = None, force: bool = False) -> dict:
    sources = sources or list(SOURCES)
    unknown = [s for s in sources if s not in SOURCES]
    if unknown:
        raise SystemExit(f"unknown source(s): {', '.join(unknown)} (known: {', '.join(SOURCES)})")
    t = time.time()
    report: dict = {"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "raw_dir": str(raw_dir()), "max_images": max_images, "sources": {}, "failures": []}
    for sid in sources:
        log.info("%s", sid)
        if sid == "usda_gin_camera":
            r = fetch_gin_camera(max_images, force)
            report["sources"][sid] = r
            log.info("  %s: %s images (%.1f MB)", r["status"], r.get("images"), (r.get("bytes") or 0) / 1e6)
            if r["status"] not in ("fetched", "skipped"):
                report["failures"].append({"source": sid, "error": r.get("error")})
            continue
        files = TABLE_FILES.get(sid) or VIDEO_FILES.get(sid) or []
        rs = fetch_files(sid, files, force)
        report["sources"][sid] = {"files": rs, "bytes": sum(r["bytes"] for r in rs if r["status"] != "failed"),
                                  "status": "ok" if all(r["status"] != "failed" for r in rs) else "partial"}
        report["failures"] += [{"source": sid, "file": r["name"], "url": r["url"], "error": r.get("error")}
                               for r in rs if r["status"] == "failed"]
    report["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report["elapsed_s"] = round(time.time() - t, 1)
    path = raw_dir() / "fetch_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    prev = {}
    if path.exists():
        try:
            prev = json.loads(path.read_text()).get("sources", {})
        except (json.JSONDecodeError, OSError):
            prev = {}
    # keep earlier results of sources not fetched in this run
    report["sources"] = {**{k: v for k, v in prev.items() if k not in report["sources"]}, **report["sources"]}
    path.write_text(json.dumps(report, indent=2))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Download the GinWorld sources into raw/ (docs/GIN.md section 1)")
    ap.add_argument("--sources", default="", help=f"comma-separated subset of: {','.join(SOURCES)}")
    ap.add_argument("--max-images", type=int, default=None,
                    help="keep the CSV plus a class-balanced subset of N gin-camera images")
    ap.add_argument("--force", action="store_true", help="re-download even when files exist")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    srcs = [s.strip() for s in a.sources.split(",") if s.strip()] or None
    rep = fetch_all(srcs, a.max_images, a.force)
    n_fail = len(rep["failures"])
    print(f"done in {rep['elapsed_s']}s -> {raw_dir()} ; report raw/fetch_report.json"
          + (f" ; {n_fail} item(s) not fetched (see report)" if n_fail else ""))
    # only a failure of the required sources fails the run; missing NRCS clips are warnings
    hard = [f for f in rep["failures"] if f["source"] != "usda_nrcs_harvest_2020"]
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
