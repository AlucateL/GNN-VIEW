"""
Record every backend response to disk, or compare two recordings.

Used as the regression gate for backend refactors: capture against the code before a
change, capture again after it, and compare. A refactor that preserves behaviour gives
byte-identical bodies on the same machine and data.

    python scripts/api_snapshot.py capture --base-url http://localhost:8080 --out /tmp/before
    python scripts/api_snapshot.py capture --base-url http://localhost:8080 --out /tmp/after
    python scripts/api_snapshot.py compare /tmp/before /tmp/after

The request list is derived from the server's own catalogue (graphs, their subgraphs and
node types, models, timestamps), so it follows whatever data is loaded. Needs only the
standard library.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# Database row times differ between two freshly seeded databases; everything else must match.
VOLATILE_KEYS = {"created_at", "updated_at"}
BBOX = {"min_lat": 30, "max_lat": 60, "min_lon": -10, "max_lon": 40}
PREV_BBOX = {"prev_min_lat": 35, "prev_max_lat": 55, "prev_min_lon": 0, "prev_max_lon": 30}


def fetch(base: str, path: str, params: list[tuple[str, str]] | None = None, timeout: int = 1800):
    url = base.rstrip("/") + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.headers.get("content-type", ""), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("content-type", ""), e.read()


def build_requests(base: str, slow: bool) -> list[tuple[str, list[tuple[str, str]]]]:
    reqs: list[tuple[str, list[tuple[str, str]]]] = [("/graphs", []), ("/models", []), ("/graphs/999999/meta", [])]
    bbox = [(k, str(v)) for k, v in BBOX.items()]
    prev = [(k, str(v)) for k, v in PREV_BBOX.items()]

    graphs = json.loads(fetch(base, "/graphs")[2])
    for g in graphs:
        gid = g["graph_id"]
        reqs.append((f"/graphs/{gid}", []))
        reqs.append((f"/graphs/{gid}/meta", []))
        meta = json.loads(fetch(base, f"/graphs/{gid}/meta")[2])
        small = meta.get("n_grid", 0) < 100_000
        for nt in meta["node_types"]:
            reqs.append((f"/graphs/{gid}/nodes/{nt}", bbox))
            reqs.append((f"/graphs/{gid}/nodes/{nt}", bbox + prev))
            if small:
                reqs.append((f"/graphs/{gid}/nodes/{nt}", []))
        for sg in meta["subgraphs"]:
            reqs.append((f"/graphs/{gid}/edges/{sg['key']}", bbox))
            reqs.append((f"/graphs/{gid}/edges/{sg['key']}", bbox + prev))
            reqs.append((f"/graphs/{gid}/graph_metrics/{sg['key']}", []))
        reqs.append((f"/graphs/{gid}/edges/not_a_subgraph", bbox))

    models = json.loads(fetch(base, "/models")[2])
    for m in models:
        mid = m["model_id"]
        reqs.append((f"/models/{mid}", []))
        for ep in ("model_info", "variables", "grid", "loaded_window", "cached_timestamps", "timestamps",
                   "normalization", "prediction_errors/timeline", "prediction_errors/timeline/components"):
            reqs.append((f"/inference/{mid}/{ep}", []))
        ts = json.loads(fetch(base, f"/inference/{mid}/timestamps")[2]).get("timestamps", [])
        if not ts:
            continue
        t = ts[min(5, len(ts) - 1)]
        ocean = m.get("domain") == "ocean"
        if ocean and not slow:
            continue
        variables = json.loads(fetch(base, f"/inference/{mid}/variables")[2])
        reqs.append((f"/inference/{mid}/prediction_errors", [("pred_time", t)]))
        reqs.append((f"/inference/{mid}/prediction_errors/range", [("pred_time", t)]))
        reqs.append((f"/inference/{mid}/prediction_errors", [("pred_time", "1999-01-01T00:00:00")]))
        if not ocean:
            atm, surf, lvl = variables["atm_vars"][2], variables["surf_vars"][0], str(variables["levels"][10])
            reqs += [
                (f"/inference/{mid}/prediction_errors", [("pred_time", t), ("variable", atm), ("z_level", lvl)]),
                (f"/inference/{mid}/prediction_errors", [("pred_time", t), ("variable", atm), ("z_level", lvl), ("with_field", "true")]),
                (f"/inference/{mid}/prediction_errors", [("pred_time", t), ("variable", atm)]),
                (f"/inference/{mid}/prediction_errors", [("pred_time", t), ("variable", surf)]),
                (f"/inference/{mid}/prediction_field", [("pred_time", t), ("variable", atm), ("z_level", lvl)]),
                (f"/inference/{mid}/prediction_field", [("pred_time", t), ("variable", surf)]),
                (f"/inference/{mid}/prediction_field", [("pred_time", t), ("variable", "no_such_variable")]),
            ]
            attr = [("pred_time", t), ("target_node", "21619"), ("target_variable", atm), ("target_level", lvl)]
            reqs += [
                (f"/integrated_gradients/{mid}/attributions", attr + [("method", "ixg"), ("source", f"{atm}@{lvl}")]),
                (f"/integrated_gradients/{mid}/attributions", attr + [("method", "ixg"), ("source", surf)] + bbox),
                (f"/integrated_gradients/{mid}/attributions", attr + [("method", "ig"), ("source", f"{atm}@{lvl}")]),
                (f"/integrated_gradients/{mid}/attributions", attr + [("method", "ixg"), ("source", "bad@x")]),
            ]
    reqs.append(("/inference/999999/variables", []))
    return reqs


def name_for(path: str, params: list[tuple[str, str]]) -> str:
    q = urllib.parse.urlencode(params)
    digest = hashlib.sha1(f"{path}?{q}".encode()).hexdigest()[:10]
    return path.strip("/").replace("/", "__") + "__" + digest


def capture(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reqs = build_requests(args.base_url, args.slow)
    index = []
    for path, params in reqs:
        t0 = time.time()
        status, ctype, body = fetch(args.base_url, path, params)
        name = name_for(path, params)
        (out / f"{name}.body").write_bytes(body)
        index.append({"name": name, "path": path, "params": params, "status": status, "content_type": ctype,
                      "bytes": len(body)})
        print(f"{status} {time.time() - t0:6.1f}s {len(body):>10} {path} {urllib.parse.urlencode(params)[:70]}", flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print(f"{len(index)} responses written to {out}")
    return 0


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k not in VOLATILE_KEYS}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def compare(args) -> int:
    a_dir, b_dir = Path(args.a), Path(args.b)
    a = {e["name"]: e for e in json.loads((a_dir / "index.json").read_text())}
    b = {e["name"]: e for e in json.loads((b_dir / "index.json").read_text())}
    bad = 0
    for name in sorted(set(a) | set(b)):
        if name not in a or name not in b:
            print(f"ONLY IN {'A' if name in a else 'B'}: {name}")
            bad += 1
            continue
        ea, eb = a[name], b[name]
        ba, bb = (a_dir / f"{name}.body").read_bytes(), (b_dir / f"{name}.body").read_bytes()
        same = ea["status"] == eb["status"] and ea["content_type"] == eb["content_type"]
        if same and ba != bb:
            if "json" in ea["content_type"]:
                same = _strip(json.loads(ba)) == _strip(json.loads(bb))
            else:
                same = False
        if not same:
            print(f"DIFF: {ea['path']} {ea['params']} status {ea['status']}/{eb['status']} bytes {len(ba)}/{len(bb)}")
            bad += 1
    print(f"{len(a)} vs {len(b)} responses, {bad} differ")
    return 1 if bad else 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--base-url", default="http://localhost:8080")
    c.add_argument("--out", required=True)
    c.add_argument("--slow", action="store_true", help="include ocean inference (minutes on CPU)")
    c.set_defaults(fn=capture)
    d = sub.add_parser("compare")
    d.add_argument("a")
    d.add_argument("b")
    d.set_defaults(fn=compare)
    args = p.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
