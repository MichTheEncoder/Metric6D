"""Validate (and optionally fix timing/cap on) BOP 6D detection submission CSVs or ZIPs.

Checks official BOP24/BOP25 submission invariants without requiring optional ``pypng``:
  - Header & 7-column CSV schema
  - Finite score/R/t/time, R orthogonality (|R^T R - I|), det(R) ~ +1, positive depth t_z > 0
  - Consistent positive per-image ``time`` (matching bop_toolkit check_consistent_timings)
  - Per-image estimate cap (100 standard, 200 for xyzibd)
  - Target image coverage against official test_targets_*.json when dataset is available

With ``--sync-json-dir``, can also repair legacy CSVs whose per-image ``time`` omitted
post-NMS time or exceeded the BOP per-image cap, writing clean copies to ``--fix-out-dir``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metric6d.utils import get_paths

BOP_HEADER = "scene_id,im_id,obj_id,score,R,t,time"


def _infer_dataset_split(path: Path) -> tuple[str | None, str | None]:
    stem = path.stem
    parts = stem.split("_")
    if len(parts) >= 2 and "-" in parts[1]:
        ds, sp = parts[1].split("-", 1)
        return ds.lower(), sp.split("-", 1)[0].lower()
    known = ("itoddmv", "xyzibd", "ipd", "tless", "icbin", "itodd", "tudl", "ycbv", "lmo", "hb", "hope", "handal", "hot3d")
    low = stem.lower()
    ds = next((k for k in known if f"_{k}_" in f"_{low}_" or low.endswith(f"_{k}")), None)
    sp = "test" if "test" in low else ("val" if "val" in low else None)
    return ds, sp


def _expected_targets(bop_root: Path, dataset: str | None, split: str | None) -> tuple[set[tuple[int, int]], str | None]:
    if not dataset or split != "test":
        return set(), None
    ds_dir = bop_root / dataset
    if not ds_dir.is_dir():
        ds_dir = bop_root / "bop_eval" / dataset
    if not ds_dir.is_dir():
        return set(), None
    for fname in ("test_targets_multiview_bop25.json", "test_targets_bop24.json", "test_targets_bop19.json"):
        tp = ds_dir / fname
        if not tp.is_file():
            continue
        rows = json.loads(tp.read_text())
        out: set[tuple[int, int]] = set()
        for r in rows:
            sid = int(r["scene_id"])
            im_v = r.get("im_id")
            if isinstance(im_v, list) and im_v:
                out.add((sid, int(im_v[0][1])))
            elif isinstance(im_v, int):
                out.add((sid, im_v))
        if out:
            return out, fname
    return set(), None


def validate_csv_lines(lines: list[str], name: str, bop_root: Path, dataset: str | None = None, split: str | None = None) -> dict:
    if dataset is None or split is None:
        inferred_ds, inferred_sp = _infer_dataset_split(Path(name))
        dataset = dataset or inferred_ds
        split = split or inferred_sp
    cap_limit = 200 if dataset == "xyzibd" else 100
    issues: list[str] = []
    if not lines:
        return dict(name=name, ok=False, issues=["Empty file"])
    header = lines[0].strip()
    if header != BOP_HEADER:
        issues.append(f"Invalid header: {header!r}")

    per_im: Counter[tuple[int, int]] = Counter()
    times: dict[tuple[int, int], float] = {}
    inconsistent_t = 0
    nonpos_t = 0
    bad_rows = 0
    neg_z = 0
    max_orth_err = 0.0
    max_det_err = 0.0
    n_rows = 0

    for line in lines[1:]:
        s = line.strip()
        if not s:
            continue
        n_rows += 1
        elems = s.split(",")
        if len(elems) != 7:
            bad_rows += 1
            continue
        try:
            sid, imid, _oid = int(elems[0]), int(elems[1]), int(elems[2])
            sc = float(elems[3])
            R = np.fromstring(elems[4], sep=" ", dtype=np.float64)
            t = np.fromstring(elems[5], sep=" ", dtype=np.float64)
            tm = float(elems[6])
        except ValueError:
            bad_rows += 1
            continue
        if R.size != 9 or t.size != 3 or not (np.isfinite(sc) and np.isfinite(tm) and np.isfinite(R).all() and np.isfinite(t).all()):
            bad_rows += 1
            continue
        R = R.reshape(3, 3)
        orth_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
        det_err = abs(float(np.linalg.det(R)) - 1.0)
        max_orth_err = max(max_orth_err, orth_err)
        max_det_err = max(max_det_err, det_err)
        if t[2] <= 0:
            neg_z += 1
        key = (sid, imid)
        per_im[key] += 1
        if tm <= 0:
            nonpos_t += 1
        if key in times:
            if abs(times[key] - tm) > 0.001:
                inconsistent_t += 1
        else:
            times[key] = tm

    max_dets = max(per_im.values()) if per_im else 0
    over_cap = sum(1 for v in per_im.values() if v > cap_limit)
    expected, target_file = _expected_targets(bop_root, dataset, split)
    missing = len(expected - set(per_im.keys())) if expected else 0
    extra = len(set(per_im.keys()) - expected) if expected else 0

    if n_rows == 0:
        issues.append("Zero prediction rows")
    if bad_rows:
        issues.append(f"{bad_rows} malformed/non-finite rows")
    if max_orth_err > 1e-3 or max_det_err > 1e-3:
        issues.append(f"Non-SO(3) rotation (orth_err={max_orth_err:.2e}, det_err={max_det_err:.2e})")
    if neg_z:
        issues.append(f"{neg_z} poses with t_z <= 0")
    if nonpos_t:
        issues.append(f"{nonpos_t} rows with time <= 0")
    if inconsistent_t:
        issues.append(f"{inconsistent_t} rows with inconsistent per-image time (>0.001s)")
    if over_cap:
        issues.append(f"{over_cap} images exceed BOP limit {cap_limit} (max={max_dets})")
    if extra:
        issues.append(f"{extra} images not in {target_file}")

    avg_t = float(np.mean(list(times.values()))) if times else -1.0
    return dict(
        name=name,
        dataset=dataset,
        split=split,
        ok=len(issues) == 0,
        rows=n_rows,
        images=len(per_im),
        expected_images=len(expected) if expected else None,
        zero_pred_target_images=missing if expected else None,
        extra_images=extra if expected else None,
        cap_limit=cap_limit,
        max_dets_per_image=max_dets,
        over_cap_images=over_cap,
        avg_time_s=round(avg_t, 3),
        max_orth_err=max_orth_err,
        issues=issues,
    )


def fix_csv(csv_path: Path, out_path: Path, json_path: Path | None = None, cap_override: int | None = None) -> dict:
    """Sort descending by score, enforce BOP per-image cap, and sync time from paired JSON if provided."""
    ds, _ = _infer_dataset_split(csv_path)
    cap = cap_override if cap_override is not None else (200 if ds == "xyzibd" else 100)
    json_times: dict[tuple[int, int], float] = {}
    if json_path is not None and json_path.is_file():
        data = json.loads(json_path.read_text())
        for fr in data.get("frames", []):
            if "total_s" in fr:
                json_times[(int(fr["scene_id"]), int(fr["im_id"]))] = float(fr["total_s"])

    by_im: dict[tuple[int, int], list[dict]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = (int(row["scene_id"]), int(row["im_id"]))
            by_im[key].append(row)

    out_rows = []
    dropped = 0
    for key in sorted(by_im):
        group = sorted(by_im[key], key=lambda r: -float(r["score"]))
        if cap > 0 and len(group) > cap:
            dropped += len(group) - cap
            group = group[:cap]
        synced_t = json_times.get(key)
        for r in group:
            if synced_t is not None:
                r = dict(r, time=str(synced_t))
            out_rows.append(r)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(BOP_HEADER.split(","))
        for r in out_rows:
            writer.writerow([r["scene_id"], r["im_id"], r["obj_id"], r["score"], r["R"], r["t"], r["time"]])
    return dict(src=str(csv_path), dst=str(out_path), kept=len(out_rows), dropped=dropped, synced_json=bool(json_times))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+", help="CSV files, ZIP archives, or directories of CSVs")
    parser.add_argument("--fix-out-dir", type=Path, default=None, help="Optional dir to write cap/timing-repaired CSVs")
    parser.add_argument("--cap", type=int, default=None, help="Override per-image cap when using --fix-out-dir")
    parser.add_argument("--bop-root", type=Path, default=None, help="Optional BOP datasets root for target coverage checks")
    args = parser.parse_args(argv)

    bop_root = args.bop_root.expanduser() if args.bop_root is not None else get_paths()["datasets_dir"]
    all_ok = True
    for inp in args.inputs:
        if inp.is_dir():
            targets = sorted(inp.glob("*.csv"))
        else:
            targets = [inp]
        for target in targets:
            if target.suffix.lower() == ".zip":
                with zipfile.ZipFile(target) as zf:
                    for member in sorted(zf.namelist()):
                        if not member.endswith(".csv"):
                            continue
                        lines = zf.read(member).decode("utf-8-sig").splitlines()
                        ds_m, sp_m = _infer_dataset_split(Path(member))
                        rep = validate_csv_lines(lines, f"{target.name}::{member}", bop_root, dataset=ds_m, split=sp_m)
                        all_ok &= rep["ok"]
                        status = "PASS" if rep["ok"] else "FAIL"
                        print(
                            f"[{status}] {rep['name']:58s} rows={rep['rows']:5d} imgs={rep['images']}/{rep['expected_images']} "
                            f"maxD={rep['max_dets_per_image']:3d}/{rep['cap_limit']} avg_t={rep['avg_time_s']:5.2f}s"
                            + ("" if rep["ok"] else f"  ISSUES={rep['issues']}")
                        )
            else:
                if args.fix_out_dir is not None:
                    jp = target.with_suffix(".json")
                    out_p = args.fix_out_dir / target.name
                    fx = fix_csv(target, out_p, jp if jp.is_file() else None, cap_override=args.cap)
                    print(f"[FIXED] {target.name} -> {out_p} (kept={fx['kept']}, dropped={fx['dropped']}, synced_json={fx['synced_json']})")
                    target = out_p
                lines = target.read_text(encoding="utf-8-sig").splitlines()
                rep = validate_csv_lines(lines, target.name, bop_root)
                all_ok &= rep["ok"]
                status = "PASS" if rep["ok"] else "FAIL"
                print(
                    f"[{status}] {rep['name']:42s} rows={rep['rows']:5d} imgs={rep['images']}/{rep['expected_images']} "
                    f"maxD={rep['max_dets_per_image']:3d}/{rep['cap_limit']} avg_t={rep['avg_time_s']:5.2f}s"
                    + ("" if rep["ok"] else f"  ISSUES={rep['issues']}")
                )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
