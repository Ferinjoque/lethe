"""
Lethe experiment analysis — stdlib only, no extra deps.

Loads all findings/exp*.csv files, computes per-condition means on the
final tick of each world, calculates Cohen's d effect sizes, and prints
a structured report suitable for copying into findings/SUMMARY.md.

Usage:
    .venv/Scripts/python scripts/analyze_experiments.py
    .venv/Scripts/python scripts/analyze_experiments.py --csv findings/exp1_trauma.csv
    .venv/Scripts/python scripts/analyze_experiments.py --csv findings/exp1_trauma_120t.csv \
        --baseline no_god --treatment high_trauma
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path


# ── Stats helpers ────────────────────────────────────────────────────────────

def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")

def _variance(xs):
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)

def _std(xs):
    return math.sqrt(_variance(xs))

def _cohens_d(a, b):
    """Pooled-SD Cohen's d: (mean_b - mean_a) / pooled_std.
    Returns 'inf' string when pooled SD is zero but means differ (perfect separation).
    """
    if not a or not b:
        return float("nan")
    pooled_var = (_variance(a) * (len(a) - 1) + _variance(b) * (len(b) - 1)) / (len(a) + len(b) - 2)
    diff = _mean(b) - _mean(a)
    if pooled_var < 1e-12:
        return math.inf if abs(diff) > 1e-12 else 0.0
    return diff / math.sqrt(pooled_var)


METRICS = [
    "emergence_score", "distortion_rate", "core_memories", "mean_trust",
    "mean_valence", "mean_resilience", "belief_count", "doctrine_count",
    "rumour_count", "message_count", "proto_myth", "god_attribution_rate",
    "location_entropy", "trust_divergence",
]

NUMERIC = set(METRICS)


# ── CSV loading ───────────────────────────────────────────────────────────────

def load_csv(path: Path) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k in NUMERIC:
                if k in row and row[k] not in ("", None):
                    try:
                        row[k] = float(row[k])
                    except ValueError:
                        pass
            if "tick" in row:
                row["tick"] = int(row["tick"])
            rows.append(row)
    return rows


def final_tick_rows(rows: list[dict]) -> list[dict]:
    """Keep only the last-tick row per (condition, knob_value, world_id)."""
    last: dict = {}
    for r in rows:
        key = (r.get("scenario", ""), r.get("knob_value", ""), r.get("world_id", ""))
        if key not in last or r["tick"] > last[key]["tick"]:
            last[key] = r
    return list(last.values())


# ── Condition grouping ────────────────────────────────────────────────────────

def group_by_condition(rows: list[dict], knob_name: str) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        scenario = r.get("scenario", "")
        kv = r.get("knob_value", "")
        if knob_name and knob_name != "none":
            key = f"{scenario} [{knob_name}={kv}]"
        else:
            key = scenario
        groups[key].append(r)
    return dict(groups)


def summarise_group(rows: list[dict]) -> dict[str, float]:
    out = {}
    for m in METRICS:
        vals = [r[m] for r in rows if isinstance(r.get(m), (int, float))]
        out[f"mean_{m}"] = round(_mean(vals), 4)
        out[f"std_{m}"] = round(_std(vals), 4)
        out[f"n"] = len(rows)
    # Most common arc
    arcs: dict[str, int] = defaultdict(int)
    for r in rows:
        arcs[r.get("arc", "?")] += 1
    out["modal_arc"] = max(arcs, key=lambda k: arcs[k]) if arcs else "?"
    return out


# ── Report printer ────────────────────────────────────────────────────────────

def print_table(groups: dict[str, dict], metrics: list[str], baseline: str | None = None):
    cols = ["condition", "n"] + metrics + ["arc"]
    col_w = max(len(c) for c in cols + list(groups)) + 2

    header = f"{'condition':<{col_w}}" + "".join(f"{m:>12}" for m in metrics) + f"{'arc':>14}"
    print(header)
    print("-" * len(header))

    for cond, stats in sorted(groups.items()):
        row = f"{cond:<{col_w}}"
        for m in metrics:
            v = stats.get(f"mean_{m}", float("nan"))
            row += f"{v:>12.4f}"
        row += f"  {stats.get('modal_arc', '?'):>12}"
        print(row)

    if baseline:
        print()
        print("Cohen's d vs baseline:", baseline)
        base_rows_all = None
        # Need raw rows — caller passes them separately; print placeholder
        print("  (see cohens_d_table below)")


def cohens_d_table(raw_groups: dict[str, list[dict]], baseline: str, metrics: list[str]):
    if baseline not in raw_groups:
        print(f"  [baseline '{baseline}' not found; skipping Cohen's d]")
        return
    base = raw_groups[baseline]
    print(f"\n{'condition':<40}" + "".join(f"{m:>16}" for m in metrics))
    print("-" * (40 + 16 * len(metrics)))
    for cond, rows in sorted(raw_groups.items()):
        if cond == baseline:
            continue
        row = f"{cond:<40}"
        for m in metrics:
            base_vals = [r[m] for r in base if isinstance(r.get(m), (int, float))]
            treat_vals = [r[m] for r in rows if isinstance(r.get(m), (int, float))]
            d = _cohens_d(base_vals, treat_vals)
            if math.isinf(d):
                row += f"{'inf':>16}"
            elif math.isnan(d):
                row += f"{'n/a':>16}"
            else:
                row += f"{d:>16.3f}"
        print(row)


# ── Main ──────────────────────────────────────────────────────────────────────

def analyse_file(path: Path, baseline: str | None, show_metrics: list[str]):
    print(f"\n{'='*70}")
    print(f"  {path.name}")
    print(f"{'='*70}")

    rows = load_csv(path)
    finals = final_tick_rows(rows)

    # Detect knob_name
    knob_names = {r.get("knob_name", "none") for r in finals}
    knob_name = (knob_names - {"none"}).pop() if len(knob_names - {"none"}) == 1 else "none"

    groups_raw = group_by_condition(finals, knob_name)
    groups_stats = {k: summarise_group(v) for k, v in groups_raw.items()}

    print(f"\n  Conditions: {sorted(groups_raw)} | n per condition: {next(iter(groups_stats.values()))['n']}")
    print()
    print_table(groups_stats, show_metrics)

    if baseline:
        cohens_d_table(groups_raw, baseline, show_metrics)

    return groups_raw, groups_stats


def main():
    p = argparse.ArgumentParser(description="Lethe experiment analyser")
    p.add_argument("--csv", nargs="+", default=None,
                   help="CSV files to analyse (default: all findings/exp*.csv)")
    p.add_argument("--baseline", default=None,
                   help="Condition name to use as Cohen's d baseline")
    p.add_argument("--metrics", nargs="+", default=[
        "emergence_score", "distortion_rate", "core_memories",
        "mean_trust", "mean_valence", "belief_count",
    ], help="Metrics to display in the summary table")
    args = p.parse_args()

    if args.csv:
        paths = [Path(c) for c in args.csv]
    else:
        paths = sorted(Path("findings").glob("exp*.csv"))

    if not paths:
        print("No experiment CSVs found in findings/. Run scripts/experiment.py first.")
        sys.exit(1)

    for path in paths:
        if not path.exists():
            print(f"  [skip] {path} not found")
            continue
        groups_raw, groups_stats = analyse_file(path, args.baseline, args.metrics)

    print("\nDone.")


if __name__ == "__main__":
    main()
