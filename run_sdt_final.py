"""Recalibrate and evaluate matched 240 ns topologies. Replay set2 communication only."""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from pathlib import Path

import analyze_input_ts as timing
import run_sdt_240ns_matched as model
from switch import BW_USAGE

EXAMPLE = model.HERE / "examples" / "set2_qwen_communication.csv"
SET2 = "set2_qwen"
LABELS = {"clos": "Clos", "oxc": "OXC", "uniform": "均匀"}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_communication(path):
    """Use the supplied stage aggregates, not the old simulator compute or TPS."""
    data = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            scheme = row["scheme"]
            key = Decimal(row["alpha"]), scheme, row["topology"], row["model"]
            if key in data:
                raise ValueError(f"duplicate simulation input: {key}")
            if scheme not in model.SCHEMES or row["topology"] not in model.KINDS:
                raise ValueError(f"unknown scheme or topology: {key}")
            values = [Decimal(row[k]) for k in (
                "kp_time_s", "pk_time_s", "pa_time_s", "ka_time_s", "af_average_time_s",
                "ttft_comm", "tbt_comm",
            )]
            if any(not v.is_finite() or v < 0 for v in values):
                raise ValueError(f"invalid communication time: {key}")
            kp, pk, pa, ka, af, ttft, tbt = values
            if af != 0:
                raise ValueError("set2 summary replay requires zero cross-frame AF")
            # Each printed time is rounded to 1e-8 s. Do not add the rounded
            # sub-stages again: the reported TTFT and first TBT are more precise.
            expected = kp + max(pk, pa) + (ka if scheme == "scheme3" else 0)
            if (abs(expected - ttft) > Decimal("2e-8")
                    or tbt != (ka if scheme == "scheme2" else 0)
                    or (scheme == "scheme1" and ka != 0)):
                raise ValueError(f"inconsistent stage times: {key}")
            data[key] = (ttft * timing.NS_PER_SECOND, tbt * timing.NS_PER_SECOND)
    return data


def compare_set2(row, snapshot, results, communication):
    """For this placement AF is local. KA occurs only once, never 999 times."""
    config = model.algorithm.resolve_task_config_path(SET2)
    alpha, scheme = Decimal(str(row["alpha"])), row["scheme"]
    models, _ = timing.load_traffic_classes(config)
    frozen = timing.load_model_compute(snapshot, config, alpha, scheme)
    comparisons, tasks = [], []
    for kind in model.KINDS:
        simulated = 0.0
        details = {t["task_name"]: t for t in results[kind]["task_details"]}
        for spec in models:
            name = spec.model_name
            key = alpha, scheme, kind, name
            if key not in communication:
                raise ValueError(f"missing simulation input: {key}")
            ttft, tbt = communication[key]
            comp = frozen[name]
            first, step, total, tps = timing.effective_metrics(spec, ttft, tbt, ttft + tbt, comp)
            simulated += tps
            tasks.append({
                "alpha": alpha, "scheme": scheme, "topology": kind, "model": name,
                "sim_ttft_comm_s": ttft / timing.NS_PER_SECOND,
                "sim_tbt_comm_s": tbt / timing.NS_PER_SECOND,
                "ttft_compute_s": comp.ttft_comp / timing.NS_PER_SECOND,
                "tbt_compute_per_step_s": comp.tbt_comp / timing.NS_PER_SECOND,
                "decode_steps": spec.output_tokens - 1, "sim_ttft_s": first,
                "sim_first_tbt_s": step, "sim_total_s": total, "sim_effective_tps": tps,
                "model_total_s": details[name]["instance_time_s"],
                "model_effective_tps": details[name]["effective_tps"],
                "compute_time_sha256": row["compute_time_sha256"],
            })
        predicted = row[f"{kind}_tps"]
        delta = model.percent(predicted, simulated)
        comparisons.append({
            "α": alpha, "Scheme": scheme[-1], "拓扑": LABELS[kind],
            "建模TPS": f"{predicted:.2f}", "修正后仿真TPS": f"{simulated:.2f}",
            "误差": f"{delta:+.2f}%" if delta is not None else "",
        })
    return comparisons, tasks


def run(jobs, output, workers, sim_csv):
    if BW_USAGE != 0.75 or any(ns != 240 for ns in model.CROSS_DELAY_NS.values()):
        raise ValueError("This comparison requires 75% utilization and 240 ns for every topology")
    communication = read_communication(sim_csv) if sim_csv else None
    if workers == 1:
        records = [model.run_case(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=min(len(jobs), workers)) as pool:
            records = list(pool.map(model.run_case, jobs))

    comparisons, tasks = [], []
    for row, raw, results in records:
        case = row["case"]
        path = timing.snapshot_path(output / "snapshots", case, Decimal(str(row["alpha"])), row["scheme"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        if communication is not None and case == SET2:
            summary, detail = compare_set2(row, path, results, communication)
            comparisons.extend(summary)
            tasks.extend(detail)
        print(row["alpha"], case, row["scheme"], *(f'{row[k + "_tps"]:.2f}' for k in model.KINDS))
    write_csv(output / "model_tps.csv", [row for row, _, _ in records])
    report = {"bandwidth_utilization": BW_USAGE, "cross_delay_ns": model.CROSS_DELAY_NS,
              "cases": [{**row, "results": results} for row, _, results in records]}
    (output / "model_details.json").write_text(
        json.dumps(model.json_safe(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if comparisons:
        write_csv(output / "set2_qwen_tasks.csv", tasks)
        write_csv(output / "set2_qwen_comparison.csv", comparisons)
        print(f"Replayed {len(tasks)} task rows from {sim_csv}, {len(comparisons)} comparisons")
    print("Output:", output.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*model.CASES, "all"), default=SET2)
    parser.add_argument("--alpha", type=float, choices=model.ALPHAS, help="default: both")
    parser.add_argument("--scheme", choices=("1", "2", "3"), help="default: all three")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--output", type=Path, help="default: results/final_240ns/<selection>")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sim-csv", type=Path, help="override the set2 communication CSV")
    group.add_argument("--model-only", action="store_true", help="skip set2 simulation replay")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    cases = model.CASES if args.case == "all" else (args.case,)
    if args.sim_csv and SET2 not in cases:
        parser.error("--sim-csv is for set2_qwen")
    alphas = sorted(model.ALPHAS) if args.alpha is None else (args.alpha,)
    schemes = model.SCHEMES if args.scheme is None else ("scheme" + args.scheme,)
    jobs = [(a, c, s) for a in alphas for c in cases for s in schemes]
    sim_csv = None if args.model_only or SET2 not in cases else (args.sim_csv or EXAMPLE)
    name = args.case
    if args.alpha is not None:
        name += f"_alpha_{args.alpha}"
    if args.scheme:
        name += f"_scheme{args.scheme}"
    if args.model_only:
        name += "_model"
    output = args.output or model.HERE / "results" / "final_240ns" / name
    run(jobs, output, args.jobs, sim_csv)


if __name__ == "__main__":
    main()
