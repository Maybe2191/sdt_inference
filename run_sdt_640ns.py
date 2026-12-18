"""Replay the 640 ns Clos comparison using the archived 240 ns calibration."""

import argparse
import csv
import hashlib
import json
import math
import tempfile
from pathlib import Path
from zipfile import ZipFile

import run_sdt_240ns_matched as baseline


CALIBRATION_NS = 240.0
CLOS_EXTRA_NS = 400.0
CLOS_EVALUATION_NS = CALIBRATION_NS + CLOS_EXTRA_NS


def replay_case(archive, entry, snapshot_path):
    alpha, case, scheme = entry["alpha"], entry["case"], entry["scheme"]
    alpha_dir = str(alpha).replace(".", "_")
    member = f"snapshots/alpha_{alpha_dir}/{case}/{scheme}/compute_time_actual.json"
    raw = archive.read(member)
    if hashlib.sha256(raw).hexdigest() != entry["compute_time_sha256"]:
        raise ValueError(f"Snapshot checksum mismatch for {member}")
    snapshot_path.write_bytes(raw)

    algorithm = baseline.algorithm
    algorithm.ALPHA_TTFT = algorithm.ALPHA_TBT = alpha
    config = algorithm.load_task_config(algorithm.resolve_task_config_path(case))
    topo = baseline.build_evaluation_topology(config, "clos", scheme)
    algorithm.load_compute_times(
        topo, source_case=case, input_path=snapshot_path, t_mode="actual",
        expected_calibration_delay_ns=CALIBRATION_NS,
    )

    # Check the baseline before applying the switch delay to Clos traffic.
    with baseline.using_stage_forward_delay_s(CALIBRATION_NS * 1e-9):
        check = topo.compute_effective_tps()
    if not math.isclose(check.effective_tps, entry["clos_tps"], rel_tol=1e-12):
        raise ValueError(f"240 ns Clos mismatch for {member}. Regenerate the baseline.")
    with baseline.using_stage_forward_delay_s(CLOS_EVALUATION_NS * 1e-9):
        clos = topo.compute_effective_tps().effective_tps

    oxc, uniform = entry["oxc_tps"], entry["uniform_tps"]
    return {
        "alpha": alpha, "case": case, "scheme": scheme,
        "clos_tps": clos, "oxc_tps": oxc, "uniform_tps": uniform,
        "oxc_vs_clos_pct": baseline.percent(oxc, clos),
        "oxc_vs_uniform_pct": baseline.percent(oxc, uniform),
        "clos_calibration_delay_ns": CALIBRATION_NS,
        "clos_cross_forward_delay_ns": CLOS_EVALUATION_NS,
        "oxc_cross_forward_delay_ns": entry["oxc_cross_forward_delay_ns"],
        "uniform_cross_forward_delay_ns": entry["uniform_cross_forward_delay_ns"],
        "compute_time_sha256": entry["compute_time_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=baseline.HERE / "results")
    args = parser.parse_args()
    replay = baseline.HERE / "SDT_240ns_clos_aligned_replay.zip"
    with ZipFile(replay) as archive, tempfile.TemporaryDirectory() as tmp:
        report = json.loads(archive.read("results.json"))
        if report["eval_cross_forward_delay_ns"] != dict.fromkeys(baseline.KINDS, CALIBRATION_NS):
            raise ValueError("Expected the 240 ns baseline for all three topologies")
        snapshot_path = Path(tmp) / "compute_time_actual.json"
        rows = [replay_case(archive, entry, snapshot_path) for entry in report["cases"]]
    rows.sort(key=lambda row: (row["alpha"], row["case"], row["scheme"]))
    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "SDT_Clos640_OXC240_Uniform240_TPS.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} cases written to {csv_path}")


if __name__ == "__main__":
    main()
