"""Replay Clos, optimized OXC and Uniform on matched placement and port budgets."""

import argparse
import csv
import hashlib
import json
import math
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import algorithm
from task import using_stage_forward_delay_s
from topology_builder import build_plane_mesh_topology

HERE = Path(__file__).resolve().parent
ALPHAS = (0.5839, 0.1126)
CASES = ("set1_qwen", "set2_qwen", "set3_qwen", "set4_qwen", "set5_qwen", "set6_dsv3")
SCHEMES = ("scheme1", "scheme2", "scheme3")
KINDS = ("clos", "oxc", "uniform")
CROSS_DELAY_NS = {
    kind: algorithm.default_evaluation_forward_delay_ns(kind == "clos")
    for kind in KINDS
}


def calibrate(topo, case, directory):
    with using_stage_forward_delay_s(CROSS_DELAY_NS["clos"] * 1e-9):
        return algorithm.write_clos_compute_times(
            topo, source_case=case, clos_baseline="clos", t_mode="actual",
            output_path=directory / "compute_time_actual.json",
        )


def build_evaluation_topology(config, kind, scheme):
    topology = config["topology"]
    cards = int(topology["cards_per_frame"])
    topo = build_plane_mesh_topology(
        int(topology["num_frames"]),
        cards_per_frame=cards,
        convergence_ratio=topology.get("convergence_ratio", "1:1"),
    )
    for entry in algorithm.iter_task_entries(config):
        topo.add_task(algorithm.build_task_from_entry(
            entry, cards_per_frame=cards, data_volume_scheme=scheme,
        ))
    topo.instance_time_mode = algorithm.InstanceTimeMode.ACTUAL
    topo.is_clos_source_run = kind == "clos"
    topo.communication_model = "port-shared"
    topo.port_scheduling = "ttft-priority"
    topo.port_include_local = False
    return topo


def evaluate(topo, kind, case, snapshot, calibration):
    loaded_delay = algorithm.load_compute_times(
        topo, source_case=case, input_path=snapshot, t_mode="actual",
        expected_calibration_delay_ns=CROSS_DELAY_NS["clos"],
    )
    assert math.isclose(loaded_delay, CROSS_DELAY_NS["clos"]) and topo.has_fixed_compute_times
    for task in topo.iter_tasks():
        task_calibration = calibration["tasks"][task.name]
        assert task.ttft_compute_time_s == task_calibration["ttft_compute_time_s"]
        assert task.tbt_compute_time_s == task_calibration["tbt_compute_time_s"]
    with using_stage_forward_delay_s(CROSS_DELAY_NS[kind] * 1e-9):
        if kind == "oxc":
            topo, result = algorithm.select_oxc_inter_frame_connection(topo)
        else:
            if kind == "uniform":
                algorithm.run_uniform_inter_frame_connection(topo)
            result = topo.compute_effective_tps()
        _, _, _, link_gbps = topo._port_shared_inputs()
    profile = calibration["calibration_topology"]
    assert len(topo.frames) == profile["num_frames"]
    assert all(task.cards_per_frame == profile["cards_per_frame"] for task in topo.iter_tasks())
    assert topo.switch_oxc_ports == profile["uplink_ports_per_frame"]
    assert link_gbps == profile["link_effective_gbps"]
    assert math.isclose(sum(task.effective_tps for task in result.task_details), result.effective_tps)
    counts = topo._count_inter_frame_links_by_pair()
    for frame in topo.frames:
        assert sum(n for pair, n in counts.items() if frame in pair) <= topo.switch_oxc_ports
    for oxc in topo.iter_oxcs():
        matrix = oxc.internal_link_matrix
        assert (matrix == matrix.T).all() and (matrix.sum(axis=1) <= 1).all()
    output = asdict(result)
    output["cross_forward_delay_ns"] = CROSS_DELAY_NS[kind]
    output["frame_pair_links"] = {f"{u}-{v}": n for (u, v), n in sorted(counts.items())}
    return output


def percent(value, baseline):
    return 100 * (value / baseline - 1) if baseline > 0 else None


def run_case(job):
    alpha, case, scheme = job
    algorithm.ALPHA_TTFT = algorithm.ALPHA_TBT = alpha
    config = algorithm.load_task_config(algorithm.resolve_task_config_path(case))
    with tempfile.TemporaryDirectory(prefix=f"sdt_{case}_{scheme}_") as scratch:
        clos_topo = build_evaluation_topology(config, "clos", scheme)
        snapshot = calibrate(clos_topo, case, Path(scratch))
        raw = snapshot.read_bytes()
        calibration = json.loads(raw)
        profile = calibration["calibration_topology"]
        assert calibration["alpha_ttft"] == calibration["alpha_tbt"] == alpha
        assert math.isclose(calibration["stage_forward_delay_ns"], CROSS_DELAY_NS["clos"])
        assert calibration["data_volume_scheme"] == scheme
        config_entries = algorithm.iter_task_entries(config)
        assert set(calibration["tasks"]) == {entry["name"] for entry in config_entries}
        for entry in config_entries:
            values = calibration["tasks"][entry["name"]]
            ttft_comm = values["ttft_comm_s"]
            decode_comm = values["communication_time_s"] - ttft_comm
            steps = max(0, entry["output_tokens"] - 1)
            assert math.isclose(
                values["ttft_compute_time_s"], ttft_comm / alpha - ttft_comm, abs_tol=1e-12,
            )
            expect_tbt = (decode_comm / alpha - decode_comm) / steps if steps else 0.0
            assert math.isclose(values["tbt_compute_time_s"], expect_tbt, abs_tol=1e-12)
        results = {
            kind: evaluate(
                clos_topo if kind == "clos" else build_evaluation_topology(config, kind, scheme),
                kind, case, snapshot, calibration,
            )
            for kind in KINDS
        }
        for detail in results["clos"]["task_details"]:
            values = calibration["tasks"][detail["task_name"]]
            assert math.isclose(
                detail["instance_time_s"],
                values["communication_time_s"] + values["total_compute_time_s"],
                abs_tol=1e-12,
            )
            assert values["calibration_satisfies_slo"] == detail["satisfies_limits"]
        assert snapshot.read_bytes() == raw
    clos, oxc, uniform = (results[kind]["effective_tps"] for kind in KINDS)
    assert oxc >= uniform
    row = {
        "alpha": alpha, "case": case, "scheme": scheme,
        "frames": profile["num_frames"],
        "npu_per_frame": profile["cards_per_frame"],
        "convergence_ratio": profile["convergence_ratio"],
        "uplink_ports_per_frame": profile["uplink_ports_per_frame"],
        "link_effective_gbps": profile["link_effective_gbps"],
        "clos_calibration_delay_ns": calibration["stage_forward_delay_ns"],
        **{f"{kind}_cross_forward_delay_ns": CROSS_DELAY_NS[kind] for kind in KINDS},
        "clos_tps": clos, "oxc_tps": oxc, "uniform_tps": uniform,
        "oxc_vs_clos_pct": percent(oxc, clos),
        "oxc_vs_uniform_pct": percent(oxc, uniform),
        "compute_time_sha256": hashlib.sha256(raw).hexdigest(),
    }
    return row, raw, results


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(alpha, case, scheme) for alpha in ALPHAS for case in CASES for scheme in SCHEMES]
    records = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for row, snapshot, details in pool.map(run_case, jobs):
            records.append((row, snapshot, details))
            print(
                row["alpha"], row["case"], row["scheme"],
                *(round(row[f"{kind}_tps"], 6) for kind in KINDS),
                *(round(row[f"oxc_vs_{kind}_pct"], 6) if row[f"oxc_vs_{kind}_pct"] is not None
                  else None for kind in ("clos", "uniform")),
                flush=True,
            )
    assert len(records) == 36 and sum(len(record[2]) for record in records) == 108
    rows = [record[0] for record in records]
    csv_path = args.output / "SDT_240ns_clos_aligned_TPS.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with zipfile.ZipFile(args.output / "SDT_240ns_clos_aligned_replay.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(csv_path, csv_path.name)
        archive.write(Path(__file__), Path(__file__).name)
        archive.write(HERE / "README.md", "README.md")
        archive.writestr("results.json", json.dumps(json_safe({
            "calibration_communication_model": "port-shared Clos",
            "calibration_cross_forward_delay_ns": CROSS_DELAY_NS["clos"],
            "eval_cross_forward_delay_ns": CROSS_DELAY_NS,
            "clos_extra_forward_delay_ns": algorithm.CLOS_EXTRA_FORWARD_DELAY_NS,
            "calibration_deployment": "same topology and task placement as evaluated Clos",
            "port_scheduling": "ttft-priority", "local_traffic": "ignore",
            "cases": [{**row, "results": results} for row, _, results in records],
        }), ensure_ascii=False, indent=2, allow_nan=False))
        for row, snapshot, _ in records:
            alpha_dir = str(row["alpha"]).replace(".", "_")
            archive.writestr(
                f"snapshots/alpha_{alpha_dir}/{row['case']}/{row['scheme']}/compute_time_actual.json",
                snapshot,
            )


if __name__ == "__main__":
    main()
