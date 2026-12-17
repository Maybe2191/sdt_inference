"""Compare Clos, fixed OXC, and Uniform using the same set2_qwen Scheme1 calibration."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import algorithm
from task import using_stage_forward_delay_s
from topology_builder import build_plane_mesh_topology

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "experiments" / "set2_port_scheduler"


def read_fixed_links(path: Path) -> dict[tuple[int, int], int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    links = {}
    for entry in payload["links"]:
        pair = (entry["frame_a"], entry["frame_b"])
        if pair in links or pair[0] >= pair[1]:
            raise ValueError("fixed links require unique pairs with frame_a < frame_b")
        count = entry["count"]
        if not isinstance(count, int) or count < 0:
            raise ValueError("fixed link counts must be nonnegative integers")
        links[pair] = count
    return links


def install_fixed_links(topo: algorithm.Topology, links: dict[tuple[int, int], int]) -> None:
    """Materialize this recorded wiring on real OXC slices; never optimize it.

    The deterministic first-fit packing is sufficient for the recorded path graph.
    Other graphs may require a different packing; a failure raises, never adds ports.
    """
    if topo._count_inter_frame_links_by_pair():
        raise ValueError("fixed wiring requires an empty topology")
    for (u, v), count in sorted(links.items()):
        if u not in topo.frames or v not in topo.frames or u >= v:
            raise ValueError("invalid fixed link endpoints")
        if not isinstance(count, int) or count < 0:
            raise ValueError("invalid fixed link count")
        for _ in range(count):
            oxc = next((o for o in topo.iter_oxcs() if o.check_link(u, v)), None)
            if oxc is None:
                raise ValueError(f"fixed wiring cannot be packed on physical OXC slices: {u}-{v}")
            oxc.add_link(u, v)
    actual = topo._count_inter_frame_links_by_pair()
    if actual != {pair: n for pair, n in links.items() if n}:
        raise RuntimeError("installed wiring differs from recorded wiring")


def evaluate(kind: str, *, include_local: bool = False, scheduling: str = "ttft-priority") -> dict:
    is_clos = kind == "clos"
    case = "set2_qwen_96NPU" if is_clos else "set2_qwen"
    config_path = ROOT / "test_cases" / case / "task_config.json"
    config = algorithm.load_task_config(config_path)
    topology = config["topology"]
    topo = build_plane_mesh_topology(**topology)
    for entry in algorithm.iter_task_entries(config):
        topo.add_task(algorithm.build_task_from_entry(
            entry, cards_per_frame=topology["cards_per_frame"], data_volume_scheme="scheme1"))
    calibration = REFERENCE / "compute_time_reference.json"
    calibration_delay_ns = algorithm.load_compute_times(
        topo, source_case="set2_qwen_96NPU", input_path=calibration, t_mode="actual")
    topo.is_clos_source_run = is_clos
    topo.communication_model = "port-shared"
    topo.port_scheduling = scheduling
    topo.port_include_local = include_local
    if kind == "oxc":
        install_fixed_links(topo, read_fixed_links(REFERENCE / "fixed_oxc_links.json"))
    # This fixture reproduces the recorded comparison with the original Clos delay.
    delay_ns = 640.0 if is_clos else 240.0
    with using_stage_forward_delay_s(delay_ns * 1e-9):
        if kind == "uniform":
            algorithm.run_uniform_inter_frame_connection(topo)
        result = topo.compute_effective_tps()
    return {
        "topology": kind,
        "case": case,
        "topology_config": topology,
        "case_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "compute_calibration_delay_ns": calibration_delay_ns,
        "cross_forward_delay_ns": delay_ns,
        "local_forward_delay_ns": topo.port_local_delay_s * 1e9,
        "fixed_compute_sha256": hashlib.sha256(calibration.read_bytes()).hexdigest(),
        "uplink_ports_per_frame": topo.switch_oxc_ports,
        "link_gbps": algorithm.DEFAULT_SWITCH_BANDWIDTH,
        "fixed_links": {f"{u}-{v}": n for (u, v), n in topo._count_inter_frame_links_by_pair().items()},
        "ep_volume_gb_per_layer": {t.name: t.ep_data_volume for t in topo.iter_tasks()},
        "stage_end_s": topo.port_stage_end_s,
        **asdict(result),
    }


def compare(*, include_local: bool = False, scheduling: str = "ttft-priority") -> dict:
    results = [evaluate(k, include_local=include_local, scheduling=scheduling)
               for k in ("clos", "oxc", "uniform")]
    return {
        "schema_version": 1,
        "scheme": "scheme1",
        "scheduling": scheduling,
        "local_traffic": "include" if include_local else "ignore",
        "assumptions": [
            "Clos 4x96 cards, 3:1; OXC and Uniform 5x64 cards, 1:1; original placements retained.",
            "Fixed OXC 82/430 circuits; Uniform uses the existing per-pair cap.",
            "All topologies use the same 240 ns compute calibration and alpha=0.1126.",
            "Cross-frame forwarding: Clos 240+400 ns; OXC and Uniform 240 ns.",
            "Communication-window model; compute time is added after communication simulation.",
            "Nonblocking Clos core; per-card 8x300 Gb/s TX/RX; fluid scheduling.",
            "Original EP fields retained: only Clos 32K task has explicit EP volume.",
            "Single-flow FA serializations are collapsed; repeated forwarding delay is compensated.",
        ],
        "results": results,
        "clos_gain_percent": 100 * (results[0]["effective_tps"] / results[1]["effective_tps"] - 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "set2_port_comparison.json")
    parser.add_argument("--include-local", action="store_true",
                        help="include same-frame traffic; changes the historical comparison's convention")
    parser.add_argument("--scheduling", choices=("ttft-priority", "fair"), default="ttft-priority")
    args = parser.parse_args()
    report = compare(include_local=args.include_local, scheduling=args.scheduling)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    for result in report["results"]:
        print(f"{result['topology']}: {result['effective_tps']:.6f} TPS")
    print(f"Clos gain: {report['clos_gain_percent']:.6f}%")
    print(f"Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
