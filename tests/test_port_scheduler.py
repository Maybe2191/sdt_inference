import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import algorithm
from oxc_refinement import refine_circuits
from port_scheduler import Flow, Workload, allocate_rates, build_workloads, simulate
from switch import ConnInfo, OXC
from reproduce_set2_ports import REFERENCE, compare, install_fixed_links, read_fixed_links
from task import InferenceTask, stage_forward_delay_s, using_stage_forward_delay_s
from topology_builder import build_plane_mesh_topology


def flow(volume, *resources, delay=0.0):
    return Flow(volume, tuple((r, 1.0) for r in resources), delay)


def workload(name, kp=(), pa=(), ka=(), fa=(), priority=1, layers=1, steps=1, ka_in_ttft=False):
    return Workload(name, (tuple(kp), tuple(pa), tuple(ka), tuple(fa)), priority, layers, steps, ka_in_ttft)


def task(name, placements, *, kp_volume=1, output_tokens=2, scheme="scheme1"):
    placements = {**placements, "A": [placements["P"][0] + 1]}
    return InferenceTask.from_mapping(
        name, placements, cards_per_frame=4, ttft_limit_s=10, tbt_limit_s=10,
        input_tokens=100, output_tokens=output_tokens, batch_size=1,
        ttft_data_volume=kp_volume / 0.036, tbt_data_volume=0,
        data_volume_scheme=scheme,
    )


class PortResourceTests(unittest.TestCase):
    def test_disjoint_frames_transmit_concurrently(self):
        a, b = ("up", 0), ("up", 1)
        timings = simulate([workload("a", kp=[flow(10, a)]),
                            workload("b", kp=[flow(10, b)])], {a: 10, b: 10})
        self.assertEqual([t.total_s for t in timings], [1, 1])

    def test_fanin_shares_one_receiver_budget(self):
        a, b, rx = ("up", 0), ("up", 1), ("rx", 2)
        timings = simulate([workload("a", kp=[flow(10, a, rx)]),
                            workload("b", kp=[flow(10, b, rx)])], {a: 10, b: 10, rx: 10})
        self.assertEqual([t.total_s for t in timings], [2, 2])

    def test_full_duplex_has_separate_capacity(self):
        tx, rx = ("up", 0), ("down", 0)
        timings = simulate([workload("a", kp=[flow(10, tx)]),
                            workload("b", kp=[flow(10, rx)])], {tx: 10, rx: 10})
        self.assertEqual([t.total_s for t in timings], [1, 1])

    def test_priority_releases_capacity_on_completion(self):
        port = ("port",)
        jobs = [workload("long", kp=[flow(10, port)], priority=6),
                workload("short", kp=[flow(2, port)], priority=1)]
        result = simulate(jobs, {port: 2})
        self.assertEqual([t.total_s for t in result], [6, 1])
        fair = simulate(jobs, {port: 2}, "fair")
        self.assertAlmostEqual(fair[0].total_s, 6)
        self.assertAlmostEqual(fair[1].total_s, 6)

    def test_priority_does_not_block_unrelated_flow(self):
        a, b = ("a",), ("b",)
        result = simulate([workload("high", kp=[flow(10, a)], priority=1),
                           workload("low", kp=[flow(10, b)], priority=2)], {a: 10, b: 10})
        self.assertEqual([t.total_s for t in result], [1, 1])

    def test_flow_completion_frees_resources_before_phase_barrier(self):
        a, b = ("a",), ("b",)
        result = simulate([
            workload("high", kp=[flow(1, a), flow(10, b)], priority=1),
            workload("low", kp=[flow(1, a)], priority=2),
        ], {a: 1, b: 1})
        self.assertEqual([t.total_s for t in result], [10, 2])

    def test_forwarding_wait_releases_transmission_resources(self):
        port = ("port",)
        result = simulate([
            workload("high", kp=[flow(1, port, delay=2)], pa=[flow(1, port)], priority=1),
            workload("low", kp=[flow(2, port)], priority=2),
        ], {port: 1})
        self.assertEqual([t.total_s for t in result], [4, 3])

    def test_missing_circuit_only_blocks_its_task(self):
        a, b = ("absent",), ("live",)
        result = simulate([workload("a", kp=[flow(1, a)]),
                           workload("b", kp=[flow(1, b)])], {a: 0, b: 1})
        self.assertTrue(math.isinf(result[0].total_s))
        self.assertEqual(result[1].total_s, 1)

    def test_progressive_fill_uses_spare_capacity(self):
        source, small = ("source",), ("small",)
        rates = allocate_rates([(0, flow(1, source, small)), (1, flow(1, source))],
                               {source: 10, small: 2}, [1, 1], "fair")
        self.assertEqual(rates, [2, 8])

    def test_partially_shared_card_pools_do_not_double_capacity(self):
        tasks = [task("a", {"K": [0, 1], "P": [4]}),
                 task("b", {"K": [1, 2], "P": [8]})]
        jobs, caps = build_workloads(tasks, kind="clos", frame_ids=[0, 1, 2],
                                    uplink_ports=100, ports_per_card=1, link_gbps=1)
        rates = allocate_rates([(i, w.phases[0][0]) for i, w in enumerate(jobs)], caps, [1, 1], "fair")
        self.assertEqual(rates, [1, 1])
        self.assertEqual(caps[("tx", 1)], 1)

    def test_endpoint_cap_limits_overprovisioned_oxc_circuit(self):
        jobs, caps = build_workloads([task("a", {"K": [0], "P": [4]})], kind="oxc",
                                    frame_ids=[0, 1], uplink_ports=100, link_gbps=1,
                                    ports_per_card=1, circuits={(0, 1): 100}, cross_delay_s=0)
        self.assertAlmostEqual(simulate(jobs, caps)[0].ttft_s, 1)

    def test_same_frame_flows_use_cards_but_no_uplink(self):
        kwargs = dict(kind="clos", frame_ids=[0], uplink_ports=1, ports_per_card=1,
                      link_gbps=1, local_delay_s=0.2)
        tasks = [task("a", {"K": [0], "P": [1]})]
        jobs, caps = build_workloads(tasks, include_local=True, **kwargs)
        kp_only = workload("a", kp=jobs[0].phases[0])
        self.assertAlmostEqual(simulate([kp_only], caps)[0].ttft_s, 1.2)
        self.assertFalse(any(r[0] in ("up", "down") for r, _ in jobs[0].phases[0][0].resources))
        jobs, caps = build_workloads(tasks, include_local=False, **kwargs)
        self.assertEqual(simulate(jobs, caps)[0].total_s, 0)

    def test_rejects_oversubscribed_fixed_circuits(self):
        with self.assertRaisesRegex(ValueError, "port budget"):
            build_workloads([], kind="oxc", frame_ids=[0, 1, 2], uplink_ports=4,
                            circuits={(0, 1): 3, (0, 2): 2})


class TimelineTests(unittest.TestCase):
    def test_no_global_phase_barrier(self):
        a, b = ("a",), ("b",)
        result = simulate([workload("a", kp=[flow(1, a)], pa=[flow(1, a)]),
                           workload("b", kp=[flow(10, b)])], {a: 1, b: 1})
        self.assertEqual([t.ttft_s for t in result], [2, 10])

    def test_fa_repeat_count_and_first_tbt(self):
        port = ("port",)
        result = simulate([workload("a", kp=[flow(1, port)], fa=[flow(2, port, delay=0.1)],
                                    layers=2, steps=3)], {port: 4})[0]
        self.assertAlmostEqual(result.ttft_s, 0.25)
        self.assertAlmostEqual(result.tbt_s, 1.2)
        self.assertAlmostEqual(result.total_s, 3.85)

    def test_multiflow_fa_keeps_layer_barriers(self):
        a, b = ("a",), ("b",)
        result = simulate([workload("a", fa=[flow(1, a, delay=0.1), flow(2, b, delay=0.1)],
                                    layers=2, steps=3)], {a: 1, b: 1})[0]
        self.assertAlmostEqual(result.tbt_s, 4.2)
        self.assertAlmostEqual(result.total_s, 12.6)

    def test_scheme3_moves_ka_into_ttft_without_changing_total(self):
        port = ("port",)
        args = dict(kp=[flow(1, port)], pa=[flow(2, port)], ka=[flow(3, port)], fa=[flow(4, port)])
        scheme2 = simulate([workload("a", **args)], {port: 1})[0]
        scheme3 = simulate([workload("a", **args, ka_in_ttft=True)], {port: 1})[0]
        self.assertEqual((scheme2.ttft_s, scheme2.tbt_s, scheme2.total_s), (3, 7, 10))
        self.assertEqual((scheme3.ttft_s, scheme3.tbt_s, scheme3.total_s), (6, 4, 10))

    def test_no_decode_does_not_send_fa(self):
        port = ("port",)
        result = simulate([workload("a", kp=[flow(1, port)], fa=[flow(10, port)], steps=0)], {port: 1})[0]
        self.assertEqual((result.ttft_s, result.tbt_s, result.total_s), (1, 0, 1))


class IntegrationTests(unittest.TestCase):
    def test_recorded_scheme1_numbers(self):
        report = compare()
        clos, oxc, uniform = report["results"]
        self.assertAlmostEqual(clos["effective_tps"], 4351084.312931705, places=6)
        self.assertAlmostEqual(oxc["effective_tps"], 4333380.123310113, places=6)
        self.assertAlmostEqual(uniform["effective_tps"], 4039038.7798973895, places=6)
        self.assertEqual({r["compute_calibration_delay_ns"] for r in report["results"]}, {240.0})
        self.assertEqual(len({r["fixed_compute_sha256"] for r in report["results"]}), 1)
        self.assertEqual([r["cross_forward_delay_ns"] for r in report["results"]], [640, 240, 240])
        self.assertEqual(oxc["fixed_links"], {"0-1": 430, "0-2": 82, "2-3": 82, "3-4": 430})
        self.assertEqual(uniform["fixed_links"], dict.fromkeys(oxc["fixed_links"], 128))
        self.assertAlmostEqual(clos["task_details"][1]["ttft_s"], 0.007453773973911125)
        self.assertEqual(clos["uplink_ports_per_frame"], 256)
        self.assertEqual(oxc["uplink_ports_per_frame"], 512)

    def test_local_traffic_changes_only_corresponding_baseline(self):
        clos, oxc, uniform = compare(include_local=True)["results"]
        self.assertAlmostEqual(clos["effective_tps"], 4350894.156084636, places=6)
        self.assertAlmostEqual(oxc["effective_tps"], 4333380.123310113, places=6)
        self.assertAlmostEqual(uniform["effective_tps"], 4039038.7798973895, places=6)

    def test_fixed_links_are_physically_installed(self):
        topo = build_plane_mesh_topology(5, cards_per_frame=64, convergence_ratio="1:1")
        links = read_fixed_links(REFERENCE / "fixed_oxc_links.json")
        install_fixed_links(topo, links)
        self.assertEqual(topo._count_inter_frame_links_by_pair(), links)
        self.assertTrue(all(n >= 0 for o in topo.iter_oxcs() for n in o.free_port_counts_snapshot().values()))

    def test_port_model_requires_frozen_compute(self):
        topo = algorithm.Topology(communication_model="port-shared")
        with self.assertRaisesRegex(ValueError, "fixed compute"):
            topo.compute_effective_tps()

    def test_clos_calibration_replays_the_same_port_shared_workload(self):
        case = "set3_qwen"
        config = algorithm.load_task_config(algorithm.resolve_task_config_path(case))
        topo = build_plane_mesh_topology(
            config["topology"]["num_frames"], cards_per_frame=64, convergence_ratio="1:1",
        )
        tasks = [
            algorithm.build_task_from_entry(entry, cards_per_frame=64, data_volume_scheme="scheme3")
            for entry in algorithm.iter_task_entries(config)
        ]
        for instance in tasks:
            topo.add_task(instance)
        topo.instance_time_mode = algorithm.InstanceTimeMode.ACTUAL
        topo.is_clos_source_run = True
        topo.communication_model = "port-shared"
        topo.port_scheduling = "ttft-priority"
        delay_ns = 640.0
        workloads, capacities = build_workloads(
            tasks, kind="clos", frame_ids=tuple(topo.frames), uplink_ports=512,
            link_gbps=300, cross_delay_s=delay_ns * 1e-9, include_local=False,
        )
        expected = simulate(workloads, capacities, "ttft-priority")
        with tempfile.TemporaryDirectory() as directory, using_stage_forward_delay_s(delay_ns * 1e-9):
            path = algorithm.write_clos_compute_times(
                topo, source_case=case, clos_baseline="clos", t_mode="actual",
                output_path=Path(directory) / "compute_time_actual.json",
            )
            snapshot = json.loads(path.read_text())
            self.assertAlmostEqual(snapshot["stage_forward_delay_ns"], delay_ns)
            self.assertEqual(snapshot["calibration_topology"]["convergence_ratio"], "1:1")
            self.assertEqual(snapshot["calibration_topology"]["uplink_ports_per_frame"], 512)
            algorithm.load_compute_times(
                topo, source_case=case, input_path=path, t_mode="actual",
                expected_calibration_delay_ns=delay_ns,
            )
            replay = topo.compute_effective_tps()

        details = {detail.task_name: detail for detail in replay.task_details}
        self.assertTrue(any(timing.total_s > timing.ttft_s for timing in expected))
        for instance, timing in zip(tasks, expected, strict=True):
            values = snapshot["tasks"][instance.name]
            self.assertAlmostEqual(values["ttft_comm_s"], timing.ttft_s)
            self.assertAlmostEqual(values["tbt_comm_s"], timing.tbt_s)
            self.assertAlmostEqual(values["communication_time_s"], timing.total_s)
            decode_comm = timing.total_s - timing.ttft_s
            self.assertAlmostEqual(
                details[instance.name].instance_time_s,
                timing.ttft_s / algorithm.ALPHA_TTFT + decode_comm / algorithm.ALPHA_TBT,
            )
            self.assertEqual(values["calibration_satisfies_slo"], details[instance.name].satisfies_limits)

    def test_slo_failure_contributes_zero_tps(self):
        topo = build_plane_mesh_topology(2, cards_per_frame=64)
        t = InferenceTask.from_mapping("a", {"K": [0], "P": [64], "A": [65]},
                                      ttft_data_volume=100, data_volume_scheme="scheme1",
                                      ttft_limit_s=1e-6, tbt_limit_s=1, batch_size=1, output_tokens=2)
        topo.add_task(t)
        topo.is_clos_source_run = True
        topo.has_fixed_compute_times = True
        topo.communication_model = "port-shared"
        self.assertEqual(topo.compute_effective_tps().effective_tps, 0)

    def test_compute_time_load_is_atomic_and_frozen(self):
        topo = build_plane_mesh_topology(4, cards_per_frame=96, convergence_ratio="3:1")
        config = algorithm.load_task_config(algorithm.resolve_task_config_path("set2_qwen_96NPU"))
        for entry in config["tasks"]:
            topo.add_task(algorithm.build_task_from_entry(entry, cards_per_frame=96, data_volume_scheme="scheme1"))
        payload = json.loads((REFERENCE / "compute_time_reference.json").read_text())
        bad = copy.deepcopy(payload)
        bad["tasks"]["qwen3_235B_A22B_2"]["tbt_compute_time_s"] = -1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "compute.json"
            path.write_text(json.dumps({**payload, "stage_forward_delay_ns": 120.0}))
            with self.assertRaisesRegex(ValueError, "calibration delay mismatch"):
                algorithm.load_compute_times(topo, source_case="set2_qwen_96NPU", input_path=path, t_mode="actual")
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                algorithm.load_compute_times(topo, source_case="set2_qwen_96NPU", input_path=path, t_mode="actual")
        self.assertFalse(topo.has_fixed_compute_times)
        self.assertTrue(all(t.ttft_compute_time_s == 0 for t in topo.iter_tasks()))
        algorithm.load_compute_times(topo, source_case="set2_qwen_96NPU",
                                     input_path=REFERENCE / "compute_time_reference.json", t_mode="actual")
        topo.is_clos_source_run = True
        first = next(topo.iter_tasks())
        self.assertAlmostEqual(topo._end_to_end_time_s(first, 1, 0.5), 1 + first.total_compute_time_s())

    def test_algorithm_run_uses_new_model_and_does_not_recalibrate(self):
        config = algorithm.load_task_config(algorithm.resolve_task_config_path("set2_qwen_96NPU"))
        old_delay = stage_forward_delay_s()
        cli = ["algorithm.py", "--task-name", "set2_qwen_96NPU", "--mode", "oxc",
               "--t-mode", "actual", "--data-volume-scheme", "scheme1"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case = root / "set2_qwen_96NPU"
            case.mkdir()
            (case / "task_config.json").write_text(json.dumps(config))
            snapshot = case / "compute_time_actual.json"
            with patch.object(algorithm, "TEST_CASES_DIR", root):
                with patch.object(sys, "argv", cli):
                    algorithm.main()
                output = algorithm.resolve_algorithm_output_path("set2_qwen_96NPU", "oxc", "actual")
                self.assertIn("Clos 标定带宽搜索补偿: 240 ns", output.read_text())
                generated = snapshot.read_bytes()
                payload = json.loads(generated)
                self.assertEqual(payload["stage_forward_delay_ns"], 240)
                eight_k = payload["tasks"]["qwen3_235B_A22B_2"]
                self.assertAlmostEqual(eight_k["ttft_compute_time_s"], 0.11070636102414012, places=12)
                self.assertEqual(eight_k["tbt_compute_time_s"], 0.0)
                with patch.object(sys, "argv", cli + ["--compute-time-case", "set2_qwen_96NPU",
                                                     "--communication-model", "port-shared"]):
                    algorithm.main()
            content = output.read_text()
            self.assertIn("阶段转发补偿: 240 ns", content)
            self.assertIn("计算时间标定转发补偿: 240 ns", content)
            self.assertNotIn("Clos 标定带宽搜索补偿", content)
            self.assertIn("port_stage_end_s", content)
            self.assertNotIn("final bandwidth allocation", content)
            self.assertEqual(snapshot.read_bytes(), generated)
        self.assertEqual(stage_forward_delay_s(), old_delay)

    def test_legacy_is_still_default(self):
        topo = algorithm.Topology()
        with patch.object(topo, "_compute_effective_tps_allocated", return_value="legacy"):
            self.assertEqual(topo.compute_effective_tps(), "legacy")
        topo.is_clos_source_run = True
        with patch.object(topo, "_compute_effective_tps_shared_clos", return_value="clos-legacy"):
            self.assertEqual(topo.compute_effective_tps(), "clos-legacy")

    def test_oxc_refines_wiring_after_using_uniform_as_starting_point(self):
        case = "set3_qwen"
        clos = case + "_96NPU"
        config_paths = {name: algorithm.resolve_task_config_path(name) for name in (case, clos)}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, config_path in config_paths.items():
                (root / name).mkdir()
                (root / name / "task_config.json").write_bytes(config_path.read_bytes())
            with patch.object(algorithm, "TEST_CASES_DIR", root):
                algorithm.run_task_suite(clos, mode="oxc", t_mode="actual", data_volume_scheme="scheme3")
                snapshot = algorithm.resolve_compute_time_output_path(clos, "actual")
                calibrated = snapshot.read_bytes()
                with using_stage_forward_delay_s(240e-9):
                    logs = {
                        mode: algorithm.run_task_suite(
                            case, mode=mode, t_mode="actual", data_volume_scheme="scheme3",
                            compute_time_case=clos, communication_model="port-shared"
                        ).read_text(encoding="utf-8")
                        for mode in ("oxc", "uniform")
                    }
                self.assertEqual(snapshot.read_bytes(), calibrated)
        self.assertIn("OXC 贪心候选 TPS: 208812.735401", logs["oxc"])
        self.assertIn("OXC 初始方案: uniform", logs["oxc"])
        self.assertIn("OXC 方案选择: refined", logs["oxc"])
        self.assertIn("有效 TPS: 271680", logs["uniform"])

        def tps(log):
            return float(next(line.split()[2] for line in log.splitlines() if line.startswith("有效 TPS:")))

        self.assertGreater(tps(logs["oxc"]), 1.01 * tps(logs["uniform"]))

    def test_oxc_refinement_retargets_a_physical_link_only_when_it_improves_tps(self):
        oxc = OXC(0, 6, {port: ConnInfo(port // 2, port % 2) for port in range(6)},
                  {frame: frame for frame in range(3)})
        oxc.add_link(0, 1)
        oxc.add_link(0, 1)
        original = tuple(oxc.iter_internal_links())
        counts, demand = {(0, 1): 2}, {(0, 1), (1, 2)}

        self.assertEqual(refine_circuits((oxc,), counts, demand, 2, lambda _: 0.0, 1.0), 0)
        self.assertEqual(tuple(oxc.iter_internal_links()), original)
        self.assertEqual(refine_circuits((oxc,), counts, demand, 2,
                                         lambda plan: 1.0 + plan.get((1, 2), 0), 1.0), 1)
        self.assertEqual(oxc.free_port_counts_snapshot(), {0: 1, 1: 0, 2: 1})
        self.assertTrue(all(n <= 1 for n in oxc.internal_link_matrix.sum(axis=1)))


if __name__ == "__main__":
    unittest.main()
