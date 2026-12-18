import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from decimal import Decimal
from io import StringIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from openpyxl import load_workbook

import analyze_input_ts as timing
import run_sdt_final as final
import run_sdt_240ns_matched as model

CONFIG = model.algorithm.resolve_task_config_path(final.SET2)
ALPHA = Decimal("0.1126")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class FinalComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.out = Path(tmp.name)
        cls.root = cls.out / "snapshots"
        jobs = [(a, final.SET2, s) for a in sorted(model.ALPHAS) for s in model.SCHEMES]
        with patch.object(model.algorithm, "ALPHA_TTFT"), patch.object(model.algorithm, "ALPHA_TBT"):
            with redirect_stdout(StringIO()):
                final.run(jobs, cls.out, 1, final.EXAMPLE)

    def test_set2_both_alphas_all_schemes(self):
        actual = read_csv(self.out / "set2_qwen_comparison.csv")
        self.assertEqual(len(actual), 18)
        self.assertEqual(actual, read_csv(final.EXAMPLE.with_name("set2_qwen_expected.csv")))
        tasks = read_csv(self.out / "set2_qwen_tasks.csv")
        self.assertEqual(len(tasks), 36)
        self.assertEqual(len({r["compute_time_sha256"] for r in tasks}), 6)
        with ZipFile(model.HERE / "SDT_240ns_clos_aligned_replay.zip") as archive:
            for path in self.root.rglob("*.json"):
                self.assertEqual(json.loads(path.read_bytes()),
                                 json.loads(archive.read(path.relative_to(self.out).as_posix())))

    def test_shared_compute_and_ka_once(self):
        spec = timing.load_traffic_classes(CONFIG)[0][0]
        stages = timing.StageTimes(*map(Decimal, (100, 50, 200, 40, 0)))
        frozen = timing.ComputeTimes(Decimal(900), Decimal(2))
        for topology in model.KINDS:
            for scheme in model.SCHEMES:
                metrics, used = timing.compute_model_metrics(
                    stages, spec, scheme=scheme, alpha=ALPHA, topology=topology, clos_compute=frozen)
                self.assertEqual(used, frozen)
                self.assertAlmostEqual(metrics.tbt_e2e * 1e9, 42 if scheme == "scheme2" else 2)
                self.assertAlmostEqual(metrics.ttft_e2e * 1e9, 1240 if scheme == "scheme3" else 1200)
                self.assertAlmostEqual(metrics.t_e2e * 1e9, 1200 + 2 * 999 + (0 if scheme == "scheme1" else 40))
        slow = timing.ComputeTimes(Decimal(0), Decimal("2e8"))
        self.assertEqual(timing.effective_metrics(spec, 0, 0, 0, slow)[3], 0)

    def test_stale_snapshot_rejected(self):
        path = timing.snapshot_path(self.root, final.SET2, ALPHA, "scheme1")
        with self.assertRaisesRegex(ValueError, "scheme"):
            timing.load_model_compute(path, CONFIG, ALPHA, "scheme2")
        with self.assertRaisesRegex(ValueError, "alpha"):
            timing.load_model_compute(path, CONFIG, Decimal("0.5839"), "scheme1")
        payload = json.loads(path.read_bytes())
        payload["stage_forward_delay_ns"] = 640
        changed = self.out / "incorrect.json"
        changed.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "stage_forward_delay"):
            timing.load_model_compute(changed, CONFIG, ALPHA, "scheme1")

    def test_raw_directory_uses_snapshot_for_clos_too(self):
        raw = self.out / "flows"
        for topology in model.KINDS:
            group = raw / "11_26" / f"set2_scheme2_{topology}"
            group.mkdir(parents=True)
            (group / timing.FLOW_CSV_NAME).write_text(
                "sb,tb,input_ts,ack_fct\n128,0,1,100\n0,64,2,200\n128,64,3,40\n"
                "128,192,1,100\n192,256,2,200\n128,256,3,40\n", encoding="utf-8")
        out = self.out / "raw.xlsx"
        timing.analyze_simulation_root(raw, CONFIG, CONFIG, out, compute_root=self.root)
        path = timing.snapshot_path(self.root, final.SET2, ALPHA, "scheme2")
        fixed = json.loads(path.read_bytes())["tasks"]
        workbook = load_workbook(out, read_only=True)
        try:
            headers, *values = workbook.active.values
            self.assertEqual(len(values), 6)
            for values_for_task in values:
                row = dict(zip(headers, values_for_task))
                compute = fixed[row["model"]]
                self.assertAlmostEqual(row["ttft_comp"], compute["ttft_compute_time_s"], places=14)
                self.assertAlmostEqual(row["tbt_e2e"], 40e-9 + compute["tbt_compute_time_s"], places=14)
                self.assertAlmostEqual(row["T_e2e"], 340e-9 + compute["total_compute_time_s"], places=14)
        finally:
            workbook.close()
        with self.assertRaises(FileNotFoundError):
            timing.analyze_simulation_root(raw, CONFIG, CONFIG, out, compute_root=self.out / "missing")

    def test_reject_duplicate_or_nonzero_af_summary(self):
        rows = read_csv(final.EXAMPLE)
        bad = self.out / "bad.csv"
        final.write_csv(bad, [rows[0], rows[0]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            final.read_communication(bad)
        final.write_csv(bad, [{**rows[0], "af_average_time_s": "0.1"}])
        with self.assertRaisesRegex(ValueError, "AF"):
            final.read_communication(bad)
