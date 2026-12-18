"""Classify traffic rows and summarize per-model communication and e2e times."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from openpyxl import Workbook


STAGE_POOL_PAIRS: tuple[tuple[str, str], ...] = (
	("K", "P"),
	("P", "K"),
	("P", "A"),
	("K", "A"),
	("A", "F"),
)
REQUIRED_POOLS = frozenset({"P", "K", "A", "F"})
NS_PER_SECOND = Decimal(10**9)
FLOW_CSV_NAME = "dcn_flows_finish.csv"
SCHEME_CHOICES = frozenset({"scheme1", "scheme2", "scheme3"})
TOPOLOGY_SUFFIXES: tuple[tuple[str, str], ...] = (
	("_uniform", "uniform"),
	("_clos", "clos"),
	("_oxc", "oxc"),
)
ALPHA_FOLDER_RE = re.compile(r"^(\d+)_(\d+)$")
SUMMARY_HEADERS = (
	"alpha_folder",
	"alpha",
	"group",
	"scheme",
	"topology",
	"model",
	"kp_time_s",
	"pk_time_s",
	"pa_time_s",
	"ka_time_s",
	"af_average_time_s",
	"ttft_comm",
	"tbt_comm",
	"ttft_comp",
	"tbt_comp",
	"ttft_e2e",
	"tbt_e2e",
	"T_e2e",
	"tps",
)


@dataclass(frozen=True)
class TrafficClass:
	model_index: int
	model_name: str
	model_layers: int
	output_tokens: int
	stage_index: int
	src_pool: str
	dst_pool: str
	src_nodes: frozenset[int]
	dst_nodes: frozenset[int]

	@property
	def stage(self) -> str:
		return f"{self.src_pool}->{self.dst_pool}"

	def matches(self, src_node: int, dst_node: int) -> bool:
		return src_node in self.src_nodes and dst_node in self.dst_nodes


@dataclass(frozen=True)
class ModelSpec:
	model_index: int
	model_name: str
	model_layers: int
	output_tokens: int
	batch_size: int
	ttft_limit_s: float
	tbt_limit_s: float


@dataclass(frozen=True)
class StageTimes:
	kp: Decimal
	pk: Decimal
	pa: Decimal
	ka: Decimal
	af_avg: Decimal


@dataclass(frozen=True)
class ComputeTimes:
	ttft_comp: Decimal
	tbt_comp: Decimal


@dataclass(frozen=True)
class ModelMetrics:
	kp_time_s: float
	pk_time_s: float
	pa_time_s: float
	ka_time_s: float
	af_average_time_s: float
	ttft_comm: float
	tbt_comm: float
	ttft_comp: float
	tbt_comp: float
	ttft_e2e: float
	tbt_e2e: float
	t_e2e: float
	tps: float


@dataclass(frozen=True)
class AnalysisResult:
	total_rows: int
	matched_rows: int
	filtered_rows: int
	output_path: Path


@dataclass(frozen=True)
class CsvDurations:
	traffic_classes: tuple[TrafficClass, ...]
	models: tuple[ModelSpec, ...]
	durations: dict[tuple[TrafficClass, int], Decimal]
	counts: Counter[tuple[TrafficClass, int]]
	total_rows: int
	matched_rows: int


def _parse_node_ranges(spec: str) -> frozenset[int]:
	nodes: set[int] = set()
	for raw_part in spec.split(","):
		part = raw_part.strip()
		if not part:
			continue
		if ".." not in part:
			nodes.add(int(part))
			continue
		start_text, end_text = part.split("..", 1)
		start = int(start_text.strip())
		end = int(end_text.strip())
		if start > end:
			raise ValueError(f"invalid node range {part!r}: start > end")
		nodes.update(range(start, end + 1))
	if not nodes:
		raise ValueError(f"empty node range specification: {spec!r}")
	return frozenset(nodes)


def _load_config(config_path: Path) -> Mapping[str, object]:
	if not config_path.is_file():
		raise FileNotFoundError(f"task config not found: {config_path}")
	with config_path.open(encoding="utf-8") as config_file:
		config = json.load(config_file)
	if not isinstance(config, Mapping):
		raise ValueError("task config root must be an object")
	return config


def _pool_nodes_by_task(
	task_entry: Mapping[str, object],
	*,
	model_name: str,
) -> dict[str, frozenset[int]]:
	raw_placements = task_entry.get("placements")
	if not isinstance(raw_placements, list):
		raise ValueError(
			f"task {model_name!r}: 'placements' must be an array"
		)

	pool_nodes: dict[str, frozenset[int]] = {}
	for placement in raw_placements:
		if not isinstance(placement, Mapping):
			raise ValueError(
				f"task {model_name!r}: each placement must be an object"
			)
		pool = str(placement.get("pool", ""))
		if pool in pool_nodes:
			raise ValueError(
				f"task {model_name!r}: duplicate pool {pool!r}"
			)
		pool_nodes[pool] = _parse_node_ranges(str(placement.get("nodes", "")))

	missing_pools = REQUIRED_POOLS - pool_nodes.keys()
	if missing_pools:
		raise ValueError(
			f"task {model_name!r}: missing pools {sorted(missing_pools)}"
		)
	return pool_nodes


def _parse_model_layers(
	task_entry: Mapping[str, object],
	*,
	model_name: str,
) -> int:
	if "model_layers" in task_entry:
		model_layers = int(task_entry["model_layers"])  # type: ignore[arg-type]
	else:
		data_volume = task_entry.get("data_volume")
		model_cfg = (
			data_volume.get("model") if isinstance(data_volume, Mapping) else None
		)
		if isinstance(model_cfg, Mapping) and "L" in model_cfg:
			model_layers = int(model_cfg["L"])  # type: ignore[arg-type]
		else:
			model_layers = 1
	if model_layers <= 0:
		raise ValueError(f"task {model_name!r}: model_layers must be positive")
	return model_layers


def _parse_model_spec(
	task_entry: Mapping[str, object],
	*,
	model_index: int,
) -> ModelSpec:
	model_name = str(task_entry.get("name", ""))
	if not model_name:
		raise ValueError(f"tasks[{model_index}] has an empty name")
	output_tokens = int(task_entry["output_tokens"])  # type: ignore[arg-type]
	model_layers = _parse_model_layers(task_entry, model_name=model_name)
	batch_size = int(task_entry["batch_size"])  # type: ignore[arg-type]
	ttft_limit_s = float(task_entry["ttft_limit_s"])  # type: ignore[arg-type]
	tbt_limit_s = float(task_entry["tbt_limit_s"])  # type: ignore[arg-type]
	if output_tokens <= 0:
		raise ValueError(f"task {model_name!r}: output_tokens must be positive")
	if batch_size <= 0:
		raise ValueError(f"task {model_name!r}: batch_size must be positive")
	return ModelSpec(
		model_index=model_index,
		model_name=model_name,
		model_layers=model_layers,
		output_tokens=output_tokens,
		batch_size=batch_size,
		ttft_limit_s=ttft_limit_s,
		tbt_limit_s=tbt_limit_s,
	)


def load_traffic_classes(
	config_path: Path,
) -> tuple[tuple[ModelSpec, ...], tuple[TrafficClass, ...]]:
	"""Build model specs and stage classifiers from a task_config.json file."""
	config = _load_config(config_path)
	raw_tasks = config.get("tasks")
	if not isinstance(raw_tasks, list) or not raw_tasks:
		raise ValueError("task config: 'tasks' must be a non-empty array")

	models: list[ModelSpec] = []
	traffic_classes: list[TrafficClass] = []
	for model_index, task_entry in enumerate(raw_tasks):
		if not isinstance(task_entry, Mapping):
			raise ValueError(f"tasks[{model_index}] must be an object")
		model = _parse_model_spec(task_entry, model_index=model_index)
		models.append(model)
		pool_nodes = _pool_nodes_by_task(
			task_entry,
			model_name=model.model_name,
		)
		for stage_index, (src_pool, dst_pool) in enumerate(STAGE_POOL_PAIRS):
			traffic_classes.append(
				TrafficClass(
					model_index=model.model_index,
					model_name=model.model_name,
					model_layers=model.model_layers,
					output_tokens=model.output_tokens,
					stage_index=stage_index,
					src_pool=src_pool,
					dst_pool=dst_pool,
					src_nodes=pool_nodes[src_pool],
					dst_nodes=pool_nodes[dst_pool],
				)
			)
	return tuple(models), tuple(traffic_classes)


def _parse_node(value: str | None, *, column: str, line_number: int) -> int:
	if value is None or not value.strip():
		raise ValueError(
			f"CSV line {line_number}: column {column!r} is empty"
		)
	try:
		return int(value)
	except ValueError as exc:
		raise ValueError(
			f"CSV line {line_number}: invalid node in {column!r}: {value!r}"
		) from exc


def _parse_first_input_ts(value: str | None, *, line_number: int) -> int:
	if value is None or not value.strip():
		raise ValueError(
			f"CSV line {line_number}: column 'input_ts' is empty"
		)
	first_value = value.split(maxsplit=1)[0]
	try:
		return int(first_value)
	except ValueError as exc:
		raise ValueError(
			f"CSV line {line_number}: first input_ts value must be an "
			f"integer, got {first_value!r}"
		) from exc


def _parse_ack_fct(value: str | None, *, line_number: int) -> Decimal:
	if value is None or not value.strip():
		raise ValueError(
			f"CSV line {line_number}: column 'ack_fct' is empty"
		)
	try:
		ack_fct = Decimal(value.strip())
	except InvalidOperation as exc:
		raise ValueError(
			f"CSV line {line_number}: ack_fct must be numeric, got {value!r}"
		) from exc
	if not ack_fct.is_finite():
		raise ValueError(
			f"CSV line {line_number}: ack_fct must be finite, got {value!r}"
		)
	return ack_fct


def _classify_row(
	traffic_classes: tuple[TrafficClass, ...],
	src_node: int,
	dst_node: int,
	*,
	line_number: int,
) -> TrafficClass | None:
	matches = [
		traffic_class
		for traffic_class in traffic_classes
		if traffic_class.matches(src_node, dst_node)
	]
	if not matches:
		return None
	if len(matches) == 1:
		return matches[0]
	descriptions = [
		f"{traffic_class.model_name}/{traffic_class.stage}"
		for traffic_class in matches
	]
	raise ValueError(
		f"CSV line {line_number}: node pair {src_node}->{dst_node} is "
		f"ambiguous: {descriptions}"
	)


def _validate_headers(fieldnames: list[str] | None) -> None:
	if fieldnames is None:
		raise ValueError("CSV file has no header row")
	missing = {"sb", "tb", "input_ts", "ack_fct"} - set(fieldnames)
	if missing:
		raise ValueError(f"CSV is missing columns: {sorted(missing)}")


def _ns_to_seconds(value: int | Decimal) -> float:
	return float(Decimal(value) / NS_PER_SECOND)


def _max_stage_time(
	stage_durations: Mapping[tuple[int, str], Sequence[Decimal]],
	model_index: int,
	stage: str,
) -> Decimal:
	values = stage_durations.get((model_index, stage), [])
	return max(values, default=Decimal(0))


def _average_stage_time(
	stage_durations: Mapping[tuple[int, str], Sequence[Decimal]],
	model_index: int,
	stage: str,
) -> Decimal:
	values = stage_durations.get((model_index, stage), [])
	if not values:
		return Decimal(0)
	return sum(values, start=Decimal(0)) / Decimal(len(values))


def stage_times_by_model(
	models: Sequence[ModelSpec],
	durations: Mapping[tuple[TrafficClass, int], Decimal],
) -> dict[str, StageTimes]:
	stage_durations: dict[tuple[int, str], list[Decimal]] = {}
	for (traffic_class, _), duration in durations.items():
		stage_durations.setdefault(
			(traffic_class.model_index, traffic_class.stage),
			[],
		).append(duration)
	times: dict[str, StageTimes] = {}
	for model in models:
		times[model.model_name] = StageTimes(
			kp=_max_stage_time(stage_durations, model.model_index, "K->P"),
			pk=_max_stage_time(stage_durations, model.model_index, "P->K"),
			pa=_max_stage_time(stage_durations, model.model_index, "P->A"),
			ka=_max_stage_time(stage_durations, model.model_index, "K->A"),
			af_avg=_average_stage_time(
				stage_durations, model.model_index, "A->F"
			),
		)
	return times


def snapshot_path(root: Path, case: str, alpha: Decimal, scheme: str) -> Path:
	alpha_dir = format(alpha.normalize(), "f").replace(".", "_")
	return root / f"alpha_{alpha_dir}" / case / scheme / "compute_time_actual.json"


def load_model_compute(
	path: Path, config_path: Path, alpha: Decimal, scheme: str,
) -> dict[str, ComputeTimes]:
	"""Read a matched 240 ns model snapshot. ComputeTimes uses ns, the JSON uses s."""
	data = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
	config = _load_config(config_path)
	topo = config["topology"]
	required = {
		"schema_version": 2, "source_case": config_path.parent.name,
		"source_baseline": "clos", "data_volume_scheme": scheme, "t_mode": "actual",
		"alpha_ttft": alpha, "alpha_tbt": alpha, "stage_forward_delay_ns": 240,
	}
	profile = {
		"kind": "clos", "communication_model": "port-shared",
		"port_scheduling": "ttft-priority", "include_local_traffic": False,
		"num_frames": topo["num_frames"], "cards_per_frame": topo["cards_per_frame"],
		"convergence_ratio": topo.get("convergence_ratio", "1:1"),
		"link_effective_gbps": 300, "uplink_ports_per_frame": 512,
	}
	for block, expected in ((data, required), (data.get("calibration_topology", {}), profile)):
		for key, value in expected.items():
			if block.get(key) != value:
				raise ValueError(f"{path}: mismatched {key}, expected {value!r}")
	tasks = config["tasks"]
	if set(data["tasks"]) != {t["name"] for t in tasks} or len(data["tasks"]) != len(tasks):
		raise ValueError(f"{path}: task names do not match {config_path}")
	result = {}
	for task in tasks:
		name = task["name"]
		row = data["tasks"][name]
		ttft, tbt, total = (Decimal(row[k]) for k in (
			"ttft_compute_time_s", "tbt_compute_time_s", "total_compute_time_s",
		))
		if any(not t.is_finite() or t < 0 for t in (ttft, tbt, total)):
			raise ValueError(f"{path}: invalid compute time for {name}")
		if abs(ttft + (task["output_tokens"] - 1) * tbt - total) > Decimal("1e-12"):
			raise ValueError(f"{path}: inconsistent compute total for {name}")
		result[name] = ComputeTimes(ttft * NS_PER_SECOND, tbt * NS_PER_SECOND)
	return result


def effective_metrics(
	model: ModelSpec, ttft_comm: Decimal, tbt_comm: Decimal, total_comm: Decimal,
	compute: ComputeTimes,
) -> tuple[float, float, float, float]:
	"""Input times in ns. Return TTFT, first TBT, total in seconds and effective TPS."""
	steps = model.output_tokens - 1
	ttft = _ns_to_seconds(ttft_comm + compute.ttft_comp)
	tbt = _ns_to_seconds(tbt_comm + compute.tbt_comp)
	total = _ns_to_seconds(total_comm + compute.ttft_comp + steps * compute.tbt_comp)
	ok = ttft <= model.ttft_limit_s and tbt <= model.tbt_limit_s and total > 0
	return ttft, tbt, total, model.batch_size * model.output_tokens / total if ok else 0.0


def compute_model_metrics(
	times: StageTimes,
	model: ModelSpec,
	*,
	scheme: str,
	alpha: Decimal,
	topology: str,
	clos_compute: ComputeTimes | None,
) -> tuple[ModelMetrics, ComputeTimes]:
	if scheme not in SCHEME_CHOICES:
		raise ValueError(f"unsupported scheme {scheme!r}")
	if alpha <= 0 or alpha > 1:
		raise ValueError(f"alpha must be in (0, 1], got {alpha}")

	decode_steps = max(0, model.output_tokens - 1)
	parallel = max(times.pk, times.pa)
	a_prefill = times.kp + parallel
	ka = Decimal(0) if scheme == "scheme1" else times.ka
	f_step = times.af_avg * model.model_layers
	if scheme == "scheme3":
		ttft_comm = a_prefill + ka
		tbt_comm = f_step
	else:
		ttft_comm = a_prefill
		tbt_comm = f_step if scheme == "scheme1" else ka + f_step
	t_comm = a_prefill + ka + f_step * decode_steps
	if clos_compute is None:
		if topology != "clos":
			raise ValueError(f"topology {topology!r} requires Clos compute times")
		# Legacy directory analysis only. A supplied snapshot also applies to Clos.
		gamma = (Decimal(1) - alpha) / alpha
		ttft_comp = ttft_comm * gamma
		remaining = t_comm - ttft_comm
		tbt_comp = (
			remaining / Decimal(decode_steps) * gamma
			if decode_steps > 0
			else Decimal(0)
		)
		clos_compute = ComputeTimes(ttft_comp, tbt_comp)
	ttft_e2e_s, tbt_e2e_s, t_e2e_s, tps = effective_metrics(
		model, ttft_comm, tbt_comm, t_comm, clos_compute,
	)
	metrics = ModelMetrics(
		kp_time_s=_ns_to_seconds(times.kp),
		pk_time_s=_ns_to_seconds(times.pk),
		pa_time_s=_ns_to_seconds(times.pa),
		ka_time_s=_ns_to_seconds(times.ka),
		af_average_time_s=_ns_to_seconds(times.af_avg),
		ttft_comm=_ns_to_seconds(ttft_comm),
		tbt_comm=_ns_to_seconds(tbt_comm),
		ttft_comp=_ns_to_seconds(clos_compute.ttft_comp),
		tbt_comp=_ns_to_seconds(clos_compute.tbt_comp),
		ttft_e2e=ttft_e2e_s,
		tbt_e2e=tbt_e2e_s,
		t_e2e=t_e2e_s,
		tps=tps,
	)
	return metrics, clos_compute


def collect_csv_durations(
	input_path: Path,
	config_path: Path,
	*,
	encoding: str = "utf-8-sig",
	delimiter: str = ",",
) -> CsvDurations:
	if not input_path.is_file():
		raise FileNotFoundError(f"input CSV not found: {input_path}")
	if len(delimiter) != 1:
		raise ValueError("delimiter must be exactly one character")

	models, traffic_classes = load_traffic_classes(config_path)
	counts: Counter[tuple[TrafficClass, int]] = Counter()
	durations: dict[tuple[TrafficClass, int], Decimal] = {}
	total_rows = 0
	matched_rows = 0

	csv.field_size_limit(2**31 - 1)
	with input_path.open("r", encoding=encoding, newline="") as input_file:
		reader = csv.DictReader(input_file, delimiter=delimiter)
		_validate_headers(reader.fieldnames)
		for row in reader:
			total_rows += 1
			src_node = _parse_node(
				row.get("sb"),
				column="sb",
				line_number=reader.line_num,
			)
			dst_node = _parse_node(
				row.get("tb"),
				column="tb",
				line_number=reader.line_num,
			)
			traffic_class = _classify_row(
				traffic_classes,
				src_node,
				dst_node,
				line_number=reader.line_num,
			)
			if traffic_class is None:
				continue
			first_input_ts = _parse_first_input_ts(
				row.get("input_ts"),
				line_number=reader.line_num,
			)
			ack_fct = _parse_ack_fct(
				row.get("ack_fct"),
				line_number=reader.line_num,
			)
			group_key = (traffic_class, first_input_ts)
			counts[group_key] += 1
			current_duration = durations.get(group_key)
			if current_duration is None or ack_fct > current_duration:
				durations[group_key] = ack_fct
			matched_rows += 1
	return CsvDurations(
		traffic_classes=traffic_classes,
		models=models,
		durations=durations,
		counts=counts,
		total_rows=total_rows,
		matched_rows=matched_rows,
	)


def _append_legacy_communication_summary(
	worksheet: Any,
	models: Sequence[ModelSpec],
	durations: Mapping[tuple[TrafficClass, int], Decimal],
) -> None:
	times = stage_times_by_model(models, durations)
	worksheet.append(
		(
			"model",
			"kp_time_s",
			"pk_time_s",
			"pa_time_s",
			"ka_time_s",
			"af_average_time_s",
			"ttft_s",
			"tbt_s",
			"communication_time_s",
		)
	)
	for model in models:
		stage = times[model.model_name]
		ttft = stage.kp + max(stage.pk, stage.pa)
		tbt = stage.ka + stage.af_avg * model.model_layers
		communication_time = (
			ttft
			+ tbt
			+ stage.af_avg * model.model_layers * (model.output_tokens - 2)
		)
		worksheet.append(
			(
				model.model_name,
				_ns_to_seconds(stage.kp),
				_ns_to_seconds(stage.pk),
				_ns_to_seconds(stage.pa),
				_ns_to_seconds(stage.ka),
				_ns_to_seconds(stage.af_avg),
				_ns_to_seconds(ttft),
				_ns_to_seconds(tbt),
				_ns_to_seconds(communication_time),
			)
		)


def analyze_csv(
	input_path: Path,
	config_path: Path,
	output_path: Path,
	*,
	encoding: str = "utf-8-sig",
	delimiter: str = ",",
) -> AnalysisResult:
	"""Write per-stage duration details and per-model communication times."""
	if not output_path.parent.is_dir():
		raise NotADirectoryError(
			f"output directory not found: {output_path.parent}"
		)
	if output_path.suffix.lower() != ".xlsx":
		raise ValueError("output file must use the .xlsx extension")

	collected = collect_csv_durations(
		input_path,
		config_path,
		encoding=encoding,
		delimiter=delimiter,
	)
	sorted_counts = sorted(
		collected.counts.items(),
		key=lambda item: (
			item[0][0].model_index,
			item[0][0].stage_index,
			item[0][1],
		),
	)
	workbook = Workbook(write_only=True)
	detail_sheet = workbook.create_sheet("stage_details")
	detail_sheet.append(
		(
			"model",
			"stage",
			"first_input_ts_s",
			"duration_s",
			"count",
		)
	)
	for (traffic_class, first_input_ts), count in sorted_counts:
		duration = collected.durations[(traffic_class, first_input_ts)]
		detail_sheet.append(
			(
				traffic_class.model_name,
				traffic_class.stage,
				_ns_to_seconds(first_input_ts),
				_ns_to_seconds(duration),
				count,
			)
		)

	summary_sheet = workbook.create_sheet("communication_times")
	_append_legacy_communication_summary(
		summary_sheet,
		collected.models,
		collected.durations,
	)
	workbook.save(output_path)
	return AnalysisResult(
		total_rows=collected.total_rows,
		matched_rows=collected.matched_rows,
		filtered_rows=collected.total_rows - collected.matched_rows,
		output_path=output_path,
	)


def parse_alpha_folder(name: str) -> Decimal | None:
	"""Parse '11_26' into communication ratio 0.1126."""
	match = ALPHA_FOLDER_RE.fullmatch(name)
	if match is None:
		return None
	whole, frac = match.group(1), match.group(2)
	percent = Decimal(whole) + Decimal(frac) / (Decimal(10) ** len(frac))
	return percent / Decimal(100)


def parse_instance_folder(name: str) -> tuple[str, str, str] | None:
	"""Return (group, scheme, topology) from '{group}_{scheme}_{topology}'."""
	for suffix, topology in TOPOLOGY_SUFFIXES:
		if not name.endswith(suffix):
			continue
		group = name[: -len(suffix)]
		if not group or "_" not in group:
			return None
		scheme = group.rsplit("_", 1)[-1]
		if scheme not in SCHEME_CHOICES:
			return None
		return group, scheme, topology
	return None


def _config_for_topology(topology: str, config: Path, config_clos: Path) -> Path:
	return config_clos if topology == "clos" else config


def analyze_simulation_root(
	root: Path,
	config_path: Path,
	config_clos_path: Path,
	output_path: Path,
	*,
	compute_root: Path | None = None,
	encoding: str = "utf-8-sig",
	delimiter: str = ",",
) -> AnalysisResult:
	if not root.is_dir():
		raise FileNotFoundError(f"simulation root not found: {root}")
	if compute_root is not None:
		if _load_config(config_path) != _load_config(config_clos_path):
			raise ValueError("matched snapshots require the same config for all topologies")
		config_path = config_path.resolve()
	if not output_path.parent.is_dir():
		raise NotADirectoryError(
			f"output directory not found: {output_path.parent}"
		)
	if output_path.suffix.lower() != ".xlsx":
		raise ValueError("output file must use the .xlsx extension")

	rows: list[tuple[Any, ...]] = []
	total_rows = 0
	matched_rows = 0
	alpha_dirs = sorted(
		path for path in root.iterdir() if path.is_dir()
	)
	found_alpha = False
	for alpha_dir in alpha_dirs:
		alpha = parse_alpha_folder(alpha_dir.name)
		if alpha is None:
			continue
		found_alpha = True
		groups: dict[str, dict[str, Path]] = defaultdict(dict)
		schemes: dict[str, str] = {}
		for instance_dir in sorted(
			path for path in alpha_dir.iterdir() if path.is_dir()
		):
			parsed = parse_instance_folder(instance_dir.name)
			if parsed is None:
				raise ValueError(
					f"unrecognized instance folder {instance_dir.name!r} "
					f"under {alpha_dir}"
				)
			group, scheme, topology = parsed
			if topology in groups[group]:
				raise ValueError(
					f"duplicate topology {topology!r} for group {group!r} "
					f"under {alpha_dir}"
				)
			groups[group][topology] = instance_dir
			existing_scheme = schemes.get(group)
			if existing_scheme is None:
				schemes[group] = scheme
			elif existing_scheme != scheme:
				raise ValueError(
					f"group {group!r} has mixed schemes "
					f"{existing_scheme!r} and {scheme!r}"
				)

		for group in sorted(groups):
			topologies = groups[group]
			scheme = schemes[group]
			clos_dir = topologies.get("clos")
			if clos_dir is None:
				raise ValueError(
					f"group {group!r} under {alpha_dir} is missing _clos"
				)
			clos_csv = clos_dir / FLOW_CSV_NAME
			if not clos_csv.is_file():
				raise FileNotFoundError(
					f"group {group!r} under {alpha_dir} is missing "
					f"{FLOW_CSV_NAME} for clos"
				)

			ordered = ["clos"]
			for topology in ("oxc", "uniform"):
				instance_dir = topologies.get(topology)
				if instance_dir is None:
					continue
				csv_path = instance_dir / FLOW_CSV_NAME
				if not csv_path.is_file():
					if compute_root is not None:
						raise FileNotFoundError(csv_path)
					continue
				ordered.append(topology)

			clos_compute_by_model: dict[str, ComputeTimes] = {}
			if compute_root is not None:
				path = snapshot_path(compute_root, config_path.parent.name, alpha, scheme)
				clos_compute_by_model = load_model_compute(path, config_path, alpha, scheme)
			for topology in ordered:
				instance_dir = topologies[topology]
				csv_path = instance_dir / FLOW_CSV_NAME
				collected = collect_csv_durations(
					csv_path,
					_config_for_topology(
						topology, config_path, config_clos_path
					),
					encoding=encoding,
					delimiter=delimiter,
				)
				total_rows += collected.total_rows
				matched_rows += collected.matched_rows
				times = stage_times_by_model(
					collected.models, collected.durations
				)
				for model in collected.models:
					clos_compute = clos_compute_by_model.get(model.model_name)
					if clos_compute is None and (topology != "clos" or compute_root is not None):
						raise ValueError(
							f"group {group!r} clos result has no model "
							f"{model.model_name!r} for {topology}"
						)
					metrics, computed = compute_model_metrics(
						times[model.model_name],
						model,
						scheme=scheme,
						alpha=alpha,
						topology=topology,
						clos_compute=clos_compute,
					)
					if topology == "clos" and compute_root is None:
						clos_compute_by_model[model.model_name] = computed
					rows.append(
						(
							alpha_dir.name,
							float(alpha),
							group,
							scheme,
							topology,
							model.model_name,
							metrics.kp_time_s,
							metrics.pk_time_s,
							metrics.pa_time_s,
							metrics.ka_time_s,
							metrics.af_average_time_s,
							metrics.ttft_comm,
							metrics.tbt_comm,
							metrics.ttft_comp,
							metrics.tbt_comp,
							metrics.ttft_e2e,
							metrics.tbt_e2e,
							metrics.t_e2e,
							metrics.tps,
						)
					)

	if not found_alpha:
		raise ValueError(
			f"no communication-ratio folders like '11_26' found under {root}"
		)
	if not rows:
		raise ValueError(f"no simulation groups found under {root}")

	workbook = Workbook()
	sheet = workbook.active
	sheet.title = "summary"
	sheet.append(SUMMARY_HEADERS)
	for row in rows:
		sheet.append(row)
	for column_cells in sheet.iter_cols(min_col=2, max_col=len(SUMMARY_HEADERS)):
		header = str(column_cells[0].value)
		if header in {"group", "model", "alpha_folder", "scheme", "topology"}:
			continue
		for cell in column_cells[1:]:
			cell.number_format = "0.########"
	workbook.save(output_path)
	return AnalysisResult(
		total_rows=total_rows,
		matched_rows=matched_rows,
		filtered_rows=total_rows - matched_rows,
		output_path=output_path,
	)


def _default_output_path(input_path: Path) -> Path:
	if input_path.is_dir():
		return input_path / "timing_analysis.xlsx"
	return input_path.with_name(f"{input_path.stem}_timing_analysis.xlsx")


def main() -> None:
	parser = argparse.ArgumentParser(
		description=(
			"Classify CSV traffic by task model/stage. A directory root "
			"aggregates clos/oxc/uniform groups; a single CSV keeps the "
			"legacy per-file report."
		)
	)
	parser.add_argument(
		"input",
		type=Path,
		help="simulation root directory or a single CSV file",
	)
	parser.add_argument(
		"--config",
		required=True,
		type=Path,
		help="task_config.json for oxc/uniform (and single-CSV mode)",
	)
	parser.add_argument(
		"--config-clos",
		type=Path,
		help="task_config.json for Clos (same as --config for matched snapshots)",
	)
	parser.add_argument(
		"--compute-root", type=Path,
		help="use run_sdt_final.py snapshots for all topologies, including Clos",
	)
	parser.add_argument(
		"--output",
		type=Path,
		help="output workbook path (default: <input>/timing_analysis.xlsx)",
	)
	parser.add_argument(
		"--encoding",
		default="utf-8-sig",
		help="input CSV encoding (default: utf-8-sig)",
	)
	parser.add_argument(
		"--delimiter",
		default=",",
		help="input CSV delimiter (default: comma)",
	)
	args = parser.parse_args()

	output_path = (
		_default_output_path(args.input)
		if args.output is None
		else args.output
	)
	if args.input.is_dir():
		if args.config_clos is None:
			raise SystemExit(
				"--config-clos is required when input is a directory"
			)
		result = analyze_simulation_root(
			args.input,
			args.config,
			args.config_clos,
			output_path,
			compute_root=args.compute_root,
			encoding=args.encoding,
			delimiter=args.delimiter,
		)
	else:
		if args.compute_root is not None:
			parser.error("--compute-root requires a simulation root directory")
		result = analyze_csv(
			args.input,
			args.config,
			output_path,
			encoding=args.encoding,
			delimiter=args.delimiter,
		)
	print(f"total rows: {result.total_rows}")
	print(f"matched rows: {result.matched_rows}")
	print(f"filtered rows: {result.filtered_rows}")
	print(f"output: {result.output_path.resolve()}")


if __name__ == "__main__":
	main()
