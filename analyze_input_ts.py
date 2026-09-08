"""Classify traffic rows and count the first integer in each input_ts string."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections.abc import Mapping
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
class AnalysisResult:
	total_rows: int
	matched_rows: int
	filtered_rows: int
	output_path: Path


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


def load_traffic_classes(config_path: Path) -> tuple[TrafficClass, ...]:
	"""Build model/stage classifiers from a task_config.json file."""
	config = _load_config(config_path)
	raw_tasks = config.get("tasks")
	if not isinstance(raw_tasks, list) or not raw_tasks:
		raise ValueError("task config: 'tasks' must be a non-empty array")

	traffic_classes: list[TrafficClass] = []
	for model_index, task_entry in enumerate(raw_tasks):
		if not isinstance(task_entry, Mapping):
			raise ValueError(f"tasks[{model_index}] must be an object")
		model_name = str(task_entry.get("name", ""))
		if not model_name:
			raise ValueError(f"tasks[{model_index}] has an empty name")
		output_tokens = int(task_entry["output_tokens"])  # type: ignore[arg-type]
		model_layers = int(task_entry.get("model_layers", 1))  # type: ignore[arg-type]
		if output_tokens <= 0:
			raise ValueError(
				f"task {model_name!r}: output_tokens must be positive"
			)
		if model_layers <= 0:
			raise ValueError(
				f"task {model_name!r}: model_layers must be positive"
			)
		pool_nodes = _pool_nodes_by_task(
			task_entry,
			model_name=model_name,
		)
		for stage_index, (src_pool, dst_pool) in enumerate(STAGE_POOL_PAIRS):
			traffic_classes.append(
				TrafficClass(
					model_index=model_index,
					model_name=model_name,
					model_layers=model_layers,
					output_tokens=output_tokens,
					stage_index=stage_index,
					src_pool=src_pool,
					dst_pool=dst_pool,
					src_nodes=pool_nodes[src_pool],
					dst_nodes=pool_nodes[dst_pool],
				)
			)
	return tuple(traffic_classes)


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


def _append_communication_summary(
	worksheet: Any,
	traffic_classes: tuple[TrafficClass, ...],
	durations: Mapping[tuple[TrafficClass, int], Decimal],
) -> None:
	stage_durations: dict[tuple[int, str], list[Decimal]] = {}
	models: dict[int, TrafficClass] = {}
	for traffic_class in traffic_classes:
		models.setdefault(traffic_class.model_index, traffic_class)
	for (traffic_class, _), duration in durations.items():
		stage_durations.setdefault(
			(traffic_class.model_index, traffic_class.stage),
			[],
		).append(duration)

	def max_stage_time(model_index: int, stage: str) -> Decimal:
		values = stage_durations.get((model_index, stage), [])
		return max(values, default=Decimal(0))

	def average_stage_time(model_index: int, stage: str) -> Decimal:
		values = stage_durations.get((model_index, stage), [])
		if not values:
			return Decimal(0)
		return sum(values, start=Decimal(0)) / Decimal(len(values))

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
	for model_index in sorted(models):
		model = models[model_index]
		kp_time = max_stage_time(model_index, "K->P")
		pk_time = max_stage_time(model_index, "P->K")
		pa_time = max_stage_time(model_index, "P->A")
		ka_time = max_stage_time(model_index, "K->A")
		af_average_time = average_stage_time(model_index, "A->F")
		ttft = kp_time + max(pk_time, pa_time)
		tbt = ka_time + af_average_time * model.model_layers
		communication_time = (
			ttft
			+ tbt
			+ af_average_time
			* model.model_layers
			* (model.output_tokens - 2)
		)
		worksheet.append(
			(
				model.model_name,
				_ns_to_seconds(kp_time),
				_ns_to_seconds(pk_time),
				_ns_to_seconds(pa_time),
				_ns_to_seconds(ka_time),
				_ns_to_seconds(af_average_time),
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
	if not input_path.is_file():
		raise FileNotFoundError(f"input CSV not found: {input_path}")
	if len(delimiter) != 1:
		raise ValueError("delimiter must be exactly one character")
	if not output_path.parent.is_dir():
		raise NotADirectoryError(
			f"output directory not found: {output_path.parent}"
		)
	if output_path.suffix.lower() != ".xlsx":
		raise ValueError("output file must use the .xlsx extension")

	traffic_classes = load_traffic_classes(config_path)
	counts: Counter[tuple[TrafficClass, int]] = Counter()
	durations: dict[tuple[TrafficClass, int], Decimal] = {}
	total_rows = 0
	matched_rows = 0

	# input_ts may itself be large, so lift csv's default 128 KiB field limit.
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

	sorted_counts = sorted(
		counts.items(),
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
		duration = durations[(traffic_class, first_input_ts)]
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
	_append_communication_summary(
		summary_sheet,
		traffic_classes,
		durations,
	)
	workbook.save(output_path)
	return AnalysisResult(
		total_rows=total_rows,
		matched_rows=matched_rows,
		filtered_rows=total_rows - matched_rows,
		output_path=output_path,
	)


def _default_output_path(input_path: Path) -> Path:
	return input_path.with_name(f"{input_path.stem}_timing_analysis.xlsx")


def main() -> None:
	parser = argparse.ArgumentParser(
		description=(
			"Classify CSV traffic by task model/stage and summarize phase "
			"durations and per-model communication times"
		)
	)
	parser.add_argument("input_csv", type=Path, help="CSV file to analyze")
	parser.add_argument(
		"--config",
		required=True,
		type=Path,
		help="task_config.json used to classify sb/tb node pairs",
	)
	parser.add_argument(
		"--output",
		type=Path,
		help="output workbook path (default: <input>_timing_analysis.xlsx)",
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
		_default_output_path(args.input_csv)
		if args.output is None
		else args.output
	)
	result = analyze_csv(
		args.input_csv,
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
