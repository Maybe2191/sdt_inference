"""Aggregate effective TPS results into one table per logical test case."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference, Series
from openpyxl.chart.data_source import AxDataSource, StrRef
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CASES_DIR = PROJECT_ROOT / "test_cases"
DEFAULT_OUTPUT_FILE = PROJECT_ROOT / "tps_comparison.xlsx"

BASELINE = "baseline"
CONTROL_SUFFIX_RE = re.compile(
	r"_(?P<variant>tbt\d+_\d+|tokens\d+K_\d+K)$"
)
CLOS_SUFFIX_RE = re.compile(
	r"^(?P<logical_case>.+)_96NPU(?:_(?P<clos_index>[2-9]\d*))?$"
)
TPS_RE = re.compile(
	r"^有效 TPS:\s+"
	r"(?P<tps>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\b",
	re.MULTILINE,
)
TBT_VARIANT_RE = re.compile(r"^tbt(?P<first>\d+)_(?P<second>\d+)$")
TOKEN_VARIANT_RE = re.compile(
	r"^tokens(?P<first>\d+)K_(?P<second>\d+)K$"
)


@dataclass(frozen=True)
class CaseDescriptor:
	logical_case: str
	topology: str
	variant: str
	config_path: Path
	output_path: Path


@dataclass(frozen=True)
class ModeConfiguration:
	input_tokens: str
	tbt_limits: str


def split_case_name(case_name: str) -> tuple[str, str]:
	"""Return the case name without its control suffix and the variant name."""
	control_match = CONTROL_SUFFIX_RE.search(case_name)
	if control_match is None:
		return case_name, BASELINE
	return case_name[: control_match.start()], control_match.group("variant")


def describe_case_directory(case_dir: Path) -> tuple[CaseDescriptor, ...]:
	"""Map a physical case directory to its logical case and topology rows."""
	base_name, variant = split_case_name(case_dir.name)
	clos_match = CLOS_SUFFIX_RE.fullmatch(base_name)
	if clos_match is not None:
		clos_index = clos_match.group("clos_index")
		topology = "clos" if clos_index is None else f"clos{clos_index}"
		return (
			CaseDescriptor(
				logical_case=clos_match.group("logical_case"),
				topology=topology,
				variant=variant,
				config_path=case_dir / "task_config.json",
				output_path=case_dir / "algorithm_output_oxc_actual.txt",
			),
		)

	return (
		CaseDescriptor(
			logical_case=base_name,
			topology="oxc",
			variant=variant,
			config_path=case_dir / "task_config.json",
			output_path=case_dir / "algorithm_output_oxc_actual.txt",
		),
		CaseDescriptor(
			logical_case=base_name,
			topology="uniform",
			variant=variant,
			config_path=case_dir / "task_config.json",
			output_path=case_dir / "algorithm_output_uniform_actual.txt",
		),
	)


def format_token_count(token_count: int) -> str:
	"""Format token counts compactly for workbook configuration columns."""
	if token_count % 1000 == 0:
		return f"{token_count // 1000}K"
	return str(token_count)


def load_mode_configuration(config_path: Path) -> ModeConfiguration:
	"""Read fixed input-token and TBT-limit values from a baseline config."""
	config = json.loads(config_path.read_text(encoding="utf-8"))
	tasks = config.get("tasks")
	if not isinstance(tasks, list) or not tasks:
		raise ValueError(f"missing non-empty tasks list in {config_path}")

	input_tokens = sorted({int(task["input_tokens"]) for task in tasks})
	tbt_limits_ms = sorted({float(task["tbt_limit_s"]) * 1000 for task in tasks})
	return ModeConfiguration(
		input_tokens=" / ".join(format_token_count(value) for value in input_tokens),
		tbt_limits=" / ".join(f"{value:g}ms" for value in tbt_limits_ms),
	)


def parse_effective_tps(output_path: Path) -> str:
	"""Extract the single displayed effective TPS value from an output file."""
	text = output_path.read_text(encoding="utf-8")
	matches = list(TPS_RE.finditer(text))
	if len(matches) == 1:
		return matches[0].group("tps")
	if not matches:
		raise ValueError(f"effective TPS line not found in {output_path}")
	raise ValueError(f"multiple effective TPS lines found in {output_path}")


def variant_sort_key(variant: str) -> tuple[int, int, int, str]:
	"""Sort TBT controls with the 50/100 baseline, then token controls."""
	if variant == BASELINE:
		return 1, 50, 100, variant

	tbt_match = TBT_VARIANT_RE.fullmatch(variant)
	if tbt_match is not None:
		return (
			1,
			int(tbt_match.group("first")),
			int(tbt_match.group("second")),
			variant,
		)

	token_match = TOKEN_VARIANT_RE.fullmatch(variant)
	if token_match is not None:
		return (
			2,
			int(token_match.group("first")),
			int(token_match.group("second")),
			variant,
		)
	return 3, 0, 0, variant


def topology_sort_key(topology: str) -> tuple[int, int, str]:
	"""Sort oxc, uniform, clos, clos2, clos3, and later Clos variants."""
	if topology == "oxc":
		return 0, 0, topology
	if topology == "uniform":
		return 1, 0, topology
	if topology == "clos":
		return 2, 1, topology
	if topology.startswith("clos") and topology[4:].isdigit():
		return 2, int(topology[4:]), topology
	return 3, 0, topology


def collect_tables(
	cases_dir: Path,
) -> tuple[
	dict[str, dict[str, dict[str, str]]],
	list[str],
	dict[str, dict[str, ModeConfiguration]],
	int,
	int,
]:
	"""Collect TPS cells and return tables, columns, parsed count, missing count."""
	if not cases_dir.is_dir():
		raise FileNotFoundError(f"test cases directory not found: {cases_dir}")

	case_dirs = sorted(
		path
		for path in cases_dir.iterdir()
		if path.is_dir()
		and path.name.startswith("set")
		and (path / "task_config.json").is_file()
	)
	if not case_dirs:
		raise ValueError(f"no test case directories found under {cases_dir}")

	tables: dict[str, dict[str, dict[str, str]]] = {}
	mode_configurations: dict[str, dict[str, ModeConfiguration]] = {}
	variants: set[str] = set()
	parsed_count = 0
	missing_count = 0

	for case_dir in case_dirs:
		for descriptor in describe_case_directory(case_dir):
			variants.add(descriptor.variant)
			if descriptor.variant == BASELINE:
				mode_configurations.setdefault(
					descriptor.logical_case, {}
				)[descriptor.topology] = load_mode_configuration(
					descriptor.config_path
				)
			topology_cells = tables.setdefault(
				descriptor.logical_case, {}
			).setdefault(descriptor.topology, {})
			if descriptor.variant in topology_cells:
				raise ValueError(
					"duplicate TPS cell for "
					f"{descriptor.logical_case}/{descriptor.topology}/"
					f"{descriptor.variant}"
				)
			if not descriptor.output_path.is_file():
				topology_cells[descriptor.variant] = ""
				missing_count += 1
				continue
			topology_cells[descriptor.variant] = parse_effective_tps(
				descriptor.output_path
			)
			parsed_count += 1

	return (
		tables,
		sorted(variants, key=variant_sort_key),
		mode_configurations,
		parsed_count,
		missing_count,
	)


def write_data_table(
	worksheet: Worksheet,
	topology_rows: dict[str, dict[str, str]],
	variants: list[str],
) -> tuple[int, int]:
	"""Write the original wide TPS table without changing its visible layout."""
	worksheet.append(["mode", *variants])
	for cell in worksheet[1]:
		cell.font = Font(bold=True)
		cell.alignment = Alignment(horizontal="center")

	topologies = sorted(topology_rows, key=topology_sort_key)
	for topology in topologies:
		cells = topology_rows[topology]
		values = [
			float(cells.get(variant, "")) if cells.get(variant, "") else None
			for variant in variants
		]
		worksheet.append([topology, *values])

	worksheet.freeze_panes = None
	worksheet.auto_filter.ref = (
		f"A1:{get_column_letter(len(variants) + 1)}{len(topologies) + 1}"
	)
	worksheet.column_dimensions["A"].width = 12
	for column_cells in worksheet.iter_cols(
		min_col=2,
		max_col=len(variants) + 1,
	):
		header = str(column_cells[0].value)
		worksheet.column_dimensions[column_cells[0].column_letter].width = max(
			15, len(header) + 2
		)
		for cell in column_cells[1:]:
			cell.number_format = "0.######"

	return 2, len(topologies) + 1


def write_hidden_chart_data(
	worksheet: Worksheet,
	*,
	start_col: int,
	first_data_row: int,
	last_data_row: int,
	topology_rows: dict[str, dict[str, str]],
	variants: list[str],
) -> tuple[int, int]:
	"""Write hidden contiguous values for a chart with non-adjacent columns."""
	for offset, variant in enumerate(variants):
		column = start_col + offset
		worksheet.cell(row=1, column=column, value=variant)
		worksheet.column_dimensions[get_column_letter(column)].hidden = True

	for row, topology in zip(
		range(first_data_row, last_data_row + 1),
		sorted(topology_rows, key=topology_sort_key),
	):
		for offset, variant in enumerate(variants):
			value = topology_rows[topology].get(variant, "")
			worksheet.cell(
				row=row,
				column=start_col + offset,
				value=float(value) if value else None,
			)

	return start_col, start_col + len(variants) - 1


def joined_configuration_label(
	mode_configurations: dict[str, ModeConfiguration],
	attribute: str,
) -> str:
	"""Join distinct fixed configuration labels for a chart title."""
	values = sorted(
		{
			getattr(configuration, attribute)
			for configuration in mode_configurations.values()
		}
	)
	if not values:
		return "unknown"
	return " | ".join(values)


def add_tps_line_chart(
	worksheet: Worksheet,
	*,
	title: str,
	mode_col: int,
	header_row: int,
	first_data_row: int,
	last_data_row: int,
	first_value_col: int,
	last_value_col: int,
	anchor_col: int,
	anchor_row: int,
) -> None:
	"""Add one mode line across the selected comparison columns."""
	if first_data_row > last_data_row or first_value_col > last_value_col:
		return

	chart = LineChart()
	chart.title = title
	chart.y_axis.title = "Effective TPS"
	chart.x_axis.title = "Control group"
	chart.style = 2
	chart.height = 8.5
	chart.width = 14.5
	chart.legend.position = "r"
	chart.legend.overlay = False
	chart.display_blanks = "gap"
	chart.visible_cells_only = False
	chart.x_axis.tickLblPos = "low"

	categories = Reference(
		worksheet,
		min_col=first_value_col,
		max_col=last_value_col,
		min_row=header_row,
	)
	for row in range(first_data_row, last_data_row + 1):
		values = Reference(
			worksheet,
			min_col=first_value_col,
			max_col=last_value_col,
			min_row=row,
			max_row=row,
		)
		series = Series(
			values,
			title=str(worksheet.cell(row=row, column=mode_col).value),
		)
		series.smooth = False
		series.marker.symbol = "circle"
		series.marker.size = 6
		series.graphicalProperties.line.width = 22000
		series.cat = AxDataSource(strRef=StrRef(f=str(categories)))
		chart.series.append(series)

	worksheet.add_chart(
		chart,
		f"{get_column_letter(anchor_col)}{anchor_row}",
	)


def write_workbook(
	output_path: Path,
	tables: dict[str, dict[str, dict[str, str]]],
	variants: list[str],
	mode_configurations: dict[str, dict[str, ModeConfiguration]],
) -> None:
	"""Write the original table plus two comparison charts per worksheet."""
	if not tables:
		raise ValueError("cannot write an empty TPS workbook")

	tbt_variants = [
		variant
		for variant in variants
		if variant == BASELINE or TBT_VARIANT_RE.fullmatch(variant)
	]
	token_variants = [
		variant
		for variant in variants
		if variant == BASELINE or TOKEN_VARIANT_RE.fullmatch(variant)
	]
	if len(tbt_variants) <= 1 or len(token_variants) <= 1:
		raise ValueError("both TBT and token control variants are required")

	output_path.parent.mkdir(parents=True, exist_ok=True)
	workbook = Workbook()
	workbook.remove(workbook.active)

	for logical_case, topology_rows in sorted(tables.items()):
		worksheet = workbook.create_sheet(title=logical_case)
		configurations = mode_configurations.get(logical_case, {})
		first_data_row, last_data_row = write_data_table(
			worksheet,
			topology_rows=topology_rows,
			variants=variants,
		)
		hidden_start_col = len(variants) + 4
		token_first_col, token_last_col = write_hidden_chart_data(
			worksheet,
			start_col=hidden_start_col,
			first_data_row=first_data_row,
			last_data_row=last_data_row,
			topology_rows=topology_rows,
			variants=token_variants,
		)
		input_tokens = joined_configuration_label(
			configurations, "input_tokens"
		)
		tbt_limits = joined_configuration_label(
			configurations, "tbt_limits"
		)
		anchor_row = last_data_row + 3
		add_tps_line_chart(
			worksheet,
			title=(
				f"{logical_case} TBT limit comparison "
				f"(input_tokens: {input_tokens})"
			),
			mode_col=1,
			header_row=1,
			first_data_row=first_data_row,
			last_data_row=last_data_row,
			first_value_col=2,
			last_value_col=len(tbt_variants) + 1,
			anchor_col=1,
			anchor_row=anchor_row,
		)
		add_tps_line_chart(
			worksheet,
			title=(
				f"{logical_case} input token comparison "
				f"(tbt_limit_s: {tbt_limits})"
			),
			mode_col=1,
			header_row=1,
			first_data_row=first_data_row,
			last_data_row=last_data_row,
			first_value_col=token_first_col,
			last_value_col=token_last_col,
			anchor_col=9,
			anchor_row=anchor_row,
		)

	workbook.save(output_path)


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Aggregate effective TPS into one wide table per logical case"
	)
	parser.add_argument(
		"--cases-dir",
		type=Path,
		default=DEFAULT_CASES_DIR,
		help=f"test case root directory (default: {DEFAULT_CASES_DIR})",
	)
	parser.add_argument(
		"--output-file",
		type=Path,
		default=DEFAULT_OUTPUT_FILE,
		help=f"XLSX output file (default: {DEFAULT_OUTPUT_FILE})",
	)
	args = parser.parse_args()

	(
		tables,
		variants,
		mode_configurations,
		parsed_count,
		missing_count,
	) = collect_tables(args.cases_dir.resolve())
	write_workbook(
		args.output_file.resolve(),
		tables,
		variants,
		mode_configurations,
	)
	print(f"Logical cases: {len(tables)}")
	print(f"Parsed TPS results: {parsed_count}")
	print(f"Missing expected output files: {missing_count}")
	print(f"Workbook written to: {args.output_file.resolve()}")


if __name__ == "__main__":
	main()
