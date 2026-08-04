"""Aggregate effective TPS results into one table per logical test case."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Font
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
	output_path: Path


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
				output_path=case_dir / "algorithm_output_oxc_actual.txt",
			),
		)

	return (
		CaseDescriptor(
			logical_case=base_name,
			topology="oxc",
			variant=variant,
			output_path=case_dir / "algorithm_output_oxc_actual.txt",
		),
		CaseDescriptor(
			logical_case=base_name,
			topology="uniform",
			variant=variant,
			output_path=case_dir / "algorithm_output_uniform_actual.txt",
		),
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
	"""Sort baseline, TBT controls, token controls, then unknown variants."""
	if variant == BASELINE:
		return 0, 0, 0, variant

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
) -> tuple[dict[str, dict[str, dict[str, str]]], list[str], int, int]:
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
	variants: set[str] = set()
	parsed_count = 0
	missing_count = 0

	for case_dir in case_dirs:
		for descriptor in describe_case_directory(case_dir):
			variants.add(descriptor.variant)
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
		parsed_count,
		missing_count,
	)


def add_tps_line_chart(worksheet: Worksheet, logical_case: str) -> None:
	"""Add one line per topology mode and one point per control column."""
	if worksheet.max_row < 2 or worksheet.max_column < 2:
		return

	chart = LineChart()
	chart.title = f"{logical_case} Effective TPS"
	chart.y_axis.title = "Effective TPS"
	chart.x_axis.title = "Control group"
	chart.style = 2
	chart.height = 9
	chart.width = 22
	chart.legend.position = "r"
	chart.display_blanks = "gap"

	data = Reference(
		worksheet,
		min_col=1,
		max_col=worksheet.max_column,
		min_row=2,
		max_row=worksheet.max_row,
	)
	categories = Reference(
		worksheet,
		min_col=2,
		max_col=worksheet.max_column,
		min_row=1,
	)
	chart.add_data(data, titles_from_data=True, from_rows=True)
	chart.set_categories(categories)
	for series in chart.series:
		series.marker.symbol = "circle"
		series.marker.size = 6
		series.graphicalProperties.line.width = 22000

	worksheet.add_chart(chart, f"A{worksheet.max_row + 3}")


def write_workbook(
	output_path: Path,
	tables: dict[str, dict[str, dict[str, str]]],
	variants: list[str],
) -> None:
	"""Write one worksheet per logical case to a single XLSX workbook."""
	if not tables:
		raise ValueError("cannot write an empty TPS workbook")

	output_path.parent.mkdir(parents=True, exist_ok=True)
	workbook = Workbook()
	workbook.remove(workbook.active)

	for logical_case, topology_rows in sorted(tables.items()):
		worksheet = workbook.create_sheet(title=logical_case)
		worksheet.append(["mode", *variants])
		for cell in worksheet[1]:
			cell.font = Font(bold=True)
			cell.alignment = Alignment(horizontal="center")

		for topology in sorted(topology_rows, key=topology_sort_key):
			cells = topology_rows[topology]
			values = [
				float(cells.get(variant, "")) if cells.get(variant, "") else None
				for variant in variants
			]
			worksheet.append([topology, *values])

		worksheet.freeze_panes = "B2"
		worksheet.auto_filter.ref = worksheet.dimensions
		worksheet.column_dimensions["A"].width = 12
		for column_cells in worksheet.iter_cols(
			min_col=2,
			max_col=worksheet.max_column,
		):
			header = str(column_cells[0].value)
			worksheet.column_dimensions[column_cells[0].column_letter].width = max(
				15, len(header) + 2
			)
			for cell in column_cells[1:]:
				cell.number_format = "0.######"

		add_tps_line_chart(worksheet, logical_case)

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

	tables, variants, parsed_count, missing_count = collect_tables(
		args.cases_dir.resolve()
	)
	write_workbook(args.output_file.resolve(), tables, variants)
	print(f"Logical cases: {len(tables)}")
	print(f"Parsed TPS results: {parsed_count}")
	print(f"Missing expected output files: {missing_count}")
	print(f"Workbook written to: {args.output_file.resolve()}")


if __name__ == "__main__":
	main()
