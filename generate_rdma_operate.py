"""Generate per-model RDMA traffic files from a task configuration."""

from __future__ import annotations

import argparse
import math
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TextIO

from algorithm import (
	TEST_CASES_DIR,
	build_task_from_entry,
	iter_task_entries,
	load_task_config,
	parse_task_names,
	resolve_task_config_path,
)
from task import (
	DATA_VOLUME_SCHEME_CHOICES,
	DEFAULT_DATA_VOLUME_SCHEME,
	InferenceTask,
	PoolKind,
	stage_data_volume_ratio,
)

RDMA_HEADER = "stat rdma operate:"
PHASE_HEADER = "phase:0"
BITS_PER_GB = 10 ** 9
BITS_PER_BYTE = 8

KP = "K->P"
KA = "K->A"
AF = "A->F"
PA = "P->A"
PK = "P->K"

Flow = tuple[int, int, int, int]
PriorityByFramePair = Mapping[tuple[int, int], int]

DIRECTION_POOL_PAIRS: dict[str, tuple[str, str]] = {
	KP: (PoolKind.K, PoolKind.P),
	KA: (PoolKind.K, PoolKind.A),
	AF: (PoolKind.A, PoolKind.F),
	PA: (PoolKind.P, PoolKind.A),
	PK: (PoolKind.P, PoolKind.K),
}


def _pool_nodes(task: InferenceTask, pool_id: str) -> tuple[int, ...]:
	for placement in task.placements:
		if placement.pool_id == pool_id:
			return placement.nodes
	raise ValueError(f"task {task.name!r} is missing pool {pool_id!r}")


def _bytes_from_gb(data_volume_gb: float) -> float:
	return data_volume_gb * BITS_PER_GB / BITS_PER_BYTE


def _message_length(total_bytes: float, pair_count: int) -> int:
	if pair_count <= 0:
		raise ValueError(f"pair_count must be positive, got {pair_count}")
	return math.floor(total_bytes / pair_count)


def _inter_frame_pairs(
	src_nodes: Sequence[int],
	dst_nodes: Sequence[int],
	*,
	cards_per_frame: int,
) -> list[tuple[int, int]]:
	if cards_per_frame <= 0:
		raise ValueError(
			f"cards_per_frame must be positive, got {cards_per_frame}"
		)
	return [
		(src_node, dst_node)
		for src_node in src_nodes
		for dst_node in dst_nodes
		if src_node // cards_per_frame != dst_node // cards_per_frame
	]


def _direction_flows(
	task: InferenceTask,
	src_pool: str,
	dst_pool: str,
	total_bytes: float,
	priority_by_frame_pair: PriorityByFramePair,
) -> list[Flow]:
	if total_bytes <= 0.0:
		return []
	src_nodes = _pool_nodes(task, src_pool)
	dst_nodes = _pool_nodes(task, dst_pool)
	pair_count = len(src_nodes) * len(dst_nodes)
	msg_len = _message_length(total_bytes, pair_count)
	flows: list[Flow] = []
	for src_node, dst_node in _inter_frame_pairs(
		src_nodes,
		dst_nodes,
		cards_per_frame=task.cards_per_frame,
	):
		frame_pair = (
			src_node // task.cards_per_frame,
			dst_node // task.cards_per_frame,
		)
		flows.append(
			(src_node, dst_node, priority_by_frame_pair[frame_pair], msg_len)
		)
	return flows


def _write_phase(
	output: TextIO,
	flows: Sequence[Flow],
	rng: random.Random,
) -> None:
	shuffled_flows = list(flows)
	rng.shuffle(shuffled_flows)
	output.write(f"{PHASE_HEADER}\n")
	for src_node, dst_node, priority, msg_len in shuffled_flows:
		output.write(
			"Type:rdma_send, "
			f"src_node:{src_node}, src_port:0, "
			f"dst_node:{dst_node}, dst_port:0, "
			f"priority:{priority}, msg_len:{int(msg_len*0.5)}\n"
		)


def _require_positive_int(
	task_cfg: Mapping[str, object],
	field: str,
	*,
	task_name: str,
) -> int:
	if field not in task_cfg:
		raise ValueError(
			f"task {task_name!r} has inter-frame A->F traffic but is missing "
			f"{field!r}"
		)
	value = int(task_cfg[field])  # type: ignore[arg-type]
	if value <= 0:
		raise ValueError(
			f"task {task_name!r}: {field} must be positive, got {value}"
		)
	return value


def _rdma_output_filename(model_index: int) -> str:
	if model_index < 0:
		raise ValueError(f"model_index must be non-negative, got {model_index}")
	suffix = "" if model_index == 0 else str(model_index)
	return f"rdma_operate{suffix}.txt"


def _inter_frame_frame_pairs(
	task: InferenceTask,
	direction: str,
) -> tuple[tuple[int, int], ...]:
	src_pool, dst_pool = DIRECTION_POOL_PAIRS[direction]
	src_nodes = _pool_nodes(task, src_pool)
	dst_nodes = _pool_nodes(task, dst_pool)
	return tuple(
		sorted(
			{
				(
					src_node // task.cards_per_frame,
					dst_node // task.cards_per_frame,
				)
				for src_node, dst_node in _inter_frame_pairs(
				src_nodes,
				dst_nodes,
				cards_per_frame=task.cards_per_frame,
			)
			}
		)
	)


def _assign_priorities(
	tasks: Sequence[InferenceTask],
) -> tuple[dict[str, dict[tuple[int, int], int]], ...]:
	"""Assign one global priority to each model/direction/frame-pair flow."""
	plans: list[dict[str, dict[tuple[int, int], int]]] = [
		{} for _ in tasks
	]
	next_priority = 0

	# Bandwidth-bearing directions first (KP, PA, KA, AF). P->K reuses the
	# matching K->P priority on the reversed frame pair.
	for model_index, task in enumerate(tasks):
		for direction in (KP, PA, KA, AF):
			if (
				direction != AF
				and stage_data_volume_ratio(
					DIRECTION_POOL_PAIRS[direction],
					data_volume_scheme=task.data_volume_scheme,
				)
				<= 0.0
			):
				continue
			for frame_pair in _inter_frame_frame_pairs(task, direction):
				plans[model_index].setdefault(direction, {})[
					frame_pair
				] = next_priority
				next_priority += 1

	for model_index, task in enumerate(tasks):
		if (
			stage_data_volume_ratio(
				DIRECTION_POOL_PAIRS[PK],
				data_volume_scheme=task.data_volume_scheme,
			)
			<= 0.0
		):
			continue
		kp_priorities = plans[model_index].get(KP, {})
		pk_plan = plans[model_index].setdefault(PK, {})
		for frame_pair in _inter_frame_frame_pairs(task, PK):
			reversed_pair = (frame_pair[1], frame_pair[0])
			priority = kp_priorities.get(reversed_pair)
			if priority is None:
				priority = next_priority
				next_priority += 1
			pk_plan[frame_pair] = priority
	return tuple(plans)


def _write_model_traffic(
	task: InferenceTask,
	task_cfg: Mapping[str, object],
	output_path: Path,
	*,
	rng: random.Random,
	af_phase_limit: int | None,
	priority_by_direction: Mapping[str, PriorityByFramePair],
) -> None:
	ttft_bytes = _bytes_from_gb(task.ttft_data_volume)
	tbt_bytes = _bytes_from_gb(task.tbt_data_volume)

	kp_flows = _direction_flows(
		task,
		PoolKind.K,
		PoolKind.P,
		ttft_bytes
		* stage_data_volume_ratio(
			(PoolKind.K, PoolKind.P),
			data_volume_scheme=task.data_volume_scheme,
		),
		priority_by_direction.get(KP, {}),
	)
	pk_flows = _direction_flows(
		task,
		PoolKind.P,
		PoolKind.K,
		ttft_bytes
		* stage_data_volume_ratio(
			(PoolKind.P, PoolKind.K),
			data_volume_scheme=task.data_volume_scheme,
		),
		priority_by_direction.get(PK, {}),
	)
	pa_flows = _direction_flows(
		task,
		PoolKind.P,
		PoolKind.A,
		ttft_bytes
		* stage_data_volume_ratio(
			(PoolKind.P, PoolKind.A),
			data_volume_scheme=task.data_volume_scheme,
		),
		priority_by_direction.get(PA, {}),
	)
	ka_flows = _direction_flows(
		task,
		PoolKind.K,
		PoolKind.A,
		tbt_bytes
		* stage_data_volume_ratio(
			(PoolKind.K, PoolKind.A),
			data_volume_scheme=task.data_volume_scheme,
		),
		priority_by_direction.get(KA, {}),
	)

	a_nodes = _pool_nodes(task, PoolKind.A)
	f_nodes = _pool_nodes(task, PoolKind.F)
	af_inter_frame_pairs = _inter_frame_pairs(
		a_nodes,
		f_nodes,
		cards_per_frame=task.cards_per_frame,
	)

	af_phase_count = 0
	af_flows: list[Flow] = []
	if af_inter_frame_pairs:
		model_layers = _require_positive_int(
			task_cfg, "model_layers", task_name=task.name
		)
		output_tokens = _require_positive_int(
			task_cfg, "output_tokens", task_name=task.name
		)
		_require_positive_int(task_cfg, "H", task_name=task.name)
		_require_positive_int(task_cfg, "topK", task_name=task.name)

		af_flows = _direction_flows(
			task,
			PoolKind.A,
			PoolKind.F,
			_bytes_from_gb(task.ep_data_volume),
			priority_by_direction[AF],
		)
		af_phase_count = model_layers * (output_tokens - 1)
		if af_phase_limit is not None:
			af_phase_count = min(af_phase_count, af_phase_limit)

	with output_path.open("w", encoding="utf-8", newline="\n") as output:
		output.write(f"{RDMA_HEADER}\n")
		_write_phase(output, kp_flows, rng)
		_write_phase(output, [*pk_flows, *pa_flows], rng)
		_write_phase(output, ka_flows, rng)

		for _ in range(af_phase_count):
			_write_phase(output, af_flows, rng)


def generate_rdma_files(
	config_path: Path,
	*,
	seed: int,
	af_phase_limit: int | None = None,
	output_dir: Path | None = None,
	data_volume_scheme: str = DEFAULT_DATA_VOLUME_SCHEME,
) -> tuple[Path, ...]:
	"""Generate one ``rdma_operate*.txt`` file per model in a config."""
	if not config_path.is_file():
		raise FileNotFoundError(f"config file not found: {config_path}")
	if af_phase_limit is not None and af_phase_limit < 0:
		raise ValueError(
			f"af_phase_limit must be non-negative, got {af_phase_limit}"
		)

	config = load_task_config(config_path)
	topology_cfg = config.get("topology")
	if not isinstance(topology_cfg, Mapping):
		raise ValueError("task_config: 'topology' must be an object")
	cards_per_frame = int(topology_cfg["cards_per_frame"])  # type: ignore[arg-type]
	if cards_per_frame <= 0:
		raise ValueError(
			f"cards_per_frame must be positive, got {cards_per_frame}"
		)

	destination = config_path.parent if output_dir is None else output_dir
	if not destination.is_dir():
		raise NotADirectoryError(f"output directory not found: {destination}")

	task_entries = tuple(iter_task_entries(config))
	tasks = tuple(
		build_task_from_entry(
			task_cfg,
			cards_per_frame=cards_per_frame,
			data_volume_scheme=data_volume_scheme,
		)
		for task_cfg in task_entries
	)
	priority_plans = _assign_priorities(tasks)

	rng = random.Random(seed)
	output_paths: list[Path] = []
	for model_index, (task_cfg, task, priority_plan) in enumerate(
		zip(task_entries, tasks, priority_plans, strict=True)
	):
		output_path = destination / _rdma_output_filename(model_index)
		_write_model_traffic(
			task,
			task_cfg,
			output_path,
			rng=rng,
			af_phase_limit=af_phase_limit,
			priority_by_direction=priority_plan,
		)
		output_paths.append(output_path)
	return tuple(output_paths)


def generate_task_suite(
	task_name: str,
	*,
	seed: int,
	af_phase_limit: int | None = None,
	data_volume_scheme: str = DEFAULT_DATA_VOLUME_SCHEME,
) -> tuple[Path, ...]:
	"""Generate traffic files in ``test_cases/<task_name>``."""
	return generate_rdma_files(
		resolve_task_config_path(task_name),
		seed=seed,
		af_phase_limit=af_phase_limit,
		data_volume_scheme=data_volume_scheme,
	)


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Generate per-model RDMA traffic files"
	)
	parser.add_argument(
		"--task-name",
		required=True,
		metavar="NAME[,NAME...]",
		help=(
			"case directory name; comma-separate multiple names under "
			f"{TEST_CASES_DIR}"
		),
	)
	parser.add_argument(
		"--seed",
		required=True,
		type=int,
		help="random seed used to shuffle flows within each phase",
	)
	parser.add_argument(
		"--af-phase-limit",
		type=int,
		metavar="COUNT",
		help=(
			"maximum number of A->F phases written per model; "
			"omit to use model_layers * (output_tokens - 1)"
		),
	)
	parser.add_argument(
		"--data-volume-scheme",
		choices=DATA_VOLUME_SCHEME_CHOICES,
		default=DEFAULT_DATA_VOLUME_SCHEME,
		help=(
			"traffic scheme: legacy, scheme1 (no KA), "
			"scheme2 (KA in TBT), scheme3 (KA in TTFT); defaults to legacy"
		),
	)
	args = parser.parse_args()

	for task_name in parse_task_names(args.task_name):
		for output_path in generate_task_suite(
			task_name,
			seed=args.seed,
			af_phase_limit=args.af_phase_limit,
			data_volume_scheme=args.data_volume_scheme,
		):
			print(output_path.resolve())


if __name__ == "__main__":
	main()
