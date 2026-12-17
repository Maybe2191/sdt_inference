"""
拓扑与连边调度骨架:框,交换机,全局任务.

拓扑连接清单由 topology_builder 生成;用例配置见
{project_root}/test_cases/{task_name}/task_config.json.
支持 --task-name=task1,task2 依次独立运行各用例目录.
--task-name=a,b,(c,d) 把括号内用例作为一组,共用组内 TBT SLO 最小的
Clos 用例写出的计算时间.
"""

from __future__ import annotations

import heapq
import json
import math
import re
from collections import deque
from collections.abc import Collection, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterator, Mapping, Sequence

from switch import ConnInfo, DEFAULT_SWITCH_BANDWIDTH, OXC, Switch
from task import (
	DATA_VOLUME_SCHEME_CHOICES,
	DEFAULT_DATA_VOLUME_SCHEME,
	DEFAULT_FRAME_NODE_MODULUS,
	DEFAULT_SLO_T_DEGRADATION_FACTOR,
	InferenceTask,
	InstanceTimeMode,
	PoolKind,
	TBT_STAGE_POOL_PAIRS,
	TBTComponents,
	TTFT_STAGE_POOL_PAIRS,
	TTFTComponents,
	TaskInstanceTiming,
	instance_timing_from_ttft_tbt,
	max_limit_instance_time_s,
	stage_forward_delay_s,
	task_instance_time_s_map,
	using_stage_forward_delay_s,
)

BANDWIDTH_UNIT = 10
BANDWIDTH_EPS = 1e-12
SWITCH_CARD_PORT_END = 512
ALGORITHM_OUTPUT_BASENAME = "algorithm_output"
COMPUTE_TIME_OUTPUT_BASENAME = "compute_time"
ALPHA_TTFT = 0.1126
ALPHA_TBT = 0.1126
# Clos 带宽搜索和逐任务计算时间反标共用同一项跨框补偿。
COMPUTE_CALIBRATION_DELAY_NS = 240.0
CLOS_EXTRA_FORWARD_DELAY_NS = 0.0
UR_RHO = 10
UR_MU = 2.0
PROJECT_ROOT = Path(__file__).resolve().parent
TEST_CASES_DIR = PROJECT_ROOT / "test_cases"
CONTROL_CASE_SUFFIX_RE = re.compile(
	r"(?P<suffix>_(?:tbt\d+_\d+|tokens\d+K_\d+K))$"
)
CLOS_CASE_ROOT_RE = re.compile(
	r"^(?P<base>.+)_96NPU(?:_(?P<clos_index>[2-9]\d*))?$"
)
# oxc 模式估算用:每框交换机总带宽(与 DEFAULT_SWITCH_BANDWIDTH 一致)
DEFAULT_FRAME_SWITCH_BANDWIDTH = DEFAULT_SWITCH_BANDWIDTH
# Clos 最上层共享带宽.分配值只作为同时在传的框对权重.
CLOS_SHARED_UPLINK_COUNT = 256
CLOS_SHARED_BANDWIDTH_GBPS = (
	CLOS_SHARED_UPLINK_COUNT * DEFAULT_SWITCH_BANDWIDTH
)
_CLOS_REMAINING_EPS_GB = 1e-6

class TorchDTypeBytes(Enum):
	"""PyTorch 元素类型对应的字节数."""

	FLOAT16 = 2


_TORCH_DTYPE_BYTES: dict[TorchDTypeBytes, int] = {
	TorchDTypeBytes.FLOAT16: 2,
}


def kv_cache_bytes_per_token(
	L: int,
	num_kv_heads: int,
	d_head: int,
	torch_dbytes: TorchDTypeBytes,
) -> int:
	"""
	单 token 的 KV Cache 占用字节数.

	2 * L * num_kv_heads * d_head * x; x 由 torch_dbytes 映射(float16 -> 2).
	"""
	if L <= 0:
		raise ValueError(f"L must be positive, got {L}")
	if num_kv_heads <= 0:
		raise ValueError(f"num_kv_heads must be positive, got {num_kv_heads}")
	if d_head <= 0:
		raise ValueError(f"d_head must be positive, got {d_head}")

	element_bytes = _TORCH_DTYPE_BYTES[torch_dbytes]
	return 2 * L * num_kv_heads * d_head * element_bytes


def parse_node_ranges(spec: str) -> tuple[int, ...]:
	"""
	解析节点区间字符串,如 ``0..5,10..20`` -> (0,1,2,3,4,5,10,...,20).
	"""
	nodes: list[int] = []
	for part in spec.split(","):
		part = part.strip()
		if not part:
			continue
		if ".." in part:
			lo_s, hi_s = part.split("..", 1)
			lo, hi = int(lo_s.strip()), int(hi_s.strip())
			if lo > hi:
				raise ValueError(f"invalid node range {part!r}: start > end")
			nodes.extend(range(lo, hi + 1))
		else:
			nodes.append(int(part))
	if not nodes:
		raise ValueError(f"empty node range spec: {spec!r}")
	return tuple(sorted(set(nodes)))


def _parse_torch_dbytes(name: str) -> TorchDTypeBytes:
	key = name.strip().lower()
	mapping = {"float16": TorchDTypeBytes.FLOAT16}
	try:
		return mapping[key]
	except KeyError as exc:
		raise ValueError(
			f"unsupported torch_dbytes {name!r}, supported: {sorted(mapping)}"
		) from exc


def compute_stage_data_volumes_from_model(
	*,
	L: int,
	num_kv_heads: int,
	d_head: int,
	torch_dbytes: TorchDTypeBytes,
	input_tokens: int,
	output_tokens: int,
	batch_size: int,
) -> tuple[float, float]:
	"""由 KV Cache 单 token 字节数 × token 数 × batch 估算 TTFT/TBT 阶段总数据量(Gb)."""
	_BITS_PER_GB = 10 ** 9  # 1 Gb = 10^9 bit
	kv_gb = (
		kv_cache_bytes_per_token(L, num_kv_heads, d_head, torch_dbytes)
		* 8
		/ _BITS_PER_GB
	)
	ttft_data_volume = kv_gb * input_tokens * batch_size * ALPHA_TTFT
	tbt_data_volume = ttft_data_volume
	return ttft_data_volume, tbt_data_volume


def compute_ep_data_volume_gb(
	*,
	H: int,
	topK: int,
	batch_size: int,
	a_pool_card_count: int,
	input_token: int,
) -> float:
	"""
	F→A EP 集合通信数据量(Gb).

	字节量 = batch_size × H × topK × 2 × A 池卡数;再按 10^9 bit/Gb 换算.
	配置无 H/topK 或 A 池卡数为 0 时由调用方传入 0 结果.
	"""
	if H <= 0 or topK <= 0 or batch_size <= 0 or a_pool_card_count <= 0:
		return 0.0
	_BITS_PER_GB = 10 ** 9
	total_bytes = batch_size * H * topK * ALPHA_TTFT * 2
	return total_bytes * 8 / _BITS_PER_GB


def _a_pool_card_count(pool_to_nodes: Mapping[str, Sequence[int]]) -> int:
	"""A 池节点总数(卡数)."""
	nodes = pool_to_nodes.get(PoolKind.A)
	if not nodes:
		return 0
	return len(nodes)


def resolve_task_dir(task_name: str) -> Path:
	"""解析用例目录: {project_root}/test_cases/{task_name}."""
	if not task_name or task_name.strip() != task_name:
		raise ValueError(f"invalid task_name {task_name!r}")
	if "/" in task_name or "\\" in task_name or ".." in task_name:
		raise ValueError(
			f"task_name must be a single directory name, got {task_name!r}"
		)
	return TEST_CASES_DIR / task_name


def resolve_task_config_path(task_name: str) -> Path:
	"""解析用例目录下的 task_config.json: test_cases/{task_name}/task_config.json."""
	return resolve_task_dir(task_name) / "task_config.json"


def algorithm_output_filename(mode: str, t_mode: str) -> str:
	"""算法输出文件名: algorithm_output_{mode}_{t_mode}.txt."""
	if mode not in ("oxc", "uniform"):
		raise ValueError(f"mode must be 'oxc' or 'uniform', got {mode!r}")
	if t_mode not in ("actual", "limit"):
		raise ValueError(f"t_mode must be 'actual' or 'limit', got {t_mode!r}")
	return f"{ALGORITHM_OUTPUT_BASENAME}_{mode}_{t_mode}.txt"


def resolve_algorithm_output_path(task_name: str, mode: str, t_mode: str) -> Path:
	"""算法运行输出文件: test_cases/{task_name}/algorithm_output_{mode}_{t_mode}.txt."""
	return resolve_task_dir(task_name) / algorithm_output_filename(mode, t_mode)


def _split_control_case_suffix(task_name: str) -> tuple[str, str]:
	"""拆分控制组后缀,返回(基础目录名,含前导下划线的后缀)."""
	match = CONTROL_CASE_SUFFIX_RE.search(task_name)
	if match is None:
		return task_name, ""
	return task_name[:match.start()], match.group("suffix")


def _parse_clos_case_name(task_name: str) -> tuple[str, str, str] | None:
	"""解析 Clos 目录名,返回(逻辑用例名,clos模式,控制组后缀)."""
	case_root, control_suffix = _split_control_case_suffix(task_name)
	match = CLOS_CASE_ROOT_RE.fullmatch(case_root)
	if match is None:
		return None
	clos_index = match.group("clos_index")
	clos_baseline = "clos" if clos_index is None else f"clos{clos_index}"
	return match.group("base"), clos_baseline, control_suffix


def _parse_clos_baseline(value: str) -> str:
	"""校验 --clos-baseline: clos / clos2 / clos3 / ..."""
	if value == "clos":
		return value
	if re.fullmatch(r"clos[2-9]\d*", value) is not None:
		return value
	raise ValueError(
		f"clos-baseline must be 'clos' or 'closN' (N >= 2), got {value!r}"
	)


def _clos_case_name(
	task_name: str,
	clos_baseline: str,
) -> str:
	"""由普通/Clos 用例名和目标 Clos 模式生成对应物理目录名."""
	parsed = _parse_clos_case_name(task_name)
	if parsed is None:
		logical_case, control_suffix = _split_control_case_suffix(task_name)
	else:
		logical_case, _, control_suffix = parsed
	clos_suffix = "" if clos_baseline == "clos" else f"_{clos_baseline[4:]}"
	return f"{logical_case}_96NPU{clos_suffix}{control_suffix}"


def compute_time_output_filename(t_mode: str) -> str:
	"""Clos 计算时间中间文件名."""
	if t_mode not in ("actual", "limit"):
		raise ValueError(f"t_mode must be 'actual' or 'limit', got {t_mode!r}")
	return f"{COMPUTE_TIME_OUTPUT_BASENAME}_{t_mode}.json"


def resolve_compute_time_output_path(task_name: str, t_mode: str) -> Path:
	"""解析指定 Clos 用例目录中的计算时间中间文件."""
	return resolve_task_dir(task_name) / compute_time_output_filename(t_mode)


def resolve_clos_compute_time_source(
	task_name: str,
	clos_baseline: str,
	t_mode: str,
) -> tuple[str, Path]:
	"""解析计算时间来源;指定 ClosN 不存在时回退到主 Clos."""
	preferred_case = _clos_case_name(task_name, clos_baseline)
	preferred_config = resolve_task_config_path(preferred_case)
	if clos_baseline == "clos" or preferred_config.is_file():
		return (
			preferred_case,
			resolve_compute_time_output_path(preferred_case, t_mode),
		)

	fallback_case = _clos_case_name(task_name, "clos")
	return fallback_case, resolve_compute_time_output_path(fallback_case, t_mode)


@dataclass(frozen=True)
class TaskSuiteRun:
	"""一次用例运行,以及它要读取的计算时间来源."""

	task_name: str
	compute_time_case: str | None = None
	write_compute_time: bool = True


def parse_task_name_groups(task_names: str) -> list[list[str]]:
	"""解析 --task-name.括号内的目录名是一组,组内逗号不拆组."""
	groups: list[list[str]] = []
	group: list[str] = []
	token: list[str] = []
	depth = 0

	def finish_token() -> None:
		name = "".join(token).strip()
		token.clear()
		if not name:
			return
		if depth == 0:
			groups.append([name])
		else:
			group.append(name)

	for char in task_names:
		if char == "(":
			if depth != 0:
				raise ValueError("nested task-name groups are not supported")
			if "".join(token).strip():
				raise ValueError(
					"task-name group must be a comma-separated item, "
					f"got {task_names!r}"
				)
			token.clear()
			depth = 1
			continue
		if char == ")":
			if depth != 1:
				raise ValueError(f"unbalanced ')' in task-name {task_names!r}")
			finish_token()
			if len(group) < 2:
				raise ValueError(
					"a task-name group must contain at least two cases, "
					f"got {task_names!r}"
				)
			groups.append(group)
			group = []
			depth = 0
			continue
		if char == ",":
			finish_token()
			continue
		token.append(char)
	if depth != 0:
		raise ValueError(f"unbalanced '(' in task-name {task_names!r}")
	finish_token()
	if group:
		raise ValueError(f"unbalanced '(' in task-name {task_names!r}")
	if not groups:
		raise ValueError("task-name must contain at least one suite name")
	return groups


def _tbt_limit_key(task_name: str) -> tuple[float, ...]:
	"""用例配置里全部 tbt_limit_s,升序后用来比较哪一组门限更小."""
	config_path = resolve_task_config_path(task_name)
	if not config_path.is_file():
		raise FileNotFoundError(
			f"config file not found: {config_path} "
			f"(expected {task_name}/task_config.json under {TEST_CASES_DIR})"
		)
	config = load_task_config(config_path)
	tasks = config.get("tasks")
	if not isinstance(tasks, list) or not tasks:
		raise ValueError(f"missing non-empty tasks list in {config_path}")
	limits: list[float] = []
	for task in tasks:
		if not isinstance(task, Mapping) or "tbt_limit_s" not in task:
			raise ValueError(
				f"task entry in {config_path} is missing tbt_limit_s"
			)
		limits.append(float(task["tbt_limit_s"]))
	return tuple(sorted(limits))


def _group_compute_time_case(task_name: str, clos_baseline: str) -> str:
	"""组内某个目录对应的 Clos 计算时间用例."""
	if _parse_clos_case_name(task_name) is not None:
		return task_name
	return _clos_case_name(task_name, clos_baseline)


def _select_group_compute_time_case(
	names: Sequence[str],
	clos_baseline: str,
) -> str:
	"""选出组内 TBT SLO 最小的成员所对应的 Clos 用例."""
	ranked: list[tuple[tuple[float, ...], str]] = []
	for name in names:
		ranked.append(
			(
				_tbt_limit_key(name),
				_group_compute_time_case(name, clos_baseline),
			)
		)
	best_key = min(key for key, _case in ranked)
	cases = {case for key, case in ranked if key == best_key}
	if len(cases) > 1:
		raise ValueError(
			"task-name group has multiple Clos cases with the same minimum "
			f"TBT limits {best_key}: {sorted(cases)}"
		)
	return cases.pop()


def plan_task_suite_runs(
	groups: Sequence[Sequence[str]],
	clos_baseline: str,
	*,
	compute_time_case: str | None = None,
) -> list[TaskSuiteRun]:
	"""展开用例。指定计算时间来源时，各成员均只读；否则按分组选标定用例。"""
	if compute_time_case is not None:
		resolve_task_dir(compute_time_case)
	seen: set[str] = set()
	runs: list[TaskSuiteRun] = []

	def add(run: TaskSuiteRun) -> None:
		if run.task_name in seen:
			raise ValueError(f"duplicate task suite name {run.task_name!r}")
		seen.add(run.task_name)
		resolve_task_dir(run.task_name)
		runs.append(run)

	for group in groups:
		names = list(group)
		if compute_time_case is not None:
			for name in names:
				add(TaskSuiteRun(
					name, compute_time_case=compute_time_case, write_compute_time=False
				))
			continue
		if len(names) == 1:
			add(TaskSuiteRun(names[0]))
			continue
		anchor = _select_group_compute_time_case(names, clos_baseline)
		ordered = [anchor] + [name for name in names if name != anchor] if (
			anchor in names
		) else list(names)
		print(
			"计算时间组: "
			+ ", ".join(names)
			+ f" -> {anchor}"
		)
		for name in ordered:
			if name == anchor:
				add(TaskSuiteRun(name))
			else:
				add(
					TaskSuiteRun(
						name,
						compute_time_case=anchor,
						write_compute_time=False,
					)
				)
	if not runs:
		raise ValueError("task-name must contain at least one suite name")
	return runs


def parse_task_names(task_names: str) -> list[str]:
	"""解析 --task-name,支持逗号分隔和括号分组的用例目录名."""
	seen: set[str] = set()
	names: list[str] = []
	for group in parse_task_name_groups(task_names):
		for name in group:
			if name in seen:
				raise ValueError(f"duplicate task suite name {name!r}")
			seen.add(name)
			resolve_task_dir(name)
			names.append(name)
	return names


class AlgorithmRunOutput:
	"""算法运行日志;先缓存在内存,退出 context 时一次性写入文件."""

	__slots__ = ("path", "_lines", "_open")

	def __init__(self, path: Path) -> None:
		self.path = path
		self._lines: list[str] = []
		self._open = False

	def __enter__(self) -> AlgorithmRunOutput:
		self._lines = []
		self._open = True
		return self

	def __exit__(self, exc_type, exc, tb) -> None:
		if self._open:
			self._flush_to_file()
			self._open = False

	def _flush_to_file(self) -> None:
		self.path.parent.mkdir(parents=True, exist_ok=True)
		self.path.write_text(
			"\n".join(self._lines) + ("\n" if self._lines else ""), encoding="utf-8"
		)

	def write_line(self, text: str = "") -> None:
		if not self._open:
			raise RuntimeError("AlgorithmRunOutput is not open")
		self._lines.append(text)


def load_task_config(path: Path) -> dict:
	with path.open(encoding="utf-8") as f:
		return json.load(f)


def _parse_pool_placements(
	task_cfg: Mapping[str, object],
) -> dict[str, tuple[int, ...]]:
	placements = task_cfg["placements"]
	if not isinstance(placements, list):
		raise ValueError("task entry: 'placements' must be an array")
	pool_to_nodes: dict[str, tuple[int, ...]] = {}
	for entry in placements:
		if not isinstance(entry, Mapping):
			raise ValueError("task entry: each placement must be an object")
		pool = str(entry["pool"])
		nodes = parse_node_ranges(str(entry["nodes"]))
		if pool in pool_to_nodes:
			raise ValueError(f"duplicate pool {pool!r} in placements")
		pool_to_nodes[pool] = nodes
	return pool_to_nodes


def build_task_from_entry(
	task_cfg: Mapping[str, object],
	*,
	cards_per_frame: int = DEFAULT_FRAME_NODE_MODULUS,
	data_volume_scheme: str = DEFAULT_DATA_VOLUME_SCHEME,
) -> InferenceTask:
	"""从 tasks 数组中的单条配置构建 InferenceTask."""
	model_cfg = task_cfg["data_volume"]["model"]  # type: ignore[index]
	if not isinstance(model_cfg, Mapping):
		raise ValueError("task entry: 'data_volume.model' must be an object")

	input_tokens = int(task_cfg["input_tokens"])  # type: ignore[arg-type]
	output_tokens = int(task_cfg["output_tokens"])  # type: ignore[arg-type]
	batch_size = int(task_cfg["batch_size"])  # type: ignore[arg-type]
	ttft_data_volume, tbt_data_volume = compute_stage_data_volumes_from_model(
		L=int(model_cfg["L"]),  # type: ignore[arg-type]
		num_kv_heads=int(model_cfg["num_kv_heads"]),  # type: ignore[arg-type]
		d_head=int(model_cfg["d_head"]),  # type: ignore[arg-type]
		torch_dbytes=_parse_torch_dbytes(str(model_cfg["torch_dbytes"])),
		input_tokens=input_tokens,
		output_tokens=output_tokens,
		batch_size=batch_size,
	)
	pool_to_nodes = _parse_pool_placements(task_cfg)
	# model_layers 用于 TBT 时延(fa_s × model_layers).
	model_layers: int | None = (
		int(task_cfg["model_layers"])  # type: ignore[arg-type]
		if "model_layers" in task_cfg
		else None
	)
	ep_data_volume = 0.0
	if "H" in task_cfg and "topK" in task_cfg:
		ep_data_volume = compute_ep_data_volume_gb(
			H=int(task_cfg["H"]),  # type: ignore[arg-type]
			topK=int(task_cfg["topK"]),  # type: ignore[arg-type]
			batch_size=batch_size,
			a_pool_card_count=_a_pool_card_count(pool_to_nodes),
			input_token=input_tokens
		)

	return InferenceTask.from_mapping(
		str(task_cfg["name"]),
		pool_to_nodes,
		cards_per_frame=cards_per_frame,
		ttft_limit_s=float(task_cfg["ttft_limit_s"]),  # type: ignore[arg-type]
		tbt_limit_s=float(task_cfg["tbt_limit_s"]),  # type: ignore[arg-type]
		input_tokens=input_tokens,
		output_tokens=output_tokens,
		batch_size=batch_size,
		model_layers=model_layers,
		ttft_data_volume=ttft_data_volume,
		tbt_data_volume=tbt_data_volume,
		ep_data_volume=ep_data_volume,
		data_volume_scheme=data_volume_scheme,
	)


def iter_task_entries(config: Mapping[str, object]) -> list[Mapping[str, object]]:
	"""解析并校验 tasks 数组,返回各 task 配置对象."""
	raw = config.get("tasks")
	if not isinstance(raw, list) or not raw:
		raise ValueError("task_config: 'tasks' must be a non-empty array")
	entries: list[Mapping[str, object]] = []
	seen_names: set[str] = set()
	for i, entry in enumerate(raw):
		if not isinstance(entry, Mapping):
			raise ValueError(f"task_config: tasks[{i}] must be an object")
		name = str(entry["name"])
		if name in seen_names:
			raise ValueError(f"task_config: duplicate task name {name!r}")
		seen_names.add(name)
		entries.append(entry)
	return entries


def build_topology_from_task_config(
	config: Mapping[str, object],
	*,
	output_dir: Path | None = None,
) -> tuple[Topology, Path, int, int]:
	topo_cfg = config["topology"]  # type: ignore[index]
	if not isinstance(topo_cfg, Mapping):
		raise ValueError("task_config: 'topology' must be an object")
	num_frames = int(topo_cfg["num_frames"])  # type: ignore[arg-type]
	cards_per_frame = int(topo_cfg["cards_per_frame"])  # type: ignore[arg-type]
	convergence_ratio_raw = topo_cfg.get("convergence_ratio", "1:1")
	from topology_builder import parse_convergence_ratio

	convergence_ratio = parse_convergence_ratio(str(convergence_ratio_raw))

	output_path: Path | None = None
	if output_dir is not None:
		from topology_builder import topology_links_output_path

		output_path = topology_links_output_path(
			num_frames,
			cards_per_frame=cards_per_frame,
			output_dir=output_dir,
		)

	topo, out_path = build_topology_from_builder(
		num_frames,
		cards_per_frame=cards_per_frame,
		convergence_ratio=convergence_ratio,
		output_path=output_path,
	)
	return topo, out_path, num_frames, cards_per_frame


def _normalize_frame_pair(frame_id_a: int, frame_id_b: int) -> tuple[int, int]:
	if frame_id_a == frame_id_b:
		raise ValueError("frame_id_a and frame_id_b must differ")
	return (
		(frame_id_a, frame_id_b)
		if frame_id_a < frame_id_b
		else (frame_id_b, frame_id_a)
	)


def format_frame_link_count_matrix(
	frame_ids: Sequence[int],
	links_by_pair: Mapping[tuple[int, int], int],
) -> str:
	"""框间连接数矩阵:第 i 行第 j 列为 frame_ids[i] 与 frame_ids[j] 之间的连接数."""
	n = len(frame_ids)
	matrix = [[0] * n for _ in range(n)]
	for i, fa in enumerate(frame_ids):
		for j, fb in enumerate(frame_ids):
			if fa == fb:
				continue
			pair = (fa, fb) if fa < fb else (fb, fa)
			matrix[i][j] = links_by_pair.get(pair, 0)

	widths = [len(str(fid)) for fid in frame_ids]
	widths.extend(len(str(matrix[i][j])) for i in range(n) for j in range(n))
	col_width = max(widths) if widths else 1
	gap = " "

	def cell(text: str | int) -> str:
		return f"{text:>{col_width}}"

	header = cell("") + gap + gap.join(cell(fid) for fid in frame_ids)
	lines = [
		"框间内部物理连接数矩阵 (行=框i, 列=框j):",
		header,
	]
	for i, fa in enumerate(frame_ids):
		lines.append(cell(fa) + gap + gap.join(cell(matrix[i][j]) for j in range(n)))
	return "\n".join(lines)


def uniform_max_links_per_frame_pair(
	num_frames: int,
	*,
	switch_oxc_ports: int = SWITCH_CARD_PORT_END,
) -> int:
	"""
	均匀模式下任意两框之间允许的最大物理连接数.

	计算方式: switch_oxc_ports // (num_frames - 1)(整除);
	余数 switch_oxc_ports % (num_frames - 1) 为每台交换机未分配的 OXC 口.
	"""
	if num_frames < 2:
		return 0
	if switch_oxc_ports <= 0:
		raise ValueError(f"switch_oxc_ports must be positive, got {switch_oxc_ports}")
	return switch_oxc_ports // (num_frames - 1)


def _validate_inter_frame_mode(mode: str) -> None:
	if mode not in ("oxc", "uniform"):
		raise ValueError(f"mode must be 'oxc' or 'uniform', got {mode!r}")


def _normalize_tasks(
	tasks: Mapping[str, InferenceTask] | Sequence[InferenceTask] | None = None,
) -> dict[str, InferenceTask]:
	"""由映射或序列构建 name -> InferenceTask 表,并校验键与 task.name 一致."""
	if not tasks:
		return {}
	if isinstance(tasks, Mapping):
		out = dict(tasks)
	else:
		out = {}
		for task in tasks:
			if task.name in out:
				raise ValueError(f"duplicate task name {task.name!r}")
			out[task.name] = task
	for name, task in out.items():
		if name != task.name:
			raise ValueError(
				f"tasks key {name!r} does not match "
				f"InferenceTask.name {task.name!r}"
			)
	return out


@dataclass(frozen=True)
class BandwidthUnitAssignment:
	"""单条有序框边上的带宽单元分配(实例×通信阶段独占)."""

	unit_index: int
	task_name: str
	pool_pair: tuple[str, str]
	directed_from: int
	directed_to: int
	marginal_effect: float


@dataclass(frozen=True)
class LinkBandwidthAllocation:
	"""一条框间链路上各带宽单元的分配结果与总边际效益."""

	frame_id_a: int
	frame_id_b: int
	unit_bandwidth: float
	assignments: tuple[BandwidthUnitAssignment, ...]
	total_marginal_benefit: float


class LinkBandwidthAllocationQueue:
	"""
	链路分配结果的优先级队列:保留总边际效益最高的至多 max_size(K)条.

	小顶堆按 total_marginal_benefit 维护当前 Top-K;pop_max 取全局最大.
	"""

	__slots__ = ("_heap", "_max_size", "_seq")

	def __init__(self, max_size: int) -> None:
		if max_size <= 0:
			raise ValueError(f"max_size K must be positive, got {max_size}")
		self._max_size = max_size
		self._heap: list[tuple[float, int, LinkBandwidthAllocation]] = []
		self._seq = 0

	def push(self, allocation: LinkBandwidthAllocation) -> None:
		self._seq += 1
		entry = (allocation.total_marginal_benefit, self._seq, allocation)
		if len(self._heap) < self._max_size:
			heapq.heappush(self._heap, entry)
		elif entry[0] > self._heap[0][0]:
			heapq.heapreplace(self._heap, entry)

	def pop_max(self) -> LinkBandwidthAllocation | None:
		if not self._heap:
			return None
		best_i = max(range(len(self._heap)), key=lambda i: self._heap[i][0])
		best = self._heap[best_i]
		self._heap[best_i] = self._heap[-1]
		self._heap.pop()
		if self._heap:
			heapq.heapify(self._heap)
		return best[2]

	def clear(self) -> None:
		self._heap.clear()
		self._seq = 0

	def __bool__(self) -> bool:
		return bool(self._heap)

	def __len__(self) -> int:
		return len(self._heap)

	@property
	def max_size(self) -> int:
		return self._max_size

	def iter_by_benefit_desc(self) -> Iterator[LinkBandwidthAllocation]:
		"""按总边际效益从高到低遍历(不弹出)."""
		for _, _, allocation in sorted(
			self._heap, key=lambda item: item[0], reverse=True
		):
			yield allocation


@dataclass(frozen=True)
class TaskStateSnapshot:
	"""各任务 bandwidth 与 Topology.task_instance_time_s 的快照(估算回滚用)."""

	bandwidths: dict[str, dict[tuple[str, str], dict[tuple[int, int], float]]]
	instance_timings: dict[str, TaskInstanceTiming]


@dataclass(frozen=True)
class OxcStateSnapshot:
	"""各 OXC internal_link_matrix 的快照(估算回滚用)."""

	link_matrices: dict[int, object]


@dataclass(frozen=True)
class ClusterStageBandwidthInfo:
	"""cluster 内单个通信阶段在带宽贪心期间不变的静态信息."""

	task: InferenceTask
	edges: tuple[tuple[int, int], ...]
	edge_set: frozenset[tuple[int, int]]
	unit_bandwidth: float
	ideal_shares: dict[tuple[int, int], float]


@dataclass(frozen=True)
class TaskStageMarginalBaseline:
	"""cluster 贪心过程中可由同一 task 的全部 stage 复用的当前指标."""

	current_nr: float
	current_timing: TaskInstanceTiming
	degrade_current_t: bool


@dataclass(frozen=True)
class StageCandidateEvaluation:
	"""可跨 cluster 内贪心轮次复用的 stage 候选计算结果."""

	share_scale: float
	baseline_timing: TaskInstanceTiming
	effect: float
	t_reduction_s: float
	updated_nr: float
	updated_instance_time_s: float
	updated_satisfies_limits: bool
	updated_stage_latency_s: float


@dataclass(frozen=True)
class TaskTpsDetail:
	"""单任务有效 TPS 计算明细."""

	task_name: str
	ttft_s: float
	tbt_s: float
	instance_time_s: float
	satisfies_limits: bool
	tokens: int
	effective_tps: float


@dataclass(frozen=True)
class EffectiveTpsResult:
	"""拓扑内多任务的有效 TPS 汇总."""

	effective_tps: float
	satisfying_tokens: int
	max_instance_time_s: float
	task_details: tuple[TaskTpsDetail, ...]


def _clos_stage_flows(
	task: InferenceTask,
	pool_od: tuple[str, str],
) -> tuple[tuple[float, float], ...]:
	"""该阶段有数据量的框对,返回 (分配带宽权重, 数据量 Gb)."""
	dv_inner = task.data_volume_by_ordered_pool_pair.get(pool_od, {})
	bw_inner = task.bandwidth_by_ordered_pool_pair.get(pool_od, {})
	flows: list[tuple[float, float]] = []
	for frame_pair, data_volume in dv_inner.items():
		volume = float(data_volume)
		if volume <= 0.0:
			continue
		flows.append((float(bw_inner.get(frame_pair, 0.0)), volume))
	return tuple(flows)


@dataclass
class _ClosTaskSim:
	"""单个实例在共享 Clos 时间线上的进度."""

	prefix: tuple[tuple[str, tuple[tuple[float, float], ...]], ...]
	prefix_index: int
	fa_template: tuple[tuple[float, float], ...]
	fa_total: int
	fa_done: int
	layers_per_tbt: int
	ka_in_ttft: bool
	active: list[list[float]]
	active_kind: str
	t_pa: float | None = None
	t_ka: float | None = None
	t_first_tbt: float | None = None
	t_comm: float | None = None
	infinite: bool = False


def _clos_mark_prefix(state: _ClosTaskSim, kind: str, clock: float) -> None:
	if kind == "pa":
		state.t_pa = clock
	elif kind == "ka":
		state.t_ka = clock


def _clos_block(state: _ClosTaskSim) -> None:
	state.infinite = True
	state.active = []
	state.t_comm = float("inf")


def _clos_activate(state: _ClosTaskSim, clock: float) -> None:
	if state.infinite or state.t_comm is not None:
		return
	while state.prefix_index < len(state.prefix):
		kind, flows = state.prefix[state.prefix_index]
		if not flows:
			_clos_mark_prefix(state, kind, clock)
			state.prefix_index += 1
			continue
		if any(weight <= 0.0 for weight, _volume in flows):
			_clos_block(state)
			return
		state.active = [[weight, volume] for weight, volume in flows]
		state.active_kind = kind
		return
	if state.fa_template and state.fa_done < state.fa_total:
		if any(weight <= 0.0 for weight, _volume in state.fa_template):
			_clos_block(state)
			return
		state.active = [
			[weight, volume] for weight, volume in state.fa_template
		]
		state.active_kind = "fa"
		return
	state.active = []
	state.t_comm = clock


def _clos_complete_stage(state: _ClosTaskSim, clock: float) -> None:
	if state.active_kind == "fa":
		state.fa_done += 1
		if (
			state.t_first_tbt is None
			and state.fa_done >= state.layers_per_tbt
		):
			state.t_first_tbt = clock
	else:
		_clos_mark_prefix(state, state.active_kind, clock)
		state.prefix_index += 1
	state.active = []
	_clos_activate(state, clock)


def _clos_drain_flows(
	flows: Sequence[Sequence[float]],
	capacity_gbps: float,
) -> float:
	"""同一实例内多条框对传完当前剩余数据需要的时间."""
	pending = [
		[flow[0], flow[1]]
		for flow in flows
		if flow[1] > _CLOS_REMAINING_EPS_GB
	]
	elapsed = 0.0
	while pending:
		total_weight = sum(flow[0] for flow in pending)
		if total_weight <= 0.0 or any(flow[0] <= 0.0 for flow in pending):
			return float("inf")
		dt = min(
			flow[1] * total_weight / (flow[0] * capacity_gbps)
			for flow in pending
		)
		elapsed += dt
		remaining_flows: list[list[float]] = []
		for weight, remaining in pending:
			remaining -= weight / total_weight * capacity_gbps * dt
			if remaining > _CLOS_REMAINING_EPS_GB:
				remaining_flows.append([weight, remaining])
		pending = remaining_flows
	return elapsed


def _clos_remember_first_tbt(
	state: _ClosTaskSim,
	epoch_start: float,
	remaining: float,
	rate: float,
	volume: float,
	horizon: float,
) -> None:
	if state.t_first_tbt is not None or rate <= 0.0:
		return
	completions_needed = state.layers_per_tbt - state.fa_done
	if completions_needed <= 0:
		state.t_first_tbt = epoch_start
		return
	t_boundary = remaining / rate + (completions_needed - 1) * (volume / rate)
	if t_boundary <= horizon + 1e-9 * max(1.0, horizon):
		state.t_first_tbt = epoch_start + t_boundary


def _clos_consume_single_fa(
	state: _ClosTaskSim,
	sent: float,
	volume: float,
	clock: float,
) -> None:
	"""在恒定速率下把 sent Gb 记入当前及后续 FA."""
	remaining = state.active[0][1]
	if sent < remaining - _CLOS_REMAINING_EPS_GB:
		state.active[0][1] = remaining - sent
		return
	sent -= remaining
	state.fa_done += 1
	if volume <= 0.0:
		_clos_block(state)
		return
	extra = int(sent / volume + 1e-8)
	leftover = sent - extra * volume
	if leftover < 0.0 and leftover > -_CLOS_REMAINING_EPS_GB:
		leftover = 0.0
	state.fa_done += extra
	if leftover >= volume - _CLOS_REMAINING_EPS_GB:
		state.fa_done += 1
		leftover = 0.0
	if state.fa_done >= state.fa_total:
		state.fa_done = state.fa_total
		state.active = []
		state.t_comm = clock
		return
	state.active[0][1] = volume - leftover
	if state.active[0][1] <= _CLOS_REMAINING_EPS_GB:
		state.fa_done += 1
		if state.fa_done >= state.fa_total:
			state.fa_done = state.fa_total
			state.active = []
			state.t_comm = clock
			return
		state.active[0][1] = volume


def _clos_fast_forward_fa(
	states: Sequence[_ClosTaskSim],
	clock: float,
	capacity_gbps: float,
) -> float:
	"""FA 阶段权重不变时直接跳到下一个实例结束,避免逐次解码步进."""
	while True:
		running = [
			state
			for state in states
			if state.t_comm is None and not state.infinite and state.active
		]
		if not running:
			return clock
		single_flow_fa = all(
			state.active_kind == "fa" and len(state.active) == 1
			for state in running
		)
		if single_flow_fa:
			total_weight = sum(state.active[0][0] for state in running)
			epoch_start = clock
			horizons: list[float] = []
			for state in running:
				weight, remaining = state.active[0]
				rate = weight / total_weight * capacity_gbps
				volume = state.fa_template[0][1]
				later = max(0, state.fa_total - state.fa_done - 1)
				horizons.append(
					remaining / rate + later * (volume / rate)
				)
			horizon = min(horizons)
			clock = epoch_start + horizon
			for state, time_left in zip(running, horizons, strict=True):
				weight, remaining = state.active[0]
				rate = weight / total_weight * capacity_gbps
				volume = state.fa_template[0][1]
				_clos_remember_first_tbt(
					state,
					epoch_start,
					remaining,
					rate,
					volume,
					horizon,
				)
				if time_left <= horizon + 1e-9 * max(1.0, horizon):
					state.fa_done = state.fa_total
					state.active = []
					state.t_comm = epoch_start + time_left
				else:
					_clos_consume_single_fa(
						state,
						rate * horizon,
						volume,
						clock,
					)
			continue
		if len(running) == 1 and running[0].active_kind == "fa":
			state = running[0]
			current = _clos_drain_flows(state.active, capacity_gbps)
			if not math.isfinite(current):
				_clos_block(state)
				return clock
			clock += current
			state.fa_done += 1
			state.active = []
			if (
				state.t_first_tbt is None
				and state.fa_done >= state.layers_per_tbt
			):
				state.t_first_tbt = clock
			left = state.fa_total - state.fa_done
			if left <= 0:
				state.t_comm = clock
				return clock
			one_fa = _clos_drain_flows(state.fa_template, capacity_gbps)
			if not math.isfinite(one_fa):
				_clos_block(state)
				return clock
			if state.t_first_tbt is None:
				needed = state.layers_per_tbt - state.fa_done
				if needed > 0:
					state.t_first_tbt = clock + one_fa * needed
			clock += one_fa * left
			state.fa_done = state.fa_total
			state.t_comm = clock
			return clock
		return clock


def _build_clos_task_sim(task: InferenceTask) -> _ClosTaskSim:
	if task.output_tokens is None or task.model_layers is None:
		raise ValueError(
			f"task {task.name!r} missing output_tokens or model_layers"
		)
	decode_steps = max(0, task.output_tokens - 1)
	fa_template = _clos_stage_flows(task, (PoolKind.F, PoolKind.A))
	return _ClosTaskSim(
		prefix=(
			("kp", _clos_stage_flows(task, (PoolKind.K, PoolKind.P))),
			("pa", _clos_stage_flows(task, (PoolKind.P, PoolKind.A))),
			("ka", _clos_stage_flows(task, (PoolKind.K, PoolKind.A))),
		),
		prefix_index=0,
		fa_template=fa_template,
		fa_total=task.model_layers * decode_steps if fa_template else 0,
		fa_done=0,
		layers_per_tbt=task.model_layers,
		ka_in_ttft=task._ka_in_ttft(),
		active=[],
		active_kind="",
	)


def _clos_task_times(state: _ClosTaskSim) -> tuple[float, float, float]:
	"""返回 (ttft_comm, 第一次 TBT 通信, 全部通信完成时刻)."""
	if (
		state.infinite
		or state.t_comm is None
		or state.t_pa is None
		or state.t_ka is None
	):
		return (float("inf"), float("inf"), float("inf"))
	ttft_comm = state.t_ka if state.ka_in_ttft else state.t_pa
	tbt_start = state.t_ka if state.ka_in_ttft else state.t_pa
	if state.t_first_tbt is None:
		tbt_comm = 0.0 if state.ka_in_ttft else state.t_ka - state.t_pa
	else:
		tbt_comm = state.t_first_tbt - tbt_start
	if -1e-9 < tbt_comm < 0.0:
		tbt_comm = 0.0
	delay = stage_forward_delay_s()
	had = {kind: bool(flows) for kind, flows in state.prefix}
	ttft_stages = int(had["kp"]) + int(had["pa"])
	if state.ka_in_ttft:
		ttft_stages += int(had["ka"])
	ttft_comm += ttft_stages * delay
	if state.t_first_tbt is None:
		tbt_stages = 0 if state.ka_in_ttft else int(had["ka"])
	else:
		tbt_stages = 0 if state.ka_in_ttft else int(had["ka"])
		tbt_stages += state.layers_per_tbt
	tbt_comm += tbt_stages * delay
	total_stages = (
			int(had["kp"]) + int(had["pa"]) + int(had["ka"]) + state.fa_total
	)
	return (ttft_comm, tbt_comm, state.t_comm + total_stages * delay)

def _shared_clos_communication_times(
	tasks: Sequence[InferenceTask],
	*,
	capacity_gbps: float,
) -> list[tuple[float, float, float]]:
	"""
	所有实例从 t=0 按 KP、PA、KA、FA 推进.

	同一时刻在传的框对按分配带宽分享 capacity_gbps.
	FA 重复 model_layers × (output_tokens - 1) 次.
	"""
	if capacity_gbps <= 0.0:
		raise ValueError(
			f"Clos shared bandwidth must be positive, got {capacity_gbps}"
		)
	states = [_build_clos_task_sim(task) for task in tasks]
	clock = 0.0
	for state in states:
		_clos_activate(state, clock)

	max_steps = 16
	for state in states:
		flow_count = max(
			(len(flows) for _kind, flows in state.prefix),
			default=1,
		)
		flow_count = max(flow_count, len(state.fa_template), 1)
		max_steps += (len(state.prefix) + state.fa_total) * flow_count
	max_steps *= 2

	steps = 0
	while True:
		clock = _clos_fast_forward_fa(states, clock, capacity_gbps)
		running = [state for state in states if state.active]
		if not running:
			break
		steps += 1
		if steps > max_steps:
			raise RuntimeError("shared Clos timing did not converge")
		total_weight = sum(flow[0] for state in running for flow in state.active)
		dt = min(
			flow[1] * total_weight / (flow[0] * capacity_gbps)
			for state in running
			for flow in state.active
		)
		if not math.isfinite(dt) or dt < 0.0:
			for state in running:
				_clos_block(state)
			break
		clock += dt
		for state in running:
			still: list[list[float]] = []
			for weight, remaining in state.active:
				rate = weight / total_weight * capacity_gbps
				remaining -= rate * dt
				if remaining > _CLOS_REMAINING_EPS_GB:
					still.append([weight, remaining])
			state.active = still
			if not state.active:
				_clos_complete_stage(state, clock)
	return [_clos_task_times(state) for state in states]


def _clos_v2_duration(flows: tuple[tuple[float, float], ...]) -> float:
	"""阶段时长取各框对 data/bandwidth 的最大值,带宽是算法最终分配."""
	elapsed = 0.0
	for weight, volume in flows:
		if volume <= 0.0:
			continue
		if weight <= 0.0:
			return float("inf")
		elapsed = max(elapsed, volume / weight)
	return elapsed


@dataclass
class _ClosV2Task:
	"""单个实例在静态带宽、阶段对齐时间线上的进度."""

	stages: tuple[tuple[str, float], ...]
	index: int
	layers_per_tbt: int
	ka_in_ttft: bool
	fa_done: int = 0
	t_kp: float | None = None
	t_pa: float | None = None
	t_ka: float | None = None
	t_first_tbt: float | None = None
	t_comm: float | None = None
	infinite: bool = False


def _build_clos_v2_task(task: InferenceTask) -> _ClosV2Task:
	if task.output_tokens is None or task.model_layers is None:
		raise ValueError(
			f"task {task.name!r} missing output_tokens or model_layers"
		)
	decode_steps = max(0, task.output_tokens - 1)
	stages: list[tuple[str, float]] = []
	for kind, pool_od in (
		("kp", (PoolKind.K, PoolKind.P)),
		("pa", (PoolKind.P, PoolKind.A)),
		("ka", (PoolKind.K, PoolKind.A)),
	):
		flows = _clos_stage_flows(task, pool_od)
		if flows:
			stages.append((kind, _clos_v2_duration(flows)))
	fa_flows = _clos_stage_flows(task, (PoolKind.F, PoolKind.A))
	fa_count = task.model_layers * decode_steps if fa_flows else 0
	if fa_count:
		fa_one = _clos_v2_duration(fa_flows)
		stages.extend(("fa", fa_one) for _ in range(fa_count))
	return _ClosV2Task(
		stages=tuple(stages),
		index=0,
		layers_per_tbt=task.model_layers,
		ka_in_ttft=task._ka_in_ttft(),
	)


def _clos_v2_record(state: _ClosV2Task, kind: str, done_at: float) -> None:
	if kind == "kp":
		state.t_kp = done_at
	elif kind == "pa":
		state.t_pa = done_at
	elif kind == "ka":
		state.t_ka = done_at
	elif kind == "fa":
		state.fa_done += 1
		if (
			state.t_first_tbt is None
			and state.fa_done >= state.layers_per_tbt
		):
			state.t_first_tbt = done_at


def _clos_v2_task_times(state: _ClosV2Task) -> tuple[float, float, float]:
	"""返回 (ttft_comm, 第一次 TBT 通信, 全部通信完成时刻)."""
	if state.infinite or state.t_comm is None:
		return (float("inf"), float("inf"), float("inf"))
	if state.t_pa is None:
		state.t_pa = 0.0 if state.t_kp is None else state.t_kp
	if state.t_ka is None:
		state.t_ka = state.t_pa
	ttft_comm = state.t_ka if state.ka_in_ttft else state.t_pa
	tbt_start = state.t_ka if state.ka_in_ttft else state.t_pa
	if state.t_first_tbt is None:
		tbt_comm = 0.0 if state.ka_in_ttft else state.t_ka - state.t_pa
	else:
		tbt_comm = state.t_first_tbt - tbt_start
	if -1e-9 < tbt_comm < 0.0:
		tbt_comm = 0.0
	return (ttft_comm, tbt_comm, state.t_comm)


def _shared_clos_communication_times_v2(
	tasks: Sequence[InferenceTask],
) -> list[tuple[float, float, float]]:
	"""
	所有实例从 t=0 按 KP、PA、KA、逐次 FA 推进.

	每轮同时跑仍有剩余阶段的实例.阶段时长是最终分配带宽下的
	data/bandwidth,等待时不改带宽.该阶段是实例最后一阶段时,
	完成时刻用自己的结束时间;否则记本轮最慢实例的结束时间,
	下一阶段从该时刻开始.FA 重复 model_layers × (output_tokens - 1) 次.
	"""
	states = [_build_clos_v2_task(task) for task in tasks]
	for state in states:
		if not state.stages:
			state.t_comm = 0.0
	clock = 0.0
	max_steps = 1 + sum(len(state.stages) for state in states)
	steps = 0
	while True:
		running = [
			state
			for state in states
			if state.t_comm is None and not state.infinite
		]
		if not running:
			break
		steps += 1
		if steps > max_steps:
			raise RuntimeError("Clos V2 timing did not converge")
		durations = [state.stages[state.index][1] for state in running]
		barrier_dt = max(durations)
		barrier = clock + barrier_dt
		for state, duration in zip(running, durations, strict=True):
			kind, _duration = state.stages[state.index]
			is_last = state.index + 1 == len(state.stages)
			own_end = clock + duration
			if is_last and math.isfinite(duration):
				_clos_v2_record(state, kind, own_end)
				state.t_comm = own_end
			elif not math.isfinite(barrier):
				state.infinite = True
				state.t_comm = float("inf")
			else:
				_clos_v2_record(state, kind, barrier)
			state.index += 1
		if not math.isfinite(barrier):
			break
		clock = barrier
	return [_clos_v2_task_times(state) for state in states]


@dataclass(frozen=True)
class ClosComputeTimeDerivation:
	"""单任务由 Clos 通信时间反推的分阶段计算时间."""

	task: InferenceTask
	communication_time_s: float
	ttft_comm_s: float
	tbt_comm_s: float
	ttft_compute_time_s: float
	tbt_compute_time_s: float
	total_compute_time_s: float
	satisfies_slo: bool
	ttft_end_to_end_s: float
	tbt_end_to_end_s: float


@dataclass(frozen=True)
class TheoreticalTpsState:
	"""可供 cluster 模拟增量更新的理论 TPS 状态."""

	effective_tps: float
	tps_by_task: dict[str, float]


@dataclass
class Frame:
	"""单框:一组交换机."""

	frame_id: int
	switches: tuple[Switch, ...]


@dataclass
class Topology:
	"""拓扑:frames / oxcs / tasks 均按 id 或 name 索引."""

	frames: dict[int, Frame] = field(default_factory=dict)
	oxcs: dict[int, OXC] = field(default_factory=dict)
	tasks: dict[str, InferenceTask] = field(default_factory=dict)
	link_allocation_top_k: int = 10
	instance_time_mode: InstanceTimeMode = InstanceTimeMode.ACTUAL
	is_clos_source_run: bool = False
	has_fixed_compute_times: bool = field(default=False, init=False)
	communication_model: str = "legacy"
	port_scheduling: str = "ttft-priority"
	port_include_local: bool = False
	port_local_delay_s: float = 120e-9
	port_stage_end_s: dict[str, tuple[float, ...]] = field(default_factory=dict, init=False)
	task_instance_time_s: dict[str, TaskInstanceTiming] = field(default_factory=dict)
	switch_ports_to_cards: int = SWITCH_CARD_PORT_END
	switch_oxc_ports: int = SWITCH_CARD_PORT_END
	run_output: AlgorithmRunOutput | None = field(
		default=None, repr=False, compare=False
	)
	link_bandwidth_allocations: LinkBandwidthAllocationQueue = field(
		default_factory=lambda: LinkBandwidthAllocationQueue(10),
		repr=False,
	)
	_frame_pair_max_links_cache: dict[
		tuple[str, int | None, int | None],
		dict[tuple[int, int], int],
	] = field(default_factory=dict, init=False, repr=False, compare=False)
	_cluster_stage_bandwidth_indices_cache: dict[
		frozenset[tuple[int, int]],
		tuple[
			dict[tuple[str, tuple[str, str]], ClusterStageBandwidthInfo],
			dict[tuple[int, int], set[tuple[str, tuple[str, str]]]],
		],
	] = field(default_factory=dict, init=False, repr=False, compare=False)

	def __post_init__(self) -> None:
		for fid, fr in self.frames.items():
			if fid != fr.frame_id:
				raise ValueError(
					f"frames key {fid} does not match Frame.frame_id {fr.frame_id}"
				)
		for oid, oxc in self.oxcs.items():
			if oid != oxc.oxc_id:
				raise ValueError(
					f"oxcs key {oid} does not match OXC.oxc_id {oxc.oxc_id}"
				)
		for name, task in self.tasks.items():
			if name != task.name:
				raise ValueError(
					f"tasks key {name!r} does not match "
					f"InferenceTask.name {task.name!r}"
				)
		self.link_bandwidth_allocations = LinkBandwidthAllocationQueue(
			self.link_allocation_top_k
		)

	def _write_run_output(self, text: str = "") -> None:
		if self.run_output is not None:
			self.run_output.write_line(text)

	def _invalidate_cluster_stage_bandwidth_indices_cache(self) -> None:
		"""task/frame 静态配置变化后清空 cluster stage 索引缓存."""
		self._cluster_stage_bandwidth_indices_cache.clear()

	def add_frame(self, frame: Frame) -> None:
		"""注册一框;frame_id 已存在则抛错."""
		if frame.frame_id in self.frames:
			raise ValueError(f"frame_id {frame.frame_id} already in topology")
		self.frames[frame.frame_id] = frame
		self._invalidate_cluster_stage_bandwidth_indices_cache()

	def frame_at(self, frame_id: int) -> Frame | None:
		return self.frames.get(frame_id)

	def iter_frames(self) -> Iterator[Frame]:
		for fid in sorted(self.frames):
			yield self.frames[fid]

	def add_oxc(self, oxc: OXC) -> None:
		"""注册一台 OXC;oxc_id 已存在则抛错."""
		if oxc.oxc_id in self.oxcs:
			raise ValueError(f"oxc_id {oxc.oxc_id} already in topology")
		self.oxcs[oxc.oxc_id] = oxc

	def oxc_at(self, oxc_id: int) -> OXC | None:
		return self.oxcs.get(oxc_id)

	def iter_oxcs(self) -> Iterator[OXC]:
		for oid in sorted(self.oxcs):
			yield self.oxcs[oid]

	def add_task(self, task: InferenceTask) -> None:
		"""注册推理任务;task.name 已存在则抛错."""
		if task.name in self.tasks:
			raise ValueError(f"task name {task.name!r} already in topology")
		self.tasks[task.name] = task
		self._invalidate_cluster_stage_bandwidth_indices_cache()

	def task_at(self, name: str) -> InferenceTask | None:
		"""按任务名获取 InferenceTask;不存在则 None."""
		return self.tasks.get(name)

	def iter_tasks(self) -> Iterator[InferenceTask]:
		for name in sorted(self.tasks):
			yield self.tasks[name]

	def _fixed_limit_instance_time_s(self) -> float:
		"""LIMIT 模式:全部实例 ttft_limit + tbt_limit*(output_tokens-1) 的最大值."""
		return max_limit_instance_time_s(self.iter_tasks())

	def _update_task_instance_time(self, task_name: str) -> TaskInstanceTiming:
		"""按 task 当前 bandwidth 重算 t/ttft/tbt 并写入 task_instance_time_s."""
		task = self.task_at(task_name)
		if task is None:
			raise ValueError(f"unknown task {task_name!r}")
		ttft, tbt = task.refresh_current_ttft_tbt()
		timing = instance_timing_from_ttft_tbt(task, ttft, tbt)
		self.task_instance_time_s[task_name] = timing
		return timing

	def _refresh_all_task_instance_times(self) -> None:
		"""全量刷新各 task 的 task_instance_time_s."""
		for task in self.iter_tasks():
			self._update_task_instance_time(task.name)

	def _peer_instance_time_s_map(self) -> dict[str, float]:
		"""ACTUAL 模式下 peer 实例时间映射;缺失 task 按当前 bandwidth 补全."""
		peer_times = task_instance_time_s_map(self.task_instance_time_s)
		for task in self.iter_tasks():
			if task.name in peer_times:
				continue
			ttft, tbt = task.compute_ttft_tbt(task.bandwidth_by_ordered_pool_pair)
			peer_times[task.name] = task.instance_time_s(ttft, tbt)
		return peer_times

	def _end_to_end_time_s(
		self,
		task: InferenceTask,
		communication_time_s: float,
		ttft_comm_s: float,
	) -> float:
		"""通信时间转为端到端完成时间."""
		if self.is_clos_source_run and not self.has_fixed_compute_times:
			if ALPHA_TTFT <= 0.0 or ALPHA_TBT <= 0.0:
				raise ValueError(
					"ALPHA_TTFT and ALPHA_TBT must be positive, got "
					f"{ALPHA_TTFT}, {ALPHA_TBT}"
				)
			tbt_total_comm_s = communication_time_s - ttft_comm_s
			return (
				ttft_comm_s / ALPHA_TTFT
				+ tbt_total_comm_s / ALPHA_TBT
			)
		return communication_time_s + task.total_compute_time_s()

	def _stage_end_to_end_times_s(
		self,
		task: InferenceTask,
		ttft_comm_s: float,
		tbt_comm_s: float,
	) -> tuple[float, float]:
		"""将阶段通信时间转换为用于 SLO 的阶段端到端时间."""
		if self.is_clos_source_run and not self.has_fixed_compute_times:
			if ALPHA_TTFT <= 0.0 or ALPHA_TBT <= 0.0:
				raise ValueError(
					"ALPHA_TTFT and ALPHA_TBT must be positive, got "
					f"{ALPHA_TTFT}, {ALPHA_TBT}"
				)
			return (
				ttft_comm_s / ALPHA_TTFT,
				tbt_comm_s / ALPHA_TBT,
			)
		return (
			ttft_comm_s + task.ttft_compute_time_s,
			tbt_comm_s + task.tbt_compute_time_s,
		)

	def _satisfies_task_slo(
		self,
		task: InferenceTask,
		ttft: TTFTComponents,
		tbt: TBTComponents,
	) -> bool:
		"""以阶段端到端时间判断 TTFT/TBT SLO."""
		ttft_s, tbt_s = self._stage_end_to_end_times_s(
			task,
			ttft.total_s(),
			tbt.total_s(task.model_layers),
		)
		return task._satisfies_slo_seconds(ttft_s, tbt_s)

	def _slo_adjusted_tokens(
		self,
		task: InferenceTask,
		ttft: TTFTComponents,
		tbt: TBTComponents,
	) -> tuple[float, float, float]:
		"""返回按端到端阶段时间调整的 Nr、TTFT、TBT."""
		ttft_s, tbt_s = self._stage_end_to_end_times_s(
			task,
			ttft.total_s(),
			tbt.total_s(task.model_layers),
		)
		return (
			task.compute_slo_adjusted_tokens_from_seconds(ttft_s, tbt_s),
			ttft_s,
			tbt_s,
		)

	def _compute_ur(
		self,
		task: InferenceTask,
		nr: float,
		t: float,
		ttft_s: float,
		tbt_s: float,
	) -> float:
		"""
		Ur = (Nr/Tr) * (1 + ρ * min(TTFT_SLO/TTFT, TBT_SLO/TBT)^μ).

		TTFT/TBT 为 0 时该项天然满足 SLO,不进入 min;为负或不合法时不加余量项.
		"""
		if t <= 0.0 or not math.isfinite(t) or not math.isfinite(nr):
			return 0.0
		base = nr / t
		if (
			ttft_s < 0.0
			or tbt_s < 0.0
			or not math.isfinite(ttft_s)
			or not math.isfinite(tbt_s)
		):
			return base
		progress_terms: list[float] = []
		if ttft_s > 0.0:
			progress_terms.append(task.ttft_limit_s / ttft_s)
		if tbt_s > 0.0:
			progress_terms.append(task.tbt_limit_s / tbt_s)
		if not progress_terms:
			return base
		progress = min(progress_terms)
		if progress < 0.0 or not math.isfinite(progress):
			return base
		decode_steps = max(0, task.output_tokens - 1)
		slo_communication_s = (
			task.ttft_limit_s + decode_steps * task.tbt_limit_s
		)
		if slo_communication_s <= 0.0 or not math.isfinite(slo_communication_s):
			return base
		reference_tps = (
			task.batch_size * task.output_tokens / slo_communication_s
		)
		return (
			base
			+ UR_RHO
			* reference_tps
			* (progress ** UR_MU)
		)

	def _apply_directed_stage_bandwidth(
		self,
		task: InferenceTask,
		directed_from: int,
		directed_to: int,
		pool_od: tuple[str, str],
		delta: float,
		*,
		sync_time: bool = True,
	) -> None:
		"""写 task 带宽;sync_time 为 True 时同步更新 Topology.task_instance_time_s."""
		task.apply_directed_stage_bandwidth(directed_from, directed_to, pool_od, delta)
		if sync_time:
			self._update_task_instance_time(task.name)

	def _apply_directed_stage_bandwidth_shares(
		self,
		task: InferenceTask,
		pool_od: tuple[str, str],
		edge_deltas: Mapping[tuple[int, int], float],
		*,
		sync_time: bool = True,
	) -> None:
		"""批量写同一 stage 的有向边带宽，并按需同步 task timing."""
		task.apply_directed_stage_bandwidth_shares(pool_od, edge_deltas)
		if sync_time:
			self._update_task_instance_time(task.name)

	def _marginal_benefit_time_kwargs(self) -> dict[str, object]:
		if self.instance_time_mode is InstanceTimeMode.LIMIT:
			return {
				"instance_time_mode": InstanceTimeMode.LIMIT,
				"fixed_instance_time_s": self._fixed_limit_instance_time_s(),
			}
		task_instance_time_s = self._peer_instance_time_s_map()
		return {
			"instance_time_mode": InstanceTimeMode.ACTUAL,
			"task_instance_time_s": task_instance_time_s,
		}

	def _snapshot_task_state(self) -> TaskStateSnapshot:
		"""深拷贝各任务 bandwidth 与 task_instance_time_s,用于估算后恢复."""
		return TaskStateSnapshot(
			bandwidths={
				name: {
					pool_od: dict(inner)
					for pool_od, inner in task.bandwidth_by_ordered_pool_pair.items()
				}
				for name, task in self.tasks.items()
			},
			instance_timings=dict(self.task_instance_time_s),
		)

	def _restore_task_state(self, snapshot: TaskStateSnapshot) -> None:
		for name, bw in snapshot.bandwidths.items():
			task = self.tasks.get(name)
			if task is None:
				continue
			task.bandwidth_by_ordered_pool_pair = {
				pool_od: dict(inner) for pool_od, inner in bw.items()
			}
		self.task_instance_time_s = dict(snapshot.instance_timings)

	def _snapshot_oxc_state(self) -> OxcStateSnapshot:
		return OxcStateSnapshot(
			link_matrices={
				oxc.oxc_id: oxc.internal_link_matrix.copy() for oxc in self.iter_oxcs()
			}
		)

	def _restore_oxc_state(self, snapshot: OxcStateSnapshot) -> None:
		for oxc in self.iter_oxcs():
			matrix = snapshot.link_matrices.get(oxc.oxc_id)
			if matrix is not None:
				oxc.internal_link_matrix = matrix.copy()
				oxc._invalidate_free_ports_cache()

	def _unit_bandwidth_for_frame(self, frame_id: int) -> float:
		return self.frames[frame_id].switches[0].bandwidth / BANDWIDTH_UNIT

	def _collect_traffic_frame_pairs(self) -> set[tuple[int, int]]:
		"""所有任务 data_volume 上存在正流量的无向框对."""
		pairs: set[tuple[int, int]] = set()
		for directed_from, directed_to in self._collect_traffic_directed_frame_edges():
			pairs.add(_normalize_frame_pair(directed_from, directed_to))
		return pairs

	def _collect_traffic_directed_frame_edges(self) -> set[tuple[int, int]]:
		"""所有任务 data_volume 上存在正流量的有向框边."""
		edges: set[tuple[int, int]] = set()
		for task in self.iter_tasks():
			for inner in task.data_volume_by_ordered_pool_pair.values():
				for (directed_from, directed_to), dv in inner.items():
					if directed_from != directed_to and float(dv) > 0.0:
						edges.add((directed_from, directed_to))
		return edges

	def _tasks_with_traffic_on_directed_edge(
		self, directed_from: int, directed_to: int
	) -> list[InferenceTask]:
		involved: list[InferenceTask] = []
		for task in self.iter_tasks():
			if task.pool_pairs_with_traffic_on_directed_edge(
				directed_from, directed_to
			):
				involved.append(task)
		return involved

	def _build_stage_link_indices(
		self,
		*,
		use_bandwidth: bool = False,
	) -> tuple[
		dict[tuple[str, tuple[str, str]], set[tuple[int, int]]],
		dict[tuple[int, int], set[tuple[str, tuple[str, str]]]],
	]:
		"""
		构建 (实例, 通信阶段) 与无向物理链路的互索引.

		use_bandwidth=False 时按 data_volume 统计;True 时按已分配 bandwidth.
		"""
		stage_to_links: dict[tuple[str, tuple[str, str]], set[tuple[int, int]]] = {}
		link_to_stages: dict[tuple[int, int], set[tuple[str, tuple[str, str]]]] = {}
		for task in self.iter_tasks():
			source = (
				task.bandwidth_by_ordered_pool_pair
				if use_bandwidth
				else task.data_volume_by_ordered_pool_pair
			)
			for pool_od, inner in source.items():
				for (directed_from, directed_to), value in inner.items():
					if directed_from == directed_to or float(value) <= 0.0:
						continue
					link = _normalize_frame_pair(directed_from, directed_to)
					stage_key = (task.name, pool_od)
					stage_to_links.setdefault(stage_key, set()).add(link)
					link_to_stages.setdefault(link, set()).add(stage_key)
		return stage_to_links, link_to_stages

	@staticmethod
	def _find_link_cluster_from_indices(
		seed: tuple[int, int],
		stage_to_links: Mapping[tuple[str, tuple[str, str]], set[tuple[int, int]]],
		link_to_stages: Mapping[tuple[int, int], set[tuple[str, tuple[str, str]]]],
	) -> frozenset[tuple[int, int]]:
		if seed not in link_to_stages:
			return frozenset({seed})

		visited: set[tuple[int, int]] = {seed}
		queue: deque[tuple[int, int]] = deque([seed])
		while queue:
			link = queue.popleft()
			for stage_key in link_to_stages.get(link, ()):
				for other in stage_to_links.get(stage_key, ()):
					if other not in visited:
						visited.add(other)
						queue.append(other)
		return frozenset(visited)

	def find_link_cluster(
		self,
		frame_id_a: int,
		frame_id_b: int,
		*,
		use_bandwidth: bool = False,
	) -> frozenset[tuple[int, int]]:
		"""
		从一根物理链路出发,沿共享 (实例, 通信阶段) 扩展,返回连通链路集合.

		两链路连通当且仅当存在某实例的某通信阶段在两条链路上均有正流量.
		"""
		seed = _normalize_frame_pair(frame_id_a, frame_id_b)
		stage_to_links, link_to_stages = self._build_stage_link_indices(
			use_bandwidth=use_bandwidth
		)
		return self._find_link_cluster_from_indices(
			seed, stage_to_links, link_to_stages
		)

	def partition_link_clusters(
		self,
		*,
		use_bandwidth: bool = False,
	) -> tuple[frozenset[tuple[int, int]], ...]:
		"""将全部有正流量的物理链路划分为互不相交的连通集合."""
		stage_to_links, link_to_stages = self._build_stage_link_indices(
			use_bandwidth=use_bandwidth
		)
		unvisited = set(link_to_stages.keys())
		clusters: list[frozenset[tuple[int, int]]] = []
		while unvisited:
			seed = unvisited.pop()
			cluster = self._find_link_cluster_from_indices(
				seed, stage_to_links, link_to_stages
			)
			clusters.append(cluster)
			unvisited -= cluster
		return tuple(clusters)

	def _build_frame_pair_max_links(
		self,
		mode: str,
		*,
		max_links_per_pair: int | None = None,
		switch_oxc_ports: int | None = None,
	) -> dict[tuple[int, int], int]:
		"""
		预计算各框对物理连接数上限(无向框对 -> max_links).

		uniform: 各框对共用 switch_oxc_ports // (num_frames - 1);
		oxc: 各框对共用 switch_oxc_ports(当前平面/框拓扑下每台 OXC 对任意框对
		可贡献 ports_per_lane 条,跨 OXC 求和即交换机 OXC 侧口总数).
		"""
		cap = self._max_link_cap_for_mode(
			mode,
			max_links_per_pair=max_links_per_pair,
			switch_oxc_ports=switch_oxc_ports,
		)
		frame_ids = sorted(self.frames)
		return {
			(fa, fb): cap for i, fa in enumerate(frame_ids) for fb in frame_ids[i + 1:]
		}

	def _max_link_cap_for_mode(
		self,
		mode: str,
		*,
		max_links_per_pair: int | None = None,
		switch_oxc_ports: int | None = None,
	) -> int:
		"""单框对物理连接数上限(oxc/uniform 模式下各框对相同)."""
		_validate_inter_frame_mode(mode)
		oxc_ports = (
			self.switch_oxc_ports if switch_oxc_ports is None else switch_oxc_ports
		)
		if mode == "uniform":
			if max_links_per_pair is not None:
				return max_links_per_pair
			return uniform_max_links_per_frame_pair(
				len(self.frames), switch_oxc_ports=oxc_ports
			)
		return oxc_ports

	def frame_pair_max_links_by_mode(
		self,
		mode: str,
		*,
		max_links_per_pair: int | None = None,
		switch_oxc_ports: int | None = None,
	) -> dict[tuple[int, int], int]:
		"""返回预计算的框对连接数上限表;同参数重复调用命中缓存."""
		cache_key = (mode, max_links_per_pair, switch_oxc_ports)
		cached = self._frame_pair_max_links_cache.get(cache_key)
		if cached is not None:
			return cached
		built = self._build_frame_pair_max_links(
			mode,
			max_links_per_pair=max_links_per_pair,
			switch_oxc_ports=switch_oxc_ports,
		)
		self._frame_pair_max_links_cache[cache_key] = built
		return built

	@staticmethod
	def _frame_pairs_from_clusters(
		clusters: Collection[frozenset[tuple[int, int]]],
	) -> frozenset[tuple[int, int]]:
		"""合并各批次内的无向物理链路(即全部有流量框对)."""
		pairs: set[tuple[int, int]] = set()
		for cluster in clusters:
			pairs.update(cluster)
		return frozenset(pairs)

	def _init_frame_pair_link_counts(
		self,
		traffic_pairs: Collection[tuple[int, int]] | None = None,
	) -> dict[tuple[int, int], int]:
		"""初始化框对连接计数;默认仅含 traffic_pairs,缺省则回退为全框对."""
		if traffic_pairs is not None:
			return {pair: 0 for pair in traffic_pairs}
		frame_ids = sorted(self.frames)
		return {
			(fa, fb): 0 for i, fa in enumerate(frame_ids) for fb in frame_ids[i + 1:]
		}

	def _init_frame_pair_link_limits(
		self,
		mode: str,
		*,
		traffic_pairs: Collection[tuple[int, int]] | None = None,
		max_links_per_pair: int | None = None,
		switch_oxc_ports: int | None = None,
	) -> dict[tuple[int, int], int]:
		"""初始化框对物理连接数上限;traffic_pairs 非 None 时只建稀疏表."""
		if traffic_pairs is None:
			return self.frame_pair_max_links_by_mode(
				mode,
				max_links_per_pair=max_links_per_pair,
				switch_oxc_ports=switch_oxc_ports,
			)
		cap = self._max_link_cap_for_mode(
			mode,
			max_links_per_pair=max_links_per_pair,
			switch_oxc_ports=switch_oxc_ports,
		)
		return {pair: cap for pair in traffic_pairs}

	def _max_links_per_frame_pair_for_mode(
		self,
		frame_id_a: int,
		frame_id_b: int,
		mode: str,
		*,
		max_links_per_pair: int | None = None,
		switch_oxc_ports: int | None = None,
	) -> int:
		"""按建链模式返回框对物理连接数上限."""
		pair = _normalize_frame_pair(frame_id_a, frame_id_b)
		max_links_by_pair = self.frame_pair_max_links_by_mode(
			mode,
			max_links_per_pair=max_links_per_pair,
			switch_oxc_ports=switch_oxc_ports,
		)
		return max_links_by_pair.get(pair, 0)

	@staticmethod
	def _count_frame_occurrences_in_link_cluster(
		cluster: frozenset[tuple[int, int]],
	) -> dict[int, int]:
		"""统计批次内各 frame_id 在全部连接中出现的次数."""
		counts: dict[int, int] = {}
		for fa, fb in cluster:
			counts[fa] = counts.get(fa, 0) + 1
			counts[fb] = counts.get(fb, 0) + 1
		return counts

	def _sort_link_cluster_by_frame_port_count(
		self, cluster: frozenset[tuple[int, int]]
	) -> list[tuple[int, int]]:
		"""
		按框对两侧 frame_id 在批次内出现次数之和降序排列连接.

		例:批次含 (0,2),(1,2) 时 frame 2 出现 2 次;连接 (2,3) 的排序键为
		count(2)+count(3).
		"""
		frame_counts = self._count_frame_occurrences_in_link_cluster(cluster)

		def sort_key(pair: tuple[int, int]) -> tuple[int, tuple[int, int]]:
			fa, fb = pair
			return (
				-(frame_counts.get(fa, 0) + frame_counts.get(fb, 0)),
				pair,
			)

		return sorted(cluster, key=sort_key)

	def _link_cluster_allocation_for_pair(
		self, frame_id_a: int, frame_id_b: int
	) -> LinkBandwidthAllocation:
		unit_bw = self._unit_bandwidth_for_frame(frame_id_a)
		return LinkBandwidthAllocation(
			frame_id_a=frame_id_a,
			frame_id_b=frame_id_b,
			unit_bandwidth=unit_bw,
			assignments=(),
			total_marginal_benefit=0.0,
		)

	@staticmethod
	def _pair_connectable_from_counts(
		free_counts: Mapping[int, int], frame_id_a: int, frame_id_b: int
	) -> bool:
		return (
			frame_id_a != frame_id_b
			and free_counts.get(frame_id_a, 0) > 0
			and free_counts.get(frame_id_b, 0) > 0
		)

	@classmethod
	def _score_cluster_pair_on_oxc_counts(
		cls,
		frame_id_a: int,
		frame_id_b: int,
		pending_pairs: Sequence[tuple[int, int]],
		free_counts: Mapping[int, int],
	) -> int:
		if not cls._pair_connectable_from_counts(
			free_counts, frame_id_a, frame_id_b
		):
			return -1
		simulated = dict(free_counts)
		simulated[frame_id_a] -= 1
		simulated[frame_id_b] -= 1
		score = 0
		for fa, fb in pending_pairs:
			if not cls._pair_connectable_from_counts(simulated, fa, fb):
				continue
			simulated[fa] -= 1
			simulated[fb] -= 1
			score += 1
		return score

	def _pick_best_oxc_for_cluster_link(
		self,
		frame_id_a: int,
		frame_id_b: int,
		sim_free_counts: Mapping[int, Mapping[int, int]],
		pending_pairs: Sequence[tuple[int, int]],
		oxcs: Sequence[OXC],
	) -> OXC | None:

		best_oxc: OXC | None = None
		max_score = -1
		perfect_score = len(pending_pairs)
		for oxc in oxcs:
			counts = sim_free_counts[oxc.oxc_id]
			if not self._pair_connectable_from_counts(
				counts, frame_id_a, frame_id_b
			):
				continue
			if not pending_pairs:
				return oxc
			score = self._score_cluster_pair_on_oxc_counts(
				frame_id_a, frame_id_b, pending_pairs, counts
			)
			if score > max_score:
				max_score = score
				best_oxc = oxc
				if score == perfect_score:
					break
		return best_oxc

	def _check_link_cluster_frame_pair_capacities(
		self,
		cluster: frozenset[tuple[int, int]],
		*,
		required_links_per_pair: int = 1,
		link_counts: Mapping[tuple[int, int], int],
		max_links_by_pair: Mapping[tuple[int, int], int],
	) -> bool:
		"""检查批次内各框对是否满足连接数上限约束."""
		if required_links_per_pair <= 0:
			raise ValueError(
				f"required_links_per_pair must be positive, "
				f"got {required_links_per_pair}"
			)
		for fa, fb in sorted(cluster):
			pair = _normalize_frame_pair(fa, fb)
			existing = link_counts.get(pair, 0)
			max_links = max_links_by_pair.get(pair, 0)
			remaining = max(0, max_links - existing)
			if remaining < required_links_per_pair:
				return False
		return True

	def _check_link_cluster_oxc_connectivities(
		self,
		cluster: frozenset[tuple[int, int]],
		*,
		required_links_per_pair: int = 1,
	) -> dict[tuple[int, int], tuple[int, ...]] | None:
		"""
		在 OXC 上为批次内各连接模拟建链并记录所选 OXC.

		按批次内 frame 出现次数降序依次尝试;多 OXC 可选时用
		score_link_bandwidth_allocations 选 OXC.
		成功返回框对 -> OXC id 元组;失败返回 None.
		"""
		if required_links_per_pair <= 0:
			raise ValueError(
				f"required_links_per_pair must be positive, "
				f"got {required_links_per_pair}"
			)
		if len(cluster) == 1 and required_links_per_pair == 1:
			pair = next(iter(cluster))
			frame_id_a, frame_id_b = pair
			for oxc in self.iter_oxcs():
				if not oxc.check_link(frame_id_a, frame_id_b):
					continue
				return {pair: (oxc.oxc_id,)}
			return None

		sorted_pairs = self._sort_link_cluster_by_frame_port_count(cluster)
		oxcs = tuple(self.iter_oxcs())
		sim_free_counts = {
			oxc.oxc_id: oxc.free_port_counts_snapshot() for oxc in oxcs
		}
		oxc_assignments: dict[tuple[int, int], list[int]] = {
			pair: [] for pair in sorted_pairs
		}

		for index, (fa, fb) in enumerate(sorted_pairs):
			pending_pairs = sorted_pairs[index + 1:]
			for _ in range(required_links_per_pair):
				selected_oxc = self._pick_best_oxc_for_cluster_link(
					fa, fb, sim_free_counts, pending_pairs, oxcs
				)
				if selected_oxc is None:
					return None
				counts = sim_free_counts[selected_oxc.oxc_id]
				counts[fa] -= 1
				counts[fb] -= 1
				oxc_assignments[(fa, fb)].append(selected_oxc.oxc_id)
		return {pair: tuple(oxc_ids) for pair, oxc_ids in oxc_assignments.items()}

	def can_connect_link_cluster(
		self,
		cluster: frozenset[tuple[int, int]],
		*,
		required_links_per_pair: int = 1,
		link_counts: Mapping[tuple[int, int], int],
		max_links_by_pair: Mapping[tuple[int, int], int],
	) -> tuple[bool, dict[tuple[int, int], tuple[int, ...]] | None]:
		"""
		判断一个链路批次(连通集合)在当前拓扑状态下是否可实现连接.

		返回 (是否可连, OXC 分配方案);仅当首项为 True 时次项为框对 -> OXC id 映射.
		link_counts / max_links_by_pair 由调用方按 oxc/uniform 策略初始化并维护.
		cluster 须为 partition_link_clusters 产出的规范无向框对集合.
		"""
		if not self._check_link_cluster_frame_pair_capacities(
			cluster,
			required_links_per_pair=required_links_per_pair,
			link_counts=link_counts,
			max_links_by_pair=max_links_by_pair,
		):
			return False, None

		oxc_assignments = self._check_link_cluster_oxc_connectivities(
			cluster,
			required_links_per_pair=required_links_per_pair,
		)
		if oxc_assignments is None:
			return False, None
		return True, oxc_assignments

	@staticmethod
	def _apply_oxc_assignments_to_link_counts(
		link_counts: dict[tuple[int, int], int],
		oxc_assignments: Mapping[tuple[int, int], tuple[int, ...]],
	) -> None:
		"""将 OXC 分配方案累加到框对连接计数矩阵."""
		for (fa, fb), oxc_ids in oxc_assignments.items():
			pair = _normalize_frame_pair(fa, fb)
			link_counts[pair] = link_counts.get(pair, 0) + len(oxc_ids)

	def _commit_cluster_oxc_connections(
		self,
		oxc_assignments: Mapping[tuple[int, int], tuple[int, ...]],
	) -> None:
		"""按批次 OXC 分配方案在对应 OXC 上建立物理连接."""
		for (fa, fb), oxc_ids in sorted(oxc_assignments.items()):
			for oxc_id in oxc_ids:
				oxc = self.oxc_at(oxc_id)
				if oxc is None:
					raise ValueError(f"unknown oxc_id {oxc_id} in cluster assignment")
				oxc.add_link(fa, fb)
				# self._write_run_output(
				# 	f"connect oxc = {oxc_id} frame_a = {fa} frame_b = {fb}"
				# )

	def _allocate_cluster_link_bandwidth(
		self, cluster: frozenset[tuple[int, int]]
	) -> None:
		"""批次内各物理链路按贪心方案分配带宽单元."""
		for fa, fb in sorted(cluster):
			unit_bw = self._unit_bandwidth_for_frame(fa)
			if unit_bw <= 0.0:
				raise ValueError(
					f"unit bandwidth must be positive for frames ({fa}, {fb}), "
					f"got {unit_bw}"
				)
			self.allocate_link_bandwidth(fa, fb, unit_bw)

	def _commit_cluster_connection(
		self,
		cluster: frozenset[tuple[int, int]],
		oxc_assignments: Mapping[tuple[int, int], tuple[int, ...]],
	) -> None:
		"""提交批次的一次 OXC 建链并分摊批次内带宽单元."""
		self._commit_cluster_oxc_connections(oxc_assignments)
		self._allocate_cluster_link_bandwidth(cluster)

	def _cluster_t_reduction_metrics(
		self,
		before_timings: Mapping[str, TaskInstanceTiming],
		after_timings: Mapping[str, TaskInstanceTiming],
	) -> tuple[float, int]:
		"""
		返回 (全局最大端到端时间缩短量, 是否影响瓶颈实例).

		瓶颈与缩短量都按端到端完成时间判断.
		"""
		if not before_timings:
			return 0.0, 0
		before_comm = task_instance_time_s_map(before_timings)
		after_comm = task_instance_time_s_map(after_timings)
		before_e2e: dict[str, float] = {}
		after_e2e: dict[str, float] = {}
		for name, comm_t in before_comm.items():
			task = self.task_at(name)
			if task is None:
				before_e2e[name] = comm_t
				after_e2e[name] = after_comm.get(name, comm_t)
				continue
			before_e2e[name] = self._end_to_end_time_s(
				task,
				comm_t,
				before_timings[name].ttft.total_s(),
			)
			after_timing = after_timings.get(name, before_timings[name])
			after_e2e[name] = self._end_to_end_time_s(
				task,
				after_timing.instance_time_s,
				after_timing.ttft.total_s(),
			)
		max_t = max(before_e2e.values())
		bottleneck_names = frozenset(
			name for name, t in before_e2e.items() if t == max_t
		)
		max_reduction = 0.0
		bottleneck_reduction = 0.0
		for name, before_t in before_e2e.items():
			reduction = before_t - after_e2e.get(name, before_t)
			max_reduction = max(max_reduction, reduction)
			if name in bottleneck_names:
				bottleneck_reduction = max(bottleneck_reduction, reduction)
		affects_bottleneck = (
			1 if bottleneck_reduction > BANDWIDTH_EPS else 0
		)
		return max_reduction, affects_bottleneck

	@staticmethod
	def _cluster_connect_selection_key(
		item: tuple[
			float,
			frozenset[tuple[int, int]],
			dict[tuple[int, int], tuple[int, ...]],
			TaskStateSnapshot,
			float,
			int,
		],
	) -> tuple[float, float, int, tuple[tuple[int, int], ...]]:
		"""
		批次连接优先级:边际效益优先;相等时按 max(t) 缩短量;再相等时优先影响瓶颈实例.
		"""
		marginal_benefit, cluster, _, _, max_t_reduction, affects_bottleneck = item
		return (
			marginal_benefit,
			max_t_reduction,
			affects_bottleneck,
			tuple(sorted(cluster)),
		)

	def _simulate_cluster_bandwidth_allocation(
		self,
		cluster: frozenset[tuple[int, int]],
		*,
		task_snapshot: TaskStateSnapshot,
		before_tps_state: TheoreticalTpsState,
	) -> tuple[float, TaskStateSnapshot, float, int]:
		"""
		模拟批次再分配一轮内部带宽单元.

		返回 (批次边际效益 ΔTPS/δB, 分配后的 task 快照,
		全局 max(t) 缩短量, 是否影响瓶颈实例).
		δB = 链路条数 × 400.

		task_snapshot / before_tps_state 由调用方在同一轮 while 内、
		遍历 cluster 之前统一计算并传入.
		"""
		directed_usage = self._init_cluster_directed_usage(cluster)
		self._preprocess_cluster_bandwidth_units(cluster, directed_usage)
		task_state_after = self._snapshot_task_state()
		after_tps = self._compute_incremental_after_tps(
			before_tps_state,
			task_snapshot.instance_timings,
			task_state_after.instance_timings,
		)
		max_t_reduction, affects_bottleneck = self._cluster_t_reduction_metrics(
			task_snapshot.instance_timings,
			task_state_after.instance_timings,
		)
		self._restore_task_state(task_snapshot)
		marginal_benefit = (
			(after_tps - before_tps_state.effective_tps) / (len(cluster) * DEFAULT_SWITCH_BANDWIDTH)
		)
		return (
			marginal_benefit,
			task_state_after,
			max_t_reduction,
			affects_bottleneck,
		)

	@staticmethod
	def _next_free_unit_index_for_directed_edge(
		skip_by_unit: Mapping[int, frozenset[tuple[int, int]]],
		directed_from: int,
		directed_to: int,
	) -> int:
		"""物理链路上该有向边下一个可用的 unit_index;满则返回 BANDWIDTH_UNIT."""
		for unit_index in range(BANDWIDTH_UNIT):
			if (directed_from, directed_to) not in skip_by_unit.get(
				unit_index, frozenset()
			):
				return unit_index
		return BANDWIDTH_UNIT

	def _init_cluster_directed_usage(
		self, cluster: frozenset[tuple[int, int]]
	) -> dict[tuple[int, int], float]:
		"""用缓存的 stage 反向索引初始化批次内有向边带宽计数."""
		_, stages_by_edge = self._build_cluster_stage_bandwidth_indices(cluster)
		return {directed_edge: 0.0 for directed_edge in stages_by_edge}

	def _directed_edge_bandwidth_cap(self, directed_from: int) -> float:
		"""单条有向框边的带宽上限(取源框交换机总带宽)."""
		return self.frames[directed_from].switches[0].bandwidth

	def _stage_directed_edges_in_cluster(
		self,
		task: InferenceTask,
		pool_od: tuple[str, str],
		cluster: frozenset[tuple[int, int]],
	) -> tuple[tuple[int, int], ...]:
		"""阶段在批次内存在正流量的有向框边."""
		dv_inner = task.data_volume_by_ordered_pool_pair.get(pool_od, {})
		edges = [
			(directed_from, directed_to)
			for (directed_from, directed_to), dv in dv_inner.items()
			if directed_from != directed_to
			   and float(dv) > 0.0
			   and _normalize_frame_pair(directed_from, directed_to) in cluster
		]
		return tuple(sorted(edges))

	def _compute_capped_stage_unit_shares(
		self,
		task: InferenceTask,
		pool_od: tuple[str, str],
		edges: Sequence[tuple[int, int]],
		unit_bandwidth: float,
		directed_usage: Mapping[tuple[int, int], float],
		*,
		ideal_shares: Mapping[tuple[int, int], float] | None = None,
	) -> tuple[Mapping[tuple[int, int], float], float] | None:
		"""
		按 data_volume 比例将 unit_bandwidth 分摊到多条有向边,并受各边剩余容量约束.

		若阶段涉及的任一有向边已达容量上限,则整阶段不再分配.
		若某边装不下理想份额,则整体按 ideal/remaining 的最小比例缩放,
		如理想 20:10:10 而首边仅剩 10,则结果为 10:5:5.
		"""
		if unit_bandwidth <= 0.0:
			return None
		if not edges:
			return None

		if ideal_shares is None:
			dv_inner = task.data_volume_by_ordered_pool_pair[pool_od]
			total_dv = sum(float(dv_inner[edge]) for edge in edges)
			ideal_shares = {
				edge: unit_bandwidth * float(dv_inner[edge]) / total_dv
				for edge in edges
			}

		scale = 1.0
		for edge in edges:
			remaining = (
				self._directed_edge_bandwidth_cap(edge[0])
				- directed_usage.get(edge, 0.0)
			)
			if remaining <= BANDWIDTH_EPS:
				return None
			ideal_share = ideal_shares[edge]
			if ideal_share <= BANDWIDTH_EPS:
				continue
			scale = min(scale, remaining / ideal_share)
		if scale <= BANDWIDTH_EPS:
			return None
		for edge in edges:
			share = ideal_shares[edge] * scale
			if share <= BANDWIDTH_EPS:
				raise ValueError(
					f"bandwidth share for directed edge {edge} is below "
					f"BANDWIDTH_EPS ({BANDWIDTH_EPS}) in stage {pool_od!r} of "
					f"task {task.name!r}: share={share:.6g}, "
					f"ideal={ideal_shares[edge]:.6g}, "
					f"scale={scale:.6g}"
				)
		return ideal_shares, scale

	@staticmethod
	def _zero_effect_stage_beats(
		task_name: str,
		t_reduction_s: float,
		*,
		best_name: str,
		best_t_reduction_s: float,
		bottleneck_names: frozenset[str],
	) -> bool:
		"""effect==0 时:优先瓶颈实例,同组内实例时间缩短更多者优先."""
		is_bottleneck = task_name in bottleneck_names
		best_is_bottleneck = best_name in bottleneck_names
		if is_bottleneck and not best_is_bottleneck:
			return True
		if not is_bottleneck and best_is_bottleneck:
			return False
		return t_reduction_s > best_t_reduction_s

	def _compute_stage_candidate_local_result(
		self,
		task: InferenceTask,
		pool_od: tuple[str, str],
		ideal_shares: Mapping[tuple[int, int], float],
		share_scale: float,
		baseline: TaskStageMarginalBaseline,
		unchanged_stage_latency_s: float,
	) -> tuple[float, float, bool, float, float, float, float]:
		"""计算不依赖全局/peer 最大时间的 stage 候选本地结果."""
		updated_stage_latency_s = (
			task.compute_stage_latency_after_bandwidth_change(
				pool_od,
				ideal_shares,
				share_scale,
				unchanged_stage_latency_s,
			)
		)
		updated_ttft, updated_tbt = task.ttft_tbt_after_stage_latency_change(
			pool_od,
			updated_stage_latency_s,
			baseline.current_timing.ttft,
			baseline.current_timing.tbt,
		)
		updated_instance_time_s = task.instance_time_s(updated_ttft, updated_tbt)
		updated_nr, updated_ttft_s, updated_tbt_s = self._slo_adjusted_tokens(
			task,
			updated_ttft,
			updated_tbt,
		)
		updated_satisfies_limits = task._satisfies_slo_seconds(
			updated_ttft_s,
			updated_tbt_s,
		)
		return (
			updated_nr,
			updated_instance_time_s,
			updated_satisfies_limits,
			updated_stage_latency_s,
			updated_ttft_s,
			updated_tbt_s,
			updated_ttft.total_s(),
		)

	def _compute_stage_unit_marginal_effect(
		self,
		task: InferenceTask,
		unit_bandwidth: float,
		baseline: TaskStageMarginalBaseline,
		updated_nr: float,
		updated_instance_time_s: float,
		updated_satisfies_limits: bool,
		updated_ttft_s: float,
		updated_tbt_s: float,
		updated_ttft_comm_s: float,
	) -> tuple[float, float]:
		"""使用当前实例端到端时间计算带宽单元 marginal effect."""
		t_reduction_s = (
			baseline.current_timing.instance_time_s - updated_instance_time_s
		)
		if unit_bandwidth <= 0.0:
			return float("-inf"), t_reduction_s

		if self.instance_time_mode is InstanceTimeMode.LIMIT:
			current_t = self._fixed_limit_instance_time_s()
			updated_t = current_t
		else:
			current_t = self._end_to_end_time_s(
				task,
				baseline.current_timing.instance_time_s,
				baseline.current_timing.ttft.total_s(),
			)
			updated_t = self._end_to_end_time_s(
				task,
				updated_instance_time_s,
				updated_ttft_comm_s,
			)
			if not updated_satisfies_limits:
				updated_t *= DEFAULT_SLO_T_DEGRADATION_FACTOR
			if baseline.degrade_current_t:
				current_t *= DEFAULT_SLO_T_DEGRADATION_FACTOR
		if (
			current_t <= 0.0
			or updated_t <= 0.0
			or not math.isfinite(current_t)
			or not math.isfinite(updated_t)
		):
			return float("-inf"), t_reduction_s

		_, current_ttft_s, current_tbt_s = self._slo_adjusted_tokens(
			task,
			baseline.current_timing.ttft,
			baseline.current_timing.tbt,
		)
		current_ur = self._compute_ur(
			task,
			baseline.current_nr,
			current_t,
			current_ttft_s,
			current_tbt_s,
		)
		updated_ur = self._compute_ur(
			task,
			updated_nr,
			updated_t,
			updated_ttft_s,
			updated_tbt_s,
		)
		effect = (updated_ur - current_ur) / unit_bandwidth
		return effect, t_reduction_s

	def _build_task_stage_marginal_baseline(
		self,
		task: InferenceTask,
	) -> TaskStageMarginalBaseline:
		"""计算当前 task 可供整个 cluster 贪心过程复用的 marginal 基线."""
		timing = self.task_instance_time_s[task.name]
		current_nr, _, _ = self._slo_adjusted_tokens(
			task,
			timing.ttft,
			timing.tbt,
		)
		return TaskStageMarginalBaseline(
			current_nr=current_nr,
			current_timing=timing,
			degrade_current_t=(
				self.instance_time_mode is not InstanceTimeMode.LIMIT
				and not self._satisfies_task_slo(task, timing.ttft, timing.tbt)
			),
		)

	def _build_cluster_stage_bandwidth_indices(
		self, cluster: frozenset[tuple[int, int]]
	) -> tuple[
		dict[tuple[str, tuple[str, str]], ClusterStageBandwidthInfo],
		dict[tuple[int, int], set[tuple[str, tuple[str, str]]]],
	]:
		"""构建或复用 stage 静态信息及 directed_edge -> stages 反向索引."""
		cached = self._cluster_stage_bandwidth_indices_cache.get(cluster)
		if cached is not None:
			return cached

		infos: dict[
			tuple[str, tuple[str, str]], ClusterStageBandwidthInfo
		] = {}
		stages_by_edge: dict[
			tuple[int, int], set[tuple[str, tuple[str, str]]]
		] = {}
		for task in self.iter_tasks():
			for pool_od in sorted(task.data_volume_by_ordered_pool_pair):
				edges = self._stage_directed_edges_in_cluster(task, pool_od, cluster)
				if not edges:
					continue
				unit_bandwidth = self._unit_bandwidth_for_frame(edges[0][0])
				dv_inner = task.data_volume_by_ordered_pool_pair[pool_od]
				total_dv = sum(float(dv_inner[edge]) for edge in edges)
				ideal_shares = {
					edge: unit_bandwidth * float(dv_inner[edge]) / total_dv
					for edge in edges
				}
				stage = (task.name, pool_od)
				infos[stage] = ClusterStageBandwidthInfo(
					task=task,
					edges=edges,
					edge_set=frozenset(edges),
					unit_bandwidth=unit_bandwidth,
					ideal_shares=ideal_shares,
				)
				for edge in edges:
					stages_by_edge.setdefault(edge, set()).add(stage)
		built = (infos, stages_by_edge)
		self._cluster_stage_bandwidth_indices_cache[cluster] = built
		return built

	def _stage_directed_edges_with_traffic(
		self,
		task: InferenceTask,
		pool_od: tuple[str, str],
	) -> tuple[tuple[int, int], ...]:
		"""阶段上存在正流量的全部有向框边."""
		dv_inner = task.data_volume_by_ordered_pool_pair.get(pool_od, {})
		return tuple(
			sorted(
				(directed_from, directed_to)
				for (directed_from, directed_to), dv in dv_inner.items()
				if directed_from != directed_to and float(dv) > 0.0
			)
		)

	def _apply_baseline_directed_traffic_allocation(
		self,
		directed_usage: dict[tuple[int, int], float],
	) -> None:
		"""
		预处理基准:为每个实例的每个通信阶段各分配一个带宽单元,
		并按 data_volume 比例分摊到该阶段涉及的全部有向框边上.
		"""
		for task in sorted(self.iter_tasks(), key=lambda infer_task: infer_task.name):
			for pool_od in sorted(task.data_volume_by_ordered_pool_pair):
				edges = self._stage_directed_edges_with_traffic(task, pool_od)
				if not edges:
					continue
				unit_bandwidth = self._unit_bandwidth_for_frame(edges[0][0])
				share_plan = self._compute_capped_stage_unit_shares(
					task,
					pool_od,
					edges,
					unit_bandwidth,
					directed_usage,
				)
				if share_plan is None:
					continue
				ideal_shares, share_scale = share_plan
				edge_deltas = {
					directed_edge: ideal_share * share_scale
					for directed_edge, ideal_share in ideal_shares.items()
				}
				self._apply_directed_stage_bandwidth_shares(
					task,
					pool_od,
					edge_deltas,
					sync_time=False,
				)
				for directed_edge, delta in edge_deltas.items():
					directed_usage[directed_edge] = (
						directed_usage.get(directed_edge, 0.0) + delta
					)

	def _try_preprocess_single_cluster_stage(
		self,
		stage_infos: Mapping[
			tuple[str, tuple[str, str]], ClusterStageBandwidthInfo
		],
		directed_usage: dict[tuple[int, int], float],
	) -> bool:
		"""单候选 stage 无需比较边际效益，直接分配到任一边饱和."""
		if len(stage_infos) != 1:
			return False

		stage, info = next(iter(stage_infos.items()))
		task_name, pool_od = stage
		current_timing = self.task_instance_time_s.get(task_name)
		if current_timing is None:
			return False
		if (
			not math.isfinite(current_timing.instance_time_s)
			or current_timing.instance_time_s <= 0.0
			or not math.isfinite(current_timing.ttft.total_s())
			or not math.isfinite(current_timing.tbt.total_s(info.task.model_layers))
		):
			return False

		allocated = False
		while True:
			share_plan = self._compute_capped_stage_unit_shares(
				info.task,
				pool_od,
				info.edges,
				info.unit_bandwidth,
				directed_usage,
				ideal_shares=info.ideal_shares,
			)
			if share_plan is None:
				break
			_, share_scale = share_plan
			edge_deltas = {
				directed_edge: ideal_share * share_scale
				for directed_edge, ideal_share in info.ideal_shares.items()
			}
			self._apply_directed_stage_bandwidth_shares(
				info.task,
				pool_od,
				edge_deltas,
				sync_time=False,
			)
			allocated = True
			for directed_edge, delta in edge_deltas.items():
				directed_usage[directed_edge] = (
					directed_usage.get(directed_edge, 0.0) + delta
				)
			if any(
				directed_usage[directed_edge]
				>= self._directed_edge_bandwidth_cap(directed_edge[0])
				- BANDWIDTH_EPS
				for directed_edge in info.edges
			):
				break

		if not allocated:
			return True

		updated_stage_latency_s = info.task.compute_stage_latency_excluding_edges(
			pool_od,
			(),
		)
		if (
			math.isfinite(updated_stage_latency_s)
			and updated_stage_latency_s > 0.0
		):
			updated_stage_latency_s += stage_forward_delay_s()
		updated_ttft, updated_tbt = info.task.ttft_tbt_after_stage_latency_change(
			pool_od,
			updated_stage_latency_s,
			current_timing.ttft,
			current_timing.tbt,
		)
		updated_timing = instance_timing_from_ttft_tbt(
			info.task,
			updated_ttft,
			updated_tbt,
		)
		info.task.current_ttft = updated_ttft
		info.task.current_tbt = updated_tbt
		self.task_instance_time_s[task_name] = updated_timing
		return True

	def _preprocess_cluster_bandwidth_units(
		self,
		cluster: frozenset[tuple[int, int]],
		directed_usage: dict[tuple[int, int], float],
	) -> None:
		"""在单个链路批次内按边际效益贪心分配带宽单元."""
		stage_infos, stages_by_edge = (
			self._build_cluster_stage_bandwidth_indices(cluster)
		)
		if self._try_preprocess_single_cluster_stage(stage_infos, directed_usage):
			return

		active_ordered_stages = sorted(stage_infos)
		bottleneck_names = self._bottleneck_task_names()
		task_baselines: dict[str, TaskStageMarginalBaseline] = {}
		unchanged_stage_latency_s: dict[
			tuple[str, tuple[str, str]], float
		] = {}
		candidate_evaluations: dict[
			tuple[str, tuple[str, str]], StageCandidateEvaluation
		] = {}
		dirty_share_stages = set(active_ordered_stages)

		while active_ordered_stages:
			best_stage: tuple[str, tuple[str, str]] | None = None
			best_evaluation: StageCandidateEvaluation | None = None
			best_effect = float("-inf")
			best_t_reduction_s = 0.0

			for stage in active_ordered_stages:
				task_name, pool_od = stage
				info = stage_infos[stage]
				evaluation = candidate_evaluations.get(stage)
				if evaluation is None or stage in dirty_share_stages:
					share_plan = self._compute_capped_stage_unit_shares(
						info.task,
						pool_od,
						info.edges,
						info.unit_bandwidth,
						directed_usage,
						ideal_shares=info.ideal_shares,
					)
					if share_plan is None:
						candidate_evaluations.pop(stage, None)
						continue
					_, share_scale = share_plan
				else:
					share_scale = evaluation.share_scale
				baseline = task_baselines.get(task_name)
				if baseline is None:
					baseline = self._build_task_stage_marginal_baseline(
						info.task
					)
					task_baselines[task_name] = baseline
				if stage not in unchanged_stage_latency_s:
					unchanged_stage_latency_s[stage] = (
						info.task.compute_stage_latency_excluding_edges(
							pool_od,
							info.edge_set,
						)
					)
				local_result_changed = (
					evaluation is None
					or evaluation.share_scale != share_scale
					or evaluation.baseline_timing != baseline.current_timing
				)
				if local_result_changed:
					(
						updated_nr,
						updated_instance_time_s,
						updated_satisfies_limits,
						updated_stage_latency_s,
						updated_ttft_s,
						updated_tbt_s,
						updated_ttft_comm_s,
					) = self._compute_stage_candidate_local_result(
						info.task,
						pool_od,
						info.ideal_shares,
						share_scale,
						baseline,
						unchanged_stage_latency_s[stage],
					)
				else:
					updated_nr = evaluation.updated_nr
					updated_instance_time_s = evaluation.updated_instance_time_s
					updated_satisfies_limits = (
						evaluation.updated_satisfies_limits
					)
					updated_stage_latency_s = evaluation.updated_stage_latency_s
				if local_result_changed:
					effect, t_reduction_s = (
						self._compute_stage_unit_marginal_effect(
							info.task,
							info.unit_bandwidth,
							baseline,
							updated_nr,
							updated_instance_time_s,
							updated_satisfies_limits,
							updated_ttft_s,
							updated_tbt_s,
							updated_ttft_comm_s,
						)
					)
					evaluation = StageCandidateEvaluation(
						share_scale=share_scale,
						baseline_timing=baseline.current_timing,
						effect=effect,
						t_reduction_s=t_reduction_s,
						updated_nr=updated_nr,
						updated_instance_time_s=updated_instance_time_s,
						updated_satisfies_limits=updated_satisfies_limits,
						updated_stage_latency_s=updated_stage_latency_s,
					)
					candidate_evaluations[stage] = evaluation
				else:
					effect = evaluation.effect
					t_reduction_s = evaluation.t_reduction_s
				if effect > best_effect:
					best_effect = effect
					best_t_reduction_s = t_reduction_s
					best_stage = stage
					best_evaluation = evaluation
				elif effect == best_effect == 0.0 and best_stage is not None:
					if self._zero_effect_stage_beats(
						task_name,
						t_reduction_s,
						best_name=best_stage[0],
						best_t_reduction_s=best_t_reduction_s,
						bottleneck_names=bottleneck_names,
					):
						best_t_reduction_s = t_reduction_s
						best_stage = stage
						best_evaluation = evaluation

			if best_stage is None or best_evaluation is None:
				break

			best_info = stage_infos[best_stage]
			task = best_info.task
			pool_od = best_stage[1]
			updated_ttft, updated_tbt = (
				task.ttft_tbt_after_stage_latency_change(
					pool_od,
					best_evaluation.updated_stage_latency_s,
					task_baselines[task.name].current_timing.ttft,
					task_baselines[task.name].current_timing.tbt,
				)
			)
			best_updated_timing = TaskInstanceTiming(
				instance_time_s=best_evaluation.updated_instance_time_s,
				ttft=updated_ttft,
				tbt=updated_tbt,
			)
			edge_deltas = {
				directed_edge: ideal_share * best_evaluation.share_scale
				for directed_edge, ideal_share in best_info.ideal_shares.items()
			}
			self._apply_directed_stage_bandwidth_shares(
				task,
				pool_od,
				edge_deltas,
				sync_time=False,
			)
			for directed_edge, delta in edge_deltas.items():
				directed_usage[directed_edge] = (
					directed_usage.get(directed_edge, 0.0) + delta
				)
			dirty_share_stages = set()
			for directed_edge in best_info.edges:
				dirty_share_stages.update(
					stages_by_edge.get(directed_edge, ())
				)
			task.current_ttft = best_updated_timing.ttft
			task.current_tbt = best_updated_timing.tbt
			self.task_instance_time_s[task.name] = best_updated_timing
			task_baselines.pop(task.name, None)
			bottleneck_names = self._bottleneck_task_names()

			saturated_edges = [
				directed_edge
				for directed_edge in best_info.edges
				if directed_usage[directed_edge]
				   >= self._directed_edge_bandwidth_cap(directed_edge[0]) - BANDWIDTH_EPS
			]
			deactivated_stages: set[tuple[str, tuple[str, str]]] = set()
			for directed_edge in saturated_edges:
				deactivated_stages.update(stages_by_edge.get(directed_edge, ()))
			if deactivated_stages:
				active_ordered_stages = [
					stage
					for stage in active_ordered_stages
					if stage not in deactivated_stages
				]
				for stage in deactivated_stages:
					candidate_evaluations.pop(stage, None)

	def preprocess_traffic_links(
		self,
		active_clusters: list[frozenset[tuple[int, int]]],
		link_counts: dict[tuple[int, int], int],
		max_links_by_pair: dict[tuple[int, int], int],
	) -> None:
		"""
		预处理分两步:

		1. 基准分配:每个实例的每个阶段先各分配一个带宽单元,按 data_volume
		   比例分摊到该阶段全部有向连接(受单连接容量约束时可等比缩减),并刷新
		   task_instance_time_s.
		2. 批次贪心:对 active_clusters 中可连批次按边际效益分配带宽单元,
		   提交 OXC 连接并更新 link_counts;不可连批次从 active_clusters 剔除.
		"""
		directed_usage: dict[tuple[int, int], float] = {}
		self._apply_baseline_directed_traffic_allocation(directed_usage)
		self._refresh_all_task_instance_times()

		for cluster in list(active_clusters):
			can_connect, oxc_assignments = self.can_connect_link_cluster(
				cluster,
				link_counts=link_counts,
				max_links_by_pair=max_links_by_pair,
			)
			if not can_connect or oxc_assignments is None:
				active_clusters.remove(cluster)
				continue
			self._preprocess_cluster_bandwidth_units(cluster, directed_usage)
			self._commit_cluster_oxc_connections(oxc_assignments)
			self._apply_oxc_assignments_to_link_counts(link_counts, oxc_assignments)

	def _compute_link_theoretical_effective_tps(self) -> float:
		"""全量计算当前理论有效 TPS."""
		return self._build_theoretical_tps_state().effective_tps

	def _task_theoretical_effective_tps(
		self,
		task: InferenceTask,
		timing: TaskInstanceTiming,
	) -> float:
		"""以单实例端到端 Ur 计算 sigmoid 调整后的理论有效 TPS."""
		nr, ttft_s, tbt_s = self._slo_adjusted_tokens(
			task,
			timing.ttft,
			timing.tbt,
		)
		if self.instance_time_mode is InstanceTimeMode.LIMIT:
			t = self._fixed_limit_instance_time_s()
		else:
			t = self._end_to_end_time_s(
				task,
				timing.instance_time_s,
				timing.ttft.total_s(),
			)
			if not self._satisfies_task_slo(task, timing.ttft, timing.tbt):
				t *= DEFAULT_SLO_T_DEGRADATION_FACTOR
		return self._compute_ur(
			task,
			nr,
			t,
			ttft_s,
			tbt_s,
		)

	def _build_theoretical_tps_state(
		self,
		timings: Mapping[str, TaskInstanceTiming] | None = None,
	) -> TheoreticalTpsState:
		"""全量构建一次理论 TPS 状态，供多个 cluster 模拟复用."""
		timing_by_task = self.task_instance_time_s if timings is None else timings
		tps_by_task: dict[str, float] = {}
		for task in self.iter_tasks():
			timing = timing_by_task.get(task.name)
			if timing is None:
				ttft, tbt = task.compute_ttft_tbt(
					task.bandwidth_by_ordered_pool_pair
				)
				timing = instance_timing_from_ttft_tbt(task, ttft, tbt)
			tps_by_task[task.name] = self._task_theoretical_effective_tps(
				task,
				timing,
			)
		return TheoreticalTpsState(
			effective_tps=sum(tps_by_task.values()),
			tps_by_task=tps_by_task,
		)

	def _compute_incremental_after_tps(
		self,
		before_state: TheoreticalTpsState,
		before_timings: Mapping[str, TaskInstanceTiming],
		after_timings: Mapping[str, TaskInstanceTiming],
	) -> float:
		"""只重算 timing 发生变化的 task，并增量合成 after TPS."""
		changed_names = {
			name
			for name, after_timing in after_timings.items()
			if before_timings.get(name) != after_timing
		}
		if not changed_names:
			return before_state.effective_tps

		after_tps = before_state.effective_tps
		for name in changed_names:
			task = self.task_at(name)
			if task is None:
				continue
			timing = after_timings[name]
			after_tps -= before_state.tps_by_task.get(name, 0.0)
			after_tps += self._task_theoretical_effective_tps(
				task,
				timing,
			)
		return after_tps

	def _assign_bandwidth_unit_index(
		self,
		frame_id_a: int,
		frame_id_b: int,
		unit_bandwidth: float,
		unit_index: int,
		time_kwargs: dict[str, object],
		*,
		apply: bool,
		skip_directions: frozenset[tuple[int, int]] = frozenset(),
	) -> list[BandwidthUnitAssignment]:
		"""
		单个 unit_index 上的有向带宽分配.

		fa→fb 与 fb→fa 各贪心选一个 (实例, 通信阶段) 独占 unit_bandwidth;
		skip_directions 标记该 unit 上已占用的有序框边.
		"""
		directed_edges = (
			(frame_id_a, frame_id_b),
			(frame_id_b, frame_id_a),
		)
		bottleneck_names = self._bottleneck_task_names()

		def _zero_effect_beats(
			task_name: str,
			t_reduction_s: float,
			*,
			best_name: str,
			best_t_reduction_s: float,
		) -> bool:
			"""effect==0 时:优先瓶颈实例,同组内 t 缩短更多者优先."""
			is_bottleneck = task_name in bottleneck_names
			best_is_bottleneck = best_name in bottleneck_names
			if is_bottleneck and not best_is_bottleneck:
				return True
			if not is_bottleneck and best_is_bottleneck:
				return False
			return t_reduction_s > best_t_reduction_s

		def best_on_edge(
			directed_from: int,
			directed_to: int,
			edge_time_kwargs: dict[str, object],
		) -> tuple[InferenceTask | None, tuple[str, str] | None, float]:
			best_task: InferenceTask | None = None
			best_pool_pair: tuple[str, str] | None = None
			best_effect = float("-inf")
			best_t_reduction_s = 0.0
			for infer_task in self.iter_tasks():
				for pool_od in sorted(
					infer_task.pool_pairs_with_traffic_on_directed_edge(
						directed_from, directed_to
					)
				):
					stage_effect = infer_task.get_conn_effect_for_directed_stage(
						directed_from,
						directed_to,
						pool_od,
						unit_bandwidth,
						**edge_time_kwargs,
					)
					effect = stage_effect.effect
					t_reduction_s = stage_effect.t_reduction_s
					if effect > best_effect:
						best_effect = effect
						best_t_reduction_s = t_reduction_s
						best_task = infer_task
						best_pool_pair = pool_od
					elif effect == best_effect == 0.0 and best_task is not None:
						if _zero_effect_beats(
							infer_task.name,
							t_reduction_s,
							best_name=best_task.name,
							best_t_reduction_s=best_t_reduction_s,
						):
							best_t_reduction_s = t_reduction_s
							best_task = infer_task
							best_pool_pair = pool_od
			return best_task, best_pool_pair, best_effect

		assignments: list[BandwidthUnitAssignment] = []
		for directed_from, directed_to in directed_edges:
			if (directed_from, directed_to) in skip_directions:
				continue
			edge_time_kwargs = (
				self._marginal_benefit_time_kwargs() if apply else time_kwargs
			)
			best_task, best_pool_pair, best_effect = best_on_edge(
				directed_from, directed_to, edge_time_kwargs
			)
			if best_task is None or best_pool_pair is None:
				continue
			assignments.append(
				BandwidthUnitAssignment(
					unit_index=unit_index,
					task_name=best_task.name,
					pool_pair=best_pool_pair,
					directed_from=directed_from,
					directed_to=directed_to,
					marginal_effect=best_effect,
				)
			)
			if apply:
				self._apply_directed_stage_bandwidth(
					best_task,
					directed_from,
					directed_to,
					best_pool_pair,
					unit_bandwidth,
					sync_time=True,
				)
		return assignments

	@classmethod
	def from_mapping(
		cls,
		frames: Mapping[int, Frame],
		tasks: Mapping[str, InferenceTask] | Sequence[InferenceTask] | None = None,
		*,
		oxcs: Mapping[int, OXC] | None = None,
		link_allocation_top_k: int = 10,
	) -> Topology:
		return cls(
			dict(frames),
			dict(oxcs or {}),
			_normalize_tasks(tasks),
			link_allocation_top_k=link_allocation_top_k,
		)

	@classmethod
	def from_frames(
		cls,
		*frames: Frame,
		tasks: Sequence[InferenceTask] = (),
		oxcs: tuple[OXC, ...] = (),
		link_allocation_top_k: int = 10,
	) -> Topology:
		d: dict[int, Frame] = {}
		for f in frames:
			if f.frame_id in d:
				raise ValueError(f"duplicate frame_id {f.frame_id} in from_frames")
			d[f.frame_id] = f
		oxc_map: dict[int, OXC] = {}
		for oxc in oxcs:
			if oxc.oxc_id in oxc_map:
				raise ValueError(f"duplicate oxc_id {oxc.oxc_id} in from_frames")
			oxc_map[oxc.oxc_id] = oxc
		return cls(
			d,
			oxc_map,
			_normalize_tasks(tasks),
			link_allocation_top_k=link_allocation_top_k,
		)

	def allocate_link_bandwidth(
		self,
		frame_id_a: int,
		frame_id_b: int,
		unit_bandwidth: float,
		*,
		skip_directions_by_unit: Mapping[int, frozenset[tuple[int, int]]] | None = None,
	) -> LinkBandwidthAllocation:
		"""
		估算链路上带宽单元的贪心分配与总边际效益.

		每个 unit_index 在 fa→fb 与 fb→fa 上各贪心选一个 (实例, 通信阶段)
		独占 ``unit_bandwidth``;``skip_directions_by_unit`` 标记各 unit 上
		调用前已占用的有序框边(预处理基准分配后传入).

		总边际效益 = (分配后理论有效 TPS - 分配前理论有效 TPS) / 链路带宽;
		链路带宽 = BANDWIDTH_UNIT × unit_bandwidth(交换机单端口总带宽).
		"""
		if unit_bandwidth <= 0.0:
			return LinkBandwidthAllocation(
				frame_id_a, frame_id_b, unit_bandwidth, (), 0.0
			)

		skip_by_unit = skip_directions_by_unit or {}
		assignments: list[BandwidthUnitAssignment] = []
		time_kwargs = self._marginal_benefit_time_kwargs()
		before_tps = self._compute_link_theoretical_effective_tps()

		for unit_index in range(BANDWIDTH_UNIT):
			skip_directions = skip_by_unit.get(unit_index, frozenset())
			unit_assignments = self._assign_bandwidth_unit_index(
				frame_id_a,
				frame_id_b,
				unit_bandwidth,
				unit_index,
				time_kwargs,
				apply=True,
				skip_directions=skip_directions,
			)
			if not unit_assignments:
				if skip_directions:
					continue
				break
			assignments.extend(unit_assignments)

		after_tps = self._compute_link_theoretical_effective_tps()
		link_bandwidth = BANDWIDTH_UNIT * unit_bandwidth
		if link_bandwidth > 0.0:
			total_marginal_benefit = (after_tps - before_tps) / link_bandwidth
		else:
			total_marginal_benefit = 0.0

		return LinkBandwidthAllocation(
			frame_id_a=frame_id_a,
			frame_id_b=frame_id_b,
			unit_bandwidth=unit_bandwidth,
			assignments=tuple(assignments),
			total_marginal_benefit=total_marginal_benefit,
		)

	def _frame_pair_connectable(self, frame_id_a: int, frame_id_b: int) -> bool:
		for cur_oxc in self.iter_oxcs():
			if cur_oxc.check_link(frame_id_a, frame_id_b):
				return True
		return False

	def _bottleneck_task_names(self) -> frozenset[str]:
		"""端到端时间为 max(t) 的全部实例(任务)名;并列瓶颈均包含."""
		times: dict[str, float] = {}
		for task in self.iter_tasks():
			timing = self.task_instance_time_s.get(task.name)
			if timing is None:
				timing = self._update_task_instance_time(task.name)
			times[task.name] = self._end_to_end_time_s(
				task,
				timing.instance_time_s,
				timing.ttft.total_s(),
			)
		if not times:
			return frozenset()
		max_t = max(times.values())
		return frozenset(name for name, t in times.items() if t == max_t)

	def _allocation_bottleneck_sort_key(
		self, allocation: LinkBandwidthAllocation, bottleneck_names: frozenset[str]
	) -> tuple[int, int, float]:
		"""
		全零边际效益时的链路排序键(越大越优先).

		对任意并列瓶颈:分配含任一瓶颈 > 任一瓶颈在该框对上有流量 >
		各瓶颈 assignment 的 marginal_effect 之和.
		"""
		if not bottleneck_names:
			return (0, 0, 0.0)
		fa, fb = allocation.frame_id_a, allocation.frame_id_b
		in_assignments = int(
			any(a.task_name in bottleneck_names for a in allocation.assignments)
		)
		has_traffic = 0
		for name in bottleneck_names:
			task = self.task_at(name)
			if task is None:
				continue
			if task.pool_pairs_with_traffic_on_directed_edge(
				fa, fb
			) or task.pool_pairs_with_traffic_on_directed_edge(fb, fa):
				has_traffic = 1
				break
		bottleneck_effect = sum(
			a.marginal_effect
			for a in allocation.assignments
			if a.task_name in bottleneck_names
		)
		return (in_assignments, has_traffic, bottleneck_effect)

	def _link_allocations_for_scoring(self) -> list[LinkBandwidthAllocation]:
		"""
		供 OXC 评分与建链使用的链路分配顺序.

		若堆内全部 total_marginal_benefit 为 0,则优先选能影响任一瓶颈实例的链路.
		"""
		allocations = list(self.link_bandwidth_allocations.iter_by_benefit_desc())
		if not allocations:
			return allocations
		if max(a.total_marginal_benefit for a in allocations) > 0.0:
			return allocations
		bottleneck_names = self._bottleneck_task_names()
		if not bottleneck_names:
			return allocations
		return sorted(
			allocations,
			key=lambda a: self._allocation_bottleneck_sort_key(a, bottleneck_names),
			reverse=True,
		)

	def _pick_best_oxc_and_top_allocation(
		self,
	) -> tuple[OXC, LinkBandwidthAllocation] | None:
		"""按堆中分配方案选最优 OXC 及其 Top-1 分配;不可连时返回 None."""
		ordered = self._link_allocations_for_scoring()
		if not ordered:
			return None
		max_score = -1
		best_oxc: OXC | None = None
		for cur_oxc in self.iter_oxcs():
			scores = cur_oxc.score_link_bandwidth_allocations(
				self.link_bandwidth_allocations,
				allocation_order=ordered,
			)
			if scores == -1:
				continue
			if scores > max_score:
				max_score = scores
				best_oxc = cur_oxc
		if best_oxc is None:
			return None
		return best_oxc, ordered[0]

	def _commit_link_allocation(
		self, target_oxc: OXC, allocation: LinkBandwidthAllocation
	) -> None:
		target_oxc.add_link(allocation.frame_id_a, allocation.frame_id_b)
		for assignment in allocation.assignments:
			task = self.task_at(assignment.task_name)
			if task is None:
				raise ValueError(
					f"unknown task {assignment.task_name!r} in link allocation"
				)
			self._apply_directed_stage_bandwidth(
				task,
				assignment.directed_from,
				assignment.directed_to,
				assignment.pool_pair,
				allocation.unit_bandwidth,
				sync_time=True,
			)

	def _establish_top_allocation_link(self) -> LinkBandwidthAllocation | None:
		"""
		按堆中分配方案选最优 OXC 建链并提交带宽.
		堆为空或无可连 OXC 时返回 None.
		"""
		picked = self._pick_best_oxc_and_top_allocation()
		if picked is None:
			return None
		selected_oxc, top_allocation = picked
		self._commit_link_allocation(selected_oxc, top_allocation)
		for task in self.iter_tasks():
			timing = self.task_instance_time_s.get(task.name)
			if timing is None:
				timing = self._update_task_instance_time(task.name)
			self._write_run_output(
				f"task = {task.name} oxc = {selected_oxc.oxc_id} "
				f"frame_a = {top_allocation.frame_id_a} "
				f"frame_b = {top_allocation.frame_id_b} "
				f"ttft = {timing.ttft.total_s()} "
				f"tbt = {timing.tbt.total_s(task.model_layers)} "
				f"instance_time = {timing.instance_time_s}"
			)
		return top_allocation

	def _run_cluster_connection_greedy_loop(
		self,
		active_clusters: list[frozenset[tuple[int, int]]],
		link_counts: dict[tuple[int, int], int],
		max_links_by_pair: dict[tuple[int, int], int],
	) -> None:
		"""按批次边际效益贪心迭代建链并提交带宽."""
		while active_clusters:
			task_snapshot = self._snapshot_task_state()
			before_tps_state = self._build_theoretical_tps_state(
				task_snapshot.instance_timings
			)
			connectable: list[
				tuple[
					float,
					frozenset[tuple[int, int]],
					dict[tuple[int, int], tuple[int, ...]],
					TaskStateSnapshot,
					float,
					int,
				]
			] = []
			still_active: list[frozenset[tuple[int, int]]] = []

			for cluster in active_clusters:
				can_connect, oxc_assignments = self.can_connect_link_cluster(
					cluster,
					link_counts=link_counts,
					max_links_by_pair=max_links_by_pair,
				)
				if not can_connect or oxc_assignments is None:
					continue
				still_active.append(cluster)
				(
					marginal_benefit,
					task_state_after,
					max_t_reduction,
					affects_bottleneck,
				) = self._simulate_cluster_bandwidth_allocation(
					cluster,
					task_snapshot=task_snapshot,
					before_tps_state=before_tps_state,
				)
				connectable.append(
					(
						marginal_benefit,
						cluster,
						oxc_assignments,
						task_state_after,
						max_t_reduction,
						affects_bottleneck,
					)
				)

			if not connectable:
				break

			best_benefit, _, best_assignments, best_task_state, _, _ = max(
				connectable,
				key=self._cluster_connect_selection_key,
			)
			if not math.isfinite(best_benefit):
				break

			self._restore_task_state(best_task_state)
			self._commit_cluster_oxc_connections(best_assignments)
			self._apply_oxc_assignments_to_link_counts(link_counts, best_assignments)

			active_clusters = still_active
			if not active_clusters:
				break

	def oxc(self) -> None:
		active_clusters: list[frozenset[tuple[int, int]]] = list(
			self.partition_link_clusters()
		)
		traffic_pairs = self._frame_pairs_from_clusters(active_clusters)
		link_counts = self._init_frame_pair_link_counts(traffic_pairs)
		max_links_by_pair = self._init_frame_pair_link_limits(
			"oxc", traffic_pairs=traffic_pairs
		)
		self.preprocess_traffic_links(
			active_clusters,
			link_counts,
			max_links_by_pair,
		)
		self._run_cluster_connection_greedy_loop(
			active_clusters, link_counts, max_links_by_pair
		)

	def count_inter_frame_internal_links(self, frame_id_a: int, frame_id_b: int) -> int:
		"""统计拓扑内两框之间已有的 OXC 内部物理连接条数."""
		pair = _normalize_frame_pair(frame_id_a, frame_id_b)
		return self._count_inter_frame_links_by_pair().get(pair, 0)

	def _count_inter_frame_links_by_pair(self) -> dict[tuple[int, int], int]:
		"""一次遍历统计各框对已有的 OXC 内部物理连接条数."""
		counts: dict[tuple[int, int], int] = {}
		for oxc in self.iter_oxcs():
			for port_a, port_b in oxc.iter_internal_links():
				sw_a = oxc.port_switch_attachment[port_a].node_id
				sw_b = oxc.port_switch_attachment[port_b].node_id
				frame_a = oxc.switch_id_to_frame.get(sw_a)
				frame_b = oxc.switch_id_to_frame.get(sw_b)
				if frame_a is None or frame_b is None:
					raise ValueError(
						f"OXC {oxc.oxc_id} internal link ({port_a}, {port_b}) "
						f"references switch without frame mapping: "
						f"switch {sw_a!r} -> frame {frame_a!r}, "
						f"switch {sw_b!r} -> frame {frame_b!r}"
					)
				pair = (frame_a, frame_b) if frame_a < frame_b else (frame_b, frame_a)
				counts[pair] = counts.get(pair, 0) + 1
		return counts

	def uniform(
		self,
		*,
		max_links_per_pair: int | None = None,
		switch_oxc_ports: int | None = None,
	) -> None:
		"""
		均匀框间建链:流程与 oxc 相同,框对连接数上限按 uniform 策略计算.

		max_links_per_pair 默认按 uniform_max_links_per_frame_pair(框数) 计算.
		"""
		oxc_ports = (
			self.switch_oxc_ports if switch_oxc_ports is None else switch_oxc_ports
		)
		cap = (
			max_links_per_pair
			if max_links_per_pair is not None
			else uniform_max_links_per_frame_pair(
				len(self.frames), switch_oxc_ports=oxc_ports
			)
		)
		if cap <= 0:
			return

		active_clusters: list[frozenset[tuple[int, int]]] = list(
			self.partition_link_clusters()
		)
		traffic_pairs = self._frame_pairs_from_clusters(active_clusters)
		link_counts = self._init_frame_pair_link_counts(traffic_pairs)
		max_links_by_pair = self._init_frame_pair_link_limits(
			"uniform",
			traffic_pairs=traffic_pairs,
			max_links_per_pair=max_links_per_pair,
			switch_oxc_ports=switch_oxc_ports,
		)
		self.preprocess_traffic_links(
			active_clusters,
			link_counts,
			max_links_by_pair,
		)
		self._run_cluster_connection_greedy_loop(
			active_clusters, link_counts, max_links_by_pair
		)

	def compute_effective_tps(self) -> EffectiveTpsResult:
		"""
		有效 TPS = 各实例有效 TPS 之和.

		Clos 当前调用 V1 `_compute_effective_tps_shared_clos`,
		按权重分享最上层带宽.V2 `_compute_effective_tps_shared_clos_v2`
		仍保留:用最终分配带宽,非最后阶段对齐到本轮最慢实例.
		OXC/Uniform 仍按各框对 data/bandwidth 独立计时.
		端到端换算与门限判断不变.
		单实例有效 TPS = tokens / 实例自身时间;不满足门限则为 0.
		"""
		if self.communication_model == "port-shared":
			return self._compute_effective_tps_port_shared()
		if self.communication_model != "legacy":
			raise ValueError(f"unknown communication model {self.communication_model!r}")
		if self.is_clos_source_run:
			return self._compute_effective_tps_shared_clos()
		return self._compute_effective_tps_allocated()

	def _port_shared_inputs(self):
		"""构建可在相同负载下复用的端口仿真输入。"""
		from port_scheduler import build_workloads

		if self.instance_time_mode != InstanceTimeMode.ACTUAL:
			raise ValueError("port-shared supports --t-mode actual only")
		rates = {switch.bandwidth for frame in self.iter_frames() for switch in frame.switches}
		if len(rates) != 1:
			raise ValueError("port-shared requires a homogeneous physical link rate")
		link_gbps = next(iter(rates))
		tasks = tuple(self.iter_tasks())
		workloads, capacities = build_workloads(
			tasks, kind="clos" if self.is_clos_source_run else "oxc",
			frame_ids=tuple(self.frames), uplink_ports=self.switch_oxc_ports,
			link_gbps=link_gbps,
			circuits=None if self.is_clos_source_run else self._count_inter_frame_links_by_pair(),
			cross_delay_s=stage_forward_delay_s(), local_delay_s=self.port_local_delay_s,
			include_local=self.port_include_local,
		)
		return tasks, workloads, capacities, link_gbps

	def _port_shared_communication(self):
		"""运行通信仿真，供计算时延标定和有效 TPS 评估共同使用。"""
		from port_scheduler import simulate

		tasks, workloads, capacities, link_gbps = self._port_shared_inputs()
		return tasks, simulate(workloads, capacities, self.port_scheduling), link_gbps

	def _compute_effective_tps_port_shared(self) -> EffectiveTpsResult:
		"""按有向端口重放固定布放/布线,计算时间必须在运行前冻结."""
		if not self.has_fixed_compute_times:
			raise ValueError("port-shared requires fixed compute times; use --compute-time-case")
		tasks, timings, _ = self._port_shared_communication()
		self.port_stage_end_s = {task.name: timing.stage_end_s for task, timing in zip(tasks, timings)}
		return self._effective_tps_from_comm_times(
			tasks, [(t.ttft_s, t.tbt_s, t.total_s) for t in timings]
		)

	def _compute_effective_tps_allocated(self) -> EffectiveTpsResult:
		"""各框对用自己的分配带宽计算 data/bandwidth."""
		details: list[TaskTpsDetail] = []
		satisfying_tokens = 0
		max_instance_time_s = 0.0
		effective_tps = 0.0

		for task in self.iter_tasks():
			if (
				task.ttft_limit_s is None
				or task.tbt_limit_s is None
				or task.output_tokens is None
				or task.batch_size is None
			):
				raise ValueError(
					f"task {task.name!r} missing ttft_limit_s, tbt_limit_s, "
					f"output_tokens or batch_size for effective TPS"
				)

			ttft, tbt = task.compute_ttft_tbt(task.bandwidth_by_ordered_pool_pair)
			ttft_comm_s = ttft.total_s()
			tbt_comm_s = tbt.total_s(task.model_layers)
			communication_time_s = task.communication_time_s(
				ttft_comm_s, tbt_comm_s, tbt.fa_s
			)
			ttft_s, tbt_s = self._stage_end_to_end_times_s(
				task,
				ttft_comm_s,
				tbt_comm_s,
			)
			instance_time_s = self._end_to_end_time_s(
				task,
				communication_time_s,
				ttft_comm_s,
			)

			satisfies = (
				math.isfinite(ttft_s)
				and math.isfinite(tbt_s)
				and math.isfinite(communication_time_s)
				and math.isfinite(instance_time_s)
				and ttft_s <= task.ttft_limit_s
				and tbt_s <= task.tbt_limit_s
			)
			tokens = task.batch_size * task.output_tokens if satisfies else 0
			task_effective_tps = (
				tokens / instance_time_s
				if tokens > 0
				and instance_time_s > 0.0
				and math.isfinite(instance_time_s)
				else 0.0
			)
			satisfying_tokens += tokens
			max_instance_time_s = max(max_instance_time_s, instance_time_s)
			effective_tps += task_effective_tps

			details.append(
				TaskTpsDetail(
					task_name=task.name,
					ttft_s=ttft_s,
					tbt_s=tbt_s,
					instance_time_s=instance_time_s,
					satisfies_limits=satisfies,
					tokens=tokens,
					effective_tps=task_effective_tps,
				)
			)

		if not details:
			return EffectiveTpsResult(0.0, 0, 0.0, ())

		return EffectiveTpsResult(
			effective_tps=effective_tps,
			satisfying_tokens=satisfying_tokens,
			max_instance_time_s=max_instance_time_s,
			task_details=tuple(details),
		)

	def _compute_effective_tps_shared_clos(self) -> EffectiveTpsResult:
		"""V1: 实例同时开始,按权重分享 Clos 最上层带宽后的完成时间与 TPS."""
		tasks = tuple(self.iter_tasks())
		comm_times = _shared_clos_communication_times(
			tasks,
			capacity_gbps=CLOS_SHARED_BANDWIDTH_GBPS,
		)
		return self._effective_tps_from_comm_times(tasks, comm_times)

	def _compute_effective_tps_shared_clos_v2(self) -> EffectiveTpsResult:
		"""V2: 最终分配带宽,非最后阶段对齐到本轮最慢实例后的完成时间与 TPS."""
		tasks = tuple(self.iter_tasks())
		comm_times = _shared_clos_communication_times_v2(tasks)
		return self._effective_tps_from_comm_times(tasks, comm_times)

	def _effective_tps_from_comm_times(
		self,
		tasks: tuple[InferenceTask, ...],
		comm_times: Sequence[tuple[float, float, float]],
	) -> EffectiveTpsResult:
		"""把各实例的 (ttft_comm, tbt_comm, t_comm) 换成有效 TPS."""
		for task in tasks:
			if (
				task.ttft_limit_s is None
				or task.tbt_limit_s is None
				or task.output_tokens is None
				or task.batch_size is None
			):
				raise ValueError(
					f"task {task.name!r} missing ttft_limit_s, tbt_limit_s, "
					f"output_tokens or batch_size for effective TPS"
				)
		details: list[TaskTpsDetail] = []
		satisfying_tokens = 0
		max_instance_time_s = 0.0
		effective_tps = 0.0
		for task, (ttft_comm_s, tbt_comm_s, communication_time_s) in zip(
			tasks, comm_times, strict=True
		):
			if (
				math.isfinite(ttft_comm_s)
				and math.isfinite(tbt_comm_s)
				and math.isfinite(communication_time_s)
			):
				ttft_s, tbt_s = self._stage_end_to_end_times_s(
					task,
					ttft_comm_s,
					tbt_comm_s,
				)
				instance_time_s = self._end_to_end_time_s(
					task,
					communication_time_s,
					ttft_comm_s,
				)
			else:
				ttft_s = float("inf")
				tbt_s = float("inf")
				instance_time_s = float("inf")
			satisfies = (
				math.isfinite(ttft_s)
				and math.isfinite(tbt_s)
				and math.isfinite(instance_time_s)
				and ttft_s <= task.ttft_limit_s
				and tbt_s <= task.tbt_limit_s
			)
			tokens = task.batch_size * task.output_tokens if satisfies else 0
			task_effective_tps = (
				tokens / instance_time_s
				if tokens > 0
				and instance_time_s > 0.0
				and math.isfinite(instance_time_s)
				else 0.0
			)
			satisfying_tokens += tokens
			max_instance_time_s = max(max_instance_time_s, instance_time_s)
			effective_tps += task_effective_tps
			details.append(
				TaskTpsDetail(
					task_name=task.name,
					ttft_s=ttft_s,
					tbt_s=tbt_s,
					instance_time_s=instance_time_s,
					satisfies_limits=satisfies,
					tokens=tokens,
					effective_tps=task_effective_tps,
				)
			)
		if not details:
			return EffectiveTpsResult(0.0, 0, 0.0, ())
		return EffectiveTpsResult(
			effective_tps=effective_tps,
			satisfying_tokens=satisfying_tokens,
			max_instance_time_s=max_instance_time_s,
			task_details=tuple(details),
		)


def run_oxc_inter_frame_connection(topo: Topology) -> None:
	"""按 Topology.oxc 在 OXC 上贪心迭代建内部链并分摊带宽."""
	topo.oxc()


def run_uniform_inter_frame_connection(
	topo: Topology,
	*,
	max_links_per_pair: int | None = None,
	switch_oxc_ports: int | None = None,
) -> None:
	"""按 Topology.uniform 在框对连接数上限内贪心建内部链并分摊带宽."""
	topo.uniform(
		max_links_per_pair=max_links_per_pair,
		switch_oxc_ports=switch_oxc_ports,
	)


def _refine_port_shared_oxc(topo: Topology, initial: EffectiveTpsResult) -> tuple[EffectiveTpsResult, int]:
	from oxc_refinement import refine_circuits
	from port_scheduler import simulate

	tasks, workloads, capacities, link_gbps = topo._port_shared_inputs()
	demand = {
		_normalize_frame_pair(resource[1], resource[2])
		for workload in workloads for phase in workload.phases for flow in phase
		for resource, _ in flow.resources if resource[0] == "circuit"
	}

	def evaluate(counts: Mapping[tuple[int, int], int]) -> float:
		test_capacities = capacities.copy()
		for (a, b), count in counts.items():
			test_capacities[("circuit", a, b)] = count * link_gbps
			test_capacities[("circuit", b, a)] = count * link_gbps
		timings = simulate(workloads, test_capacities, topo.port_scheduling)
		return topo._effective_tps_from_comm_times(
			tasks, [(t.ttft_s, t.tbt_s, t.total_s) for t in timings]
		).effective_tps

	before = topo._snapshot_oxc_state()
	stage_end = topo.port_stage_end_s
	changes = refine_circuits(
		tuple(topo.iter_oxcs()), topo._count_inter_frame_links_by_pair(), demand,
		topo.switch_oxc_ports, evaluate, initial.effective_tps,
	)
	if changes:
		final = topo.compute_effective_tps()
		if final.effective_tps > initial.effective_tps:
			return final, changes
		topo._restore_oxc_state(before)
		topo.port_stage_end_s = stage_end
	return initial, 0


def select_oxc_inter_frame_connection(topo: Topology) -> tuple[Topology, EffectiveTpsResult]:
	"""用均匀布线保底，并按最终评分优化端口仿真的物理光路。"""
	# 复制已加载的计算时间与评估设置，隔离两次建链的物理连接和任务状态。
	uniform_topo = deepcopy(topo, {id(topo.run_output): None})
	run_oxc_inter_frame_connection(topo)
	greedy_result = topo.compute_effective_tps()
	run_uniform_inter_frame_connection(uniform_topo)
	uniform_result = uniform_topo.compute_effective_tps()
	use_uniform = uniform_result.effective_tps > greedy_result.effective_tps
	selected = uniform_topo if use_uniform else topo
	result = uniform_result if use_uniform else greedy_result
	selected.run_output = topo.run_output
	selected._write_run_output(f"OXC 贪心候选 TPS: {greedy_result.effective_tps:.12g}")
	selected._write_run_output(f"均匀保底候选 TPS: {uniform_result.effective_tps:.12g}")
	seed = "uniform" if use_uniform else "greedy"
	changes = 0
	if selected.communication_model == "port-shared":
		selected._write_run_output(f"OXC 初始方案: {seed}")
		result, changes = _refine_port_shared_oxc(selected, result)
		selected._write_run_output(f"OXC 优化后 TPS: {result.effective_tps:.12g} (光路调整次数={changes})")
	selected._write_run_output(f"OXC 方案选择: {'refined' if changes else seed}")
	return selected, result


_FRAME_HEADER_RE = re.compile(r"^\[框\s+(\d+)\]\s+switch_id=(\d+)\s+port_count=(\d+)")
_SWITCH_PORT_RE = re.compile(r"^\s*port\s+(\d+)\s+->\s+node_id=(\d+)\s+node_port=(\d+)")
_OXC_HEADER_RE = re.compile(
	r"^\[OXC\s+(\d+)\]\s+plane=(\d+)\s+lane=(\d+)\s+port_count=(\d+)"
)
_OXC_ATTACHMENT_RE = re.compile(
	r"^\s*oxc_port\s+(\d+)-(\d+)\s+\(frame=(\d+)\s+lane=(\d+)\)\s+->\s+"
	r"switch_id=(\d+)\s+switch_port=(\d+)-(\d+)"
)
_TOPOLOGY_LINKS_FILENAME_RE = re.compile(r"topology_links_frames(\d+)_cards(\d+)\.txt$")


def build_topology_from_builder(
	num_frames: int,
	*,
	cards_per_frame: int = 64,
	convergence_ratio: str | object = "1:1",
	output_path: Path | None = None,
) -> tuple[Topology, Path]:
	"""
	调用 topology_builder 生成 Topology,并将连接清单写入文件供查看.

	output_path 为 None 时使用 topology_links_frames{n}_cards{c}.txt 默认路径.
	"""
	from topology_builder import (
		build_plane_mesh_topology,
		topology_links_output_path,
		write_topology_links_to_file,
	)

	topo = build_plane_mesh_topology(
		num_frames,
		cards_per_frame=cards_per_frame,
		convergence_ratio=convergence_ratio,  # type: ignore[arg-type]
	)
	out_path = (
		output_path
		if output_path is not None
		else topology_links_output_path(num_frames, cards_per_frame=cards_per_frame)
	)
	write_topology_links_to_file(topo, out_path, cards_per_frame=cards_per_frame)
	return topo, out_path


def wire_switch_oxc_port_links(
	frames: Mapping[int, Frame], oxcs: Mapping[int, OXC]
) -> None:
	"""
	根据 OXC.port_switch_attachment 反向填充交换机 port_links 中 512-1023 口.

	交换机 port_links[switch_port] = ConnInfo(oxc_id, oxc_port),与 OXC 侧记录对应.
	"""
	switch_by_id: dict[int, Switch] = {
		frame.switches[0].switch_id: frame.switches[0] for frame in frames.values()
	}
	for oxc_id, oxc in oxcs.items():
		for oxc_port, conn in oxc.port_switch_attachment.items():
			sw = switch_by_id.get(conn.node_id)
			if sw is None:
				raise ValueError(
					f"OXC {oxc_id} port {oxc_port} references unknown switch_id "
					f"{conn.node_id}"
				)
			sw_port = conn.node_port
			desired = ConnInfo(node_id=oxc_id, node_port=oxc_port)
			existing = sw.port_links.get(sw_port)
			if existing is not None:
				if existing == desired:
					continue
				raise ValueError(
					f"switch {sw.switch_id} port {sw_port} already linked to "
					f"{existing}, cannot attach OXC {oxc_id} port {oxc_port}"
				)
			sw.port_links[sw_port] = desired


def _format_port_ranges(ports: list[int]) -> str:
	"""将升序端口列表格式化为 a 或 a-b 或 a-b,c-d."""
	if not ports:
		return ""
	sorted_ports = sorted(ports)
	parts: list[str] = []
	start = prev = sorted_ports[0]
	for port in sorted_ports[1:]:
		if port == prev + 1:
			prev = port
			continue
		parts.append(str(start) if start == prev else f"{start}-{prev}")
		start = prev = port
	parts.append(str(start) if start == prev else f"{start}-{prev}")
	return ",".join(parts)


def print_topology_connections(topo: Topology, *, file: object | None = None) -> None:
	"""打印 Topology 中交换机 port_links 与 OXC 对外端口连接."""
	import sys

	out = file if file is not None else sys.stdout
	card_port_end = topo.switch_ports_to_cards

	def writeln(text: str = "") -> None:
		print(text, file=out)

	writeln("=" * 72)
	writeln("交换机端口连接 (local_port -> 卡节点)")
	writeln("=" * 72)
	for frame_id in sorted(topo.frames):
		sw = topo.frames[frame_id].switches[0]
		writeln(
			f"[框 {frame_id}] switch_id={sw.switch_id} port_count={sw.port_count} "
			f"(card ports [0,{card_port_end}), oxc ports [{card_port_end},{sw.port_count}))"
		)
		for local_port, conn in sw.iter_links():
			if local_port >= card_port_end:
				continue
			writeln(
				f"  port {local_port:4d} -> node_id={conn.node_id} "
				f"node_port={conn.node_port}"
			)
		writeln(f"  (ports {card_port_end}-{sw.port_count - 1} 由 OXC 对接,见下文)")
		writeln()

	writeln("=" * 72)
	writeln("OXC 对外连接 (oxc_port -> switch_id:switch_port)")
	writeln("=" * 72)
	oxc_ids = sorted(topo.oxcs)
	oxc_id_min = oxc_ids[0] if oxc_ids else 0
	for oxc_id in oxc_ids:
		oxc = topo.oxcs[oxc_id]
		local = oxc_id - oxc_id_min
		plane = local // 8
		lane = local % 8
		writeln(
			f"[OXC {oxc_id}] plane={plane} lane={lane} "
			f"port_count={oxc.port_count} attachments={len(oxc.port_switch_attachment)}"
		)
		by_frame: dict[int, list[tuple[int, int, int]]] = {}
		for oxc_port, conn in oxc.port_switch_attachment.items():
			frame_id = oxc.switch_id_to_frame.get(conn.node_id)
			if frame_id is None:
				continue
			by_frame.setdefault(frame_id, []).append(
				(oxc_port, conn.node_id, conn.node_port)
			)
		for frame_id in sorted(by_frame):
			items = by_frame[frame_id]
			switch_id = items[0][1]
			oxc_ports = [item[0] for item in items]
			switch_ports = [item[2] for item in items]
			writeln(
				f"  oxc_port {_format_port_ranges(oxc_ports)} (frame={frame_id} lane={lane}) "
				f"-> switch_id={switch_id} switch_port={_format_port_ranges(switch_ports)} "
				f"(frame_id={frame_id})"
			)
		writeln()


def format_task_bandwidth_allocation_lines(task: InferenceTask) -> list[str]:
	"""单任务最终带宽:按 TTFT/TBT 阶段、有序池对、框→框边输出."""
	lines: list[str] = [f"  task {task.name!r}:"]
	for phase_name, pool_pairs in (
			("TTFT", TTFT_STAGE_POOL_PAIRS),
			("TBT", TBT_STAGE_POOL_PAIRS),
	):
		phase_lines: list[str] = []
		for pool_od in pool_pairs:
			inner = task.bandwidth_by_ordered_pool_pair.get(pool_od, {})
			positive = sorted(
				((fa, fb), bw) for (fa, fb), bw in inner.items() if float(bw) > 0.0
			)
			if not positive:
				continue
			stage_total = sum(bw for _, bw in positive)
			phase_lines.append(f"    stage {pool_od}: total={stage_total:.6g}")
			for (fa, fb), bw in positive:
				phase_lines.append(f"      frame {fa} -> {fb}: {bw:.6g}")
		if phase_lines:
			lines.append(f"    {phase_name}:")
			lines.extend(phase_lines)
	return lines


def print_inference_task_summary(
	task: InferenceTask, task_cfg: Mapping[str, object]
) -> None:
	"""打印任务实例与数据量计算摘要,便于核对配置."""
	model_cfg = task_cfg["data_volume"]["model"]  # type: ignore[index]
	if not isinstance(model_cfg, Mapping):
		raise ValueError("task entry: 'data_volume.model' must be an object")

	L = int(model_cfg["L"])  # type: ignore[arg-type]
	num_kv_heads = int(model_cfg["num_kv_heads"])  # type: ignore[arg-type]
	d_head = int(model_cfg["d_head"])  # type: ignore[arg-type]
	torch_dbytes = _parse_torch_dbytes(str(model_cfg["torch_dbytes"]))

	kv_bytes = kv_cache_bytes_per_token(L, num_kv_heads, d_head, torch_dbytes)
	kv_gb = kv_bytes * 8 / 10 ** 9
	ttft, tbt = task.compute_ttft_tbt(task.bandwidth_by_ordered_pool_pair)

	print(f"=== task {task.name!r} ===")
	print(
		f"  limits: ttft_limit_s={task.ttft_limit_s}, "
		f"tbt_limit_s={task.tbt_limit_s}"
	)
	print(
		f"  tokens: input={task.input_tokens}, output={task.output_tokens}, "
		f"batch_size={task.batch_size}"
	)
	print(
		f"  model: L={L}, num_kv_heads={num_kv_heads}, d_head={d_head}, "
		f"torch_dbytes={torch_dbytes.name}"
	)
	print(f"  kv_cache: {kv_bytes} B/token, {kv_gb:.6g} Gb/token")
	print(
		f"  stage data volume: ttft={task.ttft_data_volume:.6g} Gb, "
		f"tbt={task.tbt_data_volume:.6g} Gb, ep={task.ep_data_volume:.6g} Gb"
	)
	print(f"  placements: {task.placement_map()}")
	print(
		f"  initial latency (zero link bw): "
		f"ttft={ttft.total_s():.6g}s {ttft}, "
		f"tbt={tbt.total_s(task.model_layers):.6g}s {tbt} "
		f"(model_layers={task.model_layers})"
	)
	print("  data_volume_by_ordered_pool_pair:")
	for pool_od in sorted(task.data_volume_by_ordered_pool_pair):
		inner = task.data_volume_by_ordered_pool_pair[pool_od]
		if not inner:
			continue
		total = sum(inner.values())
		print(f"    {pool_od}: total={total:.6g} Gb")
		for (fa, fb), dv in sorted(inner.items()):
			print(f"      ({fa} -> {fb}): {dv:.6g} Gb")


def write_clos_compute_times(
	topo: Topology,
	*,
	source_case: str,
	clos_baseline: str,
	t_mode: str,
	output_path: Path | None = None,
) -> Path:
	"""
	按 Clos 通信时延反推 TTFT/TBT 计算时间并写入 JSON。

	port-shared 使用评估时的布放、端口调度与当前转发补偿。
	原有的带宽分配模式仍按固定标定补偿计算。
	TTFT 计算时间按单次 TTFT 反推;TBT 计算时间按全部 decode 通信时间
	反推后均摊到 output_tokens-1 次 TBT.
	每个实例保留自身反标的计算时间，标定时的 SLO 判断单独记录。
	"""
	if not 0.0 < ALPHA_TTFT <= 1.0 or not 0.0 < ALPHA_TBT <= 1.0:
		raise ValueError(
			"ALPHA_TTFT and ALPHA_TBT must be in (0, 1], got "
			f"{ALPHA_TTFT}, {ALPHA_TBT}"
		)
	if output_path is None:
		output_path = resolve_compute_time_output_path(source_case, t_mode)
	port_shared = topo.communication_model == "port-shared"
	calibration_delay_ns = COMPUTE_CALIBRATION_DELAY_NS
	calibration_topology = None
	if port_shared:
		if not topo.is_clos_source_run or topo.has_fixed_compute_times or t_mode != "actual":
			raise ValueError("port-shared calibration requires a fresh Clos topology in actual mode")
		calibration_delay_ns = round(stage_forward_delay_s() * 1e9, 12)
		tasks, timings, link_gbps = topo._port_shared_communication()
		comm_times = [(timing.ttft_s, timing.tbt_s, timing.total_s) for timing in timings]
		port_gcd = math.gcd(topo.switch_ports_to_cards, topo.switch_oxc_ports)
		downlink_part = topo.switch_ports_to_cards // port_gcd
		uplink_part = topo.switch_oxc_ports // port_gcd
		calibration_topology = {
			"kind": "clos",
			"communication_model": topo.communication_model,
			"num_frames": len(topo.frames),
			"cards_per_frame": tasks[0].cards_per_frame,
			"convergence_ratio": f"{downlink_part}:{uplink_part}",
			"downlink_ports_per_frame": topo.switch_ports_to_cards,
			"uplink_ports_per_frame": topo.switch_oxc_ports,
			"link_effective_gbps": link_gbps,
			"port_scheduling": topo.port_scheduling,
			"include_local_traffic": topo.port_include_local,
			"local_forward_delay_ns": topo.port_local_delay_s * 1e9,
		}
	else:
		tasks = tuple(topo.iter_tasks())
		comm_times = []
		with using_stage_forward_delay_s(calibration_delay_ns * 1e-9):
			for task in tasks:
				ttft, tbt = task.compute_ttft_tbt(task.bandwidth_by_ordered_pool_pair)
				comm_times.append((
					ttft.total_s(), tbt.total_s(task.model_layers), task.instance_time_s(ttft, tbt),
				))
	derived: list[ClosComputeTimeDerivation] = []
	for task, (ttft_comm_s, tbt_comm_s, communication_time_s) in zip(
		tasks, comm_times, strict=True
	):
		if communication_time_s <= 0.0 or not math.isfinite(communication_time_s):
			raise ValueError(
				f"task {task.name!r} has invalid Clos communication time "
				f"{communication_time_s!r}"
			)
		ttft_compute_time_s = (
			ttft_comm_s / ALPHA_TTFT - ttft_comm_s
		)
		decode_steps = task.decode_steps()
		tbt_total_comm_s = communication_time_s - ttft_comm_s
		if abs(tbt_total_comm_s) <= BANDWIDTH_EPS:
			tbt_total_comm_s = 0.0
		if tbt_total_comm_s < 0.0:
			raise ValueError(
				f"task {task.name!r} has negative total TBT communication time "
				f"{tbt_total_comm_s!r}"
			)
		tbt_total_compute_time_s = (
			tbt_total_comm_s / ALPHA_TBT - tbt_total_comm_s
		)
		tbt_compute_time_s = (
			tbt_total_compute_time_s / decode_steps
			if decode_steps > 0
			else 0.0
		)
		total_compute_time_s = (
			ttft_compute_time_s + tbt_total_compute_time_s
		)
		if total_compute_time_s < 0.0 or not math.isfinite(
			total_compute_time_s
		):
			raise ValueError(
				f"task {task.name!r} has invalid derived compute time "
				f"{total_compute_time_s!r}"
			)
		if port_shared:
			ttft_end_to_end_s = ttft_comm_s + ttft_compute_time_s
			tbt_end_to_end_s = tbt_comm_s + tbt_compute_time_s
		else:
			ttft_end_to_end_s, tbt_end_to_end_s = topo._stage_end_to_end_times_s(
				task,
				ttft_comm_s,
				tbt_comm_s,
			)
		satisfies = task._satisfies_slo_seconds(
			ttft_end_to_end_s,
			tbt_end_to_end_s,
		)
		derived.append(
			ClosComputeTimeDerivation(
				task=task,
				communication_time_s=communication_time_s,
				ttft_comm_s=ttft_comm_s,
				tbt_comm_s=tbt_comm_s,
				ttft_compute_time_s=ttft_compute_time_s,
				tbt_compute_time_s=tbt_compute_time_s,
				total_compute_time_s=total_compute_time_s,
				satisfies_slo=satisfies,
				ttft_end_to_end_s=ttft_end_to_end_s,
				tbt_end_to_end_s=tbt_end_to_end_s,
			)
		)

	task_payload: dict[str, dict[str, float | bool]] = {}
	for entry in derived:
		ttft_compute_time_s = entry.ttft_compute_time_s
		tbt_compute_time_s = entry.tbt_compute_time_s
		entry.task.ttft_compute_time_s = ttft_compute_time_s
		entry.task.tbt_compute_time_s = tbt_compute_time_s
		task_payload[entry.task.name] = {
			"communication_time_s": entry.communication_time_s,
			"ttft_comm_s": entry.ttft_comm_s,
			"tbt_comm_s": entry.tbt_comm_s,
			"calibration_satisfies_slo": entry.satisfies_slo,
			"ttft_compute_time_s": ttft_compute_time_s,
			"tbt_compute_time_s": tbt_compute_time_s,
			"total_compute_time_s": (
				ttft_compute_time_s
				+ tbt_compute_time_s * entry.task.decode_steps()
			),
		}

	payload = {
		"schema_version": 2,
		"alpha_ttft": ALPHA_TTFT,
		"alpha_tbt": ALPHA_TBT,
		"data_volume_scheme": derived[0].task.data_volume_scheme,
		"source_case": source_case,
		"source_baseline": clos_baseline,
		"t_mode": t_mode,
		"stage_forward_delay_ns": calibration_delay_ns,
		"tasks": task_payload,
	}
	if calibration_topology is not None:
		payload["calibration_topology"] = calibration_topology
	output_path.write_text(
		json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
		encoding="utf-8",
	)
	return output_path


def load_compute_times(
	topo: Topology,
	*,
	source_case: str,
	input_path: Path,
	t_mode: str,
	expected_calibration_delay_ns: float = COMPUTE_CALIBRATION_DELAY_NS,
) -> float:
	"""读取并绑定按预期补偿标定的同名实例计算时间，返回标定补偿。"""
	if not input_path.is_file():
		raise FileNotFoundError(
			f"Clos compute-time file not found: {input_path}. Run "
			f"'python algorithm.py --task-name {source_case} --mode oxc "
			f"--t-mode {t_mode}' first."
		)
	payload = json.loads(input_path.read_text(encoding="utf-8"))
	if not isinstance(payload, Mapping):
		raise ValueError(f"compute-time file must contain an object: {input_path}")
	if payload.get("schema_version") != 2:
		raise ValueError(
			f"unsupported compute-time schema_version in {input_path}: "
			f"{payload.get('schema_version')!r}"
		)
	if payload.get("source_case") != source_case:
		raise ValueError(
			f"compute-time source_case mismatch in {input_path}: "
			f"expected {source_case!r}, got {payload.get('source_case')!r}"
		)
	try:
		file_alpha_ttft = float(payload["alpha_ttft"])
		file_alpha_tbt = float(payload["alpha_tbt"])
	except (KeyError, TypeError, ValueError) as exc:
		raise ValueError(
			f"invalid TTFT/TBT alpha in compute-time file: {input_path}"
		) from exc
	if not math.isclose(
		file_alpha_ttft, ALPHA_TTFT, rel_tol=0.0, abs_tol=1e-12
	):
		raise ValueError(
			f"compute-time TTFT alpha mismatch in {input_path}: "
			f"expected {ALPHA_TTFT}, got {file_alpha_ttft}"
		)
	if not math.isclose(
		file_alpha_tbt, ALPHA_TBT, rel_tol=0.0, abs_tol=1e-12
	):
		raise ValueError(
			f"compute-time TBT alpha mismatch in {input_path}: "
			f"expected {ALPHA_TBT}, got {file_alpha_tbt}"
		)
	if payload.get("t_mode") != t_mode:
		raise ValueError(
			f"compute-time t_mode mismatch in {input_path}: "
			f"expected {t_mode!r}, got {payload.get('t_mode')!r}"
		)
	task_payload = payload.get("tasks")
	if not isinstance(task_payload, Mapping):
		raise ValueError(f"missing tasks object in compute-time file: {input_path}")

	expected_names = {task.name for task in topo.iter_tasks()}
	actual_names = {str(name) for name in task_payload}
	if actual_names != expected_names:
		raise ValueError(
			f"compute-time task names mismatch in {input_path}: "
			f"expected {sorted(expected_names)}, got {sorted(actual_names)}"
		)
	expected_schemes = {
		task.data_volume_scheme for task in topo.iter_tasks()
	}
	if len(expected_schemes) != 1 or payload.get(
		"data_volume_scheme"
	) not in expected_schemes:
		raise ValueError(
			f"compute-time data_volume_scheme mismatch in {input_path}: "
			f"expected {sorted(expected_schemes)}, got "
			f"{payload.get('data_volume_scheme')!r}"
		)
	baseline_delay_ns = payload.get("stage_forward_delay_ns")
	if not isinstance(baseline_delay_ns, (int, float)) or not math.isclose(
		baseline_delay_ns, expected_calibration_delay_ns, rel_tol=0.0, abs_tol=1e-6
	):
		raise ValueError(
			f"compute-time calibration delay mismatch in {input_path}: "
			f"expected {expected_calibration_delay_ns:g} ns, got {baseline_delay_ns!r}. "
			f"Regenerate from Clos using the intended topology and delay."
		)
	staged_compute_times: list[tuple[InferenceTask, float, float]] = []
	for task in topo.iter_tasks():
		entry = task_payload.get(task.name)
		if not isinstance(entry, Mapping):
			raise ValueError(
				f"invalid compute-time entry for task {task.name!r} in {input_path}"
			)
		try:
			ttft_compute_time_s = float(entry["ttft_compute_time_s"])
			tbt_compute_time_s = float(entry["tbt_compute_time_s"])
		except (KeyError, TypeError, ValueError) as exc:
			raise ValueError(
				f"invalid staged compute time for task {task.name!r} "
				f"in {input_path}"
			) from exc
		if (
			ttft_compute_time_s < 0.0
			or tbt_compute_time_s < 0.0
			or not math.isfinite(ttft_compute_time_s)
			or not math.isfinite(tbt_compute_time_s)
		):
			raise ValueError(
				f"task {task.name!r} has invalid staged compute times "
				f"{ttft_compute_time_s!r}, {tbt_compute_time_s!r} "
				f"in {input_path}"
			)
		staged_compute_times.append((task, ttft_compute_time_s, tbt_compute_time_s))
	for task, ttft_compute_time_s, tbt_compute_time_s in staged_compute_times:
		task.ttft_compute_time_s = ttft_compute_time_s
		task.tbt_compute_time_s = tbt_compute_time_s
	topo.has_fixed_compute_times = True
	return float(baseline_delay_ns)


def default_evaluation_forward_delay_ns(is_clos: bool) -> float:
	return COMPUTE_CALIBRATION_DELAY_NS + (CLOS_EXTRA_FORWARD_DELAY_NS if is_clos else 0.0)


def run_task_suite(
	task_name: str,
	*,
	mode: str,
	t_mode: str,
	clos_baseline: str = "clos",
	profile: bool = False,
	data_volume_scheme: str = DEFAULT_DATA_VOLUME_SCHEME,
	compute_time_case: str | None = None,
	write_compute_time: bool = True,
	communication_model: str = "legacy",
	port_scheduling: str = "ttft-priority",
	port_include_local: bool = False,
	port_local_delay_s: float = 120e-9,
) -> Path:
	"""读取单个用例目录配置,建拓扑、跑框间建链并写入该目录下的输出文件."""
	from contextlib import nullcontext

	from perf_profile import format_case_summary_lines, get_session

	task_dir = resolve_task_dir(task_name)
	output_path = resolve_algorithm_output_path(task_name, mode, t_mode)
	config_path = resolve_task_config_path(task_name)
	if not config_path.is_file():
		raise FileNotFoundError(
			f"config file not found: {config_path} "
			f"(expected {task_name}/task_config.json under {TEST_CASES_DIR})"
		)
	config = load_task_config(config_path)

	perf_session = get_session()
	with AlgorithmRunOutput(output_path) as run_output:
		with perf_session.case(task_name) if profile else nullcontext():
			topo, topology_path, num_frames, cards_per_frame = (
				build_topology_from_task_config(
					config,
					output_dir=task_dir,
				)
			)
			topo.run_output = run_output  # 这是浅拷贝，两个变量指向同一个 AlgorithmRunOutput 对象，也就是说它们最终写入同一个文件

			run_output.write_line(f"拓扑已生成并写入: {topology_path.resolve()}")
			run_output.write_line(f"数据量方案: {data_volume_scheme}")
			run_output.write_line(f"阶段转发补偿: {stage_forward_delay_s() * 1e9:g} ns")

			for entry in iter_task_entries(config):
				task = build_task_from_entry(
					entry,
					cards_per_frame=cards_per_frame,
					data_volume_scheme=data_volume_scheme,
				)
				topo.add_task(task)
			clos_case = _parse_clos_case_name(task_name)
			is_clos_source_run = clos_case is not None and mode == "oxc"
			calibrating = is_clos_source_run and compute_time_case is None and write_compute_time
			topo.is_clos_source_run = is_clos_source_run
			topo.communication_model = communication_model
			topo.port_scheduling = port_scheduling
			topo.port_include_local = port_include_local
			topo.port_local_delay_s = port_local_delay_s
			if communication_model == "port-shared":
				if compute_time_case is None or t_mode != "actual":
					raise ValueError("port-shared requires --compute-time-case and --t-mode actual")
				run_output.write_line(
					f"通信模型: port-shared; scheduling={port_scheduling}; "
					f"local_traffic={'include' if port_include_local else 'ignore'}; "
					f"local_delay_ns={port_local_delay_s * 1e9:g}"
				)
			if compute_time_case is not None or not is_clos_source_run:
				if compute_time_case is not None:
					compute_source_case = compute_time_case
					compute_time_path = resolve_compute_time_output_path(
						compute_time_case,
						t_mode,
					)
				else:
					compute_source_case, compute_time_path = (
						resolve_clos_compute_time_source(
							task_name,
							clos_baseline,
							t_mode,
						)
					)
				baseline_delay_ns = load_compute_times(
					topo,
					source_case=compute_source_case,
					input_path=compute_time_path,
					t_mode=t_mode,
				)
				run_output.write_line(
					f"计算时间来源: {compute_time_path.resolve()} "
					f"(requested_baseline={clos_baseline})"
				)
				run_output.write_line(f"计算时间标定转发补偿: {baseline_delay_ns:g} ns")
			topo.instance_time_mode = (
				InstanceTimeMode.LIMIT if t_mode == "limit" else InstanceTimeMode.ACTUAL
			)
			run_output.write_line(
				f"=== inter-frame: {mode} "
				f"(task={task_name}, frames={num_frames}, "
				f"cards_per_frame={cards_per_frame}, t_mode={t_mode}) ==="
			)
			tps_result = None
			if communication_model == "port-shared" and is_clos_source_run:
				run_output.write_line("Clos: 每框独立收发预算,核心按无阻塞;不使用 OXC 配额分摊")
			elif calibrating:
				run_output.write_line(
					f"Clos 标定带宽搜索补偿: {COMPUTE_CALIBRATION_DELAY_NS:g} ns"
				)
				with using_stage_forward_delay_s(COMPUTE_CALIBRATION_DELAY_NS * 1e-9):
					run_oxc_inter_frame_connection(topo)
			elif mode == "oxc" and not is_clos_source_run:
				topo, tps_result = select_oxc_inter_frame_connection(topo)
			elif mode == "oxc":
				run_oxc_inter_frame_connection(topo)
			else:
				run_uniform_inter_frame_connection(topo)
			if calibrating:
				if clos_case is None:
					raise RuntimeError(
						f"failed to parse Clos source case {task_name!r}"
					)
				_, source_baseline, _ = clos_case
				compute_time_path = write_clos_compute_times(
					topo,
					source_case=task_name,
					clos_baseline=source_baseline,
					t_mode=t_mode,
				)
				if compute_time_path is not None:
					topo.has_fixed_compute_times = True
					run_output.write_line(
						f"计算时间标定转发补偿: {COMPUTE_CALIBRATION_DELAY_NS:g} ns"
					)
					run_output.write_line(
						f"计算时间已写入: {compute_time_path.resolve()}"
					)
			n_links = sum(
				sum(1 for _ in oxc.iter_internal_links()) for oxc in topo.iter_oxcs()
			)
			run_output.write_line(f"OXC 内部物理连接总数: {n_links}")
			links_by_pair = topo._count_inter_frame_links_by_pair()
			frame_ids = sorted(topo.frames)
			for line in format_frame_link_count_matrix(
				frame_ids, links_by_pair
			).splitlines():
				run_output.write_line(line)

			if tps_result is None:
				tps_result = topo.compute_effective_tps()
			run_output.write_line(
				f"有效 TPS: {tps_result.effective_tps:.6g} "
				f"(satisfying_tokens={tps_result.satisfying_tokens}, "
				f"max_instance_time_s={tps_result.max_instance_time_s:.6g})"
			)
			for detail in tps_result.task_details:
				run_output.write_line(
					f"  task {detail.task_name!r}: ttft={detail.ttft_s:.6g}s, "
					f"tbt={detail.tbt_s:.6g}s, instance_time={detail.instance_time_s:.6g}s, "
					f"satisfies={detail.satisfies_limits}, tokens={detail.tokens}, "
					f"effective_tps={detail.effective_tps:.6g}"
				)
				if communication_model == "port-shared":
					ends = topo.port_stage_end_s[detail.task_name]
					run_output.write_line(
						"    port_stage_end_s (通信窗口累计完成时刻): "
						+ ", ".join(f"{name}={value:.9g}" for name, value in zip(("kp", "pa", "ka", "fa"), ends))
					)
					continue
				task = topo.task_at(detail.task_name)
				if task is None:
					continue
				ttft, tbt = task.compute_ttft_tbt(
					task.bandwidth_by_ordered_pool_pair
				)
				run_output.write_line(
					f"    stage_time: kp={ttft.kp_s:.6g}s, pa={ttft.pa_s:.6g}s, "
					f"ka={(ttft.ka_s + tbt.ka_s):.6g}s, af={tbt.af_s:.6g}s, "
					f"fa={tbt.fa_s:.6g}s"
				)
			if communication_model == "legacy":
				run_output.write_line(
					"=== final bandwidth allocation by task / stage / pool pair ==="
				)
				for task in topo.iter_tasks():
					for line in format_task_bandwidth_allocation_lines(task):
						run_output.write_line(line)

		run_output.write_line(f"算法输出文件: {output_path.resolve()}")
		if profile and perf_session.case_records:
			record = perf_session.case_records[-1]
			if record.task_name == task_name:
				for line in format_case_summary_lines(record):
					run_output.write_line(line)
	return output_path


def main() -> None:
	import argparse

	parser = argparse.ArgumentParser(description="SDT 推理池化:拓扑与框间建链")
	parser.add_argument(
		"--task-name",
		required=True,
		metavar="NAME[,NAME...]",
		help=(
			"用例目录名(必填),多个用逗号分隔."
			"括号内为一组,例如 a,b,(c,d),组内共用 TBT SLO 最小的 "
			"Clos 用例的计算时间.PowerShell 下给整段参数加引号"
		),
	)
	parser.add_argument(
		"--mode",
		choices=("oxc", "uniform"),
		default="uniform",
		help="框间建链策略: oxc 贪心迭代, uniform 每框对连接数有上限",
	)
	parser.add_argument(
		"--t-mode",
		choices=("actual", "limit"),
		default="actual",
		help=(
			"实例时间 t: actual 用实时 TTFT/TBT; "
			"limit 用全实例 ttft_limit+tbt_limit*(output_tokens-1) 的最大值"
		),
	)
	parser.add_argument(
		"--clos-baseline",
		type=_parse_clos_baseline,
		default="clos",
		metavar="CLOS",
		help=(
			"计算时间来源: clos / clos2 / clos3 / ...;"
			"指定 ClosN 用例不存在时回退到 clos"
		),
	)
	parser.add_argument(
		"--compute-time-case",
		metavar="CASE",
		help=(
			"所有用例（含 Clos）读取 CASE 已生成的计算时间文件,"
			"建链和评估使用同一份计算时间,本次运行不重新标定。"
		),
	)
	parser.add_argument(
		"--data-volume-scheme",
		choices=DATA_VOLUME_SCHEME_CHOICES,
		default=DEFAULT_DATA_VOLUME_SCHEME,
		help=(
			"传输方式: legacy 保持原比例; scheme1 无 KA; "
			"scheme2 的 KA 计入 TBT; scheme3 与 scheme2 同数据量但 KA 计入 TTFT"
		),
	)
	parser.add_argument("--communication-model", choices=("legacy", "port-shared"), default="legacy",
		help="port-shared 按物理端口事件重放;需 --compute-time-case 冻结计算时间")
	parser.add_argument("--port-scheduling", choices=("ttft-priority", "fair"), default="ttft-priority",
		help="端口调度: TTFT 门限更小的任务优先,或全部任务按流量比例共享")
	parser.add_argument("--port-local-traffic", choices=("ignore", "include"), default="ignore",
		help="ignore 复现原框间流量口径;include 同时建模同框流量及端侧争用")
	parser.add_argument("--local-forward-delay-ns", type=float, default=120.0)
	parser.add_argument(
		"--profile",
		action="store_true",
		help="采集各用例 wall clock 与 Topology 热点函数耗时,写入对应用例输出文件末尾",
	)
	parser.add_argument(
		"--stage-forward-delay-ns",
		type=float,
		help=(
			f"跨框通信转发总补偿，默认 Clos {default_evaluation_forward_delay_ns(True):g} ns、"
			f"OXC/Uniform {default_evaluation_forward_delay_ns(False):g} ns；"
			f"Clos 带宽搜索和计算时间反标均使用 {COMPUTE_CALIBRATION_DELAY_NS:g} ns"
		),
	)
	args = parser.parse_args()
	if args.communication_model == "port-shared" and (args.compute_time_case is None or args.t_mode != "actual"):
		parser.error("port-shared requires --compute-time-case and --t-mode actual")
	if not math.isfinite(args.local_forward_delay_ns) or args.local_forward_delay_ns < 0:
		parser.error("--local-forward-delay-ns must be finite and nonnegative")
	if args.stage_forward_delay_ns is not None and (
		not math.isfinite(args.stage_forward_delay_ns) or args.stage_forward_delay_ns < 0
	):
		parser.error("--stage-forward-delay-ns must be finite and nonnegative")

	profile = args.profile
	if profile:
		from perf_profile import get_session, instrument_topology

		instrument_topology(Topology)
		get_session().enable()

	runs = plan_task_suite_runs(
		parse_task_name_groups(args.task_name),
		args.clos_baseline,
		compute_time_case=args.compute_time_case,
	)
	for run in runs:
		delay_ns = args.stage_forward_delay_ns
		if delay_ns is None:
			is_clos = args.mode == "oxc" and _parse_clos_case_name(run.task_name) is not None
			delay_ns = default_evaluation_forward_delay_ns(is_clos)
		with using_stage_forward_delay_s(delay_ns * 1e-9):
			run_task_suite(
				run.task_name,
				mode=args.mode,
				t_mode=args.t_mode,
				clos_baseline=args.clos_baseline,
				profile=profile,
				data_volume_scheme=args.data_volume_scheme,
				compute_time_case=run.compute_time_case,
				write_compute_time=run.write_compute_time,
				communication_model=args.communication_model,
				port_scheduling=args.port_scheduling,
				port_include_local=args.port_local_traffic == "include",
				port_local_delay_s=args.local_forward_delay_ns * 1e-9,
			)


if __name__ == "__main__":
	main()
