"""
推理任务与池布放.

约定:框号 = 节点号 // cards_per_frame(默认 64);TTFT / TBT 单位为秒.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Collection, Iterable, Mapping, Sequence

# sigmoid 标定:y = 1/ln((1-a)/a),默认 a=0.1
DEFAULT_LOGIT_A: float = 0.1
DEFAULT_LOGIT_DENOM_SCALE: float = 0.08
DEFAULT_FRAME_NODE_MODULUS: int = 64  # 默认 cards_per_frame,兼容旧引用.
DEFAULT_SLO_T_DEGRADATION_FACTOR: float = 1.0
STAGE_FORWARD_DELAY_S: float = 120 * 1 * 1e-9

def set_stage_forward_delay_s(delay_s: float) -> None:
	global STAGE_FORWARD_DELAY_S
	if delay_s < 0 or not math.isfinite(delay_s):
		raise ValueError("delay_s must be finite")
	STAGE_FORWARD_DELAY_S = delay_s

def stage_forward_delay_s() -> float:
	return STAGE_FORWARD_DELAY_S

@contextmanager
def using_stage_forward_delay_s(delay_s: float):
	previous = stage_forward_delay_s()
	set_stage_forward_delay_s(delay_s)
	try:
		yield
	finally:
		set_stage_forward_delay_s(previous)

class InstanceTimeMode(Enum):
	"""实例时间 t 的计算模式."""

	ACTUAL = "actual"
	LIMIT = "limit"


def limit_instance_time_s(task: InferenceTask) -> float:
	"""单实例门限时间: ttft_limit_s + tbt_limit_s * (output_tokens - 1)."""
	if task.ttft_limit_s is None or task.tbt_limit_s is None:
		raise ValueError("ttft_limit_s and tbt_limit_s must be set")
	if task.output_tokens is None:
		raise ValueError("output_tokens must be set")
	decode_steps = max(0, task.output_tokens - 1)
	return task.ttft_limit_s + task.tbt_limit_s * decode_steps


def max_limit_instance_time_s(tasks: Iterable[InferenceTask]) -> float:
	"""全部实例 limit_instance_time_s 的最大值;无任务时返回 0."""
	max_t = 0.0
	for task in tasks:
		max_t = max(max_t, limit_instance_time_s(task))
	return max_t


class PoolKind:
	"""常用池标识;新业务池可在此加常量,或直接传任意字符串作为 pool_id."""

	P = "P"
	K = "K"
	A = "A"
	F = "F"


@dataclass(frozen=True)
class StageDataVolumeRatios:
	"""单套阶段数据量比例;PK 仅供打流使用,不参与算法时延."""

	kp: float
	pk: float
	pa: float
	ka: float
	ka_in_ttft: bool = False


DEFAULT_DATA_VOLUME_SCHEME = "legacy"
_SCHEME2_RATIOS = dict(
	kp=0.9 * 0.04,
	pk=0.1 * 0.04,
	pa=0.1 + 0.9 * 0.96,
	ka=0.04 * 0.9,
)
STAGE_DATA_VOLUME_SCHEMES: dict[str, StageDataVolumeRatios] = {
	"legacy": StageDataVolumeRatios(kp=0.9, pk=1.0, pa=0.94, ka=0.06),
	"scheme1": StageDataVolumeRatios(
		kp=0.9 * 0.04,
		pk=0.1 * 0.04,
		pa=1.0,
		ka=0.0,
	),
	"scheme2": StageDataVolumeRatios(**_SCHEME2_RATIOS),
	"scheme3": StageDataVolumeRatios(**_SCHEME2_RATIOS, ka_in_ttft=True),
}
DATA_VOLUME_SCHEME_CHOICES: tuple[str, ...] = tuple(STAGE_DATA_VOLUME_SCHEMES)


def get_stage_data_volume_ratios(
	data_volume_scheme: str,
) -> StageDataVolumeRatios:
	"""按名称取得阶段数据量方案."""
	try:
		return STAGE_DATA_VOLUME_SCHEMES[data_volume_scheme]
	except KeyError as exc:
		raise ValueError(
			f"unknown data volume scheme {data_volume_scheme!r}; "
			f"expected one of {DATA_VOLUME_SCHEME_CHOICES}"
		) from exc


def scheme_places_ka_in_ttft(data_volume_scheme: str) -> bool:
	"""KA 是否计入 TTFT;否则计入 TBT."""
	return get_stage_data_volume_ratios(data_volume_scheme).ka_in_ttft


def stage_data_volume_ratio(
	pool_od: tuple[str, str],
	*,
	data_volume_scheme: str = DEFAULT_DATA_VOLUME_SCHEME,
) -> float:
	"""取得有序池对的比例;PK 可供打流脚本查询."""
	ratios = get_stage_data_volume_ratios(data_volume_scheme)
	if pool_od == (PoolKind.K, PoolKind.P):
		return ratios.kp
	if pool_od == (PoolKind.P, PoolKind.K):
		return ratios.pk
	if pool_od == (PoolKind.P, PoolKind.A):
		return ratios.pa
	if pool_od == (PoolKind.K, PoolKind.A):
		return ratios.ka
	if pool_od == (PoolKind.A, PoolKind.F):
		return 0.0
	if pool_od == (PoolKind.F, PoolKind.A):
		return 1.0
	raise KeyError(f"unknown ordered pool pair {pool_od!r}")


# 算法忽略 P→K;该方向只保留在 STAGE_DATA_VOLUME_SCHEMES 中供打流使用.
TTFT_STAGE_POOL_PAIRS: tuple[tuple[str, str], ...] = (
	(PoolKind.K, PoolKind.P),
	(PoolKind.P, PoolKind.A),
)
TBT_STAGE_POOL_PAIRS: tuple[tuple[str, str], ...] = (
	(PoolKind.K, PoolKind.A),
	(PoolKind.A, PoolKind.F),
	(PoolKind.F, PoolKind.A),
)

# TBT 阶段中基准数据量来自 EP 集合通信(非 tbt_data_volume)
TBT_EP_STAGE_POOL_PAIRS: frozenset[tuple[str, str]] = frozenset(
	{(PoolKind.F, PoolKind.A)}
)

DEFAULT_ALLOWED_ORDERED_CONN_POOL_PAIRS: frozenset[tuple[str, str]] = frozenset(
	(*TTFT_STAGE_POOL_PAIRS, *TBT_STAGE_POOL_PAIRS)
)


def _stage_data_volume_for_pool_pair(
	pool_od: tuple[str, str],
	*,
	ttft_data_volume: float,
	tbt_data_volume: float,
	ep_data_volume: float = 0.0,
	data_volume_scheme: str = DEFAULT_DATA_VOLUME_SCHEME,
) -> float:
	"""按阶段取基准数据量 × 该有序池对的比例."""
	ratio = stage_data_volume_ratio(
		pool_od,
		data_volume_scheme=data_volume_scheme,
	)
	if pool_od in TTFT_STAGE_POOL_PAIRS:
		return ttft_data_volume * ratio
	if pool_od in TBT_EP_STAGE_POOL_PAIRS:
		return ep_data_volume * ratio
	if pool_od in TBT_STAGE_POOL_PAIRS:
		return tbt_data_volume * ratio
	raise KeyError(f"unknown ordered pool pair {pool_od!r}")


def logit_scale_y(a: float = DEFAULT_LOGIT_A) -> float:
	"""$y = \\dfrac{1}{\\ln\\!\\left(\\dfrac{1-a}{a}\\right)}$,要求 $0 < a < 1$."""
	if not 0.0 < a < 1.0:
		raise ValueError(f"a must be in (0, 1), got {a}")
	ratio = (1.0 - a) / a
	if ratio <= 0.0:
		raise ValueError(f"(1-a)/a must be positive, got {ratio}")
	return 1.0 / math.log(ratio)


def _sigmoid(x: float) -> float:
	"""$\\dfrac{1}{1 + e^{-x}}$"""
	if x < -709:
		x = -709
	return 1.0 / (1.0 + math.exp(-x))


def sigmoid_from_limit_and_actual(
	limit: float,
	actual: float,
	*,
	a: float = DEFAULT_LOGIT_A,
	denom_scale: float = DEFAULT_LOGIT_DENOM_SCALE,
) -> float:
	"""
	计算 $\\dfrac{1}{1 + e^{-x}}$,其中

	- limit:门限值
	- actual:实际值
	- $x = \\dfrac{\\text{limit} - \\text{actual}}{y \\cdot 0.08 \\cdot \\text{limit}}$
	- $y = \\dfrac{1}{\\ln\\!\\left(\\dfrac{1-a}{a}\\right)}$(a 默认 0.1)

	denom_scale 即式中的 0.08,可改.
	"""
	if limit == 0.0:
		raise ValueError("limit must be non-zero")
	y = logit_scale_y(a)
	x = (limit - actual) / (y * denom_scale * limit)
	return _sigmoid(x)


def _merged_node_counts_by_pool_and_frame(
	placements: tuple[PoolPlacement, ...],
	*,
	cards_per_frame: int,
) -> dict[str, dict[int, int]]:
	"""pool_id -> frame_id -> 节点数(多段同 pool 合并)."""
	if cards_per_frame <= 0:
		raise ValueError(f"cards_per_frame must be positive, got {cards_per_frame}")
	out: dict[str, dict[int, int]] = {}
	for p in placements:
		per = out.setdefault(p.pool_id, {})
		for node in p.nodes:
			fid = node // cards_per_frame
			per[fid] = per.get(fid, 0) + 1
	return out


@dataclass(frozen=True)
class ConnEffectCheck:
	"""check_conn_effect 的返回值:是否受影响,以及命中的**有序**有用池对集合."""

	applies: bool
	matched_useful_pairs: frozenset[tuple[str, str]]

	def __bool__(self) -> bool:
		return self.applies


@dataclass(frozen=True)
class DirectedStageConnEffect:
	"""单阶段连边效应:边际收益 effect 与 max(t) 缩短量 t_reduction_s(秒)."""

	effect: float
	t_reduction_s: float


@dataclass(frozen=True)
class PoolPlacement:
	"""单池在节点上的布放."""

	pool_id: str
	nodes: tuple[int, ...]

	@classmethod
	def of(cls, pool_id: str, *nodes: int) -> PoolPlacement:
		return cls(pool_id, nodes)

	@classmethod
	def from_sequence(cls, pool_id: str, nodes: Sequence[int]) -> PoolPlacement:
		return cls(pool_id, tuple(nodes))


def _latency_max(*values: float) -> float:
	"""并行段取 max;任一分量为 +inf 则结果为 +inf,出现 nan 则结果为 nan."""
	best = 0.0
	for v in values:
		if math.isnan(v):
			return float("nan")
		if math.isinf(v) and v > 0:
			return float("inf")
		best = max(best, v)
	return best


def _latency_add_serial(serial_s: float, parallel_s: float) -> float:
	"""串行段 + 并行段合成总时延;任一段为 +inf 则总时为 +inf."""
	if math.isnan(serial_s) or math.isnan(parallel_s):
		return float("nan")
	if (math.isinf(serial_s) and serial_s > 0) or (
		math.isinf(parallel_s) and parallel_s > 0
	):
		return float("inf")
	return serial_s + parallel_s


@dataclass
class TTFTComponents:
	"""当前 TTFT 分解(秒):KP、PA,以及归属 TTFT 时的 KA."""

	kp_s: float = 0.0
	pa_s: float = 0.0
	ka_s: float = 0.0

	def total_s(self) -> float:
		"""TTFT = kp_s + pa_s + ka_s(秒);含 +inf 时总时为 +inf."""
		return _latency_add_serial(
			_latency_add_serial(self.kp_s, self.pa_s),
			self.ka_s,
		)


@dataclass
class TBTComponents:
	"""当前 TBT 分解(秒):有序池对 KA、AF、FA 各自耗时."""

	ka_s: float = 0.0
	af_s: float = 0.0
	fa_s: float = 0.0

	def total_s(self, model_layers: int) -> float:
		"""TBT = ka_s + fa_s × model_layers(秒);KA 计入 TTFT 时 ka_s 为 0."""
		if model_layers <= 0:
			raise ValueError(f"model_layers must be positive, got {model_layers}")
		return _latency_add_serial(self.ka_s, self.fa_s * model_layers)


@dataclass(frozen=True)
class TaskInstanceTiming:
	"""单任务实例时间及其 TTFT/TBT 分量."""

	instance_time_s: float
	ttft: TTFTComponents
	tbt: TBTComponents


def instance_timing_from_ttft_tbt(
	task: InferenceTask,
	ttft: TTFTComponents,
	tbt: TBTComponents,
) -> TaskInstanceTiming:
	"""由 TTFT/TBT 分量构建实例时间记录."""
	return TaskInstanceTiming(
		instance_time_s=task.instance_time_s(ttft, tbt),
		ttft=ttft,
		tbt=tbt,
	)


def task_instance_time_s_map(
	timings: Mapping[str, TaskInstanceTiming],
) -> dict[str, float]:
	"""从 TaskInstanceTiming 表提取 instance_time_s 映射(供边际效益等使用)."""
	return {name: timing.instance_time_s for name, timing in timings.items()}


def _stage_latency_s(
	pool_od: tuple[str, str],
	data_volume: Mapping[tuple[str, str], Mapping[tuple[int, int], float]],
	bandwidth: Mapping[tuple[str, str], Mapping[tuple[int, int], float]],
) -> float:
	"""
	单阶段(有序池对)时延:对该池对下每条框→框流取 data_volume / bandwidth,再取 max.

	无正流量时返回 0;有正流量但带宽为 0 时该流视为 +inf,阶段结果为 inf.
	"""
	dv_inner = data_volume.get(pool_od, {})
	bw_inner = bandwidth.get(pool_od, {})
	best = 0.0
	has_flow = False
	for fp, dv in dv_inner.items():
		dv_f = float(dv)
		if dv_f <= 0.0:
			continue
		has_flow = True
		bw_f = float(bw_inner.get(fp, 0.0))
		if bw_f <= 0.0:
			return float("inf")
		best = max(best, dv_f / bw_f)
	if not has_flow:
		return 0.0
	return best + STAGE_FORWARD_DELAY_S


def _stage_latency_after_bandwidth_deltas_s(
	pool_od: tuple[str, str],
	data_volume: Mapping[tuple[str, str], Mapping[tuple[int, int], float]],
	bandwidth: Mapping[tuple[str, str], Mapping[tuple[int, int], float]],
	ideal_bandwidth_shares: Mapping[tuple[int, int], float],
	share_scale: float,
	unchanged_latency_s: float,
) -> float:
	"""基于未变化边最大值，仅计算增量边生效后的 stage latency."""
	if math.isinf(unchanged_latency_s):
		return float("inf")
	dv_inner = data_volume.get(pool_od, {})
	bw_inner = bandwidth.get(pool_od, {})
	best = unchanged_latency_s
	has_flow = best > 0.0
	for frame_pair, ideal_share in ideal_bandwidth_shares.items():
		dv = dv_inner.get(frame_pair, 0.0)
		dv_f = float(dv)
		if dv_f <= 0.0:
			continue
		has_flow = True
		bw_f = float(bw_inner.get(frame_pair, 0.0))
		if frame_pair in bw_inner:
			bw_f += float(ideal_share) * share_scale
		if bw_f <= 0.0:
			return float("inf")
		best = max(best, dv_f / bw_f)
	if not has_flow:
		return 0.0
	return best + STAGE_FORWARD_DELAY_S


def compute_ttft_tbt_from_bandwidth(
	data_volume_by_ordered_pool_pair: Mapping[
		tuple[str, str], Mapping[tuple[int, int], float]
	],
	bandwidth_by_ordered_pool_pair: Mapping[
		tuple[str, str], Mapping[tuple[int, int], float]
	],
	*,
	ka_in_ttft: bool = False,
) -> tuple[TTFTComponents, TBTComponents]:
	"""
	由流量表与带宽表计算 TTFT / TBT 分解(秒).

	各阶段为对应有序池对下所有框→框流的 max(data_volume / bandwidth).
	KA 计入 TTFT 时: TTFT = KP+PA+KA, TBT = AF×L;
	否则: TTFT = KP+PA, TBT = KA+AF×L.
	"""
	ttft_lat = {
		od: _stage_latency_s(
			od, data_volume_by_ordered_pool_pair, bandwidth_by_ordered_pool_pair
		)
		for od in TTFT_STAGE_POOL_PAIRS
	}
	tbt_lat = {
		od: _stage_latency_s(
			od, data_volume_by_ordered_pool_pair, bandwidth_by_ordered_pool_pair
		)
		for od in TBT_STAGE_POOL_PAIRS
	}
	ka_s = tbt_lat[(PoolKind.K, PoolKind.A)]
	return (
		TTFTComponents(
			kp_s=ttft_lat[(PoolKind.K, PoolKind.P)],
			pa_s=ttft_lat[(PoolKind.P, PoolKind.A)],
			ka_s=ka_s if ka_in_ttft else 0.0,
		),
		TBTComponents(
			ka_s=0.0 if ka_in_ttft else ka_s,
			af_s=tbt_lat[(PoolKind.A, PoolKind.F)],
			fa_s=tbt_lat[(PoolKind.F, PoolKind.A)],
		),
	)


@dataclass
class InferenceTask:
	name: str
	placements: tuple[PoolPlacement, ...]
	cards_per_frame: int = DEFAULT_FRAME_NODE_MODULUS

	ttft_limit_s: float | None = None
	tbt_limit_s: float | None = None
	input_tokens: int | None = None
	output_tokens: int | None = None
	batch_size: int | None = None
	model_layers: int | None = None

	ttft_data_volume: float = 0.0
	tbt_data_volume: float = 0.0
	ep_data_volume: float = 0.0
	data_volume_scheme: str = DEFAULT_DATA_VOLUME_SCHEME
	current_ttft: TTFTComponents = field(default_factory=TTFTComponents)
	current_tbt: TBTComponents = field(default_factory=TBTComponents)
	ttft_compute_time_s: float = 0.0
	tbt_compute_time_s: float = 0.0

	bandwidth_by_ordered_pool_pair: dict[
		tuple[str, str], dict[tuple[int, int], float]
	] = field(default_factory=dict)
	data_volume_by_ordered_pool_pair: dict[
		tuple[str, str], dict[tuple[int, int], float]
	] = field(default_factory=dict)
	link_bandwidth_share_ratio_by_ordered_frame_pair: dict[
		tuple[int, int], dict[tuple[str, str], float]
	] = field(default_factory=dict)

	def __post_init__(self) -> None:
		get_stage_data_volume_ratios(self.data_volume_scheme)
		if self.model_layers is None:
			self.model_layers = 1
		elif self.model_layers <= 0:
			raise ValueError(
				f"model_layers must be a positive integer, got {self.model_layers!r}"
			)
		self._init_bandwidth_and_data_volume()

	def _init_bandwidth_and_data_volume(self) -> None:
		counts = _merged_node_counts_by_pool_and_frame(
			self.placements,
			cards_per_frame=self.cards_per_frame,
		)
		allowed_ordered = self._allowed_ordered_conn_pool_pairs()

		bw: dict[tuple[str, str], dict[tuple[int, int], float]] = {}
		for src, dst in allowed_ordered:
			cs = counts.get(src, {})
			cd = counts.get(dst, {})
			inner: dict[tuple[int, int], float] = {}
			for fa in cs:
				for fb in cd:
					if fa == fb:
						continue
					inner[(fa, fb)] = 0.0
			bw[(src, dst)] = inner
		self.bandwidth_by_ordered_pool_pair = bw

		dv: dict[tuple[str, str], dict[tuple[int, int], float]] = {}
		for src, dst in allowed_ordered:
			pool_od = (src, dst)
			cs = counts.get(src, {})
			cd = counts.get(dst, {})
			weights: dict[tuple[int, int], float] = {}
			for fa, na in cs.items():
				for fb, nb in cd.items():
					w = float(na * nb)
					if w > 0.0:
						weights[(fa, fb)] = w
			total_w = sum(weights.values())
			inner_d: dict[tuple[int, int], float] = {}
			if total_w > 0.0:
				alloc = _stage_data_volume_for_pool_pair(
					pool_od,
					ttft_data_volume=self.ttft_data_volume,
					tbt_data_volume=self.tbt_data_volume,
					ep_data_volume=self.ep_data_volume,
					data_volume_scheme=self.data_volume_scheme,
				)
				for (fa, fb), w in weights.items():
					if fa == fb:
						continue
					inner_d[(fa, fb)] = alloc * (w / total_w)
			dv[pool_od] = inner_d
		self.data_volume_by_ordered_pool_pair = dv

		self._init_link_bandwidth_share_ratios()

	def _compute_directed_link_share_ratios(
		self, u: int, v: int
	) -> dict[tuple[str, str], float]:
		"""有序框边 u→v 上,各有序池对按该方向的 data_volume 加权分摊(全 0 则均分)."""
		candidates: list[tuple[str, str]] = []
		for od in sorted(self._allowed_ordered_conn_pool_pairs()):
			if (u, v) in self.bandwidth_by_ordered_pool_pair.get(od, {}):
				candidates.append(od)
		if not candidates:
			return {}
		dv_all = self.data_volume_by_ordered_pool_pair
		weights = [float(dv_all.get(od, {}).get((u, v), 0.0)) for od in candidates]
		total_w = sum(weights)
		if total_w > 0.0:
			return {od: weights[i] / total_w for i, od in enumerate(candidates)}
		n = len(candidates)
		return {od: 1.0 / n for od in candidates}

	def _init_link_bandwidth_share_ratios(self) -> None:
		"""为每条有序框边 (u→v) 预计算各有序池对在带宽增量上的分摊比例."""
		directed: set[tuple[int, int]] = set()
		for inner in self.bandwidth_by_ordered_pool_pair.values():
			for fa, fb in inner:
				if fa != fb:
					directed.add((fa, fb))
		self.link_bandwidth_share_ratio_by_ordered_frame_pair = {
			(u, v): self._compute_directed_link_share_ratios(u, v)
			for (u, v) in sorted(directed)
		}

	def refresh_link_bandwidth_share_ratios(self) -> None:
		"""在手动改过 data_volume 等后,按当前数据量重算各有序框边上的分配比例."""
		self._init_link_bandwidth_share_ratios()

	def _compute_directed_link_bandwidth_share(
		self, u: int, v: int, delta: float
	) -> dict[tuple[str, str], float]:
		"""按 u→v 方向的分摊比例计算各有序池对应分到的带宽(不写表)."""
		if delta == 0.0:
			return {}
		ratios = self.link_bandwidth_share_ratio_by_ordered_frame_pair.get((u, v))
		if ratios is None:
			ratios = self._compute_directed_link_share_ratios(u, v)
		if not ratios:
			return {}
		out: dict[tuple[str, str], float] = {}
		for pool_od, r in ratios.items():
			inner = self.bandwidth_by_ordered_pool_pair.get(pool_od)
			if inner is None or (u, v) not in inner:
				continue
			out[pool_od] = delta * r
		return out

	def _accumulate_directed_link_bandwidth_share(
		self,
		u: int,
		v: int,
		shares: Mapping[tuple[str, str], float],
		*,
		base: dict[tuple[str, str], dict[tuple[int, int], float]] | None = None,
	) -> dict[tuple[str, str], dict[tuple[int, int], float]]:
		"""返回 base(默认当前 bandwidth)与 shares 在 (u,v) 上累加后的新表."""
		source = base if base is not None else self.bandwidth_by_ordered_pool_pair
		bw = {pool_od: dict(inner) for pool_od, inner in source.items()}
		for pool_od, share in shares.items():
			if share == 0.0:
				continue
			inner = bw.get(pool_od)
			if inner is None or (u, v) not in inner:
				continue
			inner[(u, v)] += share
		return bw

	def _bandwidth_after_link_bandwidth_share(
		self,
		frame_id_a: int,
		frame_id_b: int,
		delta: float,
	) -> dict[tuple[str, str], dict[tuple[int, int], float]]:
		"""
		预览在框 a↔b 物理链路上增加 delta 后的 bandwidth_by_ordered_pool_pair,
		不落库(与 apply_link_bandwidth_share 分摊规则一致).
		"""
		bw = {
			pool_od: dict(inner)
			for pool_od, inner in self.bandwidth_by_ordered_pool_pair.items()
		}
		if delta == 0.0:
			return bw
		for u, v in ((frame_id_a, frame_id_b), (frame_id_b, frame_id_a)):
			shares = self._compute_directed_link_bandwidth_share(u, v, delta)
			bw = self._accumulate_directed_link_bandwidth_share(u, v, shares, base=bw)
		return bw

	def _apply_directed_link_bandwidth_share(
		self,
		u: int,
		v: int,
		delta: float,
		*,
		shares: Mapping[tuple[str, str], float] | None = None,
	) -> None:
		if shares is None:
			shares = self._compute_directed_link_bandwidth_share(u, v, delta)
		self.bandwidth_by_ordered_pool_pair = (
			self._accumulate_directed_link_bandwidth_share(u, v, shares)
		)

	def _allowed_ordered_conn_pool_pairs(self) -> frozenset[tuple[str, str]]:
		"""返回算法参与计算的固定有序池对(P→K 除外)."""
		return DEFAULT_ALLOWED_ORDERED_CONN_POOL_PAIRS

	def compute_ttft_tbt(
		self,
		bandwidth_by_ordered_pool_pair: Mapping[
			tuple[str, str], Mapping[tuple[int, int], float]
		],
	) -> tuple[TTFTComponents, TBTComponents]:
		"""用当前 data_volume_by_ordered_pool_pair 与给定带宽表计算 TTFT / TBT."""
		return compute_ttft_tbt_from_bandwidth(
			self.data_volume_by_ordered_pool_pair,
			bandwidth_by_ordered_pool_pair,
			ka_in_ttft=self._ka_in_ttft(),
		)

	def compute_stage_latency_excluding_edges(
		self,
		pool_od: tuple[str, str],
		excluded_edges: Collection[tuple[int, int]],
	) -> float:
		"""计算 stage 中排除指定边后的最大 latency."""
		dv_inner = self.data_volume_by_ordered_pool_pair.get(pool_od, {})
		bw_inner = self.bandwidth_by_ordered_pool_pair.get(pool_od, {})
		best = 0.0
		for frame_pair, dv in dv_inner.items():
			if frame_pair in excluded_edges:
				continue
			dv_f = float(dv)
			if dv_f <= 0.0:
				continue
			bw_f = float(bw_inner.get(frame_pair, 0.0))
			if bw_f <= 0.0:
				return float("inf")
			best = max(best, dv_f / bw_f)
		return best

	def compute_ttft_tbt_after_stage_bandwidth_change(
		self,
		pool_od: tuple[str, str],
		ideal_bandwidth_shares: Mapping[tuple[int, int], float],
		share_scale: float,
		unchanged_latency_s: float,
		current_ttft: TTFTComponents,
		current_tbt: TBTComponents,
	) -> tuple[TTFTComponents, TBTComponents]:
		"""仅重算带宽发生变化的 stage latency，并复用其他 stage latency."""
		stage_latency_s = self.compute_stage_latency_after_bandwidth_change(
			pool_od,
			ideal_bandwidth_shares,
			share_scale,
			unchanged_latency_s,
		)
		return self.ttft_tbt_after_stage_latency_change(
			pool_od,
			stage_latency_s,
			current_ttft,
			current_tbt,
		)

	def compute_stage_latency_after_bandwidth_change(
		self,
		pool_od: tuple[str, str],
		ideal_bandwidth_shares: Mapping[tuple[int, int], float],
		share_scale: float,
		unchanged_latency_s: float,
	) -> float:
		"""计算增量带宽生效后的单个 stage latency，不创建 TTFT/TBT 对象."""
		return _stage_latency_after_bandwidth_deltas_s(
			pool_od,
			self.data_volume_by_ordered_pool_pair,
			self.bandwidth_by_ordered_pool_pair,
			ideal_bandwidth_shares,
			share_scale,
			unchanged_latency_s,
		)

	def _ka_in_ttft(self) -> bool:
		"""当前方案是否将 KA 计入 TTFT."""
		return scheme_places_ka_in_ttft(self.data_volume_scheme)

	def ttft_tbt_after_stage_latency_change(
		self,
		pool_od: tuple[str, str],
		stage_latency_s: float,
		current_ttft: TTFTComponents,
		current_tbt: TBTComponents,
	) -> tuple[TTFTComponents, TBTComponents]:
		"""用单个 stage latency 构造更新后的 TTFT/TBT 分量."""
		if pool_od == (PoolKind.K, PoolKind.P):
			return (
				TTFTComponents(
					kp_s=stage_latency_s,
					pa_s=current_ttft.pa_s,
					ka_s=current_ttft.ka_s,
				),
				current_tbt,
			)
		if pool_od == (PoolKind.P, PoolKind.A):
			return (
				TTFTComponents(
					kp_s=current_ttft.kp_s,
					pa_s=stage_latency_s,
					ka_s=current_ttft.ka_s,
				),
				current_tbt,
			)
		if pool_od == (PoolKind.K, PoolKind.A):
			if self._ka_in_ttft():
				return (
					TTFTComponents(
						kp_s=current_ttft.kp_s,
						pa_s=current_ttft.pa_s,
						ka_s=stage_latency_s,
					),
					current_tbt,
				)
			return (
				current_ttft,
				TBTComponents(
					ka_s=stage_latency_s,
					af_s=current_tbt.af_s,
					fa_s=current_tbt.fa_s,
				),
			)
		if pool_od == (PoolKind.A, PoolKind.F):
			return (
				current_ttft,
				TBTComponents(
					ka_s=current_tbt.ka_s,
					af_s=stage_latency_s,
					fa_s=current_tbt.fa_s,
				),
			)
		if pool_od == (PoolKind.F, PoolKind.A):
			return (
				current_ttft,
				TBTComponents(
					ka_s=current_tbt.ka_s,
					af_s=current_tbt.af_s,
					fa_s=stage_latency_s,
				),
			)
		return current_ttft, current_tbt

	def compute_metrics_after_stage_latency_change(
		self,
		pool_od: tuple[str, str],
		stage_latency_s: float,
		current_ttft: TTFTComponents,
		current_tbt: TBTComponents,
	) -> tuple[float, float, bool, float, float]:
		"""不创建分量对象，返回更新后的 (Nr, instance_time, 是否满足 SLO, ttft_s, tbt_s)."""
		ttft_s = current_ttft.total_s()
		tbt_s = current_tbt.total_s(self.model_layers)
		if pool_od == (PoolKind.K, PoolKind.P):
			ttft_s = TTFTComponents(
				kp_s=stage_latency_s,
				pa_s=current_ttft.pa_s,
				ka_s=current_ttft.ka_s,
			).total_s()
		elif pool_od == (PoolKind.P, PoolKind.A):
			ttft_s = TTFTComponents(
				kp_s=current_ttft.kp_s,
				pa_s=stage_latency_s,
				ka_s=current_ttft.ka_s,
			).total_s()
		elif pool_od == (PoolKind.K, PoolKind.A):
			if self._ka_in_ttft():
				ttft_s = TTFTComponents(
					kp_s=current_ttft.kp_s,
					pa_s=current_ttft.pa_s,
					ka_s=stage_latency_s,
				).total_s()
			else:
				tbt_s = TBTComponents(
					ka_s=stage_latency_s,
					af_s=current_tbt.af_s,
					fa_s=current_tbt.fa_s,
				).total_s(self.model_layers)
		elif pool_od == (PoolKind.F, PoolKind.A):
			tbt_s = TBTComponents(
				ka_s=current_tbt.ka_s,
				af_s=current_tbt.af_s,
				fa_s=stage_latency_s,
			).total_s(self.model_layers)
		fa_s = current_tbt.fa_s
		if pool_od == (PoolKind.F, PoolKind.A):
			fa_s = stage_latency_s
		instance_time_s = (
			self.communication_time_s(ttft_s, tbt_s, fa_s)
			+ self.total_compute_time_s()
		)
		ttft_end_to_end_s, tbt_end_to_end_s = self.stage_completion_times_s(
			ttft_s,
			tbt_s,
		)
		nr = self.compute_slo_adjusted_tokens_from_seconds(
			ttft_end_to_end_s,
			tbt_end_to_end_s,
		)
		satisfies_limits = self._satisfies_slo_seconds(
			ttft_end_to_end_s,
			tbt_end_to_end_s,
		)
		return (
			nr,
			instance_time_s,
			satisfies_limits,
			ttft_end_to_end_s,
			tbt_end_to_end_s,
		)

	def refresh_current_ttft_tbt(
		self,
		bandwidth_by_ordered_pool_pair: (
			Mapping[tuple[str, str], Mapping[tuple[int, int], float]] | None
		) = None,
	) -> tuple[TTFTComponents, TBTComponents]:
		"""计算 TTFT/TBT 并写入 current_ttft、current_tbt."""
		bw = (
			self.bandwidth_by_ordered_pool_pair
			if bandwidth_by_ordered_pool_pair is None
			else bandwidth_by_ordered_pool_pair
		)
		ttft, tbt = self.compute_ttft_tbt(bw)
		self.current_ttft = ttft
		self.current_tbt = tbt
		return ttft, tbt

	def communication_time_s(
		self,
		ttft_s: float,
		tbt_s: float,
		fa_s: float
	) -> float:
		"""
		通信时间 = KP+PA+KA + AF×L×(output_tokens-1).

		在两种切分下都等价于 TTFT + TBT + AF×L×(output_tokens-2).
		"""
		if self.output_tokens is None:
			raise ValueError("output_tokens must be set")
		if self.model_layers is None:
			raise ValueError("model_layers must be set")
		return (
			ttft_s
			+ tbt_s
			+ fa_s * self.model_layers * (self.output_tokens - 2)
		)

	def decode_steps(self) -> int:
		"""首 token 之后的 TBT 次数."""
		if self.output_tokens is None:
			raise ValueError("output_tokens must be set")
		return max(0, self.output_tokens - 1)

	def total_compute_time_s(self) -> float:
		"""整段实例计算时间: TTFT 计算 + 每 token TBT 计算."""
		return (
			self.ttft_compute_time_s
			+ self.tbt_compute_time_s * self.decode_steps()
		)

	def completion_time_s(
		self,
		ttft: TTFTComponents | None = None,
		tbt: TBTComponents | None = None,
	) -> float:
		"""OXC/Uniform 端到端完成时间: 通信时间 + 分阶段计算时间."""
		return self.instance_time_s(ttft, tbt) + self.total_compute_time_s()

	def stage_completion_times_s(
		self,
		ttft_comm_s: float,
		tbt_comm_s: float,
	) -> tuple[float, float]:
		"""OXC/Uniform 用于 SLO 的 TTFT/TBT 端到端阶段时间."""
		return (
			ttft_comm_s + self.ttft_compute_time_s,
			tbt_comm_s + self.tbt_compute_time_s,
		)

	def instance_time_s(
		self,
		ttft: TTFTComponents | None = None,
		tbt: TBTComponents | None = None,
	) -> float:
		"""单实例通信时间: KP+PA+KA + AF×L×(output_tokens-1)."""
		ttft_c = self.current_ttft if ttft is None else ttft
		tbt_c = self.current_tbt if tbt is None else tbt
		return self.communication_time_s(
			ttft_c.total_s(),
			tbt_c.total_s(self.model_layers),
			tbt_c.fa_s
		)

	def _satisfies_slo_limits(self, ttft: TTFTComponents, tbt: TBTComponents) -> bool:
		"""本用例 ttft/tbt 是否同时满足 TTFT/TBT 门限."""
		ttft_s, tbt_s = self.stage_completion_times_s(
			ttft.total_s(),
			tbt.total_s(self.model_layers),
		)
		return self._satisfies_slo_seconds(
			ttft_s,
			tbt_s,
		)

	def _satisfies_slo_seconds(self, ttft_s: float, tbt_s: float) -> bool:
		"""给定 TTFT/TBT 秒数时判断是否满足 SLO."""
		if self.ttft_limit_s is None or self.tbt_limit_s is None:
			raise ValueError("ttft_limit_s and tbt_limit_s must be set")
		return (
			math.isfinite(ttft_s)
			and math.isfinite(tbt_s)
			and ttft_s <= self.ttft_limit_s
			and tbt_s <= self.tbt_limit_s
		)

	def compute_slo_adjusted_tokens(
		self,
		ttft: TTFTComponents,
		tbt: TBTComponents,
	) -> float:
		"""计算理论有效 TPS 的分子 Nr，不涉及全局 instance time."""
		ttft_s, tbt_s = self.stage_completion_times_s(
			ttft.total_s(),
			tbt.total_s(self.model_layers),
		)
		return self.compute_slo_adjusted_tokens_from_seconds(ttft_s, tbt_s)

	def compute_slo_adjusted_tokens_from_seconds(
		self,
		ttft_s: float,
		tbt_s: float,
	) -> float:
		"""由 TTFT/TBT 秒数计算理论有效 TPS 分子 Nr."""
		if self.ttft_limit_s is None or self.tbt_limit_s is None:
			raise ValueError("ttft_limit_s and tbt_limit_s must be set")
		if self.output_tokens is None or self.batch_size is None:
			raise ValueError("output_tokens and batch_size must be set")
		if ttft_s < 0.0:
			raise ValueError(f"TTFT must be non-negative, got {ttft_s}")
		if tbt_s < 0.0:
			raise ValueError(f"TBT must be non-negative, got {tbt_s}")
		sigmoid_ttft = (
			1.0
			if ttft_s <= self.ttft_limit_s
			else sigmoid_from_limit_and_actual(self.ttft_limit_s, ttft_s)
		)
		sigmoid_tbt = (
			1.0
			if tbt_s <= self.tbt_limit_s
			else sigmoid_from_limit_and_actual(self.tbt_limit_s, tbt_s)
		)
		return self.output_tokens * self.batch_size * sigmoid_ttft * sigmoid_tbt

	def compute_bandwidth_growth_marginal_benefit(
		self,
		bandwidth_by_ordered_pool_pair: Mapping[
			tuple[str, str], Mapping[tuple[int, int], float]
		],
		*,
		instance_time_mode: InstanceTimeMode = InstanceTimeMode.ACTUAL,
		fixed_instance_time_s: float | None = None,
		task_instance_time_s: Mapping[str, float] | None = None,
		apply_slo_t_degradation: bool = False,
		slo_t_degradation_factor: float = DEFAULT_SLO_T_DEGRADATION_FACTOR,
		precomputed_ttft: TTFTComponents | None = None,
		precomputed_tbt: TBTComponents | None = None,
	) -> tuple[float, float, float]:
		"""
		带宽增长边际效益的分子与分母.

		返回 (Nr, t):
		- Nr = output_tokens * batch_size * sigmoid_ttft * sigmoid_tbt
		- t: ACTUAL 模式下为全部用例实例时间的最大值,
		  本用例取给定带宽表算出的 ttft/tbt,其余用例取 task_instance_time_s;
		  LIMIT 模式下为 fixed_instance_time_s(全实例门限时间的最大值).
		  本用例 SLO 未满足时整段 t 乘以 slo_t_degradation_factor;
		原边际效益为 Nr / t.

		precomputed_ttft/tbt 非 None 时跳过 compute_ttft_tbt,复用已有结果.
		"""
		if self.ttft_limit_s is None or self.tbt_limit_s is None:
			raise ValueError("ttft_limit_s and tbt_limit_s must be set")
		if self.output_tokens is None or self.batch_size is None:
			raise ValueError("output_tokens and batch_size must be set")

		if precomputed_ttft is not None and precomputed_tbt is not None:
			next_ttft, next_tbt = precomputed_ttft, precomputed_tbt
		else:
			next_ttft, next_tbt = self.compute_ttft_tbt(bandwidth_by_ordered_pool_pair)
		nr = self.compute_slo_adjusted_tokens(next_ttft, next_tbt)
		if instance_time_mode is InstanceTimeMode.LIMIT:
			if fixed_instance_time_s is None or fixed_instance_time_s <= 0.0:
				raise ValueError(
					"fixed_instance_time_s must be positive when "
					"instance_time_mode is LIMIT"
				)
			t = fixed_instance_time_s
		else:
			t = self._max_instance_time_s_for_marginal_benefit(
				next_ttft, next_tbt, task_instance_time_s or {}
			)
			if apply_slo_t_degradation and not self._satisfies_slo_limits(
				next_ttft, next_tbt
			):
				t *= slo_t_degradation_factor
		return nr, t, self.completion_time_s(next_ttft, next_tbt)

	def _max_instance_time_s_for_marginal_benefit(
		self,
		ttft: TTFTComponents,
		tbt: TBTComponents,
		task_instance_time_s: Mapping[str, float],
	) -> float:
		"""本用例用给定 ttft/tbt,其余用例用 task_instance_time_s,取 max(t)."""
		max_t = self.completion_time_s(ttft, tbt)
		for name, peer_t in task_instance_time_s.items():
			if name == self.name:
				continue
			max_t = max(max_t, peer_t)
		return max_t

	def _time_kwargs_with_bandwidth_instance_time(
		self,
		bandwidth_by_ordered_pool_pair: Mapping[
			tuple[str, str], Mapping[tuple[int, int], float]
		],
		*,
		instance_time_mode: InstanceTimeMode,
		fixed_instance_time_s: float | None,
		task_instance_time_s: Mapping[str, float] | None,
	) -> dict[str, object]:
		"""ACTUAL 模式下将本 task 在给定 bandwidth 下的 t 合并进 task_instance_time_s."""
		kwargs: dict[str, object] = {
			"instance_time_mode": instance_time_mode,
			"fixed_instance_time_s": fixed_instance_time_s,
		}
		if instance_time_mode is InstanceTimeMode.ACTUAL:
			times = dict(task_instance_time_s or {})
			ttft, tbt = self.compute_ttft_tbt(bandwidth_by_ordered_pool_pair)
			times[self.name] = self.completion_time_s(ttft, tbt)
			kwargs["task_instance_time_s"] = times
		return kwargs

	def check_conn_effect(self, frame_id_a: int, frame_id_b: int) -> ConnEffectCheck:
		"""
		判断有序框边 frame_id_a→frame_id_b 上是否存在流量.

		applies 为真当且仅当至少一个有序池对在该方向上的 data_volume 大于 0;
		matched_useful_pairs 为所有在该方向上有流量的有序池对.
		"""
		empty = frozenset()
		if frame_id_a == frame_id_b:
			return ConnEffectCheck(False, empty)

		matched: set[tuple[str, str]] = set()
		for pool_od, dv_inner in self.data_volume_by_ordered_pool_pair.items():
			if float(dv_inner.get((frame_id_a, frame_id_b), 0.0)) > 0.0:
				matched.add(pool_od)
		if not matched:
			return ConnEffectCheck(False, empty)
		return ConnEffectCheck(True, frozenset(matched))

	def get_conn_effect(
		self,
		frame_id_a: int,
		frame_id_b: int,
		bandwidth: float | int,
		*,
		instance_time_mode: InstanceTimeMode = InstanceTimeMode.ACTUAL,
		fixed_instance_time_s: float | None = None,
		task_instance_time_s: Mapping[str, float] | None = None,
	) -> float:
		"""两框间给定带宽增量下的边际收益."""
		assert bandwidth > 0.0
		updated_bandwidth = self._bandwidth_after_link_bandwidth_share(
			frame_id_a, frame_id_b, float(bandwidth)
		)
		time_kwargs = {
			"instance_time_mode": instance_time_mode,
			"fixed_instance_time_s": fixed_instance_time_s,
			"task_instance_time_s": task_instance_time_s,
		}
		current_nr, current_t = self.compute_bandwidth_growth_marginal_benefit(
			self.bandwidth_by_ordered_pool_pair,
			**time_kwargs,
		)
		updated_time_kwargs = self._time_kwargs_with_bandwidth_instance_time(
			updated_bandwidth,
			instance_time_mode=instance_time_mode,
			fixed_instance_time_s=fixed_instance_time_s,
			task_instance_time_s=task_instance_time_s,
		)
		updated_nr, updated_t = self.compute_bandwidth_growth_marginal_benefit(
			updated_bandwidth,
			**updated_time_kwargs,
		)
		current_marginal_benefit = current_nr / current_t
		updated_marginal_benefit = updated_nr / updated_t
		marginal_gain = updated_marginal_benefit - current_marginal_benefit
		return marginal_gain / bandwidth

	def pool_pairs_with_traffic_on_directed_edge(
		self, directed_from: int, directed_to: int
	) -> frozenset[tuple[str, str]]:
		"""有序框边 directed_from→directed_to 上存在正流量的通信阶段(有序池对)."""
		matched: set[tuple[str, str]] = set()
		for pool_od, inner in self.data_volume_by_ordered_pool_pair.items():
			if float(inner.get((directed_from, directed_to), 0.0)) > 0.0:
				matched.add(pool_od)
		return frozenset(matched)

	def _bandwidth_after_directed_stage_share(
		self,
		directed_from: int,
		directed_to: int,
		pool_od: tuple[str, str],
		delta: float,
	) -> dict[tuple[str, str], dict[tuple[int, int], float]]:
		"""预览:delta 独占分配给 pool_od 在 directed_from→directed_to 上."""
		bw = {
			pod: dict(inner)
			for pod, inner in self.bandwidth_by_ordered_pool_pair.items()
		}
		if delta == 0.0:
			return bw
		shares = {pool_od: delta}
		return self._accumulate_directed_link_bandwidth_share(
			directed_from, directed_to, shares, base=bw
		)

	def get_conn_effect_for_directed_stage(
		self,
		directed_from: int,
		directed_to: int,
		pool_od: tuple[str, str],
		bandwidth: float | int,
		*,
		instance_time_mode: InstanceTimeMode = InstanceTimeMode.ACTUAL,
		fixed_instance_time_s: float | None = None,
		task_instance_time_s: Mapping[str, float] | None = None,
	) -> DirectedStageConnEffect:
		"""
		单有序框边、单通信阶段独占带宽增量下的边际收益与 max(t) 缩短量.

		effect = (updated_nr/updated_t - current_nr/current_t) / bandwidth;
		t_reduction_s = current_t - updated_t.
		"""
		assert bandwidth > 0.0
		if pool_od not in self.pool_pairs_with_traffic_on_directed_edge(
			directed_from, directed_to
		):
			return DirectedStageConnEffect(float("-inf"), 0.0)
		updated_bandwidth = self._bandwidth_after_directed_stage_share(
			directed_from, directed_to, pool_od, float(bandwidth)
		)
		time_kwargs = {
			"instance_time_mode": instance_time_mode,
			"fixed_instance_time_s": fixed_instance_time_s,
			"task_instance_time_s": task_instance_time_s,
		}
		stage_time_kwargs = {
			**time_kwargs,
			"apply_slo_t_degradation": True,
		}
		current_nr, current_t, current_instance_time_s = (
			self.compute_bandwidth_growth_marginal_benefit(
				self.bandwidth_by_ordered_pool_pair,
				**stage_time_kwargs,
			)
		)
		updated_time_kwargs = self._time_kwargs_with_bandwidth_instance_time(
			updated_bandwidth,
			instance_time_mode=instance_time_mode,
			fixed_instance_time_s=fixed_instance_time_s,
			task_instance_time_s=task_instance_time_s,
		)
		updated_nr, updated_t, updated_instance_time_s = (
			self.compute_bandwidth_growth_marginal_benefit(
				updated_bandwidth,
				**updated_time_kwargs,
				apply_slo_t_degradation=True,
			)
		)
		current_marginal_benefit = current_nr / current_t
		updated_marginal_benefit = updated_nr / updated_t
		marginal_gain = updated_marginal_benefit - current_marginal_benefit
		effect = marginal_gain / float(bandwidth)
		t_reduction_s = current_instance_time_s - updated_instance_time_s
		return DirectedStageConnEffect(effect, t_reduction_s)

	def apply_directed_stage_bandwidth(
		self,
		directed_from: int,
		directed_to: int,
		pool_od: tuple[str, str],
		delta: float,
	) -> None:
		"""delta 独占分配给 pool_od 在 directed_from→directed_to 上."""
		if directed_from == directed_to:
			raise ValueError("directed_from and directed_to must differ")
		if delta == 0.0:
			return
		self._apply_directed_link_bandwidth_share(
			directed_from,
			directed_to,
			delta,
			shares={pool_od: delta},
		)

	def apply_directed_stage_bandwidth_shares(
		self,
		pool_od: tuple[str, str],
		edge_deltas: Mapping[tuple[int, int], float],
	) -> None:
		"""批量写入同一 stage 的多条有向边，仅复制一次对应 bandwidth inner dict."""
		source_inner = self.bandwidth_by_ordered_pool_pair.get(pool_od)
		if source_inner is None:
			return

		updated_inner: dict[tuple[int, int], float] | None = None
		for (directed_from, directed_to), delta in edge_deltas.items():
			if directed_from == directed_to:
				raise ValueError("directed_from and directed_to must differ")
			if delta == 0.0 or (directed_from, directed_to) not in source_inner:
				continue
			if updated_inner is None:
				updated_inner = dict(source_inner)
			updated_inner[(directed_from, directed_to)] += delta
		if updated_inner is None:
			return

		updated_bandwidth = dict(self.bandwidth_by_ordered_pool_pair)
		updated_bandwidth[pool_od] = updated_inner
		self.bandwidth_by_ordered_pool_pair = updated_bandwidth

	def apply_link_bandwidth_share(
		self,
		frame_id_a: int,
		frame_id_b: int,
		delta: float,
	) -> None:
		"""
		在框 frame_id_a 与 frame_id_b 之间的物理链路上增加 delta(对称),
		视作 frame_id_a→frame_id_b 与 frame_id_b→frame_id_a 两向各增加 delta,
		分别按 link_bandwidth_share_ratio_by_ordered_frame_pair 中对应有序边的比例写入
		bandwidth_by_ordered_pool_pair.
		"""
		if frame_id_a == frame_id_b:
			raise ValueError("frame_id_a and frame_id_b must differ")
		if delta == 0.0:
			return
		self._apply_directed_link_bandwidth_share(frame_id_a, frame_id_b, delta)
		self._apply_directed_link_bandwidth_share(frame_id_b, frame_id_a, delta)

	def nodes_for(self, pool_id: str) -> tuple[int, ...]:
		for p in self.placements:
			if p.pool_id == pool_id:
				return p.nodes
		return ()

	def placement_map(self) -> dict[str, tuple[int, ...]]:
		return {p.pool_id: p.nodes for p in self.placements}

	@classmethod
	def from_mapping(
		cls,
		name: str,
		pool_to_nodes: Mapping[str, Sequence[int]],
		*,
		cards_per_frame: int = DEFAULT_FRAME_NODE_MODULUS,
		ttft_limit_s: float | None = None,
		tbt_limit_s: float | None = None,
		input_tokens: int | None = None,
		output_tokens: int | None = None,
		batch_size: int | None = None,
		model_layers: int | None = None,
		ttft_data_volume: float = 0.0,
		tbt_data_volume: float = 0.0,
		ep_data_volume: float = 0.0,
		data_volume_scheme: str = DEFAULT_DATA_VOLUME_SCHEME,
		current_ttft: TTFTComponents | None = None,
		current_tbt: TBTComponents | None = None,
		ttft_compute_time_s: float = 0.0,
		tbt_compute_time_s: float = 0.0,
	) -> InferenceTask:
		placements = tuple(
			PoolPlacement.from_sequence(pid, nodes)
			for pid, nodes in pool_to_nodes.items()
		)
		return cls(
			name,
			placements,
			cards_per_frame,
			ttft_limit_s,
			tbt_limit_s,
			input_tokens,
			output_tokens,
			batch_size,
			model_layers,
			ttft_data_volume,
			tbt_data_volume,
			ep_data_volume,
			data_volume_scheme,
			current_ttft if current_ttft is not None else TTFTComponents(),
			current_tbt if current_tbt is not None else TBTComponents(),
			ttft_compute_time_s,
			tbt_compute_time_s,
		)


if __name__ == "__main__":
	demo = InferenceTask.from_mapping(
		"demo",
		{
			PoolKind.P: (1, 2, 3),
			PoolKind.K: (4, 5),
			PoolKind.A: (6,),
			PoolKind.F: (7, 8),
		},
		ttft_limit_s=5.0,
		tbt_limit_s=0.05,
	)
	print(demo.name, demo.placement_map(), demo.ttft_limit_s, demo.tbt_limit_s)
