"""运行时性能采集:用例级 wall clock 与 Topology 热点函数统计."""

from __future__ import annotations

import functools
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

# (Topology 方法名, 报告中的展示名)
TOPOLOGY_HOT_SECTIONS: tuple[tuple[str, str], ...] = (
    ("can_connect_link_cluster", "can_connect_link_cluster"),
    ("_compute_stage_unit_marginal_effect", "compute_stage_unit_marginal_effect"),
    ("_compute_link_theoretical_effective_tps", "link_theoretical_effective_tps"),
    ("_marginal_benefit_time_kwargs", "marginal_benefit_time_kwargs"),
    ("_preprocess_cluster_bandwidth_units", "preprocess_cluster_bandwidth_units"),
    ("_restore_task_state", "restore_task_state"),
    ("_simulate_cluster_bandwidth_allocation", "simulate_cluster_bandwidth_allocation"),
    ("_snapshot_task_state", "snapshot_tasks_state"),
)


@dataclass
class SectionStats:
    total_s: float = 0.0
    count: int = 0

    def record(self, elapsed_s: float) -> None:
        self.total_s += elapsed_s
        self.count += 1


@dataclass
class CasePerfRecord:
    task_name: str
    wall_clock_s: float
    sections: dict[str, SectionStats] = field(default_factory=dict)


class _ActiveCase:
    def __init__(self, task_name: str) -> None:
        self.task_name = task_name
        self.sections: dict[str, SectionStats] = {}
        self._start = time.perf_counter()

    def finish(self) -> CasePerfRecord:
        wall_clock_s = time.perf_counter() - self._start
        return CasePerfRecord(
            task_name=self.task_name,
            wall_clock_s=wall_clock_s,
            sections=dict(self.sections),
        )

    @contextmanager
    def section(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            stats = self.sections.setdefault(name, SectionStats())
            stats.record(time.perf_counter() - start)


class PerfSession:
    """一次 algorithm.py 运行的性能会话."""

    def __init__(self) -> None:
        self.enabled = False
        self._active_case: _ActiveCase | None = None
        self.case_records: list[CasePerfRecord] = []

    def enable(self) -> None:
        self.enabled = True
        self.case_records.clear()

    @contextmanager
    def case(self, task_name: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return

        active = _ActiveCase(task_name)
        previous = self._active_case
        self._active_case = active
        try:
            yield
        finally:
            self.case_records.append(active.finish())
            self._active_case = previous

    @contextmanager
    def section(self, name: str) -> Iterator[None]:
        if not self.enabled or self._active_case is None:
            yield
            return
        with self._active_case.section(name):
            yield

    def record_external_section(self, name: str, elapsed_s: float, *, count: int = 1) -> None:
        if not self.enabled or self._active_case is None:
            return
        stats = self._active_case.sections.setdefault(name, SectionStats())
        stats.total_s += elapsed_s
        stats.count += count


_SESSION = PerfSession()


def get_session() -> PerfSession:
    return _SESSION


def format_seconds(seconds: float) -> str:
    return f"{seconds:.3f}s"


def format_avg_ms(total_s: float, count: int) -> str:
    if count <= 0:
        return "0.00ms"
    return f"{total_s / count * 1000:.2f}ms"


def format_case_summary_lines(record: CasePerfRecord) -> list[str]:
    lines = [
        "=== perf summary ===",
        f"  wall_clock: {format_seconds(record.wall_clock_s)}",
        "  (section times overlap when nested; percentages vs wall_clock)",
    ]
    if not record.sections:
        return lines

    wall = record.wall_clock_s
    for name in sorted(record.sections):
        stats = record.sections[name]
        if stats.count <= 0:
            continue
        pct = (stats.total_s / wall * 100.0) if wall > 0.0 else 0.0
        lines.append(
            f"  {name}: {format_seconds(stats.total_s)} ({pct:.1f}%), "
            f"count={stats.count}, avg={format_avg_ms(stats.total_s, stats.count)}"
        )
    return lines


def _wrap_topology_method(section_name: str, fn: F) -> F:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        session = get_session()
        if not session.enabled or session._active_case is None:
            return fn(*args, **kwargs)
        with session.section(section_name):
            return fn(*args, **kwargs)

    return wrapper  # type: ignore[return-value]


def instrument_topology(topology_cls: type, sections: Sequence[tuple[str, str]] = TOPOLOGY_HOT_SECTIONS) -> None:
    """为 Topology 热点方法安装计时包装(幂等)."""
    seen: set[int] = set()

    def _instrument_one(cls: type) -> None:
        cls_id = id(cls)
        if cls_id in seen:
            return
        seen.add(cls_id)
        for attr, label in sections:
            original = getattr(cls, attr, None)
            if original is None or getattr(original, "_perf_wrapped", False):
                continue
            wrapped = _wrap_topology_method(label, original)
            wrapped._perf_wrapped = True  # type: ignore[attr-defined]
            setattr(cls, attr, wrapped)

    _instrument_one(topology_cls)

    import importlib
    import sys

    algo_mod = sys.modules.get("algorithm")
    if algo_mod is None:
        algo_mod = importlib.import_module("algorithm")
    other_cls = getattr(algo_mod, "Topology", None)
    if isinstance(other_cls, type):
        _instrument_one(other_cls)
