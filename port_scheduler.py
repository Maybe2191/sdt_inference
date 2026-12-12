"""Communication-window simulation with physical, directed port constraints.

Volumes are Gb, rates Gb/s and times seconds. Compute time is added by algorithm.py.
The model assumes a nonblocking Clos core and fluid, preemptive scheduling. OXC
circuits are fixed throughout a run. Forwarding occupies no transmission capacity.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Hashable, Mapping, Sequence

from task import InferenceTask, stage_data_volume_ratio

STAGES = (("K", "P"), ("P", "A"), ("K", "A"), ("F", "A"))
Resource = tuple[Hashable, ...]


@dataclass(frozen=True)
class Flow:
    volume_gb: float
    # Each coefficient is the fraction of this flow consuming that resource.
    resources: tuple[tuple[Resource, float], ...]
    delay_s: float = 0.0


@dataclass(frozen=True)
class Workload:
    name: str
    phases: tuple[tuple[Flow, ...], ...]
    priority: float
    layers: int
    decode_steps: int
    ka_in_ttft: bool


@dataclass(frozen=True)
class Timing:
    ttft_s: float
    tbt_s: float
    total_s: float
    stage_end_s: tuple[float, ...]


def build_workloads(
    tasks: Sequence[InferenceTask], *, kind: str, frame_ids: Sequence[int],
    uplink_ports: int, link_gbps: float = 300.0, ports_per_card: int = 8,
    circuits: Mapping[tuple[int, int], int] | None = None,
    cross_delay_s: float = 120e-9, local_delay_s: float = 120e-9,
    include_local: bool = False,
) -> tuple[list[Workload], dict[Resource, float]]:
    """Project all-to-all bytes onto frame ports and individual card TX/RX.

    Card resource keys deliberately omit task/pool names: overlapping or shared
    K pools must share their physical bandwidth, including partial overlaps.
    """
    if kind not in ("clos", "oxc"):
        raise ValueError("kind must be clos or oxc")
    if (not math.isfinite(link_gbps) or link_gbps <= 0 or
            not isinstance(uplink_ports, int) or uplink_ports <= 0 or
            not isinstance(ports_per_card, int) or ports_per_card <= 0):
        raise ValueError("port counts and link rate must be positive")
    if any(not math.isfinite(v) or v < 0 for v in (cross_delay_s, local_delay_s)):
        raise ValueError("forward delays must be finite and nonnegative")
    frames = set(frame_ids)
    capacities: dict[Resource, float] = {}
    for frame in frames:
        capacities[("up", frame)] = uplink_ports * link_gbps
        capacities[("down", frame)] = uplink_ports * link_gbps
    used_ports: dict[int, int] = defaultdict(int)
    for (u, v), count in (circuits or {}).items():
        if u >= v or u not in frames or v not in frames:
            raise ValueError("circuit keys must be valid, unique pairs with u < v")
        if not isinstance(count, int) or count < 0:
            raise ValueError("circuit counts must be nonnegative integers")
        used_ports[u] += count
        used_ports[v] += count
        capacities[("circuit", u, v)] = count * link_gbps
        capacities[("circuit", v, u)] = count * link_gbps
    if any(n > uplink_ports for n in used_ports.values()):
        raise ValueError("fixed circuits exceed a frame's physical port budget")

    workloads = []
    for task in tasks:
        if task.cards_per_frame <= 0:
            raise ValueError("cards_per_frame must be positive")
        pools: dict[str, dict[int, set[int]]] = {}
        for placement in task.placements:
            grouped = pools.setdefault(placement.pool_id, {})
            for node in placement.nodes:
                frame = node // task.cards_per_frame
                if frame not in frames or node < 0:
                    raise ValueError(f"task {task.name}: card {node} is outside topology")
                grouped.setdefault(frame, set()).add(node)
                for direction in ("tx", "rx"):
                    capacities[(direction, node)] = ports_per_card * link_gbps
        phases = []
        for src, dst in STAGES:
            source, target = pools.get(src, {}), pools.get(dst, {})
            denominator = sum(map(len, source.values())) * sum(map(len, target.values()))
            base = (task.ep_data_volume if src == "F" else
                    task.tbt_data_volume if dst == "A" and src == "K" else
                    task.ttft_data_volume)
            volume = base * stage_data_volume_ratio(
                (src, dst), data_volume_scheme=task.data_volume_scheme)
            if not math.isfinite(volume) or volume < 0:
                raise ValueError("stage volumes must be finite and nonnegative")
            if volume > 0 and not denominator:
                raise ValueError(f"task {task.name}: positive {src}->{dst} volume without endpoints")
            flows = []
            for u, src_nodes in sorted(source.items()):
                for v, dst_nodes in sorted(target.items()):
                    if volume == 0 or (u == v and not include_local):
                        continue
                    resources = [(('tx', n), 1 / len(src_nodes)) for n in sorted(src_nodes)]
                    resources += [(('rx', n), 1 / len(dst_nodes)) for n in sorted(dst_nodes)]
                    if u != v:
                        resources += [(("up", u), 1.0), (("down", v), 1.0)]
                        if kind == "oxc":
                            resource = ("circuit", u, v)
                            capacities.setdefault(resource, 0.0)
                            resources.append((resource, 1.0))
                    flows.append(Flow(
                        volume * len(src_nodes) * len(dst_nodes) / denominator,
                        tuple(resources), cross_delay_s if u != v else local_delay_s))
            phases.append(tuple(flows))
        limit = task.ttft_limit_s
        if limit is None or not math.isfinite(limit) or limit <= 0:
            raise ValueError(f"task {task.name}: TTFT limit must be finite and positive")
        workloads.append(Workload(task.name, tuple(phases), limit,
                                  task.model_layers, task.decode_steps(), task._ka_in_ttft()))
    return workloads, capacities


def allocate_rates(
    active: Sequence[tuple[int, Flow]], capacities: Mapping[Resource, float],
    priorities: Sequence[float], policy: str,
) -> list[float]:
    """Strict priority across classes; volume-weighted progressive fill within.

    Saturated flows stop increasing while unconstrained flows continue filling.
    A lower-priority flow can use resources left idle by a higher-priority flow.
    """
    if policy not in ("ttft-priority", "fair"):
        raise ValueError("policy must be ttft-priority or fair")
    left = dict(capacities)
    rates = [0.0] * len(active)
    classes: dict[float, list[int]] = defaultdict(list)
    for i, (task_index, _flow) in enumerate(active):
        classes[priorities[task_index] if policy == "ttft-priority" else 0].append(i)
    for priority in sorted(classes):
        pending = classes[priority]
        while pending:
            weights: dict[Resource, float] = defaultdict(float)
            for i in pending:
                for resource, coefficient in active[i][1].resources:
                    weights[resource] += coefficient * active[i][1].volume_gb
            multiplier = min(left[r] / w for r, w in weights.items())
            for i in pending:
                rates[i] += multiplier * active[i][1].volume_gb
            saturated = set()
            for resource, weight in weights.items():
                left[resource] = max(0.0, left[resource] - multiplier * weight)
                if left[resource] <= max(1e-10, capacities[resource] * 1e-12):
                    saturated.add(resource)
            pending = [i for i in pending if all(
                r not in saturated for r, _ in active[i][1].resources)]
    return rates


def simulate(
    workloads: Sequence[Workload], capacities: Mapping[Resource, float],
    policy: str = "ttft-priority",
) -> list[Timing]:
    """KP -> PA -> KA -> FA; no global barrier between tasks.

    A one-flow FA phase collapses its repeated serializations and adds the repeated
    forwarding compensation, matching the repository's communication-window model.
    Multi-flow FA uses per-layer barriers. Compute/KV-ready times are not simulated.
    """
    if any(not math.isfinite(c) or c < 0 for c in capacities.values()):
        raise ValueError("capacities must be finite and nonnegative")
    if policy not in ("ttft-priority", "fair"):
        raise ValueError("policy must be ttft-priority or fair")
    for workload in workloads:
        if len(workload.phases) != 4 or workload.layers <= 0 or workload.decode_steps < 0:
            raise ValueError("each workload needs four phases and valid layer/decode counts")
        if not math.isfinite(workload.priority):
            raise ValueError("priorities must be finite")
        for phase in workload.phases:
            for flow in phase:
                if (not math.isfinite(flow.volume_gb) or flow.volume_gb <= 0 or
                        not math.isfinite(flow.delay_s) or flow.delay_s < 0 or not flow.resources):
                    raise ValueError("flows need positive finite volumes and nonnegative delays")
                if len({r for r, _ in flow.resources}) != len(flow.resources):
                    raise ValueError("duplicate flow resource")
                for r, coefficient in flow.resources:
                    if r not in capacities or not math.isfinite(coefficient) or coefficient <= 0:
                        raise ValueError("flow references an invalid resource/coefficient")
    count = len(workloads)
    stages = [0] * count
    repetitions = [0] * count
    active: list[list[tuple[Flow, float, float]]] = [[] for _ in workloads]
    ready = [0.0] * count
    finishes = [0.0] * count
    ends = [[0.0] * 4 for _ in workloads]
    first_fa: list[float | None] = [None] * count
    first_left = [0.0] * count
    priorities = [w.priority for w in workloads]
    clock = 0.0

    def activate(i: int) -> None:
        workload = workloads[i]
        while stages[i] < 4:
            stage = stages[i]
            flows = workload.phases[stage]
            if not flows or (stage == 3 and workload.decode_steps == 0):
                ends[i][stage] = clock
                stages[i] += 1
                continue
            cycles = workload.layers * workload.decode_steps if stage == 3 and len(flows) == 1 else 1
            active[i] = [(f, f.volume_gb * cycles, f.delay_s * cycles) for f in flows]
            finishes[i] = clock
            if stage == 3 and len(flows) == 1:
                first_left[i] = flows[0].volume_gb * workload.layers
            break
        ready[i] = math.inf

    while True:
        for i in range(count):
            if ready[i] <= clock:
                activate(i)
        flat = [(i, flow) for i, group in enumerate(active) for flow, _, _ in group]
        if not flat and not any(math.isfinite(t) for t in ready):
            break
        rates = allocate_rates(flat, capacities, priorities, policy)
        # Permanently absent paths block only their own task, not independent tasks.
        blocked = {i for i, flow in flat if any(capacities[r] == 0 for r, _ in flow.resources)}
        if blocked:
            for i in blocked:
                active[i] = []
                ready[i] = math.inf
                stages[i] = 4
                ends[i] = [math.inf] * 4
            continue
        remaining = [v for group in active for _, v, _ in group]
        next_serial = min((clock + v / rate for v, rate in zip(remaining, rates)
                           if rate > 0), default=math.inf)
        after = min(min(ready, default=math.inf), next_serial)
        if not math.isfinite(after):
            raise RuntimeError("live flows made no progress")
        span, offset = after - clock, 0
        for i, group in enumerate(active):
            workload = workloads[i]
            if stages[i] == 3 and len(workload.phases[3]) == 1 and group and first_fa[i] is None:
                rate = rates[offset]
                if rate > 0 and rate * span >= first_left[i] - 1e-14:
                    first_fa[i] = clock + max(0.0, first_left[i]) / rate + workload.layers * group[0][0].delay_s
                first_left[i] -= rate * span
            waiting = []
            for flow, left, delay in group:
                rate = rates[offset]
                completes_now = rate > 0 and clock + left / rate <= after
                left -= rate * span
                offset += 1
                if not completes_now and left > max(1e-14, flow.volume_gb * 1e-12):
                    waiting.append((flow, left, delay))
                else:
                    finishes[i] = max(finishes[i], after + delay)
            if group and not waiting:
                stage = stages[i]
                ends[i][stage] = finishes[i]
                ready[i] = finishes[i]
                if stage == 3 and len(workload.phases[3]) > 1:
                    repetitions[i] += 1
                    if repetitions[i] == workload.layers:
                        first_fa[i] = finishes[i]
                    if repetitions[i] == workload.layers * workload.decode_steps:
                        stages[i] += 1
                else:
                    stages[i] += 1
            active[i] = waiting
        clock = after
    results = []
    for i, workload in enumerate(workloads):
        if not math.isfinite(ends[i][3]):
            results.append(Timing(math.inf, math.inf, math.inf, tuple(ends[i])))
            continue
        ttft = ends[i][2 if workload.ka_in_ttft else 1]
        first_end = first_fa[i] if first_fa[i] is not None else ends[i][2]
        results.append(Timing(ttft, max(0.0, first_end - ttft), ends[i][3], tuple(ends[i])))
    return results
