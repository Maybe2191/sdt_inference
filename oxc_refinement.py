"""Improve a physical OXC layout using the final port-shared TPS metric."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import math

from switch import OXC


FramePair = tuple[int, int]
MAX_ROUNDS = 16
MAX_EVALUATIONS = 6000
MAX_BATCH = 128


@dataclass(frozen=True)
class PortChange:
    oxc: OXC
    anchor: int
    target: int
    previous: int | None = None


@dataclass
class SlicePorts:
    oxc: OXC
    free_by_frame: dict[int, list[int]]
    links_by_pair: dict[FramePair, list[tuple[int, int]]]


def _read_slice(oxc: OXC) -> SlicePorts:
    """Index existing physical connections and unused ports on one OXC device."""
    frame_by_port = {port: oxc.switch_id_to_frame[conn.node_id]
                     for port, conn in oxc.port_switch_attachment.items()}
    free_by_frame: dict[int, list[int]] = defaultdict(list)
    free = oxc.free_ports_bitmap(oxc.internal_link_matrix)
    for port, frame in sorted(frame_by_port.items()):
        if free[port]:
            free_by_frame[frame].append(port)
    links_by_pair: dict[FramePair, list[tuple[int, int]]] = defaultdict(list)
    for p, q in oxc.iter_internal_links():
        a, b = frame_by_port[p], frame_by_port[q]
        if a == b:
            continue
        if a > b:
            a, b, p, q = b, a, q, p
        links_by_pair[a, b].append((p, q))
    return SlicePorts(oxc, free_by_frame, links_by_pair)


def _candidate_changes(
    slices: Sequence[SlicePorts],
    demand: set[FramePair],
    counts: Mapping[FramePair, int],
    uplink_ports: int,
) -> Iterator[tuple[FramePair, FramePair | None, list[PortChange]]]:
    """Yield feasible, disjoint moves for adding or retargeting a batch of circuits."""
    used: Counter[int] = Counter()
    for (a, b), n in counts.items():
        used[a] += n
        used[b] += n

    for target in sorted(demand):
        a, b = target
        room = min(uplink_ports - used[a], uplink_ports - used[b], MAX_BATCH)
        if room > 0:
            changes = [PortChange(s.oxc, p, q) for s in slices
                       for p, q in zip(s.free_by_frame.get(a, ()), s.free_by_frame.get(b, ()))]
            if changes:
                yield target, None, changes[:room]

        for donor, count in sorted(counts.items()):
            if donor == target or count <= (1 if donor in demand else 0):
                continue
            shared = next((frame for frame in target if frame in donor), None)
            if shared is None:
                continue
            new_frame = b if shared == a else a
            room = min(uplink_ports - used[new_frame], count - (donor in demand), MAX_BATCH)
            if room <= 0:
                continue
            changes = []
            for s in slices:
                for (p, q), new_port in zip(s.links_by_pair.get(donor, ()), s.free_by_frame.get(new_frame, ())):
                    anchor, previous = (p, q) if shared == donor[0] else (q, p)
                    changes.append(PortChange(s.oxc, anchor, new_port, previous))
            if changes:
                yield target, donor, changes[:room]


def _apply_changes(changes: Sequence[PortChange]) -> None:
    touched: dict[int, OXC] = {}
    # All ports in a batch are distinct on each device by construction.
    for change in changes:
        oxc, a, b, previous = change.oxc, change.anchor, change.target, change.previous
        matrix = oxc.internal_link_matrix
        if previous is not None:
            matrix[a, previous] = matrix[previous, a] = 0
        matrix[a, b] = matrix[b, a] = 1
        touched[oxc.oxc_id] = oxc
    for oxc in touched.values():
        oxc._invalidate_free_ports_cache()


def refine_circuits(
    oxcs: Sequence[OXC],
    initial_counts: Mapping[FramePair, int],
    demand: set[FramePair],
    uplink_ports: int,
    evaluate: Callable[[Mapping[FramePair, int]], float],
    initial_tps: float,
) -> int:
    """Apply only physical changes that strictly increase the replayed effective TPS."""
    if not demand:
        return 0
    counts = dict(initial_counts)
    pairs = sorted(demand | set(counts))
    scores = {tuple(counts.get(pair, 0) for pair in pairs): initial_tps}
    current_tps = initial_tps
    evaluations = 0
    applied = 0
    for _ in range(MAX_ROUNDS):
        slices = [_read_slice(oxc) for oxc in oxcs]
        best_tps = current_tps
        best = None
        for target, donor, changes in _candidate_changes(slices, demand, counts, uplink_ports):
            # Test small steps and batches so one circuit at a time is not required.
            for size in sorted({1, min(8, len(changes)), min(32, len(changes)), len(changes)}):
                candidate = dict(counts)
                candidate[target] = candidate.get(target, 0) + size
                if donor is not None:
                    candidate[donor] -= size
                key = tuple(candidate.get(pair, 0) for pair in pairs)
                if key not in scores:
                    scores[key] = evaluate(candidate)
                    evaluations += 1
                score = scores[key]
                if math.isfinite(score) and score > best_tps + 1e-8:
                    best_tps = score
                    best = candidate, changes[:size]
                if evaluations >= MAX_EVALUATIONS:
                    break
            if evaluations >= MAX_EVALUATIONS:
                break
        if best is None:
            break
        counts, changes = best
        _apply_changes(changes)
        current_tps = best_tps
        applied += len(changes)
        if evaluations >= MAX_EVALUATIONS:
            break
    return applied
