"""
交换机端口与经 OXC 的互联.

端口编号均从 0 起:交换机本地端口范围为 0 .. port_count - 1;OXC 端口为
0 .. port_count - 1.OXC 用 port_switch_attachment 记录各 OXC 口所接交换机
(ConnInfo:node 为交换机 id/port),internal_link_matrix 为 port_count×port_count
全 0/1 邻接矩阵表示 OXC 内部端口连接;
Switch 通过 ConnInfo
记录本地端口所接节点(node_id / node_port,可为 OXC 等).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterator, Mapping

if TYPE_CHECKING:
    from algorithm import LinkBandwidthAllocationQueue

import numpy as np

DEFAULT_SWITCH_BANDWIDTH = 400.0


@dataclass(frozen=True)
class ConnInfo:
    """连接信息:节点编号 node_id 与该侧 node_port(交换机或 OXC 等)."""

    node_id: int
    node_port: int

    def __post_init__(self) -> None:
        if self.node_port < 0:
            raise ValueError("node_port must be >= 0")


def _new_zero_link_matrix(port_count: int) -> np.ndarray:
    return np.zeros((port_count, port_count), dtype=np.int8)


def _validate_internal_link_matrix(matrix: np.ndarray, port_count: int) -> None:
    if matrix.shape != (port_count, port_count):
        raise ValueError(
            f"internal_link_matrix shape {matrix.shape} != "
            f"({port_count}, {port_count})"
        )
    if not np.all((matrix == 0) | (matrix == 1)):
        raise ValueError("internal_link_matrix values must be 0 or 1")


@dataclass
class OXC:
    """
    OXC 设备.

    - oxc_id:OXC 标识
    - port_count:OXC 端口数,合法端口 0 .. port_count - 1
    - port_switch_attachment:OXC 端口 -> 所接交换机 ConnInfo
    - internal_link_matrix:port_count × port_count 全 0 矩阵,连接处置 1(对称)
    """

    oxc_id: int
    port_count: int
    port_switch_attachment: dict[int, ConnInfo] = field(default_factory=dict)
    switch_id_to_frame: dict[int, int] = field(default_factory=dict)
    internal_link_matrix: np.ndarray = field(
        default_factory=lambda: np.empty((0, 0), dtype=np.int8)
    )

    def __post_init__(self) -> None:
        if self.port_count < 0:
            raise ValueError("port_count must be non-negative")
        if self.internal_link_matrix.size == 0:
            self.internal_link_matrix = _new_zero_link_matrix(self.port_count)
        else:
            _validate_internal_link_matrix(self.internal_link_matrix, self.port_count)
        for oxc_port in self.port_switch_attachment:
            self._validate_oxc_port(oxc_port)

    def _validate_oxc_port(self, port: int) -> None:
        if not (0 <= port < self.port_count):
            raise ValueError(
                f"oxc port {port} out of range 0..{self.port_count - 1} "
                f"(oxc_id={self.oxc_id!r})"
            )

    def _oxc_ports_for_frame(self, frame_id: int) -> list[int]:
        """返回 port_switch_attachment 中接在指定框上的全部 OXC 端口(可多个)."""
        ports = sorted(
            oxc_port
            for oxc_port, conn in self.port_switch_attachment.items()
            if self.switch_id_to_frame.get(conn.node_id) == frame_id
        )
        if not ports:
            raise ValueError(
                f"no oxc port attached to frame {frame_id} (oxc_id={self.oxc_id!r})"
            )
        return ports

    def _pick_oxc_port_pair_for_frames(
        self,
        frame_id_a: int,
        frame_id_b: int,
        link_matrix: np.ndarray | None = None,
    ) -> tuple[int, int]:
        """在两侧框的 OXC 端口中任选一对尚未内部连通的端口."""
        matrix = self.internal_link_matrix if link_matrix is None else link_matrix
        rows_all_zero = np.all(matrix == 0, axis=1)
        cols_all_zero = np.all(matrix == 0, axis=0)
        free_ports = rows_all_zero & cols_all_zero
        for port_a in self._oxc_ports_for_frame(frame_id_a):
            if not free_ports[port_a]:
                continue
            for port_b in self._oxc_ports_for_frame(frame_id_b):
                if free_ports[port_b]:
                    return port_a, port_b
        raise ValueError(
            f"no free oxc port pair between frames "
            f"({frame_id_a}, {frame_id_b}) (oxc_id={self.oxc_id!r})"
        )

    def check_link(
        self,
        frame_a: int,
        frame_b: int,
        link_matrix: np.ndarray | None = None,
    ) -> bool:
        """
        判断能否在 frame_a 与 frame_b 之间再增加一条内部连接.

        在 link_matrix(默认 self.internal_link_matrix)上判断:
        两框不同,两侧各有至少一个已附着 OXC 口,且存在一对尚未连通的端口.
        """
        if frame_a == frame_b:
            return False
        matrix = self.internal_link_matrix if link_matrix is None else link_matrix
        _validate_internal_link_matrix(matrix, self.port_count)
        try:
            ports_a = self._oxc_ports_for_frame(frame_a)
            ports_b = self._oxc_ports_for_frame(frame_b)
        except ValueError:
            return False
        rows_all_zero = np.all(matrix == 0, axis=1)
        cols_all_zero = np.all(matrix == 0, axis=0)
        free_ports = rows_all_zero & cols_all_zero
        return any(
            free_ports[port_a] and free_ports[port_b]
            for port_a in ports_a
            for port_b in ports_b
        )

    def available_port_pairs(self) -> list[tuple[int, int]]:
        """
        返回仍可建立内部连接的框对 (frame_id_a, frame_id_b)(frame_id_a < frame_id_b).

        在已附着且能解析框号的 OXC 端口中,若存在分属两框且尚未连通的端口对,
        则计入该框对(同一框对只出现一次).无可连框对时返回空列表.
        """
        # attached_ports = sorted(self.port_switch_attachment)
        # frame_pairs: set[tuple[int, int]] = set()
        # for i, port_a in enumerate(attached_ports):
        #     frame_a = self.switch_id_to_frame.get(
        #         self.port_switch_attachment[port_a].node_id
        #     )
        #     if frame_a is None:
        #         continue
        #     for port_b in attached_ports[i + 1 :]:
        #         frame_b = self.switch_id_to_frame.get(
        #             self.port_switch_attachment[port_b].node_id
        #         )
        #         if frame_b is None or frame_a == frame_b:
        #             continue
        #         if not self.internal_link_matrix[port_a, port_b]:
        #             fa, fb = (
        #                 (frame_a, frame_b) if frame_a < frame_b else (frame_b, frame_a)
        #             )
        #             frame_pairs.add((fa, fb))
        # return sorted(frame_pairs)
        frame_ids = sorted(
            {
                fid
                for conn in self.port_switch_attachment.values()
                if (fid := self.switch_id_to_frame.get(conn.node_id)) is not None
            }
        )
        frame_pairs: list[tuple[int, int]] = []
        for i, frame_a in enumerate(frame_ids):
            for frame_b in frame_ids[i + 1 :]:
                if self.check_link(frame_a, frame_b):
                    frame_pairs.append((frame_a, frame_b))
        return frame_pairs

    def score_link_bandwidth_allocations(
        self, link_bandwidth_allocations: LinkBandwidthAllocationQueue
    ) -> int:
        """
        按 iter_by_benefit_desc 顺序评估分配堆.
        - -1:堆为空,或首条不可连接
        - >= 0:首条可连;分值=剩余条目优先级从高到低的可连接的数目
        """
        allocations = list(link_bandwidth_allocations.iter_by_benefit_desc())
        if not allocations:
            return -1
        sim_matrix = self.internal_link_matrix.copy()
        first = allocations[0]
        if not self.check_link(first.frame_id_a, first.frame_id_b, sim_matrix):
            return -1
        self.add_link(first.frame_id_a, first.frame_id_b, sim_matrix)
        score = 0
        for allocation in allocations[1:]:
            if self.check_link(
                allocation.frame_id_a,
                allocation.frame_id_b,
                sim_matrix,
            ):
                self.add_link(
                    allocation.frame_id_a,
                    allocation.frame_id_b,
                    sim_matrix,
                )
                score += 1
        return score

    def attach_switch_port(
        self,
        oxc_port: int,
        switch_id: int,
        switch_port: int,
        frame_id: int,
    ) -> None:
        """登记 OXC 端口所接交换机,并记录该交换机所属框号."""
        self._validate_oxc_port(oxc_port)
        if switch_port < 0:
            raise ValueError("switch_port must be >= 0")
        if oxc_port in self.port_switch_attachment:
            raise ValueError(
                f"oxc port {oxc_port} already attached (oxc_id={self.oxc_id!r})"
            )
        self.switch_id_to_frame[switch_id] = frame_id
        self.port_switch_attachment[oxc_port] = ConnInfo(
            node_id=switch_id,
            node_port=switch_port,
        )

    def add_link(
        self,
        frame_id_a: int,
        frame_id_b: int,
        link_matrix: np.ndarray | None = None,
    ) -> None:
        """
        按框号在 port_switch_attachment 中各取一侧 OXC 端口(可有多口),
        任选一对尚未连通的端口,在邻接矩阵上置 1(对称).

        link_matrix 为 None 时修改 self.internal_link_matrix;
        否则在传入矩阵上修改(用于评分等模拟建链,不改变 OXC 实际状态).
        """
        if frame_id_a == frame_id_b:
            raise ValueError("frame_id_a and frame_id_b must differ")
        matrix = self.internal_link_matrix if link_matrix is None else link_matrix
        port_a, port_b = self._pick_oxc_port_pair_for_frames(
            frame_id_a, frame_id_b, link_matrix=matrix
        )
        matrix[port_a, port_b] = 1
        matrix[port_b, port_a] = 1

    def switch_attachment_at(self, oxc_port: int) -> tuple[int, int] | None:
        """返回 OXC 端口所接 (switch_id, switch_port);无记录则 None."""
        conn = self.port_switch_attachment.get(oxc_port)
        if conn is None:
            return None
        return (conn.node_id, conn.node_port)

    def iter_internal_links(self) -> Iterator[tuple[int, int]]:
        """按端口对 (i, j)(i < j)遍历 OXC 内部连接."""
        rows, cols = np.where(np.triu(self.internal_link_matrix, k=1))
        for i, j in zip(rows.tolist(), cols.tolist()):
            yield (i, j)

    @classmethod
    def from_mapping(
        cls,
        oxc_id: int,
        port_count: int,
        *,
        port_switch_attachment: Mapping[int, ConnInfo] | None = None,
        internal_link_matrix: np.ndarray | list[list[int]] | None = None,
    ) -> OXC:
        attachments = dict(port_switch_attachment or {})
        if internal_link_matrix is None:
            matrix = _new_zero_link_matrix(port_count)
        else:
            matrix = np.asarray(internal_link_matrix, dtype=np.int8)
        _validate_internal_link_matrix(matrix, port_count)
        oxc = cls(
            oxc_id,
            port_count,
            attachments,
            internal_link_matrix=matrix,
        )
        for a, b in oxc.iter_internal_links():
            if a not in attachments or b not in attachments:
                raise ValueError(f"internal link {a, b} missing port_switch_attachment")
        return oxc


@dataclass
class Switch:
    """
    switch_id:交换机标识.
    port_count:本地端口数;合法 local_port 为 0 .. port_count - 1.
    port_links:初始可空,之后用 add_link 登记;同一 local_port 重复登记会报错.
    bandwidth:侧带宽容量或可用带宽(非负).
    """

    switch_id: int
    port_count: int
    port_links: dict[int, ConnInfo] = field(default_factory=dict)
    bandwidth: float = DEFAULT_SWITCH_BANDWIDTH

    def __post_init__(self) -> None:
        if self.port_count < 0:
            raise ValueError("port_count must be non-negative")
        if self.bandwidth < 0:
            raise ValueError("bandwidth must be non-negative")
        for lp, link in list(self.port_links.items()):
            self._validate_link(lp, link)

    def _validate_link(self, local_port: int, link: ConnInfo) -> None:
        if not (0 <= local_port < self.port_count):
            raise ValueError(
                f"local port {local_port} out of range 0..{self.port_count - 1} "
                f"(switch_id={self.switch_id!r})"
            )

    def add_link(self, local_port: int, link: ConnInfo) -> None:
        """登记一条端口连接;该本地端口已有连接时抛出 ValueError."""
        if local_port in self.port_links:
            raise ValueError(
                f"local port {local_port} already has a link (switch_id={self.switch_id!r})"
            )
        self._validate_link(local_port, link)
        self.port_links[local_port] = link

    def link_at(self, local_port: int) -> ConnInfo | None:
        """返回本地端口上的节点跳接;若无记录则 None."""
        return self.port_links.get(local_port)

    def iter_links(self) -> Iterator[tuple[int, ConnInfo]]:
        """按本地端口号排序遍历已记录的连接."""
        for lp in sorted(self.port_links):
            yield lp, self.port_links[lp]

    @classmethod
    def from_mapping(
        cls,
        switch_id: int,
        port_count: int,
        port_links: Mapping[int, ConnInfo],
        *,
        bandwidth: float = DEFAULT_SWITCH_BANDWIDTH,
    ) -> Switch:
        return cls(switch_id, port_count, dict(port_links), bandwidth)


if __name__ == "__main__":
    oxc = OXC(oxc_id=1, port_count=32)
    oxc.attach_switch_port(2, switch_id=101, switch_port=0, frame_id=0)
    oxc.attach_switch_port(17, switch_id=202, switch_port=6, frame_id=1)
    oxc.add_link(frame_id_a=0, frame_id_b=1)
    print(oxc.oxc_id, oxc.port_switch_attachment, oxc.internal_link_matrix)

    sw101 = Switch(101, 48)
    sw101.add_link(0, ConnInfo(node_id=1, node_port=2))

    sw202 = Switch(202, 48)
    sw202.add_link(6, ConnInfo(node_id=1, node_port=17))

    print(sw101.switch_id, sw101.link_at(0))
    print(sw202.switch_id, sw202.link_at(6))
