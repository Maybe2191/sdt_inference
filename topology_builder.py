"""
按平面/框规模生成默认拓扑:GPU、交换机、OXC 及端口连接.

编号约定(默认每框 64 张卡、收敛比 1:1):
- 卡(节点)号:0 .. cards_per_frame * num_frames - 1,框 f 上卡为 f*cards_per_frame + c
- 交换机 id:num_frames*cards_per_frame .. +num_frames-1,与框一一对应
- OXC id:从 num_frames*cards_per_frame+num_frames 起(默认 64 台)

交换机总口数 = 8*cards_per_frame + OXC 侧口数;OXC 侧口数由 convergence_ratio 决定.
例如 cards_per_frame=64、1:1 时 NPU 512 + OXC 512 = 1024;
cards_per_frame=96、3:1 时 NPU 768 + OXC 256 = 1024.

OXC:oxc_id=oxc_id_base+8p+k;oxc_id_base=num_frames*cards_per_frame+num_frames.
每台 OXC(平面 p、链路 k)在各框交换机上共用对应 OXC 口段;OXC 内部连接不由本模块配置.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from algorithm import Frame, Topology, wire_switch_oxc_port_links
from switch import ConnInfo, DEFAULT_SWITCH_BANDWIDTH, OXC, Switch

CARDS_PER_FRAME_DEFAULT = 64
NUM_OXCS_DEFAULT = 64
PLANES_PER_SWITCH = 8
OXCS_PER_PLANE = 8
DEFAULT_CONVERGENCE_RATIO = "1:1"
DEFAULT_FRAME_SWITCH_BANDWIDTH = DEFAULT_SWITCH_BANDWIDTH

# 64 卡、1:1 收敛时的默认端口划分(兼容旧常量引用).
SWITCH_PORTS_TO_CARDS = PLANES_PER_SWITCH * CARDS_PER_FRAME_DEFAULT
SWITCH_PORTS_TO_OXC = SWITCH_PORTS_TO_CARDS
SWITCH_PORT_COUNT = SWITCH_PORTS_TO_CARDS + SWITCH_PORTS_TO_OXC


@dataclass(frozen=True)
class ConvergenceRatio:
    """Switch 上 NPU 侧与 OXC 侧端口数之比,如 3:1 表示 NPU:OXC = 768:256."""

    npu_ports_part: int
    oxc_ports_part: int

    def __post_init__(self) -> None:
        if self.npu_ports_part <= 0 or self.oxc_ports_part <= 0:
            raise ValueError(
                "convergence ratio parts must be positive, "
                f"got {self.npu_ports_part}:{self.oxc_ports_part}"
            )


@dataclass(frozen=True)
class SwitchPortLayout:
    """由 cards_per_frame 与 convergence_ratio 推导的交换机端口划分."""

    cards_per_frame: int
    convergence: ConvergenceRatio

    @property
    def switch_ports_to_npu(self) -> int:
        return PLANES_PER_SWITCH * self.cards_per_frame

    @property
    def switch_ports_to_oxc(self) -> int:
        return (
            self.switch_ports_to_npu
            * self.convergence.oxc_ports_part
            // self.convergence.npu_ports_part
        )

    @property
    def switch_port_count(self) -> int:
        return self.switch_ports_to_npu + self.switch_ports_to_oxc

    @property
    def ports_per_plane_on_oxc(self) -> int:
        return self.switch_ports_to_oxc // PLANES_PER_SWITCH

    @property
    def ports_per_lane_on_oxc(self) -> int:
        return self.ports_per_plane_on_oxc // OXCS_PER_PLANE


_CONVERGENCE_RATIO_RE = re.compile(r"^\s*(\d+)\s*:\s*(\d+)\s*$")


def parse_convergence_ratio(value: str | ConvergenceRatio) -> ConvergenceRatio:
    """解析 task_config 中的 convergence_ratio,如 ``3:1`` 或 ``3: 1``."""
    if isinstance(value, ConvergenceRatio):
        return value
    match = _CONVERGENCE_RATIO_RE.match(value)
    if match is None:
        raise ValueError(
            f"convergence_ratio must look like '3:1', got {value!r}"
        )
    return ConvergenceRatio(int(match.group(1)), int(match.group(2)))


def compute_switch_port_layout(
    cards_per_frame: int,
    convergence_ratio: str | ConvergenceRatio = DEFAULT_CONVERGENCE_RATIO,
) -> SwitchPortLayout:
    """根据每框卡数与收敛比计算 Switch 端口划分."""
    if cards_per_frame <= 0:
        raise ValueError(f"cards_per_frame must be positive, got {cards_per_frame}")
    layout = SwitchPortLayout(
        cards_per_frame=cards_per_frame,
        convergence=parse_convergence_ratio(convergence_ratio),
    )
    if layout.switch_ports_to_oxc <= 0:
        raise ValueError(
            f"convergence_ratio {layout.convergence.npu_ports_part}:"
            f"{layout.convergence.oxc_ports_part} yields non-positive OXC ports "
            f"for cards_per_frame={cards_per_frame}"
        )
    if layout.switch_ports_to_oxc % PLANES_PER_SWITCH != 0:
        raise ValueError(
            f"OXC port count {layout.switch_ports_to_oxc} must divide evenly by "
            f"{PLANES_PER_SWITCH} planes"
        )
    if layout.ports_per_plane_on_oxc % OXCS_PER_PLANE != 0:
        raise ValueError(
            f"OXC ports per plane {layout.ports_per_plane_on_oxc} must divide evenly "
            f"by {OXCS_PER_PLANE} lanes"
        )
    return layout


def card_node_id(frame_id: int, card_index: int, *, cards_per_frame: int) -> int:
    """框内卡下标 card_index -> 全局节点号."""
    return frame_id * cards_per_frame + card_index


def switch_id_for_frame(frame_id: int, *, num_frames: int, cards_per_frame: int) -> int:
    """框号 -> 交换机 id."""
    return num_frames * cards_per_frame + frame_id


def switch_port_for_plane_card(
    plane: int,
    card_index: int,
    *,
    cards_per_frame: int,
) -> int:
    """平面 p、框内卡下标 c -> 交换机 NPU 侧本地端口."""
    return plane * cards_per_frame + card_index


def switch_port_for_oxc(
    plane: int,
    lane: int,
    lane_offset: int,
    *,
    layout: SwitchPortLayout,
) -> int:
    """平面 p、OXC 链路 lane、lane 内偏移 -> 各框交换机上相同的 OXC 侧端口号."""
    return (
        layout.switch_ports_to_npu
        + plane * layout.ports_per_plane_on_oxc
        + lane * layout.ports_per_lane_on_oxc
        + lane_offset
    )


def oxc_id_base(*, num_frames: int, cards_per_frame: int) -> int:
    """首台 OXC 的全局 id(紧接最后一台 switch_id 之后)."""
    return num_frames * cards_per_frame + num_frames


def oxc_id_for_plane_lane(
    plane: int,
    lane: int,
    *,
    num_frames: int,
    cards_per_frame: int,
) -> int:
    """平面 p、平面内链路 k(0..7) -> OXC id."""
    return oxc_id_base(num_frames=num_frames, cards_per_frame=cards_per_frame) + (
        plane * OXCS_PER_PLANE + lane
    )


def build_switch_for_frame(
    frame_id: int,
    *,
    num_frames: int,
    layout: SwitchPortLayout,
) -> Switch:
    """单框交换机:NPU 侧接卡,OXC 侧由 wire_switch_oxc_port_links 写入."""
    sid = switch_id_for_frame(
        frame_id, num_frames=num_frames, cards_per_frame=layout.cards_per_frame
    )
    port_links: dict[int, ConnInfo] = {}
    for plane in range(PLANES_PER_SWITCH):
        for card_index in range(layout.cards_per_frame):
            local_port = switch_port_for_plane_card(
                plane, card_index, cards_per_frame=layout.cards_per_frame
            )
            node_id = card_node_id(
                frame_id, card_index, cards_per_frame=layout.cards_per_frame
            )
            port_links[local_port] = ConnInfo(node_id=node_id, node_port=plane)
    return Switch(
        switch_id=sid,
        port_count=layout.switch_port_count,
        port_links=port_links,
        bandwidth=DEFAULT_FRAME_SWITCH_BANDWIDTH,
    )


def build_oxc_for_plane_lane(
    plane: int,
    lane: int,
    *,
    num_frames: int,
    layout: SwitchPortLayout,
) -> OXC:
    """
    单台 OXC(平面 plane、链路 lane).

    对每个框 attach ports_per_lane_on_oxc 条,接该框交换机 OXC 口段(各框端口号相同).
    不配置 OXC 内部连接矩阵.
    """
    cards_per_frame = layout.cards_per_frame
    oxc_id = oxc_id_for_plane_lane(
        plane, lane, num_frames=num_frames, cards_per_frame=cards_per_frame
    )
    ports_per_lane = layout.ports_per_lane_on_oxc
    port_count = num_frames * ports_per_lane
    attachments: dict[int, ConnInfo] = {}

    for frame_id in range(num_frames):
        sw_id = switch_id_for_frame(
            frame_id, num_frames=num_frames, cards_per_frame=cards_per_frame
        )
        for lane_offset in range(ports_per_lane):
            oxc_port = frame_id * ports_per_lane + lane_offset
            sw_port = switch_port_for_oxc(
                plane, lane, lane_offset, layout=layout
            )
            attachments[oxc_port] = ConnInfo(node_id=sw_id, node_port=sw_port)

    oxc = OXC(
        oxc_id=oxc_id,
        port_count=port_count,
        port_switch_attachment=attachments,
    )
    for frame_id in range(num_frames):
        oxc.switch_id_to_frame[
            switch_id_for_frame(
                frame_id, num_frames=num_frames, cards_per_frame=cards_per_frame
            )
        ] = frame_id
    return oxc


def build_plane_mesh_topology(
    num_frames: int,
    *,
    cards_per_frame: int = CARDS_PER_FRAME_DEFAULT,
    convergence_ratio: str | ConvergenceRatio = DEFAULT_CONVERGENCE_RATIO,
    num_oxcs: int = NUM_OXCS_DEFAULT,
) -> Topology:
    """
    构建 n 框默认拓扑.

    Parameters
    ----------
    num_frames:
        框数 n.
    cards_per_frame:
        每框 GPU 数,默认 64;卡号 0 .. cards_per_frame*n-1.
    convergence_ratio:
        Switch 上 NPU:OXC 端口数之比,默认 ``1:1``.
    num_oxcs:
        OXC 数量,默认 64(=8 平面 × 每平面 8 台).

    Returns
    -------
    Topology
        frames 与 oxcs 已填充;tasks 为空.
    """
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    if num_oxcs != NUM_OXCS_DEFAULT:
        raise ValueError(
            f"num_oxcs must be {NUM_OXCS_DEFAULT} for default plane/lane layout, "
            f"got {num_oxcs}"
        )
    layout = compute_switch_port_layout(cards_per_frame, convergence_ratio)
    frames: dict[int, Frame] = {}
    for frame_id in range(num_frames):
        sw = build_switch_for_frame(frame_id, num_frames=num_frames, layout=layout)
        frames[frame_id] = Frame(frame_id=frame_id, switches=(sw,))

    oxcs: dict[int, OXC] = {}
    for plane in range(PLANES_PER_SWITCH):
        for lane in range(OXCS_PER_PLANE):
            oxc = build_oxc_for_plane_lane(
                plane, lane, num_frames=num_frames, layout=layout
            )
            oxcs[oxc.oxc_id] = oxc

    wire_switch_oxc_port_links(frames, oxcs)

    topo = Topology.from_mapping(frames=frames, oxcs=oxcs, tasks=None)
    topo.switch_ports_to_cards = layout.switch_ports_to_npu
    topo.switch_oxc_ports = layout.switch_ports_to_oxc
    return topo


def topology_links_output_path(
    num_frames: int,
    *,
    cards_per_frame: int = CARDS_PER_FRAME_DEFAULT,
    output_dir: str | Path | None = None,
) -> Path:
    """拓扑连接导出文件路径,文件名含框数与每框卡数."""
    directory = (
        Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent
    )
    return directory / f"topology_links_frames{num_frames}_cards{cards_per_frame}.txt"


def write_topology_links_to_file(
    topo: Topology,
    path: str | Path,
    *,
    cards_per_frame: int = CARDS_PER_FRAME_DEFAULT,
) -> Path:
    """将所有交换机端口与 OXC 链路写入文件."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        print_topology_links(topo, cards_per_frame=cards_per_frame, file=f)
    return out_path


def print_topology_links(
    topo: Topology,
    *,
    cards_per_frame: int = CARDS_PER_FRAME_DEFAULT,
    file: object | None = None,
) -> None:
    """打印所有交换机端口接线与 OXC 对外连接(委托 algorithm.print_topology_connections)."""
    from algorithm import print_topology_connections

    print_topology_connections(topo, file=file)


def describe_topology(
    num_frames: int,
    *,
    cards_per_frame: int = CARDS_PER_FRAME_DEFAULT,
    convergence_ratio: str | ConvergenceRatio = DEFAULT_CONVERGENCE_RATIO,
) -> str:
    """返回拓扑编号与接线规则的简要说明."""
    n = num_frames
    layout = compute_switch_port_layout(cards_per_frame, convergence_ratio)
    c = layout.cards_per_frame
    lines = [
        f"框数 n={n}, 每框 {c} 卡, 卡号 [0, {n * c})",
        f"收敛比 NPU:OXC = {layout.convergence.npu_ports_part}:"
        f"{layout.convergence.oxc_ports_part}",
        f"交换机 id [{n * c}, {n * c + n}), 每框 1 台, {layout.switch_port_count} 口 "
        f"(NPU {layout.switch_ports_to_npu}, OXC {layout.switch_ports_to_oxc})",
        f"OXC id [{oxc_id_base(num_frames=n, cards_per_frame=c)}, "
        f"{oxc_id_base(num_frames=n, cards_per_frame=c) + NUM_OXCS_DEFAULT}), "
        f"每台端口数 {n * layout.ports_per_lane_on_oxc}",
        f"交换机 [0,{layout.switch_ports_to_npu}): 口 p*{c}+c -> 卡 node_id;node_port=平面 p",
        f"交换机 [{layout.switch_ports_to_npu},{layout.switch_port_count}): "
        f"平面 p 内 OXC k 用口 "
        f"{layout.switch_ports_to_npu}+p*{layout.ports_per_plane_on_oxc}+k*"
        f"{layout.ports_per_lane_on_oxc} .. +{layout.ports_per_lane_on_oxc - 1}",
        "OXC: oxc_id=oxc_id_base+8p+k; 口 f*lane_ports.. -> 框 f 交换机(同上端口号)",
        "OXC 内部连接: 不在此生成(由其它流程配置)",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="构建平面 mesh 拓扑并导出连接清单")
    parser.add_argument(
        "-n",
        "--num-frames",
        type=int,
        default=4,
        help="框数 (默认 4)",
    )
    parser.add_argument(
        "-c",
        "--cards-per-frame",
        type=int,
        default=CARDS_PER_FRAME_DEFAULT,
        help="每框 GPU 数 (默认 64)",
    )
    parser.add_argument(
        "--convergence-ratio",
        default=DEFAULT_CONVERGENCE_RATIO,
        help="Switch NPU:OXC 端口比 (默认 1:1)",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录 (默认: 本脚本所在目录)",
    )
    args = parser.parse_args()

    topo = build_plane_mesh_topology(
        args.num_frames,
        cards_per_frame=args.cards_per_frame,
        convergence_ratio=args.convergence_ratio,
    )
    out_path = topology_links_output_path(
        args.num_frames,
        cards_per_frame=args.cards_per_frame,
        output_dir=args.output_dir,
    )
    write_topology_links_to_file(topo, out_path, cards_per_frame=args.cards_per_frame)
    print(
        describe_topology(
            args.num_frames,
            cards_per_frame=args.cards_per_frame,
            convergence_ratio=args.convergence_ratio,
        )
    )
    print(f"连接清单已写入: {out_path.resolve()}")
