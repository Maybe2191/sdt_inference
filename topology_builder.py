"""
按平面/框规模生成默认拓扑:GPU、交换机、OXC 及端口连接.

编号约定(默认每框 64 张卡):
- 卡(节点)号:0 .. cards_per_frame * num_frames - 1,框 f 上卡为 f*cards_per_frame + c
- 交换机 id:num_frames*cards_per_frame .. +num_frames-1,与框一一对应
- OXC id:从 num_frames*cards_per_frame+num_frames 起(默认 64 台),端口数 num_frames*8

交换机共 1024 口:0-511 接卡(8 平面 × 每平面 64 卡,node_port=平面号),512-1023 接 OXC.

OXC:oxc_id=oxc_id_base+8p+k;oxc_id_base=num_frames*cards_per_frame+num_frames.
每台 OXC(平面 p、链路 k)在各框交换机上共用 OXC 口 512+p*64+k*8..+7(每平面 8 台各 8 口);
OXC 口 f*8..f*8+7 接框 f 交换机(64*n+f) 的上述口;OXC 内部连接不由本模块配置.
"""

from __future__ import annotations

from pathlib import Path

from algorithm import Frame, Topology, wire_switch_oxc_port_links
from switch import ConnInfo, DEFAULT_SWITCH_BANDWIDTH, OXC, Switch

CARDS_PER_FRAME_DEFAULT = 64
NUM_OXCS_DEFAULT = 64
PLANES_PER_SWITCH = 8
PORTS_PER_PLANE = 64
OXCS_PER_PLANE = 8
PORTS_PER_PLANE_ON_OXC_SWITCH = 4
SWITCH_PORTS_TO_CARDS = PLANES_PER_SWITCH * PORTS_PER_PLANE
SWITCH_PORTS_TO_OXC = SWITCH_PORTS_TO_CARDS
SWITCH_PORT_COUNT = SWITCH_PORTS_TO_CARDS + SWITCH_PORTS_TO_OXC
DEFAULT_FRAME_SWITCH_BANDWIDTH = DEFAULT_SWITCH_BANDWIDTH


def card_node_id(frame_id: int, card_index: int, *, cards_per_frame: int) -> int:
    """框内卡下标 card_index -> 全局节点号."""
    return frame_id * cards_per_frame + card_index


def switch_id_for_frame(frame_id: int, *, num_frames: int, cards_per_frame: int) -> int:
    """框号 -> 交换机 id."""
    return num_frames * cards_per_frame + frame_id


def switch_port_for_plane_card(plane: int, card_index: int, cards_per_frame: int) -> int:
    """平面 p、框内卡下标 c -> 交换机本地端口 [0, 511]."""
    return plane * cards_per_frame + card_index


def switch_port_for_oxc(
    plane: int,
    lane: int,
    lane_offset: int,
) -> int:
    """平面 p、OXC 链路 lane、平面内偏移(0..7) -> 各框交换机上相同的 OXC 侧端口号."""
    return (
        768
        + plane * 32
        + lane * PORTS_PER_PLANE_ON_OXC_SWITCH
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
    cards_per_frame: int = CARDS_PER_FRAME_DEFAULT,
    switch_port_count: int = SWITCH_PORT_COUNT,
) -> Switch:
    """单框交换机:1024 口;[0,511] 接卡,[512,1023] 接 OXC(由 wire_switch_oxc_port_links 写入)."""
    sid = switch_id_for_frame(
        frame_id, num_frames=num_frames, cards_per_frame=cards_per_frame
    )
    port_links: dict[int, ConnInfo] = {}
    for plane in range(PLANES_PER_SWITCH):
        for card_index in range(cards_per_frame):
            local_port = switch_port_for_plane_card(plane, card_index, cards_per_frame)
            node_id = card_node_id(frame_id, card_index, cards_per_frame=cards_per_frame)
            port_links[local_port] = ConnInfo(node_id=node_id, node_port=plane)
    return Switch(
        switch_id=sid,
        port_count=switch_port_count,
        port_links=port_links,
        bandwidth=DEFAULT_FRAME_SWITCH_BANDWIDTH,
    )


def build_oxc_for_plane_lane(
    plane: int,
    lane: int,
    *,
    num_frames: int,
    cards_per_frame: int = CARDS_PER_FRAME_DEFAULT,
) -> OXC:
    """
    单台 OXC(平面 plane、链路 lane).

    对每个框 attach 8 条:OXC 口 f*8..f*8+7 接该框交换机 OXC 口
    512+p*64+lane*8..+7(各框端口号相同).不配置 OXC 内部连接矩阵.
    """
    oxc_id = oxc_id_for_plane_lane(
        plane, lane, num_frames=num_frames, cards_per_frame=cards_per_frame
    )
    port_count = num_frames * PORTS_PER_PLANE_ON_OXC_SWITCH
    attachments: dict[int, ConnInfo] = {}

    for frame_id in range(num_frames):
        sw_id = switch_id_for_frame(
            frame_id, num_frames=num_frames, cards_per_frame=cards_per_frame
        )
        for lane_offset in range(PORTS_PER_PLANE_ON_OXC_SWITCH):
            oxc_port = frame_id * PORTS_PER_PLANE_ON_OXC_SWITCH + lane_offset
            sw_port = switch_port_for_oxc(plane, lane, lane_offset)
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
    num_oxcs:
        OXC 数量,默认 64(=8 平面 × 每平面 8 台).

    Returns
    -------
    Topology
        frames 与 oxcs 已填充;tasks 为空.
    """
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    if cards_per_frame <= 0:
        raise ValueError(f"cards_per_frame must be positive, got {cards_per_frame}")
    if num_oxcs != NUM_OXCS_DEFAULT:
        raise ValueError(
            f"num_oxcs must be {NUM_OXCS_DEFAULT} for default plane/lane layout, "
            f"got {num_oxcs}"
        )
    frames: dict[int, Frame] = {}
    for frame_id in range(num_frames):
        sw = build_switch_for_frame(
            frame_id, num_frames=num_frames, cards_per_frame=cards_per_frame
        )
        frames[frame_id] = Frame(frame_id=frame_id, switches=(sw,))

    oxcs: dict[int, OXC] = {}
    for plane in range(PLANES_PER_SWITCH):
        for lane in range(OXCS_PER_PLANE):
            oxc = build_oxc_for_plane_lane(
                plane, lane, num_frames=num_frames, cards_per_frame=cards_per_frame
            )
            oxcs[oxc.oxc_id] = oxc

    wire_switch_oxc_port_links(frames, oxcs)

    return Topology.from_mapping(frames=frames, oxcs=oxcs, tasks=None)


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
    num_frames: int, *, cards_per_frame: int = CARDS_PER_FRAME_DEFAULT
) -> str:
    """返回拓扑编号与接线规则的简要说明."""
    n = num_frames
    c = cards_per_frame
    lines = [
        f"框数 n={n}, 每框 {c} 卡, 卡号 [0, {n * c})",
        f"交换机 id [{n * c}, {n * c + n}), 每框 1 台, {SWITCH_PORT_COUNT} 口",
        f"OXC id [{oxc_id_base(num_frames=n, cards_per_frame=c)}, "
        f"{oxc_id_base(num_frames=n, cards_per_frame=c) + NUM_OXCS_DEFAULT}), "
        f"每台端口数 {n * PORTS_PER_PLANE_ON_OXC_SWITCH}",
        "交换机 [0,511]: 口 p*64+c -> 卡 node_id;ConnInfo.node_port=平面 p",
        "交换机 [512,1023]: 平面 p 内 OXC k 用口 512+p*64+k*8 .. +7(各框相同)",
        "OXC: oxc_id=oxc_id_base+8p+k; 口 f*8..f*8+7 -> 框 f 交换机(同上端口号)",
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
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录 (默认: 本脚本所在目录)",
    )
    args = parser.parse_args()

    topo = build_plane_mesh_topology(args.num_frames)
    out_path = topology_links_output_path(args.num_frames, output_dir=args.output_dir)
    write_topology_links_to_file(topo, out_path)
    print(describe_topology(args.num_frames))
    print(f"连接清单已写入: {out_path.resolve()}")
