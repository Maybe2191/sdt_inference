# set2_qwen：按物理端口比较 Clos、固定布线 OXC 和均匀拓扑

Scheme1 的三种拓扑共用按 240 ns 标定的 Clos 计算时间。忽略同框流量时，Clos 为 **4,351,084.31 TPS**，固定布线 OXC 为 **4,333,380.12 TPS**，均匀拓扑为 **4,039,038.78 TPS**。Clos 比固定布线 OXC 高 **0.408554%**。数值由通信模型计算，未进行 NPU 实机测试。

## 1. 保持的条件与比较边界

| 项目 | Clos | OXC / 均匀 |
|---|---|---|
| 用例 | `set2_qwen_96NPU` | `set2_qwen` |
| 框数、每框卡数 | 4 × 96 | 5 × 64 |
| 收敛比 | 3:1 | 1:1 |
| 每框上联端口 | 256 | 512 |
| 有效单端口速率 | 400 × 0.75 = 300 Gb/s | 同左 |
| 每框收、发预算 | 各 76.8 Tb/s | 各 153.6 Tb/s |
| 每卡收、发预算 | 各 8 × 300 = 2.4 Tb/s | 同左 |
| 32 卡 A 池接收上限 | 76.8 Tb/s | 76.8 Tb/s |
| 跨框转发补偿 | 240 + 400 = 640 ns/阶段 | 240 ns/阶段 |
| 计算时间 | 读取按 240 ns 标定的快照 | 同一份快照 |
| 框间连接 | 核心按无阻塞；每框独立预算 | OXC 固定原有 82 / 430 条光路；均匀按现有逻辑限制每对最多 128 条 |

保留仓库原始布放，不做等框数、等上联预算替换，也不执行新一轮布放搜索。Clos 的原始 8K P 位于框 1，A/F 位于框 2；它与此前讨论的“移动 32 张 P 到 A/F 同框”属于不同实验。该布放改动没有用于生成本次目标数值，因此没有加入本次复现。

固定 OXC 布线为 `0↔1:430, 0↔2:82, 2↔3:82, 3↔4:430`，共 1,024 条无向物理连接。两条 KP 各有 82 条，两条 PA 各有 430 条。复现程序会在实际 64 个 OXC 分片上建立这些连接并核对矩阵，端口不足即报错。它不调用新的 OXC 布线优化。

**必须保留的两个口径说明：**

- 目标数字采用原程序的“只统计跨框通信”口径，同框流量不进入计时。新模型提供 `include` 模式，将同框流量也投影到卡 TX/RX，采用 120 ns 本地转发补偿。两种结果分别输出。
- 原始用例的 EP 字段不完全一致：Clos 的 32K 任务有 `H=4096, topK=8, model_layers=94`，8K 任务没有；OXC 两个任务均没有这些字段。本次保留原配置，因此不能据此宣称是相同完整 EP 工作负载下的拓扑优劣。公平评估补齐 EP 字段、改变布放或重新优化 OXC 时，应另行冻结输入、重跑比较。

这些条件说明本结果只回答“原收敛比、原布放、固定 OXC 布线下，改进通信计时与端口调度会得到什么”。它不证明 Clos 在重新优化 OXC 后仍领先。

## 2. 修改方案

旧 Clos V1 把全部活动框对的流量放入一个全局 `256 × 300 Gb/s` 带宽池，使用最终算法分配带宽作权重。这样不同框、不同方向的流也会争用同一全局预算。OXC 旧计时则直接使用框对分配带宽，没有共同的 32 卡端侧接收上限。

新模式显式建立以下资源：

1. 每框独立 `up(frame)` / `down(frame)`，上联容量由既有收敛比推导；收发方向分开。
2. 每张卡独立 `tx(card)` / `rx(card)`，每方向容量为 2.4 Tb/s。资源键使用真实卡号，不使用任务名；共享或部分重叠的 K 池不会重复获得容量。
3. OXC 再约束 `circuit(src_frame, dst_frame)`，容量为原光路条数 × 300 Gb/s。反向使用独立方向容量。
4. 同框流量在 `include` 模式下只占卡端口，不占框间上联或光路。

对每条按卡数比例投影的流，调度速率满足每个资源的约束：

\[
\sum_{f\ni e} a_{f,e}r_f\le C_e.
\]

卡资源上的系数 `a` 为该流分摊到单卡的比例；框间端口及光路上的系数为 1。源/目的卡在同一框内按均匀流量模型处理，不模拟单卡热点差异。

任务依次执行 `KP → PA → KA → FA`。任务之间没有全局阶段屏障。`ttft-priority` 按 TTFT 门限从小到大分级；本用例的 8K 为 1 s、32K 为 6 s，因此 8K 优先。相同优先级内按流量比例渐进分配，某条流的瓶颈资源饱和后，其余无该瓶颈的流仍可增加速率。低优先级可以使用高优先级没有占用的资源。

每次流完成、阶段转发补偿结束后重新分配。完成流立即释放传输容量，下一阶段在前一阶段完成后启动。`fair` 对照项去掉任务间优先级，保留相同物理约束。

`FA` 次数由 `model_layers × (output_tokens − 1)` 推导，没有把 94、999 或两个任务硬编码进求解器。单流 FA 合并重复序列化并累加转发补偿，沿用产生目标数字的近似；多流 FA 保留逐层屏障。**合并 FA 时不逐层插入可被别的任务利用的转发空隙**，因此这仍是通信窗口近似，而不是完整的分层计算/通信时间线。没有实现按层 KV 就绪即传或计算通信重叠。

标定使用原 Clos 带宽分配。建链搜索保留原有 120 ns 口径，以保持带宽分配可比；在固定的分配上，用 240 ns 重算各阶段通信时间，再按原有 α 推导 TTFT 和每步 TBT 的计算时间。三种拓扑读取同一份 `compute_time_reference.json`。Clos 的 400 ns 额外补偿只在最终跨框通信评估中生效。读取旧的 120 ns 标定文件时会提示重新生成。

有效 TPS 继续使用仓库当前公式：

\[
\mathrm{TPS}_{eff}=\sum_{i:\;TTFT_i\le S_i^{TTFT},\;TBT_i\le S_i^{TBT}}
\frac{BS_i L_{out,i}}{T^{comm}_{i,total}+T^{compute}_{i,TTFT}+(L_{out,i}-1)T^{compute}_{i,TBT}}.
\]

这里的 TBT 是第一次 Decode 的通信时间加固定计算时间；总时间由整个通信窗口结束时刻计算，不用第一次 TBT 直接乘以全部 Decode 步数。

## 3. 具体改动文件

| 文件 | 代码改动 |
|---|---|
| `algorithm.py` | 增加 `--communication-model port-shared`、`--port-scheduling`、`--port-local-traffic`、`--local-forward-delay-ns`；`Topology.compute_effective_tps()` 接入新模拟器；保留此前 `--compute-time-case` 冻结计算时间修复；用累计阶段完成时刻输出新模型日志。 |
| `port_scheduler.py` | `build_workloads()` 按卡、框、方向生成资源；`allocate_rates()` 执行优先级和渐进带宽分配；`simulate()` 在完成事件后重算速率，输出 TTFT、首步 TBT、完整通信时间。 |
| `task.py` | 在带宽搜索、标定和评估之间临时切换阶段补偿，退出后恢复调用者的设置。 |
| `reproduce_set2_ports.py` | 使用同一份快照评估三种拓扑，输出标定补偿和评估补偿、配置哈希、光路矩阵及逐任务指标。 |
| `experiments/set2_port_scheduler/compute_time_reference.json` | 保存 Scheme1 按 240 ns 重新标定的计算时间。 |
| `experiments/set2_port_scheduler/fixed_oxc_links.json` | 保存原 82/430 光路数量及来源提交。 |
| `tests/test_port_scheduler.py` | 检查物理容量、共享端点、双向独立、事件释放、阶段依赖、FA 次数、KA 归属、冻结计算、SLO 门限和目标数字。 |
| `results/set2_port_comparison*.json` | 两种同框通信口径的实跑输出。 |

核心接入位置为：

```python
if self.communication_model == "port-shared":
    return self._compute_effective_tps_port_shared()
```

新方法将 `build_workloads(...) → simulate(...)` 的 `(ttft_s, tbt_s, total_s)` 交给现有 `_effective_tps_from_comm_times()`，沿用 SLO 筛选和各实例 TPS 求和。默认通信模型仍为 `legacy`。两种模型的命令行默认评估补偿均按拓扑选择，`--stage-forward-delay-ns` 可以显式覆盖通信评估值。

普通 `algorithm.py --mode oxc` 的非 Clos 用例会独立构建贪心和均匀两套物理布线，用相同计算时间、转发补偿和通信模型评估，取有效 TPS 较高者作为起点。`port-shared` 从该起点继续搜索两类物理操作：使用同一台 OXC 上的空闲端口增加光路，或保留一条光路的一端、将另一端改接至同机的空闲端口。搜索保留每条有流量的已连框对的最后一条光路。每步用端口仿真和同一 SLO 门限重新计算有效 TPS，只应用提高 TPS 的操作。

搜索最多进行 16 轮、6000 次候选评分，每批最多调整 128 条光路。最终重放实际物理布线确认得分。日志记录贪心候选、均匀候选、初始方案、优化后 TPS 和最终选择。`legacy` 使用原有按阶段带宽评估的候选择优。精确重现 82/430 原布线应使用专用复现入口，该入口评估指定布线。

## 4. 复现命令

在仓库根目录执行，使用 Python 3.10+ 和仓库原有 NumPy 依赖，无新增第三方依赖：

```bash
python reproduce_set2_ports.py
python reproduce_set2_ports.py --include-local --output results/set2_port_comparison_local.json
python -m unittest discover -s tests -v
```

同一条复现命令支持 Windows PowerShell。可选 `--scheduling fair` 进行调度策略对照，输出时使用不同 `--output` 路径。

| 计时口径 | Clos TPS | 固定布线 OXC TPS | 均匀 TPS | Clos 相对 OXC |
|---|---:|---:|---:|---:|
| 忽略同框通信 | 4,351,084.312932 | 4,333,380.123310 | 4,039,038.779897 | +0.408554% |
| 计入同框通信 | 4,350,894.156085 | 4,333,380.123310 | 4,039,038.779897 | +0.404166% |

原口径的逐任务结果：

| 拓扑 / 输入 | TTFT (ms) | 首步 TBT (ms) | 有效 TPS |
|---|---:|---:|---:|
| Clos / 8K | 7.453774 | 0 | 4,293,127.228167 |
| Clos / 32K | 0.925789 | 1.046074 | 57,957.084765 |
| 固定 OXC / 8K | 7.497131 | 0 | 4,268,299.259311 |
| 固定 OXC / 32K | 3.393646 | 0.488791 | 65,080.864000 |
| 均匀 / 8K | 8.051833 | 0 | 3,974,250.277845 |
| 均匀 / 32K | 5.612453 | 0.488791 | 64,788.502052 |

8K 的 TBT=0 来自该历史配置缺少 EP 量且冻结计算快照 TBT=0，不是实机 Decode 无耗时。Clos 的 32K TTFT 在忽略同框模式下较小，是因为该任务 P/A 同框部分被略去；应结合 `include` 模式看完整端侧争用。

8K 的 KP 和 PA 均跨框。Clos 的两段传输与补偿合计 `20.809777 + 578.049365 + 2×0.640 = 600.139142 µs`。固定 OXC 的 KP 受 82 条光路限制，两段合计 `64.967109 + 578.049365 + 2×0.240 = 643.496474 µs`。两边加相同的标定计算时间 6.853634831 ms，得到表中的 TTFT。

专用复现入口直接用已提交的快照。用通用入口切换用例或数据量方案时，先运行第一条命令生成该方案的计算时间，再运行后三条。普通 OXC 入口会重新建链并择优，固定 82/430 布线的对比请用专用入口。

```bash
python algorithm.py --task-name set2_qwen_96NPU --mode oxc --t-mode actual --data-volume-scheme scheme1
python algorithm.py --task-name set2_qwen_96NPU --mode oxc --t-mode actual --data-volume-scheme scheme1 --compute-time-case set2_qwen_96NPU --communication-model port-shared
python algorithm.py --task-name set2_qwen --mode oxc --t-mode actual --data-volume-scheme scheme1 --compute-time-case set2_qwen_96NPU --communication-model port-shared
python algorithm.py --task-name set2_qwen --mode uniform --t-mode actual --data-volume-scheme scheme1 --compute-time-case set2_qwen_96NPU --communication-model port-shared
```

第一条命令写入 `test_cases/set2_qwen_96NPU/compute_time_actual.json`，其余三条只读该文件。重新生成仓库里的 Scheme1 快照时，将该文件复制到 `experiments/set2_port_scheduler/compute_time_reference.json`。切换 Scheme2 或 Scheme3 时，将四条命令中的方案名一起修改，各方案分别标定。

## 5. 验证与适用范围

自动化验证覆盖数值复现、端口预算、部分重叠共享 K 池、32 卡接收约束、独立框并发、收发全双工、按流完成释放带宽、转发期间释放资源、阶段依赖、缺失光路、KA 在 TTFT/TBT 中的归属、FA 重复次数和首步 TBT、SLO 不达标归零、旧入口默认行为及标定文件只读。

测试对象是 Python 仿真逻辑。没有验证硬件 QoS 下发、真实 Clos 核心过载、队列包级竞争、OXC 重构时间、计算重叠或长时间连续请求。复现输入、逐任务结果及假设已保存在 JSON 中，后续修改条件后应重新生成结果，不能继续引用本次数值。
