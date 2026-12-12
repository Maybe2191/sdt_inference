# set2_qwen：按物理端口复现 Clos / 固定布线 OXC 对比

本改动基于 `0914` 的 `bf7ea95d01ca5b124d6e1288dda07c9324364a2e`，将前次实验的临时计算方法接入 `algorithm.py`。复现目标为 Scheme1 下 Clos **4,365,143.20 TPS**、原布线 OXC **4,348,940.00 TPS**，差值 **+0.372578%**。数值由通信模型计算，未进行 NPU 实机测试。

## 1. 保持的条件与比较边界

| 项目 | Clos | OXC |
|---|---|---|
| 用例 | `set2_qwen_96NPU` | `set2_qwen` |
| 框数、每框卡数 | 4 × 96 | 5 × 64 |
| 收敛比 | 3:1 | 1:1 |
| 每框上联端口 | 256 | 512 |
| 有效单端口速率 | 400 × 0.75 = 300 Gb/s | 同左 |
| 每框收、发预算 | 各 76.8 Tb/s | 各 153.6 Tb/s |
| 每卡收、发预算 | 各 8 × 300 = 2.4 Tb/s | 同左 |
| 32 卡 A 池接收上限 | 76.8 Tb/s | 76.8 Tb/s |
| 跨框转发补偿 | 520 ns/阶段 | 120 ns/阶段 |
| 计算时间 | 读取同一份冻结快照 | 同左 |
| 框间连接 | 核心按无阻塞；每框独立预算 | 固定原有 82 / 430 条光路 |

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

计算时间从 `compute_time_reference.json` 读取，两个拓扑使用相同 SHA-256 的快照。网络变化只改变通信时间，不能再用 `communication / alpha` 重新反推计算时间。新模式在未加载固定计算时间时直接报错。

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
| `reproduce_set2_ports.py` | 固定 Scheme1、原布放、520/120 ns 和 OXC 布线，一条命令复现；输出配置哈希、计算时间哈希、光路矩阵、逐任务指标。 |
| `experiments/set2_port_scheduler/compute_time_reference.json` | 保存前次 Scheme1/120 ns 标定的计算时间快照，避免本次运行重新标定。 |
| `experiments/set2_port_scheduler/fixed_oxc_links.json` | 保存原 82/430 光路数量及来源提交。 |
| `tests/test_port_scheduler.py` | 检查物理容量、共享端点、双向独立、事件释放、阶段依赖、FA 次数、KA 归属、冻结计算、SLO 门限和目标数字。 |
| `results/set2_port_comparison*.json` | 两种同框通信口径的实跑输出。 |

核心接入位置为：

```python
if self.communication_model == "port-shared":
    return self._compute_effective_tps_port_shared()
```

新方法将 `build_workloads(...) → simulate(...)` 的 `(ttft_s, tbt_s, total_s)` 交给现有 `_effective_tps_from_comm_times()`，沿用 SLO 筛选和各实例 TPS 求和。默认仍为 `legacy`，原运行命令继续走旧算法。

OXC 的原贪心建链收益函数没有改成这个新模型。普通 `algorithm.py` 的 OXC 路径是“原算法建链后，用新端口模型评估”；精确重现 82/430 原布线应使用专用复现入口，不能把新建链输出标为固定布线实验。

## 4. 复现命令

在仓库根目录执行，使用 Python 3.10+ 和仓库原有 NumPy 依赖，无新增第三方依赖：

```bash
python reproduce_set2_ports.py
python reproduce_set2_ports.py --include-local --output results/set2_port_comparison_local.json
python -m unittest discover -s tests -v
```

同一条复现命令支持 Windows PowerShell。可选 `--scheduling fair` 进行调度策略对照，输出时使用不同 `--output` 路径。

| 计时口径 | Clos TPS | 固定布线 OXC TPS | Clos 相对差值 |
|---|---:|---:|---:|
| 原口径，忽略同框通信 | 4,365,143.195225 | 4,348,940.002382 | +0.372578% |
| 计入同框通信 | 4,364,859.728184 | 4,348,940.002382 | +0.366060% |

原口径的逐任务结果：

| 拓扑 / 输入 | TTFT (ms) | 首步 TBT (ms) | 有效 TPS |
|---|---:|---:|---:|
| Clos / 8K | 7.451643 | 0 | 4,294,355.217508 |
| Clos / 32K | 0.924723 | 0.945896 | 70,787.977717 |
| 固定 OXC / 8K | 7.495000 | 0 | 4,269,513.084324 |
| 固定 OXC / 32K | 3.392460 | 0.399894 | 79,426.918057 |

8K 的 TBT=0 来自该历史配置缺少 EP 量且冻结计算快照 TBT=0，不是实机 Decode 无耗时。Clos 的 32K TTFT 在忽略同框模式下较小，是因为该任务 P/A 同框部分被略去；应结合 `include` 模式看完整端侧争用。

8K 的数值可以手工核验：KP=1.5981908852736 Gb、PA=44.3941912576 Gb；Clos 两阶段各取 76.8 Tb/s，通信约为 `20.809777 + 578.049365 + 2×0.520 = 599.899142 µs`。OXC 的 KP 受 82×300 Gb/s 限制，PA 受 A32 接收上限限制，通信为 `64.967109 + 578.049365 + 2×0.120 = 643.256474 µs`。两边加相同计算时间 6.851743393 ms，得到表中的 TTFT。

若要将新模型用于其他已有用例，先有匹配方案的固定计算文件，再运行：

```bash
python algorithm.py --task-name set2_qwen_96NPU --mode oxc --t-mode actual --data-volume-scheme scheme1 --compute-time-case set2_qwen_96NPU --communication-model port-shared --port-scheduling ttft-priority --port-local-traffic include --stage-forward-delay-ns 520
```

此命令读取 `test_cases/set2_qwen_96NPU/compute_time_actual.json`，不会写回标定文件；不存在时会报错。专用复现入口直接读取 `experiments` 中的快照，不需要预先执行标定命令。快照带有方案校验，不能把 Scheme1 标定文件直接当作其他方案的标定文件。

## 5. 验证与适用范围

自动化验证覆盖数值复现、端口预算、部分重叠共享 K 池、32 卡接收约束、独立框并发、收发全双工、按流完成释放带宽、转发期间释放资源、阶段依赖、缺失光路、KA 在 TTFT/TBT 中的归属、FA 重复次数和首步 TBT、SLO 不达标归零、旧入口默认行为及标定文件只读。

测试对象是 Python 仿真逻辑。没有验证硬件 QoS 下发、真实 Clos 核心过载、队列包级竞争、OXC 重构时间、计算重叠或长时间连续请求。复现输入、逐任务结果及假设已保存在 JSON 中，后续修改条件后应重新生成结果，不能继续引用本次数值。
