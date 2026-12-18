# SDT 统一带宽对照版

分支 `sdt-final-240ns` 以 `6c29c86` 的同布放建模脚本为基础。默认重跑 set2_qwen，输出 2 组 α × 3 个 Scheme × 3 种拓扑的建模和仿真对照。所有时间输入默认以秒为单位，原始流文件中的 ack_fct 以 ns 为单位。

## 一键复现

使用 Python 3.10 或更高版本，在解压或克隆后的仓库根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python -B run_sdt_final.py
```

结果在 `results/final_240ns/set2_qwen/` 下。

| 输出 | 内容 |
| --- | --- |
| `set2_qwen_comparison.csv` | 18 行对照，误差按建模 TPS / 修正后仿真 TPS − 1 计算。百分比基于未舍入值。 |
| `set2_qwen_tasks.csv` | 36 行逐任务时延、TPS 和计算快照 SHA-256 |
| `model_tps.csv` | 每组的三种建模 TPS、OXC 相对提升百分数、硬件配置和各拓扑补偿 |
| `model_details.json` | 各任务 SLO、有效 TPS、各框对链路数 |
| `snapshots/` | 按 α、用例、Scheme 分开的 6 份逐任务 Clos 计算时延快照 |

## 核对实验配置

- 同一份 `test_cases/set2_qwen/task_config.json`，5 框，每框 64 卡、512 条上联，1:1 无收敛。两个任务的输入分别为 32000、8000 token，批量均为 32，输出均为 1000 token。
- 三种拓扑的卡端口、框上下联和适用的框间光路均按 400 Gb/s × 75% = 300 Gb/s 建模。无均匀拓扑特例。Clos 共享框上下联，OXC 和均匀拓扑还受框对光路数限制。
- 三种拓扑的跨框补偿均为 240 ns，Clos 额外补偿为 0。用 port-shared、ttft-priority 和 actual 模式，忽略同框流量。
- ALPHA_TTFT = ALPHA_TBT，分别取 0.1126 和 0.5839。沿用原模型，α 同时参与流量缩放和计算时间反推。每个 α 和 Scheme 独立标定，跨拓扑和仿真复算共享计算时间。
- 每次运行通过 `run_sdt_240ns_matched.run_case` 重新生成 Clos 快照、建链并执行三种拓扑的端口调度。OXC 先比较贪心和均匀布线，再根据有效 TPS 调整光路。运行不读取历史 TPS 表或存档中的求解结果。

## 计算与仿真数据

对每个任务，令 N = 输出 token 数 − 1，γ = (1 − α) / α。计算时间由建模 Clos 反推。

- TTFT 计算时间 = Clos 的 TTFT 通信时间 × γ。
- 单步 TBT 计算时间 = (Clos 总通信时间 − Clos 的 TTFT 通信时间) × γ / N。N 为 0 时单步计算时间为 0。
- 总耗时 = 本拓扑总通信时间 + TTFT 计算时间 + N × 单步 TBT 计算时间。
- 用 TTFT 和首步 TBT 分别判定是否满足 SLO。达标任务贡献批量 × 输出 token 数 / 总耗时，未达标任务贡献 0。对任务贡献求和得到拓扑有效 TPS。

Scheme1 全量传输，无 K→A。Scheme2 将 K→A 计入首步 TBT，Scheme3 将 K→A 计入 TTFT。两种增量方式都只计一次 K→A。set2 的 A 和 F 在同框，表内跨框 AF 时间为 0，因此总通信时间等于 ttft_comm + tbt_comm。此模型不计同框通信，部分任务反推的单步计算时间为零，结果用于同一假设下的对照。

`examples/set2_qwen_communication.csv` 只含用户提供的 36 行仿真通信数据和标识字段。按原汇总精度直接读 ttft_comm、tbt_comm，分项仅用于校验。程序对这些通信时间代入新快照，未重跑外部网络仿真器。仿真器实际转发时延和速率需要由原仿真配置确认。`examples/set2_qwen_expected.csv` 只供回归测试。

对照原表，18 项建模 TPS 取整后均一致，18 个误差按百分比保留两位小数也均一致。修正后仿真 TPS 取整有 4 处微小差异，均在 α = 0.5839。下表估算了通信时间显示至小数点后 8 位所允许的变化区间。每个非零汇总时间按 ±5 ns 计算，固定建模快照，分别取各任务总时间的上下界后计算 TPS。缺少原始全精度流数据，无法唯一确定差异来源。

| Scheme | 拓扑 | 原表 | 本次复算 | 显示精度允许的 TPS 区间 |
| --- | --- | ---: | ---: | ---: |
| 2 | 均匀 | 5,637,620 | 5,637,624.42 | 5,637,617.71 至 5,637,631.13 |
| 3 | Clos | 6,507,242 | 6,507,240.52 | 6,507,236.10 至 6,507,244.94 |
| 3 | OXC | 6,410,759 | 6,410,754.84 | 6,410,750.49 至 6,410,759.19 |
| 3 | 均匀 | 5,635,724 | 5,635,722.91 | 5,635,719.55 至 5,635,726.26 |

## 常用命令

```bash
# 单组
python -B run_sdt_final.py --case set2_qwen --alpha 0.1126 --scheme 2

# 跑全部六个基础用例，包含 108 个建模 TPS。仅 set2 有配套仿真通信数据
python -B run_sdt_final.py --case all --jobs 6

# 修改了配置后只跑建模，避免沿用旧仿真数据
python -B run_sdt_final.py --case set5_qwen --model-only

# 使用新的 set2 通信汇总，列名与随包输入一致，要求跨框 AF 为 0
python -B run_sdt_final.py --sim-csv my_set2.csv --output results/my_set2

# 单元测试和端到端回归测试
python -B -m unittest discover -s tests -v
```

## 用原始流文件统计

先用默认命令生成快照。假设目录 `sim_root/11_26/set2_scheme2_clos/dcn_flows_finish.csv`，另外两种拓扑的目录尾缀为 `_oxc` 和 `_uniform`，α = 0.5839 的父目录为 `58_39`。流表需包含 sb、tb、input_ts 和 ack_fct。使用相同布放配置并显式指定快照目录。

```bash
python -B analyze_input_ts.py sim_root \
  --config test_cases/set2_qwen/task_config.json \
  --config-clos test_cases/set2_qwen/task_config.json \
  --compute-root results/final_240ns/set2_qwen/snapshots \
  --output results/set2_simulation.xlsx
```

指定 `--compute-root` 时，三种拓扑都读取建模快照，缺失或 α、Scheme、任务名、标定补偿等不一致时会报错。省略该参数时，目录统计仍由仿真 Clos 反标。首步 TBT 统一为首步通信加单步计算。原始流统计保留更多时间精度，结果可能与 8 位小数的汇总复算略有差异。

## 版本与兼容性

从完整 Git 包可独立克隆，保留原工作目录和分支。在包所在目录执行以下命令。

```bash
git clone -b sdt-final-240ns SDT_final_240ns_75pct.bundle sdt_inference_final
cd sdt_inference_final
git log -1 --oneline
```

原 `6c29c86` 的 640 ns 回放脚本改名为 `run_sdt_640ns.py`，仅用于旧实验。该脚本读取原有 240 ns 存档，再给 Clos 评估加 400 ns。旧版通用 `algorithm.py` 的默认参数和历史命令清单也不用于本表。要复现本表请使用 `run_sdt_final.py`。
