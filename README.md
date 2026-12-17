# SDT 最终对比实验

使用 Python 3.10 或更高版本并安装 NumPy。在仓库根目录运行以下命令，复现两组 α 下的拓扑比较。

```bash
python -B run_sdt_final.py
```

结果保存在 `results/SDT_Clos640_OXC240_Uniform240_TPS.csv`，覆盖两组 α、六个用例和三个 Scheme。TPS 单位为 token/s，百分比按 100 × (OXC TPS / 对照 TPS − 1) 计算。

## 复现口径

三种拓扑使用相同的任务布放、64 NPU/框、1:1、每框 512 条上联和每端口 300 Gb/s 有效速率。端口调度采用 `port-shared` 和 `ttft-priority`，忽略同框流量。

`run_sdt_final.py` 从随包的 `SDT_240ns_clos_aligned_replay.zip` 读取 36 份按 240 ns 标定的计算时延快照，检查 SHA-256 和 240 ns Clos 基线，然后在 Clos 通信仿真中加入 400 ns 交换转发时延。Clos 评估共计 640 ns。OXC 和均匀拓扑沿用同一组快照对应的 240 ns 基线结果。

## 重新生成基线

若修改了模型、布放、流量或布线算法，先在仓库根目录运行 `python -B run_sdt_240ns_matched.py`。该命令会重新计算三种拓扑的 240 ns 基线并覆盖仓库根目录下的基线 ZIP。再运行 `python -B run_sdt_final.py` 生成最终对比。

基线 ZIP 中的 `snapshots/` 包含两组 α 对应的逐任务计算时延快照，`results.json` 包含三种拓扑在 240 ns 下的逐任务时延、SLO 判定和有效 TPS。
