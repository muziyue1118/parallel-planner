# 新平台外部显存对照

本包只测固定训练配置的显存。覆盖 Qwen Chat、nanoGPT-Seis、Llama-3.2-1B-Instruct 与 Qwen3-30B-A3B，设备包括 A800、A30、T4、MI300X、MI350 级和 B300。排除前一版显存集与 Nanotron。计分前不应打开 `sealed/`。

## 离线复现

从含有 `parallel_planner/api.py` 的项目根目录运行。若试验包另放，请调整脚本路径。选择全新输出目录，保留已有试验记录。

```shell
python -B tools/memory_holdout03/score.py --project . --out replay-03/memory --predict-only
python -B tools/memory_holdout03/score.py --project . --out replay-03/memory --score-only
```

第一条命令只加载预登记、输入和本地引擎，保存全量预测与 SHA-256。第二条核对引擎、评分程序、输入、预测和样本覆盖，再打开观测生成 scores.json 和 memory_holdout.md。可在第二条命令加 `--expected-forecast` 并附上预先独立保存的预测摘要，避免本地预测文件与摘要被一起改写。若省略两种模式开关，脚本仍先保存预测再评分。公开文献由负责整理数据的人员阅读，属于开发者与标签隔离。读取答案后更改估算方法重新运行应标成回放。

## 统计规则

- 主集 10 条来自不同的模型、布局、微批或设备配置。另有 2 条仅变更编译或启动环境的对照，独立展示。按来源和设备的表行均为主集的不同切片，不能累加。
- 禁用经验吞吐曲线。所有框架用通用实现近似，固定策略回放，不运行搜索。默认预留保留在容量判定中。仅比较明确来自 PyTorch 最大已分配量的连续记录，此时扣除人工预留。其他显存口径留在原始观测中。
- A30 单步更新按项目的两卡配置近似，T4 精度按脚本模板，AMD 的微批按每卡每步总 token 与梯度累积次数还原。缺少精确运行时和逐秩配置的地方均在 [来源说明](sealed/sources.md) 中记录。该文件会揭示标签。
- [预登记](protocol.md)、[封存输入](inputs.json) 和 [评分代码](score.py) 可在预测前审阅。保留全部文件字节，修改换行符也会导致摘要变化。

## 文件摘要

| 文件 | SHA-256 |
|---|---|
| protocol.md | eeee969e4eccdcf040babe319d746a2d17156c8fd629e32134bed9028b0d17f9 |
| inputs.json | aa89822b476cb5e7f9267f07d37873583754067419340476d95f9cc505d0909d |
| score.py | e63427370e4e6ec5907bb0af746c9eab3fae98b6c0c70ed4d529dac391094944 |
| sealed/observations.json | e8048eb10d0473fc92f2e44bdd6f2f5d2858b1c4042a8733ea2c0f07986ec2f0 |
| sealed/sources.md | fbe60559a35610ce1754a171231d9e24d26785f89e0ea5d5eab485a10cf5c5ff |
