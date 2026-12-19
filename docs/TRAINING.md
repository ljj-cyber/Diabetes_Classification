# 开发与调参指南

## 先明确要改哪个文件

| 工作 | 文件 | 接口 |
|---|---|---|
| 尝试新主干或完整网络 | [models/example_cnn.py](../models/example_cnn.py)、[model_factory.py](../model_factory.py) | 新增同名 Python 模块，配置 backbone |
| 改共享特征之后的预测层 | [models/heads.py](../models/heads.py) | 输出 ce、coral 或两者的 logits |
| 改损失与解码 | [objectives.py](../objectives.py) | loss_fn、decode |
| 改训练增强与采样 | [dataset.py](../dataset.py) | Retina、make_loader |
| 改重复标签处理与划分 | [splits.py](../splits.py) | training_targets、split_records |
| 改训练步骤或优化器 | [engine.py](../engine.py) | Engine、make_optimizer |
| 改验证指标与导出字段 | [metrics.py](../metrics.py) | grades、score |
| 跑单次训练、网格、汇总、复核 | [train.py](../train.py)、[tune.py](../tune.py)、[report.py](../report.py)、[evaluate.py](../evaluate.py) | 分别对应四个命令入口 |

## 只换模型结构

复制 `models/example_cnn.py` 成 `models/my_net.py`，只改 `build_backbone(weights, **kwargs)`。返回 `(nn.Module, 特征维度)`。模块输入是已做 ImageNet 标准化的 RGB 张量 `[B,3,H,W]`，输出 `[B,D]`。下面的例子假设保留示例中的 width 参数。

```bash
python train.py --backbone my_net --weights none --model-kwargs '{"width":48}' \
  --head dual --epochs 5 --output outputs/my_net_trial
```

- 工厂按模块名自动发现本地插件。仅运行可信的仓库代码。内置主干名优先。插件在 `weights="none"` 时应只创建网络结构，复载权重无需重新下载。
- 如需完全替换网络，在该模块定义 `build_model(cfg, prior, weights)`，优先级高于 `build_backbone`。返回模型需有 `.backbone` 子模块，其参数使用 lr，其余参数使用 head_lr。根据 cfg.head 返回字典 `{"ce": [B,5]}`、`{"coral": [B,4]}` 或两者。输出必须是未激活的张量。prior 是训练组统计得到的四个累积先验。
- 内置主干的 weights 可选 imagenet、none 或 torchvision 原始分类模型权重文件。切换主干时不要复用其他结构的预训练文件。训练生成的 best.pt 交给 evaluate.py。

## 只调超参数

单次配置参考 [base.json](../configs/base.json)，省略值取 [Config](../config.py) 默认值。网格文件的 base 相对网格文件解析，数据和输出路径相对命令工作目录解析。以下示例保存到 configs/my_grid.json。

```json
{
  "base": "base.json",
  "prefix": "my",
  "fixed": {"backbone": "efficientnet_b0", "head": "dual"},
  "grid": {
    "lr": [0.00005, 0.0001],
    "ce_weight": [0.25, 0.5, 0.75],
    "seed": [42, 43]
  }
}
```

```bash
python tune.py configs/my_grid.json --dry-run
python tune.py configs/my_grid.json --devices 0 1 --output outputs/my_grid
python tune.py configs/my_grid.json --devices 0 1 --output outputs/my_grid --resume
```

网格取笛卡尔积，按声明顺序编号。exclude 可排除已跑的组合，见 [B3](../configs/b3.json)。用 `--set epochs=10 workers=4` 改固定参数，不允许覆盖正在搜索的轴。用 `--only B1-07 B1-10` 按编号接单，各队员使用独立输出目录。指定 `--devices cpu` 可在 CPU 上调试，单次训练用 `--device cpu`。若外层已设置 CUDA_VISIBLE_DEVICES，指定的设备应在其范围内。

启动后查看 `outputs/my_grid/my-01.log`。Linux 下每个目录同时只允许一个调度器。续跑保持原配置和 --only 选择，在整个调度及子进程退出后执行。已完成实验跳过，未完成目录移至 .previous-N 后从头训练，不恢复到中断的 epoch。代码、权重或数据变更后使用新目录。结果表在队列结束时生成，个别任务失败不阻塞剩余组合。

## 按组会方案执行

[本轮四主干实验](SEARCH_RESULTS.md) 使用 [b1_plus.json](../configs/b1_plus.json)，保留原 18 组编号并新增 B1-19 至 B1-24。两卡各跑两个进程时可用 `python tune.py configs/b1_plus.json --devices 4 5 --jobs-per-device 2 --set workers=4 --output outputs/new_B1`。默认每卡一个训练进程。请根据分配的设备、显存和 CPU 余量调整并行度。

只启动当前阶段。默认 B0、soft 等值是示例，下阶段需替换为上阶段实际选择。不要一次性运行以下所有命令。

```bash
python tune.py configs/b1.json --devices 0 1 --output outputs/B1
python tune.py configs/b2.json --devices 0 1 --output outputs/B2 --set backbone=efficientnet_b0
python tune.py configs/b3.json --devices 0 1 --output outputs/B3 --set backbone=efficientnet_b0 labels=soft
python tune.py configs/b4.json --devices 0 1 --output outputs/B4 --set backbone=efficientnet_b0 labels=soft lr=0.00005 ce_weight=0.25
python report.py outputs/B1 outputs/B2 outputs/B3 outputs/B4 --output outputs/combined
```

1. B1 筛选 18 组。按每个主干 6 个匹配条件的平均主指标选择主干。先核实课程评分和预训练权重规则，默认 QWK 可在 base.json 改为 macro_f1 或 accuracy。
2. B2 在该主干上复跑种子 43、44，共 12 组。合并 B1 与 B2，从三种子结果决定双头使用 hard 或 soft。
3. B3 比较学习率和分类损失系数的 8 个额外组合。中心点已在 B1 跑过，须一并比较。
4. B4 仅当非中心点获胜才补两个种子。若跳过，汇总命令也去掉 outputs/B4。report.py 只读取已列出实验目录的调参结果，同一配置除 seed 外所有字段相同时汇总均值和样本标准差。要求实验 ID 唯一、同配置不重复 seed。确认 completed 等于 expected，且种子数符合设计后再比较。

**统一监督和解码**。标签 hard 取组内众数，平票时取并列等级的较低中位数。soft 取组内经验频率。每个训练组每轮只出现一次。CE 使用五级分布，CORAL 用四个累积目标的平均 BCE。dual 的损失为 ce_weight × CE + (1 − ce_weight) × CORAL。fusion 独立控制解码时 CE 分支的权重。统一按四个超过 0.5 的累积概率个数定级。另记录 CE 原生 argmax 和各分支单独解码的结果。

**划分和选模**。默认从 outputs/tuning_fold0/split.csv 读取，缺失时使用原始数据与固定种子重建清单并校验哈希。训练 1,950 行、调参 387 行、历史对照 592 行。自定义 --split-file 必须提供 id_code、diagnosis、sha256、split 四列，全量匹配，图片哈希不可跨组。模型种子只影响训练。旧模式 --fold 会重新按指定种子生成五折，CORAL 单头使用原来四项求和的损失，不能和新协议混排。

## 产物与最终选模

每个 run 保存 config.json、run.json（环境、参数量、代码与划分哈希）、folds.csv、逐轮 metrics.jsonl、最佳 best.pt、validation.csv 和 summary.json。验证 CSV 包含各分支 logits、累计概率、预测与原始标注。训练阶段仅在 tune 上按主指标选轮，同分保留较早轮次。批量结果见 results.csv 和 by_config.csv。

锁定方案后，按需单独评估，替换为实际运行目录。

```bash
python evaluate.py --run outputs/B1/B1-10 --split reference
python evaluate.py --run outputs/B1/B1-10 --split test
```

reference 输出 reference.json 和 reference.csv。test 输出 test_scores.csv 和保留模板顺序的 submission.csv。不访问 Kaggle 服务。可加 `--output 新目录` 避免与已有结果冲突。旧版 B0/CORAL 权重支持 test 模式。历史对照集曾用于旧实验选轮，不能当作独立盲测集。

在训练环境中运行 `python -m unittest discover -s tests -v` 做离线单元测试，无需比赛图片或预训练权重。
