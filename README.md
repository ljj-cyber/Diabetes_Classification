# Diabetes · 眼底图像分级

[Kaggle 课程比赛 ml2026teamhw3](https://www.kaggle.com/competitions/ml2026teamhw3) 使用 APTOS 2019 眼底图像。训练标签为 `diagnosis`，取值 0 到 4。

## 准备数据

首次下载前，请用自己的 Kaggle 账号加入比赛，并将个人 API token 保存到 `~/.kaggle/access_token`。在 Linux 上用 `chmod 600 ~/.kaggle/access_token` 限制读取权限。

在仓库根目录执行以下命令。已有环境时跳过第一行。

```bash
conda env create -f environment.yml
conda activate diabetes
python download.py
```

脚本将数据解压到仓库的 `data/`。请为下载和解压预留约 20 GB 空间。

| 目录 | 数量 | 对应文件 |
| --- | ---: | --- |
| `data/train_images/` | 2,929 | `data/student_train.csv` |
| `data/test_images/` | 733 | `data/sample_submission.csv` |

CSV 的 `id_code` 包含文件扩展名。测试集提交样例中的分级是占位值。

再次运行会检查图片文件名、数量和训练标签。若下载中断，先把不完整的 `data/` 移到仓库外，再重新运行。Git 已忽略数据、凭据和训练输出。每位队员在自己的工作目录中下载数据。

## 训练眼底分级模型

在仓库根目录使用 [训练环境](environment-train.yml)。所有实验命令中的 GPU 编号均为示例，请替换为实际分配的卡。项目根目录放在数据盘时，下面的设置也将预训练权重放在数据盘。本机临时目录只用于进程通信。

```bash
conda env create -f environment-train.yml
conda activate diabetes-train
export TORCH_HOME="$PWD/data/torch"
export TMPDIR=/tmp
python prepare.py --size 384 --workers 8
CUDA_VISIBLE_DEVICES=0 python train.py --config configs/base.json \
  --head dual --labels soft --lr 0.0001 --output outputs/my_dual
```

- [模型工厂](model_factory.py) 支持 EfficientNet-B0/B2/B3、ResNet18/50、ConvNeXt-Tiny/Small。用 `--backbone resnet18` 切换主干。新增结构可复制 [插件示例](models/example_cnn.py)，无需修改训练循环。
- [默认配置](configs/base.json) 可按实验复制。命令行覆盖 JSON，参数名中的下划线在命令行写成短横线。用 `python train.py --help` 查看完整参数。
- 默认只用 train 和 tune，按 tune 的最佳 QWK 保存权重。第一次运行自动重建并验证缺失的固定清单。只有显式传入 `--fold 0` 到 `--fold 4` 才走旧五折训练及测试预测流程。
- `data/rgb_v1_384/` 保存 384 像素 RGB 缓存。更换输入图像后应移走对应缓存。各尺寸建议先单独预处理一次，再启动多卡搜索。
- 单次训练目录必须是新目录，省略 `--output` 时自动生成。测试预测只写本地文件。

## 批量调参与模型复核

[本轮选型报告](docs/SEARCH_RESULTS.md) 汇总了四个主干、三种预测头和两种标签的对照结果。[逐次训练表](docs/SEARCH_RUNS.csv) 可按实验编号查询超参数和指标。

```bash
python tune.py configs/b1.json --dry-run
python tune.py configs/b1.json --devices 0 1 --output outputs/B1
python evaluate.py --run outputs/my_dual --split test
```

第一条仅打印 18 组参数。第二条在两张卡上各启动一个独立训练进程，自动领取剩余任务。第三条从单次示例的最佳权重生成提交文件。正式实验应替换为选定的运行目录。

参阅 [队友开发与调参指南](docs/TRAINING.md) 了解怎样添加模型、认领部分实验、调整搜索范围、汇总多种子结果和锁定后复核。
