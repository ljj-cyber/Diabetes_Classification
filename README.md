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

准备好上述数据后，在仓库根目录创建训练环境。示例使用一张 GPU，按实际分配设置 `CUDA_VISIBLE_DEVICES`。

```bash
conda env create -f environment-train.yml
conda activate diabetes-train
CUDA_VISIBLE_DEVICES=0 TMPDIR=/tmp TORCH_HOME="$PWD/data/torch" python -u train.py --epochs 20 --fold 0 --batch-size 16 \
  --workers 8 --output outputs/coral_fold0
```

默认使用 torchvision 的 EfficientNet-B0 ImageNet 权重。可用 `--weights /path/to/b0.pth` 显式提供 torchvision 原始权重，或用 `--weights none` 随机初始化。每次训练请指定独立输出目录。

在这台服务器上，使用本机临时目录存放多进程通信文件，避免在 NFS 目录清理套接字时出现 `Device or resource busy`。原图、预处理缓存、预训练权重和训练结果均保存在数据盘。

- 首次运行会裁去外围黑边、等比缩放并补边，将 384×384 RGB 数据和文件哈希缓存到 `data/rgb_v1_384/`，约 1.6 GB。也可先单独执行 `python prepare.py --workers 8`。原图变更后先移走旧缓存。
- 五折按训练图像 SHA-256 分组并按等级分层。每轮每个训练组只取一张图，四个 CORAL 目标分别是组内等级高于 0、1、2、3 的比例。验证保留每行原标签。该分组仅识别文件完全相同的图像。
- 输出目录中，`folds.csv` 记录折号，`config.json` 记录参数，`metrics.jsonl` 每轮追加验证指标。按本地二次加权 Kappa（QWK）选出 `best.pt` 和对应的 `validation.csv`。最后读取最佳权重生成 733 行 `submission.csv`，仅写入本地。
