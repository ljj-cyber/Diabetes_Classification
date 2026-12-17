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
