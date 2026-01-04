# ReacSpec
Code for reaction spectra prediction

## NPY Regression Starter

使用 PyTorch 对形状为 `(N, 12000)` 的 `.npy` 数据集进行序列回归：前 8000 维作为输入，后 4000 维作为目标。输入部分被切成 `(2, 4000)` 双通道，所有模型均以双通道长度 4000 为输入。提供 CNN / Transformer / 1D UNet / Transformer-UNet 等模型、Pearson 相关系数损失，以及训练与可视化工具。

## 环境依赖

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 目录结构

- `dataset.py`：加载 `.npy` 数据、划分 train/val/test。
- `models/`：`CNN1D`、`TransformerRegressor`、`UNet1D`。
- `trainer.py`：训练循环，Pearson 相关系数为目标。
- `utils/metrics.py`：Pearson 相关系数与损失。
- `plotting.py`：训练曲线、相关系数分布可视化。
- `train.py`：命令行入口。

## 快速开始

假设数据文件为 `xxx.npy`：

```bash
python train.py ~/Data/ReacSpec/sml_ir_norm_4000.npy  \
  --model transformer \
  --epochs 100 \
  --batch-size 32 \
  --lr 2e-4 \
  --scheduler cosine \
  --loss-type hybrid --pearson-weight 0.7 \
  --dropout 0.2 \
  --weight-decay 1e-4 \
  --device cuda  # 如有 GPU
```

输出（默认 `outputs/`）包含：
- 模型权重：`model_best.pt`、按间隔保存的 checkpoint。
- 训练曲线：`plots/training_curves.png`。
- 测试相关系数分布：`plots/corr_distribution.png`。
- 评估指标：`metrics.json`（测试集 loss / corr mean / corr std）。

## 主要参数

- `--model`：`cnn` | `transformer` | `unet` | `transunet`（Transformer 下/上采样、8000→双通道 4000x2 输入）。
- `--input-len` / `--target-len`：默认 8000 / 4000。
- `--train-ratio` / `--val-ratio`：划分比例，剩余即测试集。
- `--batch-size`、`--epochs`、`--lr`、`--weight-decay` 等优化相关。
- `--scheduler`：`none` / `cosine` / `plateau`。
- `--loss-type`：`hybrid`（Pearson+MSE）、`pearson`、`mse`、`mae`、`smoothl1`、`huber`；`--pearson-weight` 调节混合权重。
- `--spec-loss-type`：`none` / `cosine` / `grad_l1` / `spectral_mse` / `spectral_mae`，可与基损失叠加；`--spec-loss-weight` 控制权重。
- `--huber-delta`、`--smoothl1-beta`：对应损失的形状参数。
- `--dropout`：传入模型的统一 dropout，建议 Transformer 使用 0.2 以上对抗过拟合。
- `--device`：`cuda` / `cpu`。

## 评估与可视化

训练结束后会自动：
- 在验证集上选取最佳相关系数的 checkpoint。
- 在测试集上计算 Pearson 相关系数分布并绘制直方图。
- 保存训练/验证 loss 及验证相关系数曲线。

## 生成/测试用的假数据

若需快速验证流程，可生成随机数据并跑一次小训练：

```bash
python scripts/gen_dummy.py --out demo.npy --samples 512
python train.py demo.npy --epochs 2 --batch-size 8 --model cnn --device cpu --output demo_output
```

### 超参扫描

使用 `scripts/sweep.py` 进行批量训练，默认每组 100 轮，结束后把结果复制到 `sweeps/archive/<tag>`，tag 含超参信息：

```bash
python scripts/sweep.py ~/Data/ReacSpec/sml_ir_norm_4000.npy \
  --models transformer transunet \
  --lrs 5e-4 3e-4 \
  --batch-sizes 128 \
  --loss-types mae \
  --spec-loss-types grad_l1 \
  --spec-loss-weights 0.1 0.2 \
  --dropouts 0.2 \
  --weight-decays 2e-4 1e-4 \
  --noise-stds 0.01 0.02 \
  --pearson-weights 0.7 \
  --epochs 100 \
  --device cuda
```

## 自定义

- 可在 `models/` 目录添加新模型，并在 `MODEL_REGISTRY` 中注册。
- 若需要归一化或数据增强，可在 `NPSequenceDataset.__getitem__` 中扩展。
