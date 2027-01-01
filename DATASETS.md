# 新增多视图数据集

在项目目录使用 PowerShell，运行本次新增的四个数据集。

```powershell
python .\run_all_ablation.py --datasets cifar10 100leaves aloi100 outdoorscene --data-root "D:\Code\MyCode\tcp_rus_fixed\datasets" --out-root ".\runs\new4"
```

省略 `--datasets` 会运行原有 15 个加上述 4 个数据集。另可通过 `--datasets landuse21` 运行 `LandUse_21.mat`。

| 数据集名称 | 对应文件 |
| --- | --- |
| cifar10 | cifar-10-matlab.tar.gz 或解压出的 cifar-10-batches-mat 目录 |
| 100leaves | 100Leaves.mat |
| aloi100 | ALOI100.mat |
| outdoorscene | OutdoorScene.mat |
| landuse21 | LandUse_21.mat |

CIFAR-10 采用 RGB 三个通道作为视图，每个视图有 1024 维。直接读取归档内任意目录层级的 `data_batch_1.mat` 至 `data_batch_5.mat` 和 `test_batch.mat`。验证集默认从五个训练批次中按类别抽取 10%，测试集沿用官方划分。标准化只使用训练集统计量。

MAT 支持 X 等 cell 数组、X1/X2 等编号矩阵、标签向量和单标签 one-hot 编码。100Leaves 也支持按 margin、shape、texture 分成三组的 192 维特征。含预设划分的文件可使用 train_X、test_X 等字段或 train_idx、test_idx 等索引。自动识别失败时，按报错中列出的实际字段名指定特征和标签。以下示例假设特征字段是 HOG 和 GIST，标签字段是 Y。

```powershell
python .\data.py --dataset outdoorscene --data-root ".\datasets" --mat-view-keys HOG GIST --label-key Y
```

`train_staged.py` 和 `ablation_main.py` 也接受这些字段选项。执行 `python -m unittest discover` 可运行合成数据测试和原模型测试。
