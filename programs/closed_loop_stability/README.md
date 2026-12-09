# FNO 闭环局部稳定性诊断

本程序补充检查：已训练 FNO 嵌入 Poisson--Newton 更新后，完整闭环映射在已有终态附近的局部响应。读取现有 checkpoint 与 MAT 轨迹，不训练模型、不重跑偏压扫描、不调用传统密度积分，也不修改论文。

## 运行

在本文件所在目录打开 PowerShell，激活包含 `torch`、`numpy`、`scipy`、`matplotlib` 的 Python 环境。默认使用 PATH 上的 Python，不需要 MATLAB。

```powershell
# 只核对源文件/checkpoint 哈希及 MAT 元数据，不进行模型推理
.\run_diagnostic.ps1 -CheckOnly

# 先运行一个工况，确认结果目录与诊断检查正常
.\run_diagnostic.ps1 -Case '0.067097:18'

# 正式小规模诊断：4 个 Ef x 3 个固定 bias index，共 12 个工况
.\run_diagnostic.ps1
```

默认工况在看结果前固定为四个 Ef 水平与 bias index `[1,18,36]` 的笛卡尔积，即偏压 `[0,0.17,0.35]` V。单工况运行用于检查流程，不应代替完整预定集合的汇报。

可选命令：

```powershell
# 全部 144 个 FNO 终态，可按需要自行扩大范围
.\run_diagnostic.ps1 -FullGrid

# 指定 Python 或新输出目录，已有目录会被拒绝覆盖
.\run_diagnostic.ps1 -Python (Get-Command python).Source -Output '.\results\fno_stability_run1'

# 同时选取多个明确工况
python -B .\diagnose_fno.py --run --case 0.067097:18 --case 0.123456:36

# 仅运行合成数据单元测试，不读取真实 checkpoint 或计算真实工况
python -B -m unittest discover -s . -p test_core.py -v
```

可用 `-NoPlots` 关闭绘图、`-Threads 4` 调整 CPU 线程数。Python 命令必须显式传入 `--run` 或 `--check-inputs`，避免误启动。程序不自动使用 GPU。

## 分析的数学对象

只分析纯 FNO 求解器后期采用的固定阻尼 `alpha=0.5`，不将首步 `alpha=1` 混入同一个映射。136 个网格节点固定两端边界，仅对 134 个内部未知量求导。

记完整势能为 `U`，内部自由变量为 `v=U_internal/q`，网络预测为 `n_hat(U)`。程序严格沿用现有 MATLAB 求解器的缩放单位：`q=1.60218`、`k_b=1.380650524e-4`、`T=300`、`epsilon=11.4*0.08854187817`、`dx=1`。它们不是未缩放的 SI 常数，不可直接替换为 SI 数值。

```text
R = A U_internal + q^2 (n_hat_internal - NX_internal) + boundary
B = A - beta diag(n_hat_internal),  beta = q^2/(k_b T)
d = solve(B, R)
T_hat_v(v) = v - alpha*d/q

D T_hat_v = I - alpha B^(-1) [A + (q^2 I + beta diag(d)) D_v n_hat / q]
```

自动微分贯穿归一化、FNO、反归一化、`B(n)` 和线性求解，不把 `B` 当作常数。另按上述解析公式计算 Jacobian，并用中心差分作独立数值检查。

`v` 是原求解器的 `U/q` 坐标，扰动半径以此定义；程序不重新标定论文中的其他物理量。该统一标量坐标变换保持闭环 Jacobian 的谱与诱导范数。条件通道固定为 `NX(1)`，与原桥接程序的 `F0` 一致，扰动时不改变器件条件或边界。

## 精度与模型一致性

- 复用原桥接文件的 FNO 架构和已有权重。原程序使用 float32；诊断采用 float64/complex128 数学延拓，保留全部复数权重的实部与虚部。
- 固定坐标和掺杂通道保留原 float32 取值；势能通道在双精度中连续归一化，不对输入量化操作求导。因此结果不是“float32 舍入函数的导数”。
- 先比较原桥接推理与可微 float32 适配器，再报告 float64 相对 float32 的密度差异。源程序/checkpoint 哈希不一致会停止，避免默默使用其他版本。
- 读取 checkpoint 的实际密度变换：若为 `log1p`，严格保留原桥接程序的非负截断；若为 `zscore`，不额外投影。记录截断活跃点、恰位于折点的节点与扰动后的活跃集变化。
- 已保存的最后一个 `n_history` 列对应倒数第二个 `u_history` 状态。程序按此回放最后一步，而不是错误地把它视为终态密度。
- 先使用保存密度回放 Poisson 更新，检验公式和边界，再用当前桥接推理回放以检查记录一致性。这里使用 `torch.linalg.solve` 求解同一个三对角方程，原 MATLAB 使用 `purse` 追赶法；检查容差允许浮点求解差异。

## 输出与判读

每次运行新建 `summit/experiments/local_stability_diagnostic/<时间戳>/`，保存：

- `summary.csv`：各工况 Jacobian 二范数、无穷范数、谱半径、`B` 的最小奇异值与条件数、终态再更新残差，以及质量检查警告。
- `run_metadata.json`：完整配置、预定工况、随机种子、输入和代码哈希、软件版本及完成状态。
- `report.md`、`stability_summary.pdf/png`：简要汇总；图中的范数、谱半径与采样增益是不同指标。
- 各工况子目录：`jacobian_arrays.npz`、`metrics.json`、`reconstruction.json`、`finite_difference_checks.csv`、`perturbations.csv`。
- 失败时保留 `failure.txt`，不会自动删除失败工况、重新挑选样本或静默重试。

局部扰动采用 Jacobian 最大右奇异向量、三个正弦方向和八个固定随机方向；每个方向在四个半径上检查正负两侧。报告 `||T(v+delta)-T(v)||/||delta||`、线性化余项、密度符号及 `B` 条件数。余项除以扰动平方只是采样诊断量，不能当作严格的 Jacobian Lipschitz 常数。

先检查 `status` 和 `quality_warnings`。退出码 `0` 表示所有预定工况完成且通过配置中的数值一致性检查；`2` 表示所有工况均计算完成，但存在需要复核的项目，PowerShell 只显示警告并保留该退出码；`1` 表示至少一个工况失败或发生运行错误，已有部分结果仍保留。其他非零退出码可能表示命令行输入错误或运行中断。退出码与“是否压缩”无关：范数大于 1 的真实结果同样需要保留。

常见复核标记：`native_replay_mismatch` 表示用当前原生桥接推理回放保存轨迹时，单步更新差异超过配置中的阈值；它不同于使用保存密度检验更新公式的误差。`sampled_clamp_active_set_changes` 表示某些扰动使节点进入或离开密度非负截断区，是局部响应的观测结果，不是线性求解器崩溃。根据 `reconstruction.json` 和 `perturbations.csv` 定位，不要仅为消除标记放宽阈值。

2026-09-29 的最初版本曾把所有非零退出码显示为 PowerShell 终止异常，并将单个工况失败也归入 `review_required`。查看该版本结果时，应以 `summary.csv` 的逐工况 `status` 和 `failure.txt` 为准；无需为更新提示方式重跑已有实验。

`||DT||_2<1` 是中心点的数值信息；`rho(DT)<1` 与欧氏范数压缩也不是同一件事。正式证明某个邻域压缩还需要邻域内的统一导数界、可微性和适当的自映射条件。该实验用于判断这些条件是否值得进一步研究，不自动输出“已严格证明压缩”。保存的终态也不是精确不动点，其再更新残差会单独报告。

运行前只交付代码与合成测试，不预写真实实验结论。运行后先检查结果及 PNG，再决定是否将一个紧凑结果表或图加入论文；本程序不会自动同步论文、GitHub 或数据压缩包。
