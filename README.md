# 项目二：用 Matplotlib 可视化 Iris 分类器的判断

本项目把**已经训练好的**分类器在特征空间中的判断画出来：二维决策区域、三类概率图层、
三维决策平面与三维概率体，并额外回放 301 个训练状态。模型参数由课程提供，
本仓库只负责可视化，不涉及训练。课程原始任务说明见 [`ASSIGNMENT.md`](ASSIGNMENT.md)。

## 结果速览

| 项目 | 结果 |
| --- | --- |
| 逻辑回归（留出集 45 朵） | 41/45 = **91.1%** |
| 随机森林（留出集 45 朵） | 43/45 = **95.6%** |
| 三维二分类模型（100 朵，原始 cm） | **训练**准确率 97.0%（无留出集） |
| 决策面验算点 $(x_2,x_3)=(3.00,5.00)$ | $x_4 = 1.5698$ cm |
| 回放最佳状态 | epoch 125，验证 95.6% / 训练 98.1% |

## 1. 代码结构与职责

| 文件 | 来源 | 职责 |
| --- | --- | --- |
| `main.py` | 课程提供 | 载入 Iris、105/45 分层切分、标准化、训练两个分类器并调度绘图 |
| `tasks.py` | **本人实现** | 四个绘图函数（Task 1–3）与 Task 4 的 `draw_frame` 钩子 |
| `task4.py` | **本人实现** | 回放 301 个保存状态，输出三联图与准确率曲线 |
| `evidence.py` | **本人实现** | 重跑报告中的全部指标与图，写入 `docs/` |
| `data/` | 课程提供 | `learning_states.npz`（301 组权重）与 `learning_history.csv`（301 行准确率） |
| `task-sources/` | 课程提供 | Task 1–4 的讲义 PDF |
| `docs/` | 生成 | 指标 CSV、`plane.txt`、报告用图 |
| `report/` | **本人实现** | 实验报告的 LaTeX 源与图 |
| `outputs/` | 生成 | `main.py` 与 `task4.py` 输出的图（不入库） |

数据流：

```
Iris (150,4) ──取第3、4列──▶ X (150,2)      # 花瓣长 x3、花瓣宽 x4(cm)
                             │
     105/45 分层切分 ─────────┤
                             ▼
         scaler.fit(X[train])  ──▶  probe grid (19200,2) ──▶ scaler.transform
                             ▼                                      │
                LogisticRegression / RandomForest ◀─────────────────┘
                             ▼
        predict_proba → (19200,3) → reshape(120,160,3) → contourf
```

## 2. 环境与依赖

- Python ≥ 3.9（实测 3.13.9）
- numpy 2.3.5、matplotlib 3.10.6、scikit-learn 1.7.2、Pillow

```bash
python -m pip install -r requirements.txt
```

## 3. 数据

Iris 由 scikit-learn 内置，**不需要下载任何数据**。仓库内的 `data/` 是课程提供的
Task 4 状态文件，体积很小（约 44 KB），已直接入库：

- `learning_states.npz`：`weights (301, 2, 3)`、`biases (301, 3)`
- `learning_history.csv`：301 个 epoch 的训练/验证准确率

## 4. 运行步骤

以下命令都在仓库根目录执行：

```bash
# 1) 生成 Task 1–3 的 6 张图；--completed 在仍有未实现函数时返回非 0
python main.py --completed

# 2) 回放 301 个训练状态，输出三联图与准确率曲线
python task4.py

# 3) 重跑报告中的全部指标，写入 docs/
python evidence.py
```

预期输出（节选）：

```
logistic validation accuracy 0.9111111111111111
forest validation accuracy 0.9555555555555556
SAVED logistic_regions
...
SAVED probability_3d
Unfinished plotting calls: 0
```

## 5. 实现说明

| 位置 | 做法 |
| --- | --- |
| `plot_regions` | `contourf` 用离散 `levels=[-0.5,0.5,1.5,2.5]` 铺底色，再按类别 `scatter` 叠加观测样本；颜色不一致处即错分 |
| `plot_probabilities` | 从 `probabilities[..., k]` 取层；三张图共用 `linspace(0,1,11)` 的 `levels`，色标才可比；函数无 `fig` 参数，用 `axes[k].figure` 加色标 |
| `plot_boundary_3d` | 由 $w_2x_2+w_3x_3+w_4x_4+b=0$ 解出 $x_4=-(w_2x_2+w_3x_3+b)/w_4$，再 `plot_surface` |
| `plot_probability_3d` | $9\times11\times7=693$ 个探针；`classes_=[1,2]`，virginica 是**第 1 列**，用 `list(classes_).index(2)` 查列号 |
| `task4.py` / `draw_frame` | 预测用标准化坐标、画图用原始 cm 坐标；`argmax` 不需要 softmax |

两处与直觉不同的约定：

1. **标准化只在训练集上 fit**（均值 3.7848/1.2057，标准差 1.7755/0.7738），
   验证集与全部探针都用同一个 scaler，避免数据泄漏；
2. 三维边界面**只画在实测 $x_4\in[1.0,2.5]$ cm 的范围内**——再往外没有花可以对照，
   画出来会是一张飘在数据盒子外面的灰片。

## 6. 结果图与指标

`docs/figures/` 下 8 张图，均由 `evidence.py` 生成：

| 文件 | 内容 |
| --- | --- |
| `logistic_regions.png` / `forest_regions.png` | 两种模型的决策区域（直线 vs 轴对齐台阶） |
| `logistic_probabilities.png` / `forest_probabilities.png` | 三类概率图层，共用 0–1 色标 |
| `boundary_3d.png` | 三维 0.5 决策面 |
| `probability_3d.png` | 三维概率体 |
| `replay.png` | epoch 0 / 15 / 300 三联回放 |
| `replay_accuracy.png` | 301 个状态的训练/验证准确率 |

指标文件：

- `docs/metrics.csv`：两个模型的验证准确率
- `docs/misclassified.csv`：留出集上全部 6 个错分样本（含三个概率）
- `docs/plane.txt`：三维边界系数、验算点与解出的 $x_4$ 表
- `docs/replay.csv`：301 个 epoch 的准确率

## 7. 实验报告

`report/` 是 SZU 实验报告模板的 LaTeX 工程，用 **XeLaTeX** 编译：

```bash
cd report && xelatex main.tex
```

或在 Overleaf 上传后把 Compiler 设为 XeLaTeX。

## 8. 已知限制

- 二维任务只用了花瓣长、花瓣宽两个特征，信息量少于四维；
- 三维二分类模型用全部 100 朵非 setosa 花训练、**没有留出集**，其 97.0% 是训练准确率，
  不能与 91.1%（留出集）直接比较；
- 图中的每个格子都是**合成的探针**，是"如果这里有一朵花"的假设输入，不是真实观测；
- 随机森林的 `predict_proba` 是 100 棵树的投票比例，与逻辑回归的模型概率含义不同，
  两者数值不应直接比较大小；
- 单次 105/45 切分，未做交叉验证，准确率的抽样波动约 ±4%。

## 9. 学术诚信

课程提供了 `main.py`、`data/` 下的 301 个状态与准确率历史、起始的 `tasks.py` 骨架
与讲义。本人完成 `tasks.py` 中四个绘图函数与 Task 4 钩子、`task4.py`、`evidence.py`、
仓库 README 与实验报告。实现与调试过程中使用了 AI 编程助手进行思路梳理、代码审查与
文字整理，所有数值均由 `evidence.py` 重新跑出，可用第 4 节的命令复现。
