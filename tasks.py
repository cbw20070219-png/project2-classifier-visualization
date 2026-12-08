"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
from matplotlib.colors import ListedColormap

# ---------------------------------------------------------------- 公共常量
NAMES     = ["setosa", "versicolor", "virginica"]
POINT_C   = ["#4C86C6", "#D97B2B", "#2E8B6F"]   # 深色：观测到的花
REGION_C  = ["#CBDCF0", "#F7DCC2", "#C6E3D4"]   # 浅色：预测区域
REGION_CMAP = ListedColormap(REGION_C)
# 把数轴切成三段：[-0.5,0.5]=类0, [0.5,1.5]=类1, [1.5,2.5]=类2
LEVELS3 = [-0.5, 0.5, 1.5, 2.5]


# ---------------------------------------------------------------- 入口校验
# 形状不对时在**函数入口**就报错，并说明该怎么改；
# 否则错误会一路穿到 contourf / reshape / 矩阵乘时才炸，报错信息与真正原因无关。
def _need(cond, msg):
    if not cond:
        raise ValueError(msg)


def _check_grid(xx, yy, arr, name):
    _need(arr.shape == xx.shape,
          f"{name} 的形状 {arr.shape} 与网格 {xx.shape} 不一致："
          f"预测结果需先 reshape 回网格形状再传入")


def _check_3d_input(X, model=None):
    _need(X.ndim == 2 and X.shape[1] == 3,
          f"X 应为 (n,3) 的三维特征，实际 {X.shape}")
    if model is not None:
        _need(2 in list(model.classes_),
              f"classes_={list(model.classes_)} 中没有 virginica(2)，无法取该列概率")


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    """两层：底色是模型的预测，点是真的花。颜色不一致处就是判错的样本。"""
    _check_grid(xx, yy, region, "region")
    _need(X.ndim == 2 and X.shape[1] == 2, f"X 应为 (n,2)，实际 {X.shape}")
    _need(len(y) == len(X), f"X 与 y 的样本数不一致：{len(X)} vs {len(y)}")

    ax.contourf(xx, yy, region, levels=LEVELS3, cmap=REGION_CMAP)

    for k, name in enumerate(NAMES):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], s=18, c=POINT_C[k],
                   edgecolor="white", linewidth=.4, label=name)

    ax.set_xlabel("x3 · petal length (cm)")
    ax.set_ylabel("x4 · petal width (cm)")
    ax.set_title("Predicted regions and observed species")
    ax.legend(loc="upper left", fontsize=8)


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """每个类别一张概率图。三张共用同一组 levels，色标才可比。"""
    _need(probabilities.ndim == 3,
          f"probabilities 应为 (ny, nx, n_class)，实际 {probabilities.shape}")
    _check_grid(xx, yy, probabilities[..., 0], "probabilities[..., k]")
    _need(probabilities.shape[2] == len(class_names),
          f"概率层数 {probabilities.shape[2]} 与类别数 {len(class_names)} 不一致")
    _need(len(axes) == len(class_names),
          f"子图数 {len(axes)} 与类别数 {len(class_names)} 不一致")

    levels = np.linspace(0, 1, 11)          # 0, 0.1, ..., 1.0
    for k, name in enumerate(class_names):
        ax = axes[k]
        cf = ax.contourf(xx, yy, probabilities[..., k], levels=levels,
                         cmap="viridis", vmin=0, vmax=1)
        ax.figure.colorbar(cf, ax=ax, shrink=.85, label=f"P({name})")
        ax.set_title(f"P({name})")
        ax.set_xlabel("x3 · petal length (cm)")
        ax.set_ylabel("x4 · petal width (cm)")


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    """观测点 + P(virginica)=0.5 的平面：w2·x2 + w3·x3 + w4·x4 + b = 0。"""
    _check_3d_input(X)

    for k in (1, 2):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], s=22, c=POINT_C[k],
                   edgecolor="white", linewidth=.4, depthshade=False,
                   label=NAMES[k])

    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]
    _need(abs(w4) > 1e-12,
          f"w4={w4:.3g}≈0：该平面垂直于 x4 轴，本式无法解出 x4，需改解 x2 或 x3")

    # x3 只取 4.4–5.3：再往外解出的 x4 会跑出实测范围（1.0–2.5 cm）
    x2g, x3g = np.meshgrid(np.linspace(2.0, 3.8, 14),
                           np.linspace(4.4, 5.3, 14))
    x4g = -(w2 * x2g + w3 * x3g + b) / w4

    ax.plot_surface(x2g, x3g, x4g, alpha=.32, color="#7F8C8D", edgecolor="none")
    ax.set_zlim(1.0, 2.5)

    ax.set_xlabel("x2 · sepal width (cm)")
    ax.set_ylabel("x3 · petal length (cm)")
    ax.set_zlabel("x4 · petal width (cm)")
    ax.set_title("Decision boundary P(virginica) = 0.5")
    ax.legend(loc="upper left", fontsize=8)
    ax.view_init(elev=20, azim=-60)


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    """在三维网格上撒探针，每个探针按 P(virginica) 上色，得到「概率体」。"""
    _check_3d_input(X, model)

    x2v = np.linspace(2.0, 3.8, 9)
    x3v = np.linspace(3.0, 6.9, 11)
    x4v = np.linspace(1.0, 2.5, 7)
    g2, g3, g4 = np.meshgrid(x2v, x3v, x4v, indexing="ij")
    probes = np.c_[g2.ravel(), g3.ravel(), g4.ravel()]      # (693, 3)

    p = model.predict_proba(probes)
    j = list(model.classes_).index(2)      # classes_=[1,2] → virginica 在第 1 列
    q = p[:, j]

    sc = ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2], c=q,
                    cmap="viridis", vmin=0, vmax=1, marker="s", s=8, alpha=.55)
    ax.figure.colorbar(sc, ax=ax, shrink=.6, pad=.12, label="P(virginica)")

    for k in (1, 2):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], s=26, c=POINT_C[k],
                   edgecolor="white", linewidth=.4, depthshade=False,
                   label=NAMES[k])

    ax.set_xlabel("x2 · sepal width (cm)")
    ax.set_ylabel("x3 · petal length (cm)")
    ax.set_zlabel("x4 · petal width (cm)")
    ax.set_title("P(virginica) on a 3D probe grid")
    ax.legend(loc="upper left", fontsize=8)
    ax.view_init(elev=20, azim=-60)


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    """Task 4 钩子：用保存的 (W, b) 画一帧，不重新训练。

    state = (W, b, scaler)：保存的权重按**标准化坐标**训练，
    但画图必须用**原始 cm 坐标**，所以 scaler 一起传进来。
    """
    _need(isinstance(state, (tuple, list)) and len(state) == 3,
          "state 应为 (W, b, scaler) 三元组")
    W, b, scaler = state
    _need(grid.ndim == 2 and grid.shape[1] == 2,
          f"grid 应为 (n,2) 的原始坐标，实际 {grid.shape}")
    _need(np.prod(shape) == len(grid),
          f"shape={shape} 的元素数 {np.prod(shape)} 与 grid 行数 {len(grid)} 不一致")
    _need(W.shape[0] == 2, f"W 的第一维应为 2（特征数），实际 {W.shape}")

    labels = (scaler.transform(grid) @ W + b).argmax(axis=1).reshape(shape)
    xx = grid[:, 0].reshape(shape)
    yy = grid[:, 1].reshape(shape)

    ax.contourf(xx, yy, labels, levels=LEVELS3, cmap=REGION_CMAP)
    for k, name in enumerate(NAMES):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], s=12, c=POINT_C[k],
                   edgecolor="white", linewidth=.3, label=name)

    ax.set_xlabel("x3 · petal length (cm)")
    ax.set_ylabel("x4 · petal width (cm)")
