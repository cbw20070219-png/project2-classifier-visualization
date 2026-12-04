"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
from matplotlib.colors import ListedColormap

# ---------------------------------------------------------------- 公共常量
NAMES     = ["setosa", "versicolor", "virginica"]
POINT_C   = ["#4C86C6", "#D97B2B", "#2E8B6F"]   # 深色：观测到的花
REGION_C  = ["#CBDCF0", "#F7DCC2", "#C6E3D4"]   # 浅色：预测区域
REGION_CMAP = ListedColormap(REGION_C)
# 把数轴切成三段：[-0.5,0.5]=类0, [0.5,1.5]=类1, [1.5,2.5]=类2
# 不写 levels，contourf 会把整数当连续量插值出「半个 setosa」这种没有意义的颜色
LEVELS3 = [-0.5, 0.5, 1.5, 2.5]


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    """两层：底色是模型的预测，点是真的花。颜色不一致处就是判错的样本。"""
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
    levels = np.linspace(0, 1, 11)          # 0, 0.1, ..., 1.0
    for k, name in enumerate(class_names):
        ax = axes[k]
        cf = ax.contourf(xx, yy, probabilities[..., k], levels=levels,
                         cmap="viridis", vmin=0, vmax=1)
        # 函数没有 fig 参数，顺着轴找回画布
        ax.figure.colorbar(cf, ax=ax, shrink=.85, label=f"P({name})")
        ax.set_title(f"P({name})")
        ax.set_xlabel("x3 · petal length (cm)")
        ax.set_ylabel("x4 · petal width (cm)")


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    """观测点 + P(virginica)=0.5 的平面：w2·x2 + w3·x3 + w4·x4 + b = 0。"""
    for k in (1, 2):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], s=22, c=POINT_C[k],
                   edgecolor="white", linewidth=.4, depthshade=False,
                   label=NAMES[k])

    # 二分类的 coef_ 是 (1, 3)，intercept_ 是 (1,)
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    # 让 x2、x3 自由变化，从 s=0 里解出 x4（前提 w4 != 0）
    # x3 只取 4.4–5.3 这一段：再往外，边界上的 x4 就跑出实测范围（1.0–2.5 cm），
    # 那条线没有花可以对照，画出来只会变成一张飘在数据外面的大灰片
    x2g, x3g = np.meshgrid(np.linspace(2.0, 3.8, 14),
                           np.linspace(4.4, 5.3, 14))
    x4g = -(w2 * x2g + w3 * x3g + b) / w4

    ax.plot_surface(x2g, x3g, x4g, alpha=.32, color="#7F8C8D", edgecolor="none")
    ax.set_zlim(1.0, 2.5)                     # z 轴卡在实测范围

    ax.set_xlabel("x2 · sepal width (cm)")
    ax.set_ylabel("x3 · petal length (cm)")
    ax.set_zlabel("x4 · petal width (cm)")
    ax.set_title("Decision boundary P(virginica) = 0.5")
    ax.legend(loc="upper left", fontsize=8)
    ax.view_init(elev=20, azim=-60)


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    """在三维网格上撒探针，每个探针按 P(virginica) 上色，得到「概率体」。"""
    x2v = np.linspace(2.0, 3.8, 9)
    x3v = np.linspace(3.0, 6.9, 11)
    x4v = np.linspace(1.0, 2.5, 7)
    # indexing="ij" 保证三个数组的 [i,j,k] 对应同一个空间点
    g2, g3, g4 = np.meshgrid(x2v, x3v, x4v, indexing="ij")
    probes = np.c_[g2.ravel(), g3.ravel(), g4.ravel()]      # (693, 3)

    p = model.predict_proba(probes)                         # (693, 2)
    # 这个模型的 classes_ 是 [1, 2]，virginica 在**第 1 列**（不是第 2 列）
    j = list(model.classes_).index(2)
    q = p[:, j]

    sc = ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2], c=q,
                    cmap="viridis", vmin=0, vmax=1, marker="s", s=8, alpha=.55)
    # pad 往右让一点，色标才不会压住 z 轴标签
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

    state = (W, b, scaler)：保存的权重是按**标准化坐标**训练出来的，
    但画图必须用**原始 cm 坐标**，所以 scaler 一起传进来。
    """
    W, b, scaler = state

    # 预测用标准化坐标；softmax 是单调的，argmax 不需要真的算概率
    labels = (scaler.transform(grid) @ W + b).argmax(axis=1).reshape(shape)

    # 画图用原始坐标：grid 就是 np.c_[xx.ravel(), yy.ravel()]，两列 reshape 回去
    xx = grid[:, 0].reshape(shape)
    yy = grid[:, 1].reshape(shape)

    ax.contourf(xx, yy, labels, levels=LEVELS3, cmap=REGION_CMAP)
    for k, name in enumerate(NAMES):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], s=12, c=POINT_C[k],
                   edgecolor="white", linewidth=.3, label=name)

    ax.set_xlabel("x3 · petal length (cm)")
    ax.set_ylabel("x4 · petal width (cm)")
