"""Task 4：回放 data/learning_states.npz 里保存的 301 个训练状态。

花的位置永远不动，只有 theta = (W, b) 在变 —— 所以看到的是「学习过程」本身。
输出：outputs/replay.png、outputs/replay_accuracy.png
"""
from pathlib import Path
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import draw_frame

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------- 和 main.py 完全一致的预处理
iris = load_iris()
X, y = iris.data[:, 2:4], iris.target
train, val = train_test_split(np.arange(len(y)), test_size=.3,
                              stratify=y, random_state=42)
scaler = StandardScaler().fit(X[train])          # 只喂训练行

xx, yy = np.meshgrid(np.linspace(.6, 7.3, 160), np.linspace(-.1, 2.8, 120))
grid = np.c_[xx.ravel(), yy.ravel()]             # 原始 cm 坐标（draw_frame 内部再标准化）

states = np.load("data/learning_states.npz")
W, B = states["weights"], states["biases"]
print("states:", W.shape, B.shape, "-> 301 个 epoch")

# ---------------------------------------------------------------- 图一：三帧对比
PICKS = (0, 15, 300)
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), layout="constrained")
for ax, e in zip(axes, PICKS):
    draw_frame(ax, (W[e], B[e], scaler), grid, xx.shape, X, y)
    ax.set_title(f"Epoch {e}", fontsize=10)
axes[0].legend(loc="upper left", fontsize=8)
fig.suptitle("Replaying saved states — flowers stay fixed, the boundary moves")
fig.savefig(OUT / "replay.png", dpi=160, bbox_inches="tight")
plt.close(fig)
print("SAVED outputs/replay.png")

# ---------------------------------------------------------------- 图二：准确率曲线
rows = list(csv.DictReader(open("data/learning_history.csv")))
ep = np.array([float(r["epoch"]) for r in rows])
tr = np.array([float(r["train_accuracy"]) for r in rows])
va = np.array([float(r["val_accuracy"]) for r in rows])

best = int(np.argmax(va))
print(f"best validation: epoch {best}  val={va[best]:.4f}  train={tr[best]:.4f}")
print(f"final state    : epoch {len(va)-1}  val={va[-1]:.4f}  train={tr[-1]:.4f}")

fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
ax.plot(ep, tr, lw=1.8, label="training")
ax.plot(ep, va, lw=1.6, ls="--", label="validation")
for e in PICKS + (best,):
    ax.axvline(e, color="#999", lw=.8, ls=":")
ax.scatter([best], [va[best]], s=40, color="#D97B2B", zorder=5,
           label=f"best validation (epoch {best})")
ax.set_xlabel("epoch · one pass over the training set")
ax.set_ylabel("accuracy")
ax.set_ylim(.2, 1.02)
ax.grid(alpha=.25)
ax.legend(loc="lower right", fontsize=9)
ax.set_title("Accuracy across saved states")
fig.savefig(OUT / "replay_accuracy.png", dpi=160, bbox_inches="tight")
plt.close(fig)
print("SAVED outputs/replay_accuracy.png")
