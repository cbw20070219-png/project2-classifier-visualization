"""重跑实验报告里的每一个数字与图，全部输出到 docs/。

用法：python evidence.py
产物：
    docs/metrics.csv        两个模型的验证准确率
    docs/misclassified.csv  留出集上的每一个错分样本
    docs/plane.txt          三维边界面系数与验算点
    docs/figures/*.png      报告用图（从 outputs/ 复制）
"""
from pathlib import Path
import csv
import shutil

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

DOCS = Path("docs")
FIG = DOCS / "figures"
DOCS.mkdir(exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 与 main.py 完全一致的管线
iris = load_iris()
X, y = iris.data[:, 2:4], iris.target
names = iris.target_names
train, val = train_test_split(np.arange(len(y)), test_size=.3,
                              stratify=y, random_state=42)
scaler = StandardScaler().fit(X[train])
print(f"split: train={len(train)}  val={len(val)}  "
      f"scaler mean={scaler.mean_.round(4)}  scale={scaler.scale_.round(4)}")

# ---------------------------------------------------------------- 1) 验证准确率 + 错分样本
rows_m, rows_x = [], []
for name, model in [("logistic", LogisticRegression(max_iter=500)),
                    ("forest", RandomForestClassifier(n_estimators=100, random_state=42))]:
    model.fit(scaler.transform(X[train]), y[train])
    pred = model.predict(scaler.transform(X[val]))
    proba = model.predict_proba(scaler.transform(X[val]))
    ok = int((pred == y[val]).sum())
    rows_m.append([name, len(val), ok, f"{ok / len(val):.4f}",
                   str(model.classes_.tolist())])
    print(f"{name:9s} {ok}/{len(val)} = {ok / len(val):.4f}   classes_={model.classes_.tolist()}")

    for i in np.where(pred != y[val])[0]:
        r = val[i]
        rows_x.append([name, int(r), f"{X[r, 0]:.1f}", f"{X[r, 1]:.1f}",
                       names[y[r]], names[pred[i]],
                       f"{proba[i, 0]:.3f}", f"{proba[i, 1]:.3f}", f"{proba[i, 2]:.3f}"])

with open(DOCS / "metrics.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["model", "n_val", "n_correct", "accuracy", "classes_"])
    w.writerows(rows_m)

with open(DOCS / "misclassified.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["model", "row", "x3_cm", "x4_cm", "true", "pred",
                "p_setosa", "p_versicolor", "p_virginica"])
    w.writerows(rows_x)
print(f"misclassified rows: {len(rows_x)}")

# ---------------------------------------------------------------- 2) 三维边界面
mask = y > 0
X3 = iris.data[mask][:, [1, 2, 3]]
y3 = y[mask]
m3 = LogisticRegression(max_iter=1000).fit(X3, y3)
w2, w3, w4 = m3.coef_[0]
b = m3.intercept_[0]
center = -(w2 * 3.00 + w3 * 5.00 + b) / w4

lines = [
    "binary model: versicolor (1) vs virginica (2)",
    "fitted on all 100 non-setosa flowers, RAW cm units, no hold-out split",
    f"classes_ = {m3.classes_.tolist()}",
    f"train accuracy = {m3.score(X3, y3):.4f}",
    "",
    f"w2 (sepal width)   = {w2:.6f}",
    f"w3 (petal length)  = {w3:.6f}",
    f"w4 (petal width)   = {w4:.6f}",
    f"b                  = {b:.6f}",
    "",
    "boundary: w2*x2 + w3*x3 + w4*x4 + b = 0",
    f"solve x4 = -(w2*x2 + w3*x3 + b) / w4",
    "",
    f"check point (x2=3.00, x3=5.00) -> x4 = {center:.4f} cm",
    "",
    "solved x4 (cm), rows = x3, cols = x2:",
    f"{'':>6}" + "".join(f"{v:>8.2f}" for v in (2.80, 3.00, 3.20)),
]
for x3v in (4.50, 5.00, 5.50):
    lines.append(f"{x3v:>6.2f}" + "".join(
        f"{-(w2 * x2v + w3 * x3v + b) / w4:>8.2f}" for x2v in (2.80, 3.00, 3.20)))
(DOCS / "plane.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"plane: w=({w2:.4f}, {w3:.4f}, {w4:.4f})  b={b:.4f}  x4(3,5)={center:.4f}")

# ---------------------------------------------------------------- 3) 学习回放的最佳 epoch
rows = list(csv.DictReader(open("data/learning_history.csv", encoding="utf-8")))
va = np.array([float(r["val_accuracy"]) for r in rows])
tr = np.array([float(r["train_accuracy"]) for r in rows])
best = int(np.argmax(va))
with open(DOCS / "replay.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["epoch", "train_accuracy", "val_accuracy"])
    for r in rows:
        w.writerow([int(float(r["epoch"])), f"{float(r['train_accuracy']):.4f}",
                    f"{float(r['val_accuracy']):.4f}"])
print(f"replay: best epoch {best} (val={va[best]:.4f}), final (val={va[-1]:.4f})")

# ---------------------------------------------------------------- 4) 报告用图
COPIED = ["logistic_regions", "logistic_probabilities", "forest_regions",
          "forest_probabilities", "boundary_3d", "probability_3d",
          "replay", "replay_accuracy"]
n = 0
for stem in COPIED:
    src = Path("outputs") / f"{stem}.png"
    if src.exists():
        shutil.copy2(src, FIG / f"{stem}.png")
        n += 1
    else:
        print(f"  ! missing {src}")
print(f"copied {n} figures -> {FIG}")

# ---------------------------------------------------------------- 5) 一句话汇总
print("\n=== summary ===")
for r in rows_m:
    print(f"  {r[0]:9s} accuracy={r[3]}")
print(f"  boundary x4(3.00, 5.00) = {center:.4f} cm")
print(f"  best replay state = epoch {best} (val {va[best]:.4f})")
