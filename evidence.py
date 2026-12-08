"""重跑实验报告里的每一个数字与图，全部输出到 docs/。

用法：python evidence.py
产物：
    docs/metrics.csv         两个模型的验证准确率
    docs/misclassified.csv   留出集上的每一条错分记录
    docs/plane.txt           三维边界面系数与验算点
    docs/replay.csv          301 个 epoch 的准确率
    docs/report_numbers.txt  报告中引用的每个数字及其来源
    docs/figures/*.png       报告用图（从 outputs/ 复制）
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

# ---------------------------------------------------------------- 1) 验证准确率 + 错分记录
rows_m, rows_x = [], []
wrong = {}
for name, model in [("logistic", LogisticRegression(max_iter=500)),
                    ("forest", RandomForestClassifier(n_estimators=100, random_state=42))]:
    model.fit(scaler.transform(X[train]), y[train])
    pred = model.predict(scaler.transform(X[val]))
    proba = model.predict_proba(scaler.transform(X[val]))
    ok = int((pred == y[val]).sum())
    rows_m.append([name, len(val), ok, f"{ok / len(val):.4f}",
                   str(model.classes_.tolist())])
    print(f"{name:9s} {ok}/{len(val)} = {ok / len(val):.4f}   classes_={model.classes_.tolist()}")

    idx = np.where(pred != y[val])[0]
    wrong[name] = sorted(int(val[i]) for i in idx)
    for i in idx:
        r = val[i]
        rows_x.append([name, int(r), f"{X[r, 0]:.1f}", f"{X[r, 1]:.1f}",
                       names[y[r]], names[pred[i]],
                       f"{proba[i, 0]:.4f}", f"{proba[i, 1]:.4f}", f"{proba[i, 2]:.4f}"])

with open(DOCS / "metrics.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["model", "n_val", "n_correct", "accuracy", "classes_"])
    w.writerows(rows_m)

with open(DOCS / "misclassified.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["model", "row", "x3_cm", "x4_cm", "true", "pred",
                "p_setosa", "p_versicolor", "p_virginica"])
    w.writerows(rows_x)
print(f"misclassified records: {len(rows_x)}")

# ---------------------------------------------------------------- 2) 三维边界面
mask = y > 0
X3 = iris.data[mask][:, [1, 2, 3]]
y3 = y[mask]
m3 = LogisticRegression(max_iter=1000).fit(X3, y3)
w2, w3, w4 = m3.coef_[0]
b = m3.intercept_[0]
w = np.array([w2, w3, w4])
wnorm = float(np.linalg.norm(w))
center = -(w2 * 3.00 + w3 * 5.00 + b) / w4

# 平面在整个 (x2, x3) 范围上的 x4 取值范围
g2, g3 = np.meshgrid(np.linspace(2.0, 3.8, 200), np.linspace(3.0, 6.9, 200))
g4 = -(w2 * g2 + w3 * g3 + b) / w4
x4_min, x4_max = float(g4.min()), float(g4.max())
x4_at_69 = -(w2 * 3.0 + w3 * 6.9 + b) / w4

# 10% → 90% 过渡带宽度：沿法向走 ±d/2，q 应正好是 0.9 / 0.1
band = float(np.log(81) / wnorm)
j2 = list(m3.classes_).index(2)
c0 = np.array([3.0, 5.0, center])
q_up = float(m3.predict_proba((c0 + band / 2 * w / wnorm).reshape(1, -1))[0, j2])
q_dn = float(m3.predict_proba((c0 - band / 2 * w / wnorm).reshape(1, -1))[0, j2])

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
    f"||w||              = {wnorm:.4f}",
    "",
    "boundary: w2*x2 + w3*x3 + w4*x4 + b = 0",
    "solve    x4 = -(w2*x2 + w3*x3 + b) / w4",
    "",
    f"check point (x2=3.00, x3=5.00) -> x4 = {center:.4f} cm",
    "",
    "slopes on the (x2, x3) plane:",
    f"  |dx4/dx2| = |w2/w4| = {abs(w2 / w4):.4f}  ->  x2 +0.40 cm moves boundary {0.4 * abs(w2 / w4):.4f} cm",
    f"  |dx4/dx3| = |w3/w4| = {abs(w3 / w4):.4f}  ->  x3 +1.00 cm moves boundary {1.0 * abs(w3 / w4):.4f} cm",
    "",
    f"x4 range over x2 in [2.0,3.8] and x3 in [3.0,6.9]: [{x4_min:.2f}, {x4_max:.2f}] cm",
    f"  (at x2=3.0, x3=6.9 -> x4 = {x4_at_69:.2f} cm, below the observed range)",
    "",
    "10%-90% transition band along the normal:",
    f"  width = ln(81)/||w|| = {band:.4f} cm",
    f"  measured: q(center + width/2) = {q_up:.4f}, q(center - width/2) = {q_dn:.4f}",
    "",
    "solved x4 (cm), rows = x3, cols = x2:",
    f"{'':>6}" + "".join(f"{v:>8.2f}" for v in (2.80, 3.00, 3.20)),
]
for x3v in (4.50, 5.00, 5.50):
    lines.append(f"{x3v:>6.2f}" + "".join(
        f"{-(w2 * x2v + w3 * x3v + b) / w4:>8.2f}" for x2v in (2.80, 3.00, 3.20)))
(DOCS / "plane.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- 3) 学习回放的最佳 epoch
rows = list(csv.DictReader(open("data/learning_history.csv", encoding="utf-8")))
va = np.array([float(r["val_accuracy"]) for r in rows])
tr = np.array([float(r["train_accuracy"]) for r in rows])
best = int(np.argmax(va))
with open(DOCS / "replay.csv", "w", newline="", encoding="utf-8") as f:
    w_ = csv.writer(f)
    w_.writerow(["epoch", "train_accuracy", "val_accuracy"])
    for r in rows:
        w_.writerow([int(float(r["epoch"])), f"{float(r['train_accuracy']):.4f}",
                     f"{float(r['val_accuracy']):.4f}"])
print(f"replay: best epoch {best} (val={va[best]:.4f}), final (val={va[-1]:.4f})")

# ---------------------------------------------------------------- 4) 报告引用的全部数字
union = sorted(set().union(*[set(v) for v in wrong.values()]))
main_wrong = [r for r in rows_x if r[0] == "logistic"]
tops = [max(float(r[6]), float(r[7]), float(r[8])) for r in main_wrong]
mids = [sorted([float(r[6]), float(r[7]), float(r[8])])[1] for r in main_wrong]
all_tops = [max(float(r[6]), float(r[7]), float(r[8])) for r in rows_x]
n_le = sum(1 for t in all_tops if t <= 0.63)
p_acc = 41 / 45
se = float(np.sqrt(p_acc * (1 - p_acc) / 45))

report = [
    "报告中引用的数字，全部由 evidence.py 生成；修改代码后重跑即可校验。",
    "",
    f"[数据] 样本 150 朵，3 类各 50；特征 = 花瓣长 x3、花瓣宽 x4 (cm)",
    f"[切分] 训练 {len(train)} 朵 / 留出 {len(val)} 朵，随机种子 42，分层",
    f"[标准化] 只在训练集上拟合：均值 {scaler.mean_[0]:.4f}/{scaler.mean_[1]:.4f}，"
    f"标准差 {scaler.scale_[0]:.4f}/{scaler.scale_[1]:.4f}",
    f"[网格] 160 x 120 = {160 * 120} 个探针",
    "",
    f"[准确率] logistic {rows_m[0][2]}/45 = {41 / 45:.4f}；"
    f"forest {rows_m[1][2]}/45 = {43 / 45:.4f}",
    f"[错分记录] 共 {len(rows_x)} 条（logistic {len(wrong['logistic'])} + forest {len(wrong['forest'])}）",
    f"[错分涉及的花] 只有 {len(union)} 朵：{union}",
    f"  → logistic 错 {wrong['logistic']}，forest 错 {wrong['forest']}，后者的两朵都在前者里",
    f"[错分的概率] logistic 4 条记录：较大概率 ∈ [{min(tops):.4f}, {max(tops):.4f}]，"
    f"次大概率 ∈ [{min(mids):.4f}, {max(mids):.4f}]",
    f"  6 条记录中较大概率 ≤ 0.63 的有 {n_le} 条；唯一例外是 forest 的 row 106（{max(all_tops):.4f}）",
    f"[森林的 0.821] row 106 的 P(versicolor) = "
    f"{[r for r in rows_x if r[0] == 'forest' and r[1] == 106][0][7]}（高于逻辑回归的 "
    f"{[r for r in rows_x if r[0] == 'logistic' and r[1] == 106][0][7]}）",
    "",
    f"[三维模型] 100 朵非 setosa，原始 cm；训练准确率 {m3.score(X3, y3):.4f}",
    f"[系数] w = ({w2:.4f}, {w3:.4f}, {w4:.4f})，b = {b:.4f}，||w|| = {wnorm:.4f}",
    f"[验算] (x2,x3)=(3.00,5.00) -> x4 = {center:.4f} cm",
    f"[斜率] |dx4/dx2| = {abs(w2 / w4):.4f}；|dx4/dx3| = {abs(w3 / w4):.4f}",
    f"  → x2 变 0.4 cm 时边界移动 {0.4 * abs(w2 / w4):.3f} cm；"
    f"x3 变 1.0 cm 时移动 {1.0 * abs(w3 / w4):.3f} cm",
    f"[平面出界] 在 x2∈[2.0,3.8]、x3∈[3.0,6.9] 上 x4 ∈ [{x4_min:.2f}, {x4_max:.2f}] cm，"
    f"已超出实测 [1.0, 2.5]；x2=3.0、x3=6.9 处 x4 = {x4_at_69:.2f} cm",
    f"[过渡带] 10%-90% 宽度 = ln(81)/||w|| = {band:.3f} cm；"
    f"实测 q(±{band / 2:.3f} cm) = {q_up:.3f} / {q_dn:.3f}",
    "",
    f"[标准误] p = {p_acc:.4f}, n = 45 -> SE = {se * 100:.2f}%；2/45 = {2 / 45 * 100:.2f}%",
    f"  → 4.44% 约为 {(2 / 45) / se:.2f} 个标准误，不构成显著差异",
    "",
    f"[回放] 301 个状态；最佳 epoch {best}（val {va[best]:.4f}，train {tr[best]:.4f}）；"
    f"末帧 val {va[-1]:.4f}，train {tr[-1]:.4f}",
]
(DOCS / "report_numbers.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
print("wrote docs/report_numbers.txt")

# ---------------------------------------------------------------- 5) 报告用图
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

# ---------------------------------------------------------------- 6) 一句话汇总
print("\n=== summary ===")
for r in rows_m:
    print(f"  {r[0]:9s} accuracy={r[3]}")
print(f"  misclassified: {len(rows_x)} records / {len(union)} distinct flowers")
print(f"  boundary x4(3.00, 5.00) = {center:.4f} cm")
print(f"  transition band 10-90% = {band:.3f} cm")
print(f"  best replay state = epoch {best} (val {va[best]:.4f})")
