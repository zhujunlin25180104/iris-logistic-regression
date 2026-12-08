import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 设置中文字体，防止图表里的中文变成方块
plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows 用黑体
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号

# 1. 数据准备
iris = load_iris()
X, y = iris.data, iris.target
feature_names = iris.feature_names
target_names = iris.target_names

df = pd.DataFrame(X, columns=feature_names)
df["species"] = [target_names[i] for i in y]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2. 基础模型训练
model = LogisticRegression(solver="lbfgs", max_iter=200, random_state=42)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

print("="*30)
print("基础模型准确率:", accuracy_score(y_test, y_pred))
print("="*30)

# ================= 生成报告图表并保存 =================

print("正在生成图表并保存到 screenshots 文件夹...")

# 图1：特征两两散点图
plt.figure(figsize=(10, 8))
sns.pairplot(df, hue="species", diag_kind="kde", palette="husl")
plt.savefig("screenshots/03_pairplot.png", dpi=300, bbox_inches='tight')
plt.close() # 关闭当前图，防止内存溢出

# 图2：混淆矩阵热力图
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=target_names, yticklabels=target_names)
plt.title("测试集混淆矩阵 (Baseline)")
plt.xlabel("预测类别")
plt.ylabel("真实类别")
plt.tight_layout()
plt.savefig("screenshots/04_confusion_matrix.png", dpi=300)
plt.close()

# 图3：特征系数条形图
coef_df = pd.DataFrame(model.coef_, columns=feature_names, index=target_names)
coef_df.T.plot(kind="bar", figsize=(10, 6))
plt.title("逻辑回归特征系数（标准化后）")
plt.ylabel("系数大小")
plt.axhline(0, color="gray", linewidth=0.8)
plt.tight_layout()
plt.savefig("screenshots/05_coefficients.png", dpi=300)
plt.close()

# ================= 进阶对比实验：C 值的影响 =================
print("\n正在运行 C 值对比实验...")

C_values = [0.01, 0.1, 1, 10, 100]
train_accs = []
test_accs = []

for c in C_values:
    # C 是正则化强度的倒数，C 越小正则化越强
    clf = LogisticRegression(C=c, solver="lbfgs", max_iter=1000, random_state=42)
    clf.fit(X_train_scaled, y_train)
    train_accs.append(clf.score(X_train_scaled, y_train))
    test_accs.append(clf.score(X_test_scaled, y_test))
    print(f"C={c:5}, 训练集准确率: {train_accs[-1]:.4f}, 测试集准确率: {test_accs[-1]:.4f}")

# 图4：C 值对比折线图
plt.figure(figsize=(8, 5))
plt.plot(C_values, train_accs, marker='o', label='训练集准确率', linestyle='-')
plt.plot(C_values, test_accs, marker='s', label='测试集准确率', linestyle='--')
plt.xscale('log') # 使用对数坐标轴，因为 C 跨度很大
plt.xlabel('正则化参数 C (对数坐标)')
plt.ylabel('准确率')
plt.title('不同 C 值对模型准确率的影响')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig("screenshots/06_c_value_comparison.png", dpi=300)
plt.close()

print("\n所有图表已成功保存到 screenshots 文件夹！")