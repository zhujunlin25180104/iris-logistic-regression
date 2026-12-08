import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. 加载数据
iris = load_iris()
X, y = iris.data, iris.target
target_names = iris.target_names

# 2. 看一眼数据规模
df = pd.DataFrame(X, columns=iris.feature_names)
print("数据前5行：")
print(df.head())
print("\n每类样本数：")
print(pd.Series(y).value_counts())

# 3. 划分训练集/测试集（70% 训练，30% 测试）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 4. 标准化（逻辑回归对尺度敏感，必须做）
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. 训练逻辑回归
model = LogisticRegression(solver="lbfgs", max_iter=200, random_state=42)
model.fit(X_train_scaled, y_train)

# 6. 预测并评估
y_pred = model.predict(X_test_scaled)
print("\n测试集准确率：", accuracy_score(y_test, y_pred))
print("\n分类报告：")
print(classification_report(y_test, y_pred, target_names=target_names))