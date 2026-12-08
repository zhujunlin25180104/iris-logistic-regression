# 鸢尾花分类实验 - 逻辑回归 (Iris Logistic Regression)

## 📌 1. 项目简介
本项目是机器学习课程的实践作业。实验采用经典的鸢尾花（Iris）数据集，通过 Python 与 Scikit-learn 库，搭建了**逻辑回归（Logistic Regression）**多分类模型。项目涵盖了数据探索、特征标准化、模型训练、多维度评估（混淆矩阵、特征系数），以及针对正则化参数 `C` 的对比实验。

## 📁 2. 项目结构
*   `iris_baseline.py`: 基础版代码，包含数据加载、划分、训练与基础文本评估。
*   `iris_advanced.py`: 进阶版代码，自动生成特征散点图、混淆矩阵、特征系数条形图，并执行正则化参数 C 的对比实验。
*   `screenshots/`: 存放代码运行截图与自动生成的模型评估图表。

## 💻 3. 运行环境
*   Python 3.x
*   pandas, scikit-learn, matplotlib, seaborn

## 📊 4. 实验结果与分析

### 4.1 数据探索与特征分布
通过特征两两散点图可以看出，**Setosa** 类别在花瓣长度和宽度上与其他两类有着极高的区分度；而 **Versicolor** 和 **Virginica** 在部分特征空间上存在一定重叠，这为后续的错分现象提供了直观解释。

![pairplot](screenshots/03_pairplot.png)

### 4.2 基础模型评估
*   训练集/测试集划分比例：70% / 30%（采用分层抽样 `stratify=y`）。
*   **测试集准确率 (Accuracy)：0.9111**
*   **混淆矩阵分析**：Setosa 类别完美分类（15/15）；错分主要发生在 Versicolor 和 Virginica 之间（Versicolor 有 1 个被错认为 Virginica，Virginica 有 3 个被错认为 Versicolor）。这与特征分布图中两者的重叠区域相吻合。

![confusion matrix](screenshots/04_confusion_matrix.png)

### 4.3 模型可解释性（特征系数）
经过 `StandardScaler` 标准化后，逻辑回归模型的系数反映了特征对分类的重要性。如图所示，`petal width (cm)`（花瓣宽度）和 `petal length (cm)`（花瓣长度）的系数绝对值最大。对 Virginica 类别而言，花瓣宽度起到了强烈的正向决定作用；而对 Setosa 而言则是强烈的负向作用。

![coefficients](screenshots/05_coefficients.png)

### 4.4 正则化参数 C 的影响
逻辑回归中的 `C` 控制正则化强度的倒数（C 越小，正则化越强，模型越简单；C 越大，正则化越弱，模型越复杂）。
通过实验记录 `C = 0.01, 0.1, 1, 10, 100` 的模型表现：
*   随着 C 增大，**训练集准确率**从 0.90 一路攀升至 1.00，模型在训练集上逐渐达到完全拟合。
*   **测试集准确率**在 `C = 1` 附近达到最高（约 0.91），但在 `C = 100` 时下降到了 0.89。
*   **结论**：当 C 取值过大（如 100）时，正则化约束过弱，模型出现了典型的**过拟合**现象，泛化能力下降。

![C value](screenshots/06_c_value_comparison.png)

## 💡 5. 总结与心得
1.  **理论与实践结合**：通过代码实现，深刻理解了逻辑回归利用 Sigmoid/Softmax 函数将线性输出转化为概率的过程，以及 `predict_proba` 与 `predict` 的本质区别。
2.  **数据预处理的重要性**：实验中验证了特征标准化对逻辑回归模型收敛的正面作用，避免了量纲差异导致的权重失衡。
3.  **评估指标的多样性**：相比于单一的 Accuracy，混淆矩阵能直观暴露模型在哪两个类别间容易“犹豫”；而分类报告中的 Precision 和 Recall 则提示我们，在实际应用中应根据业务需求（更看重查准还是查全）来优化模型。
4.  **超参数调优意识**：C 值对比实验让我直观看到了模型复杂度与泛化能力之间的博弈（Bias-Variance Tradeoff），理解了正则化项在防止过拟合中的关键作用。

---
*Created as part of the Machine Learning Course Experiment.*
