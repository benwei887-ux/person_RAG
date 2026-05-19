import pandas as pd
import matplotlib.pyplot as plt

# ===== 1. 构造数据 =====
data = {
    "方案": ["有改写有重排序", "无改写有重排序", "有改写无重排序", "无改写无重排序"],
    "faithfulness": [0.8796, 0.8504, 0.8294, 0.9046],
    "answer_relevancy": [0.7948, 0.7777, 0.7287, 0.7944],
    "context_precision": [0.9000, 1.0000, 0.9470, 1.0000],
    "context_recall": [0.9833, 0.9333, 0.9500, 0.9730]
}

df = pd.DataFrame(data)

# ===== 2. 设置中文字体，防止乱码 =====
plt.rcParams['font.sans-serif'] = ['SimHei']   # Windows 常用
plt.rcParams['axes.unicode_minus'] = False

# ===== 3. 定义要绘制的指标 =====
metrics_info = {
    "faithfulness": "Faithfulness 指标对比",
    "answer_relevancy": "Answer Relevancy 指标对比",
    "context_precision": "Context Precision 指标对比",
    "context_recall": "Context Recall 指标对比"
}

# ===== 4. 分别绘制四个图 =====
for metric, title in metrics_info.items():
    plt.figure(figsize=(8, 5))
    bars = plt.bar(df["方案"], df[metric])

    plt.title(title)
    plt.xlabel("方案")
    plt.ylabel(metric)
    plt.ylim(0.7, 1.05)
    plt.grid(axis='y', linestyle='--', alpha=0.5)

    # 在柱子顶部显示数值
    for bar, value in zip(bars, df[metric]):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.005,
            f"{value:.4f}",
            ha='center',
            va='bottom',
            fontsize=10
        )

    plt.tight_layout()
    plt.show()