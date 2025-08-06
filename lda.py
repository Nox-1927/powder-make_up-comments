import os
import pandas as pd
from gensim import corpora, models
from gensim.models.coherencemodel import CoherenceModel
import jieba
import re
import matplotlib.pyplot as plt
import numpy as np


# 1. 文本预处理函数
def preprocess(text):
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z]", " ", text)
    words = jieba.lcut(text)
    stopwords = load_stopwords("hit_stopwords.txt")
    filtered = [w for w in words if w not in stopwords and len(w) > 1]
    return " ".join(filtered)


# 2. 加载停用词
def load_stopwords(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return set(line.strip() for line in f)


# 3. 曲率法自动识别折肘点
def curvature_elbow(num_topics, scores):
    x = np.array(num_topics)
    y = np.array(scores)
    n = len(x)
    curvatures = []
    for i in range(1, n - 1):
        x1, y1 = x[i - 1], y[i - 1]
        x2, y2 = x[i], y[i]
        x3, y3 = x[i + 1], y[i + 1]
        a = np.array([x1, y1])
        b = np.array([x2, y2])
        c = np.array([x3, y3])
        ab = b - a
        bc = c - b
        ac = c - a
        cross = abs(ab[0]*bc[1] - ab[1]*bc[0])
        ab_norm = np.linalg.norm(ab)
        bc_norm = np.linalg.norm(bc)
        ac_norm = np.linalg.norm(ac)
        if ab_norm * bc_norm * ac_norm == 0:
            curvature = 0
        else:
            curvature = 2 * cross / (ab_norm * bc_norm * ac_norm)
        curvatures.append(curvature)
    max_idx = np.argmax(curvatures) + 1
    return num_topics[max_idx]


# 4. 寻找最优主题数
# 代码基于之前版本，加入两个图的输出功能
# 在 find_optimal_num_topics 函数中添加绘图并保存

# 代码基于之前版本，加入两个图的输出功能
# 在 find_optimal_num_topics 函数中添加绘图并保存

def find_optimal_num_topics(corpus, id2word, texts, start=2, limit=20, step=2, output_dir="."):
    coherence_values = []
    perplexity_values = []
    num_topics_range = list(range(start, limit, step))

    for num_topics in num_topics_range:
        lda_model = models.LdaModel(
            corpus=corpus,
            id2word=id2word,
            num_topics=num_topics,
            random_state=100,
            passes=10,
            alpha='auto'
        )

        coherencemodel = CoherenceModel(
            model=lda_model,
            texts=texts,
            dictionary=id2word,
            coherence='c_v'
        )
        coherence_values.append(coherencemodel.get_coherence())
        perplexity = lda_model.log_perplexity(corpus)
        perplexity_values.append(perplexity)

    # 标准化后合成综合指标
    coherence_norm = (np.array(coherence_values) - min(coherence_values)) / (
            max(coherence_values) - min(coherence_values))
    perplexity_norm = 1 - (np.array(perplexity_values) - min(perplexity_values)) / (
            max(perplexity_values) - min(perplexity_values))
    composite_scores = 0.7 * coherence_norm + 0.3 * perplexity_norm

    # 曲率法识别最佳主题数
    k_candidate_by_curvature = curvature_elbow(num_topics_range, composite_scores)

    # 图 1：困惑度与一致性联图
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()

    ax1.plot(num_topics_range, coherence_values, 'b-o', label='Coherence')
    ax2.plot(num_topics_range, perplexity_values, 'g-o', label='Perplexity')

    ax1.set_ylabel("Coherence", color='b')
    ax2.set_ylabel("Log Perplexity", color='g')
    ax1.set_xlabel("Number of Topics")
    fig.suptitle("Coherence and Perplexity vs Number of Topics")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "coherence_perplexity.png"))
    plt.close(fig)

    # 图 2：综合得分与曲率联图
    curvatures = []
    for i in range(1, len(num_topics_range) - 1):
        x1, y1 = num_topics_range[i - 1], composite_scores[i - 1]
        x2, y2 = num_topics_range[i], composite_scores[i]
        x3, y3 = num_topics_range[i + 1], composite_scores[i + 1]
        a = np.array([x1, y1])
        b = np.array([x2, y2])
        c = np.array([x3, y3])
        ab = b - a
        bc = c - b
        ac = c - a
        cross = abs(ab[0]*bc[1] - ab[1]*bc[0])
        ab_norm = np.linalg.norm(ab)
        bc_norm = np.linalg.norm(bc)
        ac_norm = np.linalg.norm(ac)
        curvature = 2 * cross / (ab_norm * bc_norm * ac_norm) if ab_norm * bc_norm * ac_norm != 0 else 0
        curvatures.append(curvature)

    curvatures = [0] + curvatures + [0]  # 填补两端

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()

    ax1.plot(num_topics_range, composite_scores, color='y', marker='o', label="Composite Score")
    ax2.plot(num_topics_range, curvatures, 'c-o', label="Curvature")

    elbow_idx = num_topics_range.index(k_candidate_by_curvature)
    ax1.plot(k_candidate_by_curvature, composite_scores[elbow_idx], 'ro', label=f"Elbow at {k_candidate_by_curvature}")
    ax2.plot(k_candidate_by_curvature, curvatures[elbow_idx], 'ro')

    ax1.set_ylabel("Composite Score", color='y')
    ax2.set_ylabel("Curvature", color='c')
    ax1.set_xlabel("Number of Topics")
    fig.suptitle("Composite Score and Curvature vs Number of Topics")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "composite_curvature.png"))
    plt.close(fig)

    # 使用最佳主题数训练最终模型
    best_lda_model = models.LdaModel(
        corpus=corpus,
        id2word=id2word,
        num_topics=k_candidate_by_curvature,
        random_state=100,
        passes=15,
        alpha='auto'
    )

    return k_candidate_by_curvature, best_lda_model, (
        os.path.join(output_dir, "coherence_perplexity.png"),
        os.path.join(output_dir, "composite_curvature.png")
    )

# 获取主题关键词及其权重
def get_topic_keywords(lda_model, num_words=10):
    topics = lda_model.print_topics(num_words=num_words)
    topic_keywords = {}
    for idx, topic in enumerate(topics):
        keywords = [keyword.split("*")[1].strip().replace('"', '') for keyword in topic[1].split('+')]
        weights = [float(keyword.split("*")[0].strip()) for keyword in topic[1].split('+')]
        topic_keywords[f"Topic {idx + 1}"] = list(zip(keywords, weights))
    return topic_keywords


if __name__ == "__main__":
    input_names = ["MAC情感分析结果.xlsx", "DIOR情感分析结果.xlsx",
                   "NARS情感分析结果.xlsx", "兰蔻情感分析结果.xlsx",
                   "彩棠情感分析结果.xlsx", "蜜丝婷情感分析结果.xlsx",
                   "欧莱雅情感分析结果.xlsx", "卡姿兰情感分析结果.xlsx",
                   "UNNY情感分析结果.xlsx"]
    output_names = ["MAC主题分析结果.xlsx", "DIOR主题分析结果.xlsx",
                    "NARS主题分析结果.xlsx", "兰蔻主题分析结果.xlsx",
                    "彩棠主题分析结果.xlsx", "蜜丝婷主题分析结果.xlsx",
                    "欧莱雅主题分析结果.xlsx", "卡姿兰主题分析结果.xlsx",
                    "UNNY主题分析结果.xlsx"]

    for input_name, output_name in zip(input_names, output_names):
        output_dir = os.path.splitext(output_name)[0]
        os.makedirs(output_dir, exist_ok=True)

        df = pd.read_excel(input_name)
        if "处理后的评论" not in df.columns:
            raise ValueError(f"{input_name} 必须包含标题为'处理后的评论'的列")

        preprocessed_texts = df["处理后的评论"].apply(preprocess).tolist()
        tokenized_texts = [text.split() for text in preprocessed_texts]

        id2word = corpora.Dictionary(tokenized_texts)
        corpus = [id2word.doc2bow(text) for text in tokenized_texts]

        optimal_k, best_lda_model, plot_path = find_optimal_num_topics(
            corpus, id2word, tokenized_texts, output_dir=output_dir
        )
        print(f"{input_name}: 推荐最优主题数: {optimal_k}")

        topic_keywords = get_topic_keywords(best_lda_model, num_words=10)

        topic_df = pd.DataFrame(
            {topic: [keywords[i][0] for i in range(len(keywords))] for topic, keywords in topic_keywords.items()})
        weight_df = pd.DataFrame(
            {topic: [keywords[i][1] for i in range(len(keywords))] for topic, keywords in topic_keywords.items()})

        with pd.ExcelWriter(os.path.join(output_dir, output_name), engine='openpyxl') as writer:
            topic_df.to_excel(writer, sheet_name='主题关键词', index=False)
            weight_df.to_excel(writer, sheet_name='主题权重', index=False)

        print(f"LDA主题分析完成！生成文件: {os.path.join(output_dir, output_name)}")