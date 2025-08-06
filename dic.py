import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import defaultdict, Counter
import math
import json
import os
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# 文件列表
excel_files = [
    'Dior情感分析结果.xlsx',
    'MAC情感分析结果.xlsx',
    'NARS情感分析结果.xlsx',
    'UNNY情感分析结果.xlsx',
    '兰蔻情感分析结果.xlsx',
    '卡姿兰情感分析结果.xlsx',
    '彩棠情感分析结果.xlsx',
    '欧莱雅情感分析结果.xlsx',
    '蜜丝婷情感分析结果.xlsx'
]

# 打印当前工作目录以进行调试
print(f"Current working directory: {os.getcwd()}")


# 一、基础词库构建
def load_lexicon(file_path, encoding='utf-8'):
    with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
        words = [line.strip() for line in f.readlines()]
    return words


# 使用相对路径加载情感词典文件
lexicon_dir = 'D:\\pycharm_workspace\\znsywtyn'
positive_words_1 = load_lexicon(os.path.join(lexicon_dir, '正面情感词语(中文).txt'))
positive_words_2 = load_lexicon(os.path.join(lexicon_dir, '正面评价词语(中文).txt'))
negative_words_1 = load_lexicon(os.path.join(lexicon_dir, '负面情感词语(中文).txt'))
negative_words_2 = load_lexicon(os.path.join(lexicon_dir, '负面评价词语(中文).txt'))

# 合并正面和负面情感词
positive_words = list(set(positive_words_1 + positive_words_2))
negative_words = list(set(negative_words_1 + negative_words_2))

# 添加通用情感词
base_positive_words = ["好", "喜欢", "推荐"]
base_negative_words = ["差", "讨厌", "不买"]

positive_words.extend(base_positive_words)
negative_words.extend(base_negative_words)

positive_words = list(set(positive_words))
negative_words = list(set(negative_words))

# 调试信息：打印加载的情感词数量
print(f"Loaded {len(positive_words)} positive words and {len(negative_words)} negative words.")


# 二、领域特征词提取
def extract_domain_specific_terms(comments):
    tfidf = TfidfVectorizer(max_features=500)
    tfidf.fit([' '.join(comment) for comment in comments])
    top_words = tfidf.get_feature_names_out()
    return set(top_words)


# 加载所有评论
all_comments = []
for file in excel_files:
    df = pd.read_excel(file)
    if '处理后的评论' in df.columns:
        all_comments.extend([comment.split() for comment in df['处理后的评论'].dropna()])

all_comments_flat = [word for sublist in all_comments for word in sublist]

domain_specific_terms = set(all_comments_flat)

# 调试信息：打印领域特征词的数量
print(f"Extracted {len(domain_specific_terms)} domain-specific terms.")

# 统计词频
word_freq = Counter(all_comments_flat)


# 生成词云图
def generate_wordcloud(word_freq):
    wordcloud = WordCloud(font_path='simhei.ttf', width=800, height=400,
                          background_color='white').generate_from_frequencies(word_freq)
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.show()


# 生成并显示词云图
generate_wordcloud(word_freq)


# 三、情感极性标注
def calculate_pmi(word, pos_word_freq, neg_word_freq, total_word_count, pos_class_count, neg_class_count, V):
    p_w_c_pos = (pos_word_freq[word] + 1) / (total_word_count + V)
    p_w_c_neg = (neg_word_freq[word] + 1) / (total_word_count + V)
    p_w = (pos_word_freq[word] + neg_word_freq[word] + 1) / (total_word_count + V)
    p_c_pos = (sum(pos_word_freq.values()) + 1) / (total_word_count + 2)
    p_c_neg = (sum(neg_word_freq.values()) + 1) / (total_word_count + 2)

    pmi_pos = math.log(p_w_c_pos / (p_w * p_c_pos), 2)
    pmi_neg = math.log(p_w_c_neg / (p_w * p_c_neg), 2)

    if pmi_pos > pmi_neg:
        return 'positive', pmi_pos
    else:
        return 'negative', pmi_neg


# 加载所有正面和负面评论
positive_comments = []
negative_comments = []

for file in excel_files:
    df = pd.read_excel(file)
    if '处理后的评论' in df.columns and '情感倾向' in df.columns:
        positive_comments.extend([comment.split() for comment in df[df['情感倾向'] == '正面']['处理后的评论'].dropna()])
        negative_comments.extend([comment.split() for comment in df[df['情感倾向'] == '负面']['处理后的评论'].dropna()])

# 计算总词数和类别词数
total_word_count = sum(word_freq.values())
pos_class_count = sum(sum(Counter(comment).values()) for comment in positive_comments)
neg_class_count = sum(sum(Counter(comment).values()) for comment in negative_comments)

# 计算每个词的词频
pos_word_freq = Counter([word for comment in positive_comments for word in comment])
neg_word_freq = Counter([word for comment in negative_comments for word in comment])

V = len(domain_specific_terms)  # 词汇表大小

domain_lexicon = {}
for word in domain_specific_terms:
    if word in positive_words + negative_words:
        polarity, score = calculate_pmi(word, pos_word_freq, neg_word_freq, total_word_count, pos_class_count,
                                        neg_class_count, V)
        domain_lexicon[word] = {'polarity': polarity, 'score': score}

# 调试信息：打印一些领域词及其极性和分数
sample_words = list(domain_lexicon.keys())[:10]
for word in sample_words:
    print(f"Word: {word}, Polarity: {domain_lexicon[word]['polarity']}, Score: {domain_lexicon[word]['score']}")


# 四、情感强度分级
def assign_intensity_score(word, lexicon, intensifiers, word_freq):
    intensity_map = {
        "惊艳": 3, "一生推": 3,
        "垃圾": -3, "灾难": -3,
        "不错": 2, "值得买": 2,
        "失望": -2, "一般": -2,
        "可以": 1, "还行": 1,
        "略干": -1, "微暗沉": -1
    }

    base_score = lexicon[word]['score']

    # 添加连续型强度调整
    for intensifier, factor in intensifiers.items():
        if intensifier in word:
            return base_score * factor

    # 如果不在intensity_map中，且没有找到程度词，则返回一个缩放后的PMI值
    return base_score * 5  # 缩放PMI值以增加区分度


# 加载程度级别词语
intensifiers_file = os.path.join(lexicon_dir, '程度级别词语(中文).txt')
intensifiers = {}
with open(intensifiers_file, 'r', encoding='utf-8', errors='ignore') as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) == 2:
            intensifier, factor = parts
            intensifiers[intensifier] = float(factor)

for word in domain_lexicon:
    domain_lexicon[word]['intensity_score'] = assign_intensity_score(word, domain_lexicon, intensifiers, word_freq)


# 五、特殊结构处理
def apply_special_rules(sentiment_scores, preceding_words, negations):
    if any(neg in preceding_words for neg in negations):
        sentiment_scores *= -0.8  # 部分否定
    return sentiment_scores


# 六、词典验证与优化
# 这里假设我们已经有了人工校验的结果，并进行了必要的修正

# 最终词典结构
final_lexicon = {
    "version": "粉底液1.2",
    "positive": [],
    "negative": [],
    "intensifiers": intensifiers,
    "negations": ["不", "没", "无", "非"]
}

for word, data in domain_lexicon.items():
    if data['polarity'] == 'positive':
        final_lexicon["positive"].append(
            {"word": word, "score": data['score'], "intensity_score": data['intensity_score']})
    elif data['polarity'] == 'negative':
        final_lexicon["negative"].append(
            {"word": word, "score": data['score'], "intensity_score": data['intensity_score']})


# 应用示例
def analyze_comment(comment, lexicon, negations):
    words = comment.split()
    sentiment_scores = []

    for i, word in enumerate(words):
        found = False
        for entry in lexicon['positive']:
            if entry['word'] == word:
                score = entry['score']
                preceding_words = words[max(0, i - 3):i]
                score = apply_special_rules(score, preceding_words, negations)
                sentiment_scores.append(score)
                found = True
                break
        if not found:
            for entry in lexicon['negative']:
                if entry['word'] == word:
                    score = entry['score']
                    preceding_words = words[max(0, i - 3):i]
                    score = apply_special_rules(score, preceding_words, negations)
                    sentiment_scores.append(score)
                    found = True
                    break

    total_score = sum(sentiment_scores)
    if total_score > 0:
        return "正面", total_score
    elif total_score < 0:
        return "负面", total_score
    else:
        return "中性", total_score


example_comment = "家人们也是遇到人生粉底液了超级好用还很持妆，无脑冲！"
result, score = analyze_comment(example_comment, final_lexicon, final_lexicon['negations'])
print(f"评论: {example_comment}\n情感分析结果: {result}, 得分: {score}")

# 输出最终词典为 JSON
with open('powder_makeup_lexicon.json', 'w', encoding='utf-8') as f:
    json.dump(final_lexicon, f, ensure_ascii=False, indent=4)

print("情感词典已保存为 powder_makeup_lexicon.json")



