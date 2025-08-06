import os
import pandas as pd
from snownlp import SnowNLP, sentiment
import jieba
import re
import chardet
import tempfile

def load_stopwords(file_path):
    # 检测文件编码
    with open(file_path, "rb") as f:
        result = chardet.detect(f.read())
    encoding = result['encoding']

    # 使用检测到的编码读取文件
    with open(file_path, "r", encoding=encoding) as f:
        stopwords = set([line.strip() for line in f])
    return stopwords
stopwords = load_stopwords("hit_stopwords.txt")

def preprocess(text):
    # 去除特殊符号
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z]", " ", text)
    # 分词
    words = jieba.lcut(text)
    # 过滤停用词 + 空字符串（保留单字词）
    filtered = [w for w in words if w not in stopwords and w.strip() != ""]
    return " ".join(filtered)

def train_model():
    pos_data = []
    neg_data = []

    with open("custom_pos_291.txt", "r", encoding="utf-8") as f:
        for line in f:
            pos_data.append(preprocess(line.strip()))

    with open("custom_neg_290.txt", "r", encoding="utf-8") as f:
        for line in f:
            neg_data.append(preprocess(line.strip()))


    with tempfile.NamedTemporaryFile(delete=False, mode='w', encoding='utf-8') as pos_temp_file:
        pos_temp_file.write('\n'.join(pos_data))
        pos_temp_path = pos_temp_file.name

    with tempfile.NamedTemporaryFile(delete=False, mode='w', encoding='utf-8') as neg_temp_file:
        neg_temp_file.write('\n'.join(neg_data))
        neg_temp_path = neg_temp_file.name


    sentiment.train(pos_temp_path, neg_temp_path)
    sentiment.save("sentiment.marshal")

    os.remove(pos_temp_path)
    os.remove(neg_temp_path)


def analyze_excel(input_name="comments.xlsx", output_name="result.xlsx"):
    try:
        # 直接读取xlsx文件
        df = pd.read_excel(input_name)

        # 打印列名以进行调试
        print("DataFrame 列名:", list(df.columns))

        # 清理列名中的多余空格
        df.columns = df.columns.str.strip()

        # 校验列和分析等操作
        if "评论" not in df.columns:
            raise ValueError("Excel必须包含标题为'评论'的列")

        df["处理后的评论"] = df["评论"].apply(preprocess)
        sentiment.load("sentiment.marshal")
        df["情感得分"] = df["处理后的评论"].apply(lambda x: SnowNLP(x).sentiments)
        df["情感倾向"] = df["情感得分"].apply(lambda x: "正面" if x > 0.5 else "负面")

        df.to_excel(os.path.join(os.getcwd(), output_name), index=False, engine='openpyxl')
        print(f"分析完成！生成文件: {output_name}")
    except FileNotFoundError:
        print(f"错误：当前目录下未找到 {input_name}")
    except Exception as e:
        print(f"发生错误: {str(e)}")


if __name__ == "__main__":
    train_model()
    sentiment.load("sentiment.marshal")

analyze_excel(
        input_name="卡姿兰.xlsx",
        output_name="卡姿兰情感分析结果.xlsx"
    )
