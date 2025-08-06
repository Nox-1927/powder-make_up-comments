import json
import csv

# 定义输入和输出文件路径
input_json_file = 'powder_makeup_lexicon.json'
output_csv_file = 'powder_makeup_lexicon.csv'

# 读取 JSON 文件
with open(input_json_file, 'r', encoding='utf-8') as f:
    lexicon_data = json.load(f)

# 提取版本信息
version = lexicon_data['version']

# 提取情感词典数据
positive_words = lexicon_data['positive']
negative_words = lexicon_data['negative']
intensifiers = lexicon_data['intensifiers']
negations = lexicon_data['negations']

# 写入 CSV 文件
with open(output_csv_file, 'w', encoding='utf-8', newline='') as csvfile:
    fieldnames = ['word', 'polarity', 'score', 'intensity_score']
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

    # 写入表头
    writer.writeheader()

    # 写入正面情感词
    for word_data in positive_words:
        row = {
            'word': word_data['word'],
            'polarity': 'positive',
            'score': word_data['score'],
            'intensity_score': word_data.get('intensity_score', None)
        }
        writer.writerow(row)

    # 写入负面情感词
    for word_data in negative_words:
        row = {
            'word': word_data['word'],
            'polarity': 'negative',
            'score': word_data['score'],
            'intensity_score': word_data.get('intensity_score', None)
        }
        writer.writerow(row)

print(f"JSON data has been successfully converted to {output_csv_file}")



