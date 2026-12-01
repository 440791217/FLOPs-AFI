# data_loader.py
# 通用数据读取接口
# Author: 彭璟（可按需要署名）
# Description: 支持 CSV / Excel / JSON / TXT 数据读取

import os
import json
import pandas as pd


class DataLoader:
    """
    通用数据读取类
    """

    @staticmethod
    def read_csv(file_path, encoding="utf-8"):
        """
        读取 CSV 文件
        """
        DataLoader._check_file(file_path)
        return pd.read_csv(file_path, encoding=encoding)

    @staticmethod
    def read_excel(file_path, sheet_name=0):
        """
        读取 Excel 文件
        """
        DataLoader._check_file(file_path)
        return pd.read_excel(file_path, sheet_name=sheet_name)

    @staticmethod
    def read_json(file_path, encoding="utf-8"):
        """
        读取 JSON 文件
        """
        DataLoader._check_file(file_path)
        with open(file_path, "r", encoding=encoding) as f:
            return json.load(f)

    @staticmethod
    def read_txt(file_path, encoding="utf-8"):
        """
        读取 TXT 文件（按行返回）
        """
        DataLoader._check_file(file_path)
        with open(file_path, "r", encoding=encoding) as f:
            return f.readlines()

    @staticmethod
    def read_auto(file_path):
        """
        根据文件后缀自动选择读取方式
        """
        suffix = os.path.splitext(file_path)[1].lower()

        if suffix == ".csv":
            return DataLoader.read_csv(file_path)
        elif suffix in [".xls", ".xlsx"]:
            return DataLoader.read_excel(file_path)
        elif suffix == ".json":
            return DataLoader.read_json(file_path)
        elif suffix == ".txt":
            return DataLoader.read_txt(file_path)
        else:
            raise ValueError(f"不支持的文件类型: {suffix}")

    @staticmethod
    def _check_file(file_path):
        """
        文件存在性检查
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

if __name__=='__main__':
    # # 1. 读取 CSV
    # df = DataLoader.read_csv("8m多表数据汇总.csv")
    # print(df.head())

    # 2. 读取 Excel
    df = DataLoader.read_excel("8m多表数据汇总.xlsx", sheet_name=0)
    # 遍历列名并获取每列数据
    for column in df.columns:
        print("Column:",column)
        # print(f"Column: {column}, Data: {df[column]}")
        continue
        # 遍历行数据
        for index, row in df.iterrows():
            print(f"Row {index}: {row[column]}")
    # # 3. 自动识别文件类型（推荐）
    # data = DataLoader.read_auto("data/sample.json")
    # print(df_excel)