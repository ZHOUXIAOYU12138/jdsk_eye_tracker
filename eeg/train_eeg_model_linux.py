# -*- coding: utf-8 -*-
"""
Linux端 TGAM 脑电(皱眉) 模型训练脚本
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

CSV_FILENAME = "eeg_frown_dataset.csv"
MODEL_FILENAME = "eeg_rf_model.pkl"

def train_model():
    print(f"正在读取数据集: {CSV_FILENAME} ...")
    try:
        df = pd.read_csv(CSV_FILENAME)
    except FileNotFoundError:
        print("未找到数据集，请先运行采集脚本！")
        return

    X = df.drop('label', axis=1).values
    y = df['label'].values

    print(f"数据集加载成功！总样本数: {len(X)}")
    print(f"其中 不皱眉(0): {sum(y==0)} 个, 皱眉(1): {sum(y==1)} 个")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("正在训练随机森林模型...")
    # 限制 n_jobs=2 以防止开发板内存耗尽或死机
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=2)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n模型在测试集上的准确率: {acc * 100:.2f}%\n")
    print("详细分类报告:")
    print(classification_report(y_test, y_pred, target_names=['不皱眉', '皱眉']))

    joblib.dump(clf, MODEL_FILENAME)
    print(f"模型已保存至: {MODEL_FILENAME}")

if __name__ == "__main__":
    train_model()