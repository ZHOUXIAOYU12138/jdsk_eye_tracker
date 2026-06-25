# -*- coding: utf-8 -*-
"""
Linux端 EMG FFT 模型训练脚本
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

CSV_FILENAME = "emg_fft_dataset.csv"
MODEL_FILENAME = "emg_rf_model.pkl"

def main():
    print(f"正在加载数据集: {CSV_FILENAME} ...")
    try:
        df = pd.read_csv(CSV_FILENAME)
    except FileNotFoundError:
        print("未找到数据集文件，请先运行采集脚本！")
        return

    print("\n数据标签分布:")
    print(df['label'].value_counts())

    X = df.drop('label', axis=1).values
    y = df['label'].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print(f"\n训练集样本数: {len(X_train)}")
    print(f"测试集样本数: {len(X_test)}")

    print("\n开始训练模型...")
    # 注意：在树莓派等嵌入式Linux设备上，建议将 n_jobs 设为 1 或 2，防止内存耗尽
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=2)
    clf.fit(X_train, y_train)

    print("模型训练完成，正在评估...")
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\n模型准确率 (Accuracy): {acc * 100:.2f}%")
    print("\n详细分类报告:")
    print(classification_report(y_test, y_pred, target_names=['静止 (0)', '晃动 (1)']))

    joblib.dump(clf, MODEL_FILENAME)
    print(f"\n模型已保存至: {MODEL_FILENAME}")

if __name__ == "__main__":
    main()