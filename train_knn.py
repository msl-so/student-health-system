"""
训练课程演示用的 KNN 生活方式分类模型。
数据为人工生成的模拟数据，不代表真实调查数据。
运行后生成 model/knn_model.pkl，特征列与 app.py 保持一致。
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

FEATURES = ["breakfast", "vegetables", "diet_regular",
            "exercise_days", "exercise_minutes"]
CLASS_NAMES = [
    "饮食和运动习惯都比较规律",
    "饮食较规律，但运动不足",
    "运动较规律，但饮食有待改善",
    "饮食和运动习惯都有改善空间",
]
rng = np.random.default_rng(42)

def make_group(n, label):
    if label == 0:
        breakfast = rng.choice([1, 2], n, p=[0.2, 0.8])
        vegetables = rng.choice([1, 2], n, p=[0.25, 0.75])
        diet_regular = rng.choice([1, 2], n, p=[0.2, 0.8])
        exercise_days = rng.integers(3, 8, n)
        exercise_minutes = rng.integers(30, 91, n)
    elif label == 1:
        breakfast = rng.choice([1, 2], n, p=[0.2, 0.8])
        vegetables = rng.choice([1, 2], n, p=[0.25, 0.75])
        diet_regular = rng.choice([1, 2], n, p=[0.2, 0.8])
        exercise_days = rng.integers(0, 3, n)
        exercise_minutes = rng.integers(0, 31, n)
    elif label == 2:
        breakfast = rng.choice([0, 1], n, p=[0.65, 0.35])
        vegetables = rng.choice([0, 1], n, p=[0.65, 0.35])
        diet_regular = rng.choice([0, 1], n, p=[0.65, 0.35])
        exercise_days = rng.integers(3, 8, n)
        exercise_minutes = rng.integers(30, 91, n)
    else:
        breakfast = rng.choice([0, 1], n, p=[0.7, 0.3])
        vegetables = rng.choice([0, 1], n, p=[0.7, 0.3])
        diet_regular = rng.choice([0, 1], n, p=[0.7, 0.3])
        exercise_days = rng.integers(0, 3, n)
        exercise_minutes = rng.integers(0, 31, n)

    X = pd.DataFrame({
        "breakfast": breakfast,
        "vegetables": vegetables,
        "diet_regular": diet_regular,
        "exercise_days": exercise_days,
        "exercise_minutes": exercise_minutes,
    })
    return X[FEATURES], np.full(n, label, dtype=int)

def main():
    parts = [make_group(300, label) for label in range(4)]
    X = pd.concat([p[0] for p in parts], ignore_index=True)[FEATURES]
    y = np.concatenate([p[1] for p in parts])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 保存完整流水线：标准化 + KNN，app.py 可直接 model.predict(DataFrame)
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=5, weights="distance")),
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print("模拟测试集准确率：", round(accuracy_score(y_test, pred), 3))
    print(classification_report(
        y_test, pred, labels=[0, 1, 2, 3],
        target_names=CLASS_NAMES, zero_division=0
    ))

    out_dir = Path(__file__).resolve().parent / "model"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "knn_model.pkl"
    joblib.dump(model, out_file)
    print(f"模型已保存到：{out_file}")
    print("请将 model 文件夹上传到 GitHub 仓库根目录。")

if __name__ == "__main__":
    main()
