import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


def read_split_data(data_path):
    """
    데이터 경로 입력 시 train / val / test set 분리
    """
    train = pd.read_csv(data_path + "train.csv").drop(columns=["ID"])
    test = pd.read_csv(data_path + "test.csv").drop(columns=["ID"])

    X = train.drop("임신 성공 여부", axis=1)
    y = train["임신 성공 여부"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Train Size:{len(X_train)}")
    print(f"Validation Size:{len(X_val)}")
    print(f"Test Size:{len(test)}")

    return X_train, X_val, y_train, y_val, test


def evaluate_metrics(y_true, y_pred, y_prob):
    """
    평가 지표 한번에 출력
    param:
        y_true: 실제 y값
        Y_pred: 모델을 통해 예측한 y값의 레이블
        y_prob: 모델을 통해 예측한 y의 확률

    return :
        metric of model
        - y_val 넣을 경우 validation score 출력
    """
    metrics = {
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "F1 Score": f1_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Confusion Matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

    print("Evaluation Metrics:")
    for key, value in metrics.items():
        if key == "Confusion Matrix":
            print(f"\n{key}:")
            cm_df = pd.DataFrame(
                value,
                index=["Actual 0", "Actual 1"],
                columns=["Predicted 0", "Predicted 1"],
            )
            print(cm_df)
        else:
            print(f"{key}: {value:.4f}")

    return metrics
