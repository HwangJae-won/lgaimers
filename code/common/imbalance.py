#https://imbalanced-learn.org/stable/index.html
# pip install imbalanced-learn

from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE, SVMSMOTE
from imblearn.under_sampling import EditedNearestNeighbours
from imblearn.combine import SMOTETomek, SMOTEENN
from imblearn.pipeline import Pipeline


def imbalance_method(method, X_train, y_train):
    """
    - 옵션 지정에 따라 불균형 처리 방법을 다르게 적용할 수 있음
    
    param:
        - method : ["smote", "adasyn", "borderline_smote", "svm_smote", "smote_enn", "smote_tomek", "borderline_smote_enn"]
        - X_train , y_train : 반드시 train 데이터에만 적용할 것 (val, test에는 적용하면 안됨)
    
    return:
        - X_resampled, y_resampled : 샘플링이 적용된 데이터셋 반환
    """
    # 기본값 설정
    X_resampled, y_resampled = X_train, y_train  
    
    # Oversampling
    if method == "smote":
        smote = SMOTE(random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        
    elif method == "adasyn":
        ada = ADASYN(random_state=42)
        X_resampled, y_resampled = ada.fit_resample(X_train, y_train)
        
    elif method == "borderline_smote":
        sm = BorderlineSMOTE(kind='borderline-1', random_state=42)  # kind='borderline-2'도 가능
        X_resampled, y_resampled = sm.fit_resample(X_train, y_train)
    
    elif method == "borderline_smote_2":
        sm = BorderlineSMOTE(kind='borderline-2', random_state=42)  # kind='borderline-2'도 가능
        X_resampled, y_resampled = sm.fit_resample(X_train, y_train)
        
    elif method == "svm_smote":
        svm_s = SVMSMOTE(random_state=42)
        X_resampled, y_resampled = svm_s.fit_resample(X_train, y_train)

    # Combine Methods (Over + Under Sampling)
    elif method == "smote_enn":
        smote_enn = SMOTEENN(random_state=42)
        X_resampled, y_resampled = smote_enn.fit_resample(X_train, y_train)

    elif method == "smote_tomek":
        smt = SMOTETomek(random_state=42)
        X_resampled, y_resampled = smt.fit_resample(X_train, y_train)
    
    elif method == "borderline_smote_enn":
        borderline_smote = BorderlineSMOTE(kind='borderline-1', random_state=42)
        enn = EditedNearestNeighbours(n_neighbors=3)
        pipeline = Pipeline([
            ('borderline_smote', borderline_smote),
            ('enn', enn)
        ])
        X_resampled, y_resampled = pipeline.fit_resample(X_train, y_train)

    else:
        raise ValueError(f"Unsupported method: {method}. Choose from ['smote', 'adasyn', 'borderline_smote', 'borderline_smote_2', 'svm_smote', 'smote_enn', 'smote_tomek', 'borderline_smote_enn'].")

    
    print(f'Before size of data{len(X_train)}')
    print(f'After size of data{len(X_resampled)}')
    
    return X_resampled, y_resampled