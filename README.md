# LG Aimers — IVF 임신 성공 여부 예측

LG Aimers 데이터 분석 경진대회 과제. 난임 시술(IVF/DI) 임상 데이터를 바탕으로
**임신 성공 여부**(`임신 성공 여부`)를 예측하는 이진 분류 문제입니다.

- 제출물은 하드 라벨이 아닌 **성공 확률**(`predict_proba(...)[:, 1]`)이며,
  `sample_submission.csv`의 `probability` 컬럼에 채워 제출합니다.
- 모든 피처명은 한글 원문 그대로 사용합니다 (예: `시술 유형`, `특정 시술 유형`).
- 타겟은 클래스 불균형(실패 다수)이 있어 리샘플링(SMOTE/SMOTEENN 등)이 핵심 요소입니다.

## 데이터

`train.csv`, `test.csv`, `sample_submission.csv` (커밋되어 있지 않음, 대회 배포 `dataset.zip` 압축 해제 필요).
`ID` 컬럼은 로드 시 드롭합니다.

## 저장소 구조

```
code/   — 전처리·EDA·모델링·제출 코드 전부
```

## 분석 파이프라인

`code/Processing_0218.ipynb` → `code/Modeling_tuning.ipynb` 순으로 진행되는
end-to-end 파이프라인이 기본 분석 방법입니다. 공통 유틸: `code/utils.py`, `code/imbalance.py`.

- `utils.py::read_split_data` — train/test 로드, `ID` 드롭, `train_test_split(stratify=y)`로 train/val 분리
- `utils.py::evaluate_metrics` — ROC-AUC/F1/Precision/Recall/Accuracy/Confusion Matrix 일괄 출력
- `imbalance.py::imbalance_method` — SMOTE / ADASYN / BorderlineSMOTE / SVMSMOTE / SMOTEENN / SMOTETomek / BorderlineSMOTE+ENN 파이프라인을 문자열 옵션으로 선택 적용 (val/test에는 적용 금지)

**전처리 / 피처 엔지니어링** (`Processing_0218.ipynb`):

- **나이**: `시술 당시 나이`를 구간 중앙값으로 매핑(`만18-34세`→26 등), `알 수 없음`은 train 중앙값으로 대체. 파생 피처 `is_old_mother`(35세 이상)
- **시술 유형**: `특정 시술 유형`을 IVF/DI/Unknown 3분류로 정규화(`categorize_treatment`), `is_IVF_related` / `is_DI_related` / `is_unknown` 플래그 생성 후 `TargetEncoder`로 인코딩. Unknown 비율이 고령군에 집중되는 것을 EDA로 확인
- **시술 시기 코드**: 성공률과 무관해 드롭
- **불임 원인 17개 컬럼**: RandomForest feature importance로 확인 후 `남성/여성 불임 여부`, `불임 원인 개수`, `부부 동시 불임 여부`, `고위험 불임 여부`(3개 이상) 등 집계 피처 추가, 원본 컬럼도 유지
- **배란 유도 유형**: 표본 수 극소로 드롭
- **DI 전용 수치형 컬럼 15개**: `시술 유형==DI`(0)인 행만 -1로 결측 대체, `배아 생성 주요 이유`에서 `is_embryo_donation` 파생 후 `TargetEncoder`
- **난자/정자 출처**: 매핑 후 `TargetEncoder`, 기증자 나이는 구간 중앙값 매핑 + 중앙값 대체 + 시술 성공률과의 상호작용 피처(`egg_donor_age_impact` 등)
- **횟수 컬럼 10개**(`총 시술 횟수` 등): `"N회"/"6회 이상"` 문자열을 숫자로 파싱(`convert_treatment_count`) 후 `clinic_treatment_ratio`, `IVF_ratio`, `DI_ratio`, `treatment_to_pregnancy_ratio` 등 비율 피처 생성
- 연속형/이진형 나머지 컬럼은 중앙값/0 대체
- Feature Selection: RandomForest importance → VarianceThreshold(0.01) → 상관관계·VIF(>10) 제거 → PCA(95% 분산) 순으로 실험 (VIF+PCA 조합은 오히려 성능 저하 확인, 최종 채택 안 함)

**모델링** (`Modeling_tuning.ipynb`):

- `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)`로 범주형 인코딩 (train에 fit, val/test는 transform만)
- `pycaret.classification`으로 모델 비교(`compare_models`) 후 GBC/LightGBM/CatBoost를 `tune_model(optimize="AUC")`로 개별 튜닝
- Bagging(`BaggingClassifier`) / Stacking(`stack_models`) / Soft Voting(`blend_models`) 앙상블 비교
- TabNet(`pytorch_tabnet`) 실험 진행 중 (K-Fold + `TabNetClassifier`) — 미완성/실험 단계
- 최종 제출: `sample_submission["probability"]`에 `predict_proba[:, 1]` 대입 후 `submission/`에 저장

## 실행 방법

```bash
conda env create ...  # pandas, numpy, scikit-learn, imbalanced-learn, category_encoders,
                       # lightgbm, catboost, pycaret, pytorch_tabnet, missingno, seaborn, optuna
```

1. 대회 `dataset.zip`을 `code/dataset/`에 압축 해제 (`.gitignore`로 제외됨)
2. `code/Processing_0218.ipynb` 실행 → 전처리된 `train/val/test_processing.csv` 생성
3. `code/Modeling_tuning.ipynb` 실행 → 모델 비교/튜닝/앙상블
4. `sample_submission["probability"]`에 `predict_proba[:, 1]`을 대입해 `code/submission/`에 저장 후 제출

macOS에서 한글 폰트가 깨지면 `rc('font', family='AppleGothic')`, 다른 OS는 폰트명을 교체하세요.
