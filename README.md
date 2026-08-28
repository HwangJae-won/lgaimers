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

역할별로 분류되어 있습니다. 사람이 아닌 **기능**으로 나눴습니다.

```
code/
  common/        공용 모듈 (전처리·평가·리샘플링·시각화 유틸)
  eda/           탐색적 데이터 분석 노트북
  preprocessing/ 전처리·피처 엔지니어링 파이프라인
  modeling/      모델 학습·튜닝·앙상블·제출 파이프라인
  legacy/        초기 baseline부터 이어지는 반복 실험 기록 (현재는 미채택)
```

### `code/common/` — 공용 모듈

| 파일 | 설명 |
|---|---|
| `utils.py` | `read_split_data`(train/test 로드 + `ID` 드롭 + `train_test_split(stratify=y)`), `evaluate_metrics`(ROC-AUC/F1/Precision/Recall/Accuracy/Confusion Matrix 일괄 출력) |
| `imbalance.py` | `imbalance_method(method, X, y)` — SMOTE/ADASYN/BorderlineSMOTE/SVMSMOTE/SMOTEENN/SMOTETomek/BorderlineSMOTE+ENN을 문자열 옵션으로 선택 적용 (train에만 적용, val/test 금지) |
| `plot.py` | `plot_pareto_chart`(범주별 성공률 누적 막대 + 값 비율 꺾은선), `plot_binary_chart`(이진 피처 다중 서브플롯 비교) |

### `code/eda/` — 탐색적 분석

| 파일 | 설명 |
|---|---|
| `EDA_simple.ipynb` | 기초 EDA(결측치/분포/타겟 불균형 확인) + `ExtraTreesClassifier` + SMOTE/SMOTEENN + pycaret AutoML로 끝까지 제출까지 만들어보는 최초 베이스라인 |
| `EDA_numerical.ipynb` | 수치형 20개 컬럼 히스토그램/박스플롯/결측 비율 분석. "경과일" 계열 변수는 변형 필요, count 계열은 과도하게 skewed 확인 |
| `EDA_ttest.ipynb` | SMOTEENN/BorderlineSMOTE/ADASYN 리샘플링 방식 비교 검증 + 시간 간격 파생 피처(난자 채취~배아 이식 등)의 타겟 관련성을 `scipy.stats.ttest_ind`로 통계 검정 |
| `eda_DI.ipynb` | DI(인공수정, 전체의 약 2%) 시술군만 분리해 수치형/이진형/순서형/명목형 컬럼별로 값이 하나뿐이거나 전부 0인 컬럼을 식별해 드롭 후보 정리, feature importance 기반 selection 실험 |
| `eda_IVF.ipynb` | IVF 시술군만 분리한 동일한 분석. 결측치 패턴(해동 관련 컬럼은 "해동 안 함"과 "0일 해동"을 구분해야 함), 수치형 상관관계 히트맵 기반 다중공선성 후보 정리 |
| `insight01_procedure_type.ipynb` | 수치형 컬럼 결측 패턴 분석 중 발견한 인사이트 — 결측/0이 아닌 값이 공통적으로 `시술 유형`, `정자 출처`뿐이라 **DI/IVF 데이터셋을 분리해서 보는 게 낫다**는 결론(`eda_DI`/`eda_IVF` 분리의 근거) |
| `common_code_test.ipynb` | `common/` 모듈(`imbalance_method`, `evaluate_metrics`) 동작 검증용 테스트 노트북. SMOTEENN vs BorderlineSMOTE+ENN 성능 비교 |

### `code/preprocessing/` — 전처리 파이프라인

**`Processing_0218.ipynb`을 대표 전처리 파이프라인으로 채택**합니다 (`Modeling_tuning.ipynb`와 이어짐):

- **나이**: `시술 당시 나이`를 구간 중앙값으로 매핑(`만18-34세`→26 등), `알 수 없음`은 train 중앙값으로 대체. 파생 피처 `is_old_mother`(35세 이상)
- **시술 유형**: `특정 시술 유형`을 IVF/DI/Unknown 3분류로 정규화(`categorize_treatment`), `is_IVF_related` / `is_DI_related` / `is_unknown` 플래그 생성 후 `TargetEncoder`로 인코딩. Unknown 비율이 고령군에 집중되는 것을 EDA로 확인
- **시술 시기 코드**: 성공률과 무관해 드롭
- **불임 원인 17개 컬럼**: RandomForest feature importance로 확인 후 `남성/여성 불임 여부`, `불임 원인 개수`, `부부 동시 불임 여부`, `고위험 불임 여부`(3개 이상) 등 집계 피처 추가, 원본 컬럼도 유지
- **배란 유도 유형**: 표본 수 극소로 드롭
- **DI 전용 수치형 컬럼 15개**: `시술 유형==DI`(0)인 행만 -1로 결측 대체, `배아 생성 주요 이유`에서 `is_embryo_donation` 파생 후 `TargetEncoder`
- **난자/정자 출처**: 매핑 후 `TargetEncoder`, 기증자 나이는 구간 중앙값 매핑 + 중앙값 대체 + 시술 성공률과의 상호작용 피처(`egg_donor_age_impact` 등)
- **횟수 컬럼 10개**(`총 시술 횟수` 등): `"N회"/"6회 이상"` 문자열을 숫자로 파싱(`convert_treatment_count`) 후 `clinic_treatment_ratio`, `IVF_ratio`, `DI_ratio`, `treatment_to_pregnancy_ratio` 등 비율 피처 생성
- 연속형/이진형 나머지 컬럼은 중앙값/0 대체
- 결과물은 `process_data/{train,val,test}_processing.csv`로 저장, `Modeling_tuning.ipynb`가 이어서 사용

| 파일 | 설명 |
|---|---|
| `Processing_0218.ipynb` | **대표 채택** — 위 파이프라인 |
| `Processing_0214.ipynb` | `Processing_0218`의 이전 버전 (초기 전처리 실험) |
| `encoding.py` | 대안 전처리 스크립트 — `특정 시술 유형`을 IVF/ICSI/IUI 등 멀티-핫 인코딩 + 조합 플래그(`is_single_treatment` 등), `이식 비율`/`ICSI 성공률`/`fertility_decline_index` 등 비율형 파생 피처. `Processing_0218`보다 정보 손실이 적은 대안이지만 `LabelEncoder`를 컬럼마다 재사용해 train만 처리하는 구조라 test에 그대로 재사용 불가 (재사용 시 컬럼별 인코더 분리 필요) |
| `encode.py` | 대안 전처리 스크립트 — 나이를 중앙값 대신 순서형 정수(0~5)로 인코딩, `배아 생성 주요 이유`를 멀티라벨 이진 인코딩, 나머지는 One-Hot. `encoding.py`와 유사하나 더 단순 |
| `outlier.ipynb` | `encoding.py` 결과물(`processed_train.csv`)에 IQR 기반 이상치 클리핑(`Q1-1.5IQR` ~ `Q3+1.5IQR`) 적용 실험 |
| `process_data/{train,val,test}_processing.csv` | `Processing_0218.ipynb` 실행 결과물 (전처리 완료된 데이터) |

### `code/modeling/` — 모델링·제출

**`Modeling_tuning.ipynb`을 대표 모델링 파이프라인으로 채택**합니다:

- `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)`로 범주형 인코딩 (train에 fit, val/test는 transform만)
- `pycaret.classification`으로 모델 비교(`compare_models`) 후 GBC/LightGBM/CatBoost를 `tune_model(optimize="AUC")`로 개별 튜닝
- Bagging(`BaggingClassifier`) / Stacking(`stack_models`) / Soft Voting(`blend_models`) 앙상블 비교
- TabNet(`pytorch_tabnet`) 실험 진행 중 (K-Fold + `TabNetClassifier`) — 미완성/실험 단계
- 최종 제출: `sample_submission["probability"]`에 `predict_proba[:, 1]` 대입 후 `submission/`에 저장

| 파일 | 설명 |
|---|---|
| `Modeling_tuning.ipynb` | **대표 채택** — 위 파이프라인 |
| `feature_selection.ipynb` | `Processing_0218` 결과물 기반 Feature Selection 실험: VarianceThreshold(0.01) → 상관관계(0.9 이상) 확인 → VIF(>10 제거) → LightGBM importance top-N 스윕(AUC vs 피처 개수) → Permutation Importance. VIF+PCA 조합은 오히려 성능 저하 확인되어 최종 채택 안 함 |
| `feature_selection_lgbm_submit.ipynb` | 대안 파이프라인 — 시술유형 멀티라벨 이진화 + 나이 구간 중앙값 매핑 → BorderlineSMOTE 리샘플링 → LightGBM 학습·제출 (`experiment_8_lgbmclassifier.csv` 생성) |
| `model_comparison_optuna_tuning.ipynb` | 대안 파이프라인 — LightGBM/XGBoost/HistGradientBoosting/CatBoost 4개 모델 성능 비교 후 Optuna로 HistGB·LGBM 하이퍼파라미터 튜닝(각 50~100 trials), VotingClassifier 앙상블 실험(가중치 `[1,3,4,4,2]`) |
| `feature_encoding_number.ipynb` | 대안 파이프라인 — LGBM importance 기반 피처 선택 + Optuna 튜닝 + Bagging 앙상블 실험, `common/plot.py`의 `plot_pareto_chart` 활용 |
| `voting_ensemble_submission.ipynb` | **저장소에서 가장 완성도 높은 대안 파이프라인** — VIF/상관관계 기반 컬럼 드롭, `착상 전 유전 검사/PGD/PGS`를 IVF 조건부로만 0 대체하는 결측치 처리, Optuna로 CatBoost 튜닝, 최종적으로 Bagging/XGBoost/LightGBM/HistGB/CatBoost를 가중치(`[1,3,4,4,2]`) Soft VotingClassifier로 앙상블 |
| `submission_smoteenn.ipynb` | 대안 파이프라인 — 수치형/이진형/순서형/명목형 컬럼별 전처리 후 SMOTEENN 리샘플링 + `SelectFromModel` 기반 피처 선택 + `ExtraTreesClassifier` |
| `smoteenn_baseline.ipynb` | SMOTEENN 리샘플링 변수 탐색 (1) — 전체 컬럼 Ordinal 인코딩 후 SMOTEENN + ExtraTrees, `smoteenn_submit.csv` 생성 |
| `smoteenn_binary_ordinal_split.ipynb` | SMOTEENN 리샘플링 변수 탐색 (2) — 컬럼을 이진/순서형/명목형으로 나눠 개별 인코딩 후 SMOTEENN 적용하는 대안 구조 |
| `submission/experiment_{2,6,7,8}_lgbmclassifier.csv` | 위 대안 실험들에서 생성된 제출 파일 샘플 |

### `code/legacy/` — 초기 반복 실험 (미채택)

`baseline` → `baseline_feature_engineering_resample_first` → (`Logistic`/`pycaret`/`rf` 각 변형) → `processing_rezero` 순으로 이어지는 초기 베이스라인 반복 실험 기록입니다. 모두 "Import → Data Load → EDA → Pre-processing → Resampling → Train → Predict → Submission" 동일 구조를 반복하며 전처리/모델을 바꿔가며 실험한 흔적으로, 이후 `preprocessing/`·`modeling/`의 파이프라인으로 대체되어 **현재는 미채택**입니다.

| 파일 | 설명 |
|---|---|
| `baseline.ipynb` | 최초 베이스라인 (EDA → 전처리 → `ExtraTreesClassifier` → 제출) |
| `baseline_feature_engineering_resample_first.ipynb` | 베이스라인에 컬럼 드롭/중앙값·최빈값 대체/시술유형 범주화 + `BorderlineSMOTE` 추가 |
| `Logistic_feature_engineering_resample3.ipynb` | 위 전처리 + `SMOTEENN`/`BorderlineSMOTE`+ENN 리샘플링, `LogisticRegression`/`CatBoost`/`pycaret` 시도 |
| `pycaret_engineering_resample3.ipynb` | 동일 전처리 + pycaret AutoML 비교 |
| `pycaret_public_engineering_resample3.ipynb` | 동일 전처리 + PCA + pycaret AutoML 비교 |
| `rf_feature_engineering_resample2.ipynb` | 동일 전처리 계열 + RandomForest/SVM/XGBoost 비교 |
| `processing_rezero.ipynb` | 전처리를 처음부터 다시 짚어보는 재작업 실험 (train/test 분포 비교부터 재시작) |
| `summary/{train,test}_x_summary.csv` | 위 실험들에서 사용한 피처 요약 통계 |

## 실행 방법

```bash
conda env create ...  # pandas, numpy, scikit-learn, imbalanced-learn, category_encoders,
                       # lightgbm, catboost, pycaret, pytorch_tabnet, missingno, seaborn, optuna
```

1. 대회 `dataset.zip`을 각 폴더 하위 `dataset/`에 압축 해제 (`.gitignore`로 제외됨)
2. `code/preprocessing/Processing_0218.ipynb` 실행 → 전처리된 `process_data/{train,val,test}_processing.csv` 생성
3. `code/modeling/Modeling_tuning.ipynb` 실행 → 모델 비교/튜닝/앙상블
4. `sample_submission["probability"]`에 `predict_proba[:, 1]`을 대입해 `code/modeling/submission/`에 저장 후 제출

macOS에서 한글 폰트가 깨지면 `rc('font', family='AppleGothic')`, 다른 OS는 폰트명을 교체하세요.
