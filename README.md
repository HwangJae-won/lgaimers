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

팀원별 작업 폴더 구조를 유지합니다 (파일명은 대회 진행 중 실험 로그 성격이 강해 원본 그대로 보존):

```
Jaewon/     — 대표 분석 파이프라인 (아래 참고)
euiseo/     — 멀티-핫 시술유형 인코딩, 비율형 파생 피처
eunuhi/     — 순서형 나이 인코딩 + 멀티라벨 이진 인코딩
minseong/   — Optuna 튜닝 + Voting 앙상블 기반 제출 파이프라인, feature selection 실험
```

## 대표 분석 파이프라인 (Jaewon)

`Jaewon/code/Processing_0218.ipynb` → `Jaewon/code/Modeling_tuning.ipynb` 순으로 진행되는
end-to-end 파이프라인을 기본 분석 방법으로 채택합니다. 공통 유틸은 `Jaewon/common/`:

- `common/utils.py::read_split_data` — train/test 로드, `ID` 드롭, `train_test_split(stratify=y)`로 train/val 분리
- `common/utils.py::evaluate_metrics` — ROC-AUC/F1/Precision/Recall/Accuracy/Confusion Matrix 일괄 출력
- `common/imbalance.py::imbalance_method` — SMOTE / ADASYN / BorderlineSMOTE / SVMSMOTE / SMOTEENN / SMOTETomek / BorderlineSMOTE+ENN 파이프라인을 문자열 옵션으로 선택 적용 (val/test에는 적용 금지)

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
- TabNet(`pytorch_tabnet`) 실험 진행 중 (K-Fold + `TabNetClassifier`) — 미완성/실험 단계이며 커밋명의 "PSO"는 코드상 구현이 확인되지 않음. 재사용 시 검증 필요
- 최종 제출: `sample_submission["probability"]`에 `predict_proba[:, 1]` 대입 후 `submission/`에 저장

## 팀원 브랜치에서 가져온 재사용 가치 있는 기법

이번 정리에서 `main`에 없던 **`euiseo/` 폴더 전체를 새로 편입**했습니다. 그 외 브랜치의 다음 기법들은
Jaewon 파이프라인과 비교해 대안적 접근으로 참고할 가치가 있어 기록해둡니다 (자동 병합은 하지 않음 — 실데이터로 검증 필요):

- **`euiseo/encoding.py`** — `특정 시술 유형`을 `is_IVF`/`is_ICSI`/... 멀티-핫 인코딩 + 조합 플래그(`is_single_treatment`, `is_multiple_treatments`, `is_same_treatment_combination`)로 처리. Jaewon의 3분류(IVF/DI/Unknown) target encoding보다 정보 손실이 적은 대안. 또한 `이식 비율`, `저장 비율`, `ICSI 성공률`, `배아 생존율`, `DI_성공률`, `IVF_성공률`, `fertility_decline_index`(35세 초과분) 등 비율형 파생 피처가 Jaewon 파이프라인에는 없어 추가 검토 가치 있음. (주의: 원본 스크립트는 `LabelEncoder`를 컬럼마다 재사용하고 train만 처리해 test에 그대로 재사용 불가 — 이식 시 인코더를 컬럼별로 분리하고 train/test 분리 로직 보강 필요)
- **`eunuhi/encode.py`** — 나이 구간을 중앙값이 아닌 순서형 정수(0~5)로 인코딩하는 대안, `배아 생성 주요 이유`를 멀티라벨 이진 인코딩. euiseo 버전과 유사하나 더 단순함
- **`minseong/experiment/submission.ipynb`** — 저장소 내에서 가장 완성도 높은 대안 모델링 파이프라인:
  - VarianceThreshold + 상관관계/VIF 기반 컬럼 드롭, `착상 전 유전 검사/PGD/PGS`를 IVF 조건부로만 0 대체하는 정교한 결측치 처리
  - `Optuna`로 CatBoost 하이퍼파라미터 튜닝 (`depth`, `learning_rate`, `iterations`, `l2_leaf_reg` 등)
  - 최종 모델로 `VotingClassifier(voting="soft")`에 Bagging/XGBoost/LightGBM/HistGradientBoosting/CatBoost를 가중치(`weights=[1,3,4,4,2]`) 부여해 앙상블 — Jaewon 파이프라인의 단일/블렌딩 모델보다 다양성이 높음
- **`minseong/experiment/feature_selection.ipynb`** — LightGBM feature importance 기반 top-N 스윕(AUC vs. 피처 개수 곡선)과 Permutation Importance 비교. Jaewon의 RF importance + VIF/PCA 방식과 교차 검증용으로 참고 가치 있음

## 실행 방법

```bash
conda env create ...  # pandas, numpy, scikit-learn, imbalanced-learn, category_encoders,
                       # lightgbm, catboost, pycaret, pytorch_tabnet, missingno, seaborn, optuna
```

1. 대회 `dataset.zip`을 각 작업 폴더 하위(`Jaewon/dataset/` 등, `.gitignore`로 제외됨)에 압축 해제
2. `Jaewon/code/Processing_0218.ipynb` 실행 → 전처리된 `train/val/test_processing.csv` 생성
3. `Jaewon/code/Modeling_tuning.ipynb` 실행 → 모델 비교/튜닝/앙상블
4. `sample_submission["probability"]`에 `predict_proba[:, 1]`을 대입해 `submission/`에 저장 후 제출

macOS에서 한글 폰트가 깨지면 `rc('font', family='AppleGothic')`, 다른 OS는 폰트명을 교체하세요.
