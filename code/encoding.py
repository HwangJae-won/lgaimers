import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def preprocess_data(df):
    # 지정된 5개 컬럼만 제거
    columns_to_drop = [
        "저장된 신선 난자 수",
        "배아 해동 경과일",
        "난자 해동 경과일",
        "난자 혼합 경과일",
        "난자 채취 경과일",
    ]
    df = df.drop(columns=columns_to_drop, errors="ignore")

    # 결측치 처리
    df["착상 전 유전 검사 사용 여부"] = df["착상 전 유전 검사 사용 여부"].fillna(0)
    df["착상 전 유전 진단 사용 여부"] = df["착상 전 유전 진단 사용 여부"].fillna(0)
    df["PGD 시술 여부"] = df["PGD 시술 여부"].fillna(0)
    df["PGS 시술 여부"] = df["PGS 시술 여부"].fillna(0)
    df["대리모 여부"] = df["대리모 여부"].fillna(0)

    # 범주형 변수 인코딩
    le = LabelEncoder()
    categorical_columns = [
        "시술 당시 나이",
        "시술 유형",
        "배란 유도 유형",
        "난자 출처",
        "정자 출처",
        "난자 기증자 나이",
        "정자 기증자 나이",
    ]
    for col in categorical_columns:
        df[col] = le.fit_transform(df[col].astype(str))

    # 특정 시술 유형 처리
    def encode_treatment_type(treatment_str):
        treatments = [
            "IVF",
            "ICSI",
            "IUI",
            "ICI",
            "GIFT",
            "FER",
            "Generic DI",
            "IVI",
            "BLASTOCYST",
            "AH",
            "Unknown",
        ]
        encoded = {f"is_{t}": 0 for t in treatments}
        encoded.update(
            {
                "is_single_treatment": 0,
                "is_same_treatment_combination": 0,
                "is_multiple_treatments": 0,
            }
        )

        if pd.isna(treatment_str) or treatment_str == "Unknown":
            encoded["is_Unknown"] = 1
            return encoded

        if ":" in treatment_str:
            encoded["is_same_treatment_combination"] = 1
            parts = treatment_str.split(":")
        else:
            parts = [treatment_str]

        all_treatments = []
        for part in parts:
            sub_treatments = part.split("/")
            if len(sub_treatments) > 1:
                encoded["is_multiple_treatments"] = 1
            all_treatments.extend(sub_treatments)

        if len(all_treatments) == 1:
            encoded["is_single_treatment"] = 1

        for treatment in all_treatments:
            treatment = treatment.strip()
            if treatment in treatments:
                encoded[f"is_{treatment}"] = 1

        return encoded

    treatment_encoded = (
        df["특정 시술 유형"].apply(encode_treatment_type).apply(pd.Series)
    )
    df = pd.concat([df, treatment_encoded], axis=1)
    df = df.drop(columns=["특정 시술 유형"])

    # 횟수 관련 변수 처리
    count_columns = [
        "총 시술 횟수",
        "클리닉 내 총 시술 횟수",
        "IVF 시술 횟수",
        "DI 시술 횟수",
        "총 임신 횟수",
        "IVF 임신 횟수",
        "DI 임신 횟수",
        "총 출산 횟수",
        "IVF 출산 횟수",
        "DI 출산 횟수",
    ]
    for col in count_columns:
        df[col] = df[col].replace("6회 이상", "6").str.replace("회", "").astype(int)

    # 배아 생성 주요 이유 처리
    reasons = ["현재 시술용", "배아 저장용", "기증용", "난자 저장용", "연구용"]
    for reason in reasons:
        df[f"배아생성이유_{reason}"] = (
            df["배아 생성 주요 이유"]
            .fillna("")
            .str.contains(reason)
            .astype(float)
            .fillna(0)
            .astype(int)
        )
    df = df.drop(columns=["배아 생성 주요 이유"])

    # 정자 출처 처리
    df["정자출처_배우자"] = (
        df["정자 출처"].isin(["배우자 제공", "배우자 및 기증 제공"]).astype(int)
    )
    df["정자출처_기증"] = (
        df["정자 출처"].isin(["기증 제공", "배우자 및 기증 제공"]).astype(int)
    )
    df = df.drop(columns=["정자 출처"])

    # 새로운 feature
    df["이식 비율"] = df["이식된 배아 수"] / df["총 생성 배아 수"]
    df["저장 비율"] = df["저장된 배아 수"] / df["총 생성 배아 수"]
    df["ICSI 성공률"] = df["미세주입에서 생성된 배아 수"] / df["미세주입된 난자 수"]
    df["배아 생존율"] = df["이식된 배아 수"] / (
        df["해동된 배아 수"] + df["총 생성 배아 수"]
    )

    df["DI_성공률"] = df["DI 임신 횟수"] / df["DI 시술 횟수"]
    df["IVF_성공률"] = df["IVF 임신 횟수"] / df["IVF 시술 횟수"]
    df["fertility_decline_index"] = (
        df["시술 당시 나이"].map(
            {
                "만18-34세": 30,
                "만35-37세": 36,
                "만38-39세": 38.5,
                "만40-42세": 41,
                "만43-44세": 43.5,
                "만45-50세": 47.5,
                "알 수 없음": np.nan,
            }
        )
        - 30
    ).clip(lower=0)

    # 목표 변수 처리
    df["임신 성공 여부"] = df["임신 성공 여부"].astype(int)

    # 남은 결측치 0으로 대체
    df = df.fillna(0)

    return df


# 데이터 로드 및 전처리
df = pd.read_csv("data/train.csv")
df_cleaned = preprocess_data(df)
df_cleaned.to_csv("data/processed_train.csv", index=False)
