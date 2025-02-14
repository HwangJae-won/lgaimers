import pandas as pd
import numpy as np

# 데이터 로드 및 전처리
df = pd.read_csv('C:/Users/hui/lg_aimers/pre/data/train.csv')

def encode_treatment_age(age_group):
    """시술 당시 나이 데이터를 순서대로 인코딩"""
    age_order = {
        '만18-34세': 0,
        '만35-37세': 1,
        '만38-39세': 2,
        '만40-42세': 3,
        '만43-44세': 4,
        '만45-50세': 5,
        '알 수 없음': -1  # 알 수 없음을 별도 카테고리로 처리
    }
    return age_order.get(age_group, -1)

def encode_donor_age(age_group):
    """기증자 나이 데이터를 순서대로 인코딩"""
    age_order = {
        '만20세 이하': 0,
        '만21-25세': 1,
        '만26-30세': 2,
        '만31-35세': 3,
        '만36-40세': 4,
        '만41-45세': 5,
        '알 수 없음': -1  # 알 수 없음을 별도 카테고리로 처리
    }
    return age_order.get(age_group, -1)

def encode_treatment_type(treatment_str):
    """특정 시술 유형을 멀티 레이블 이진 인코딩"""
    encoded = {
        'is_IVF': 0,
        'is_ICSI': 0,
        'is_IUI': 0,
        'is_ICI': 0,
        'is_GIFT': 0,
        'is_FER': 0,
        'is_Generic_DI': 0,  # 추가
        'is_IVI': 0,         # 추가
        'has_BLASTOCYST': 0,
        'has_AH': 0,
        'is_Unknown': 0
    }
    
    if pd.isna(treatment_str) or treatment_str == 'Unknown':
        encoded['is_Unknown'] = 1
        return encoded
    
    # '/' 와 ':' 로 구분된 모든 시술 처리
    all_treatments = []
    for part in treatment_str.split(':'):
        all_treatments.extend(part.split('/'))
    
    for treatment in all_treatments:
        treatment = treatment.strip()
        if 'IVF' in treatment:
            encoded['is_IVF'] = 1
        if 'ICSI' in treatment:
            encoded['is_ICSI'] = 1
        if 'IUI' in treatment:
            encoded['is_IUI'] = 1
        if 'ICI' in treatment:
            encoded['is_ICI'] = 1
        if 'GIFT' in treatment:
            encoded['is_GIFT'] = 1
        if 'FER' in treatment:
            encoded['is_FER'] = 1
        if 'Generic DI' in treatment:
            encoded['is_Generic_DI'] = 1
        if 'IVI' in treatment:
            encoded['is_IVI'] = 1
        if 'BLASTOCYST' in treatment:
            encoded['has_BLASTOCYST'] = 1
        if 'AH' in treatment:
            encoded['has_AH'] = 1
            
    return encoded

def encode_embryo_purpose(purpose_str):
    """배아 생성 주요 이유를 멀티 레이블 이진 인코딩"""
    encoded = {
        'is_donation_purpose': 0,
        'is_egg_storage_purpose': 0,
        'is_embryo_storage_purpose': 0,
        'is_research_purpose': 0,
        'is_current_treatment_purpose': 0
    }
    
    if pd.isna(purpose_str):
        return encoded
    
    purposes = purpose_str.split(',')
    for purpose in purposes:
        purpose = purpose.strip()
        if '기증용' in purpose:
            encoded['is_donation_purpose'] = 1
        if '난자 저장용' in purpose:
            encoded['is_egg_storage_purpose'] = 1
        if '배아 저장용' in purpose:
            encoded['is_embryo_storage_purpose'] = 1
        if '연구용' in purpose:
            encoded['is_research_purpose'] = 1
        if '현재 시술용' in purpose:
            encoded['is_current_treatment_purpose'] = 1
            
    return encoded

def encode_count(count_str):
    """횟수 관련 데이터 인코딩"""
    if pd.isna(count_str):
        return -1
    # 문자열이 아닌 경우 문자열로 변환
    if not isinstance(count_str, str):
        count_str = str(count_str)
    if count_str == '6회 이상':
        return 6
    return int(count_str.replace('회', ''))

def encode_data(df):
    """전체 데이터프레임 인코딩"""
    encoded_df = pd.DataFrame()
    
    # 1. 이미 숫자형인 칼럼들은 그대로 유지
    numeric_columns = ['임신 시도 또는 마지막 임신 경과 연수', '총 생성 배아 수', '미세주입된 난자 수',
                      '미세주입에서 생성된 배아 수', '이식된 배아 수', '미세주입 배아 이식 수',
                      '저장된 배아 수', '미세주입 후 저장된 배아 수', '해동된 배아 수', '해동 난자 수',
                      '수집된 신선 난자 수', '저장된 신선 난자 수', '혼합된 난자 수',
                      '파트너 정자와 혼합된 난자 수', '기증자 정자와 혼합된 난자 수',
                      '난자 채취 경과일', '난자 해동 경과일', '난자 혼합 경과일',
                      '배아 이식 경과일', '배아 해동 경과일', '배란 자극 여부', '단일 배아 이식 여부', 
                      '착상 전 유전 검사 사용 여부', '착상 전 유전 진단 사용 여부', '남성 주 불임 원인', 
                      '남성 부 불임 원인', '여성 주 불임 원인', '여성 부 불임 원인', '부부 주 불임 원인',
                      '부부 부 불임 원인', '불명확 불임 원인', '불임 원인 - 난관 질환',
                      '불임 원인 - 남성 요인', '불임 원인 - 배란 장애', '불임 원인 - 여성 요인',
                      '불임 원인 - 자궁경부 문제', '불임 원인 - 자궁내막증', '불임 원인 - 정자 농도',
                      '불임 원인 - 정자 면역학적 요인', '불임 원인 - 정자 운동성', '불임 원인 - 정자 형태',
                      '동결 배아 사용 여부', '신선 배아 사용 여부', '기증 배아 사용 여부',
                      '대리모 여부', 'PGD 시술 여부', 'PGS 시술 여부', '임신 성공 여부']
    
    for col in numeric_columns:
        if col in df.columns:
            encoded_df[col] = df[col]
    
    # 2. One-Hot Encoding 적용 (결측값을 별도 카테고리로 처리)
    categorical_columns = {
        '시술 시기 코드': None,
        '시술 유형': None,
        '배란 유도 유형': ['알 수 없음'],  # 결측값을 별도 카테고리로 처리
        '난자 출처': ['알 수 없음'],  # 결측값을 별도 카테고리로 처리
        '정자 출처': ['미할당']  # 결측값을 별도 카테고리로 처리
    }
    
    for col, missing_categories in categorical_columns.items():
        if col in df.columns:
            # 결측값을 별도 카테고리로 처리
            if missing_categories:
                df[col] = df[col].fillna('알 수 없음')
            dummies = pd.get_dummies(df[col], prefix=col)
            encoded_df = pd.concat([encoded_df, dummies], axis=1)
    
    # 3. Label Encoding 적용 (순서가 있는 범주형)
    # 시술 당시 나이 인코딩
    if '시술 당시 나이' in df.columns:
        encoded_df['시술 당시 나이'] = df['시술 당시 나이'].apply(encode_treatment_age)
    
    # 기증자 나이 인코딩
    if '난자 기증자 나이' in df.columns:
        encoded_df['난자 기증자 나이'] = df['난자 기증자 나이'].apply(encode_donor_age)
    if '정자 기증자 나이' in df.columns:
        encoded_df['정자 기증자 나이'] = df['정자 기증자 나이'].apply(encode_donor_age)
    
    # 횟수 관련 칼럼 인코딩
    count_columns = ['총 시술 횟수', '클리닉 내 총 시술 횟수', 'IVF 시술 횟수', 'DI 시술 횟수',
                    '총 임신 횟수', 'IVF 임신 횟수', 'DI 임신 횟수', '총 출산 횟수',
                    'IVF 출산 횟수', 'DI 출산 횟수']
    
    for col in count_columns:
        if col in df.columns:
            encoded_df[col] = df[col].apply(encode_count)
    
    # 4. Multi-Label Binary Encoding 적용
    # 특정 시술 유형 인코딩
    if '특정 시술 유형' in df.columns:
        treatment_encoded = df['특정 시술 유형'].apply(encode_treatment_type)
        for key in treatment_encoded.iloc[0].keys():
            encoded_df[key] = treatment_encoded.apply(lambda x: x[key])
    
    # 배아 생성 주요 이유 인코딩
    if '배아 생성 주요 이유' in df.columns:
        purpose_encoded = df['배아 생성 주요 이유'].apply(encode_embryo_purpose)
        for key in purpose_encoded.iloc[0].keys():
            encoded_df[key] = purpose_encoded.apply(lambda x: x[key])
    
    # 인코딩된 데이터의 NaN 값 처리
    encoded_df = encoded_df.fillna(encoded_df.mean())  # NaN을 각 특성의 평균값으로 대체
    
    return encoded_df
