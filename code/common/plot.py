import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import math

import pandas as pd
import matplotlib.pyplot as plt

def plot_pareto_chart(df, column, target_series):
    """
    특정 컬럼과 타겟 변수를 비교하는 누적형 Pareto Chart를 개별적으로 생성하는 함수.
    
    Parameters:
        df (pd.DataFrame): 데이터프레임
        column (str): 분석할 컬럼명
        target_series (pd.Series): 타겟 값 (0 또는 1)으로 이루어진 시리즈
    """
    # 🔹 데이터 유효성 검사
    if column not in df.columns:
        print(f"⚠ Warning: Column '{column}' not found in DataFrame.")
        return

    if len(df) != len(target_series):
        print(f"⚠ Warning: DataFrame과 target_series 길이가 일치하지 않습니다.")
        return

    # 🔹 전체 target에서 1 비율 계산
    target_series = target_series.astype(float)
    total_target_ratio = target_series.mean() * 100  # 전체 1 비율(%)

    # 🔹 데이터프레임 병합 (groupby 용이하게)
    df_temp = df.copy()
    df_temp["target"] = target_series

    # 🔹 데이터 비율 계산
    feature_counts = df_temp.groupby([column, "target"]).size().unstack(fill_value=0)
    feature_counts.columns = ["count_0", "count_1"]
    feature_counts["total"] = feature_counts["count_0"] + feature_counts["count_1"]

    # 각 값의 퍼센티지 계산
    feature_counts["percentage_0"] = feature_counts["count_0"] / feature_counts["total"] * 100
    feature_counts["percentage_1"] = feature_counts["count_1"] / feature_counts["total"] * 100
    feature_counts["value_percentage"] = feature_counts["total"] / df.shape[0] * 100  # ✅ 전체 데이터에서 해당 value의 비율

    # 🔹 개별 Figure 생성
    plt.figure(figsize=(8, 5))

    # 🔹 막대그래프 (누적형) - 1(주황색), 0(파란색)
    plt.bar(feature_counts.index, feature_counts["percentage_1"], color="#ff7f0e", alpha=0.8, label="1")
    plt.bar(feature_counts.index, feature_counts["percentage_0"], bottom=feature_counts["percentage_1"], color="#1f77b4", alpha=0.8, label="0")

    plt.xlabel(column)
    if len(feature_counts) >= 8:
        plt.xticks(rotation='vertical')
    plt.title(f"{column} - Target")

    # 🔹 Target에서 1 전체 비율 점선 추가 (빨간색)
    plt.axhline(total_target_ratio, color='red', linestyle='dashed', linewidth=1.5, label=f"Overall 1% ({total_target_ratio:.2f}%)")

    # 🔹 두 번째 y축 생성 (꺾은선 그래프) - 각 값의 비율을 독립적으로 표시
    ax2 = plt.gca().twinx()
    ax2.plot(feature_counts.index, feature_counts["value_percentage"], color="black", marker="o", linestyle="-", label="값 비율")
    ax2.set_ylabel("값 비율(%)")
    
    # 🔹 꺾은선 그래프 위에 값 비율 표시
    for i, txt in enumerate(feature_counts["value_percentage"]):
        ax2.annotate(f"{txt:.2f}%", (feature_counts.index[i], feature_counts["value_percentage"][i]), 
                     ha='center', va='bottom', fontsize=10, color='black')

    # 범례 추가
    plt.legend(title="Target")

    # 그래프 출력
    plt.show()


def plot_binary_chart(df, column, target_column):

    # 🔹 서브플롯 설정 (3열 배열)
    num_cols = 3
    num_rows = math.ceil(len(column) / num_cols)
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(15, num_rows * 5))
    axes = axes.flatten()

    # 🔹 전체 target에서 1 비율 계산
    df[target_column] = df[target_column].astype(float)
    total_target_ratio = df[target_column].mean() * 100  # 전체 1 비율(%)

# 🔹 개별 feature에 대해 barplot 그리기
    for i, column in enumerate(column):
        # 데이터 비율 계산
        feature_counts = df.groupby([column, target_column]).size().reset_index(name="count")
        feature_counts["percentage"] = feature_counts["count"] / feature_counts.groupby(column)["count"].transform("sum") * 100

        # 전체 데이터에서 해당 컬럼의 0과 1 비율 계산
        total_counts = df[column].value_counts(normalize=True) * 100

        # 그래프 그리기
        sns.barplot(x=column, y="percentage", hue=target_column, data=feature_counts, ax=axes[i])

        # 🔹 Target의 1 전체 비율 점선 추가
        axes[i].axhline(total_target_ratio, color='red', linestyle='dashed', linewidth=1.5, label=f"Overall 1% ({total_target_ratio:.2f}%)")

        # 🔹 막대 위에 퍼센트 표시 (0%는 제거)
        for p in axes[i].patches:
            if p.get_height() > 0:  # 0%인 경우 표시하지 않음
                axes[i].annotate(f'{p.get_height():.2f}%', (p.get_x() + p.get_width() / 2., p.get_height()), 
                                ha='center', va='bottom', fontsize=10, color='black')

        # 🔹 x축 하단에 전체 데이터에서 0과 1의 비율 표시
        zero_percent = total_counts.get(0, 0)
        one_percent = total_counts.get(1, 0)
        axes[i].set_xticklabels([f"0 ({zero_percent:.2f}%)", f"1 ({one_percent:.2f}%)"])

        axes[i].set_title(f"{column} vs {target_column}")
        axes[i].set_xlabel("")
        axes[i].set_ylabel("Percentage")

        # 🔹 범례 추가
        axes[i].legend()

    # 🔹 남은 빈 플롯 삭제
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()


