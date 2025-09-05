# streamlit_app.py
# ----------------
# 사용법: streamlit run streamlit_app.py
# 필요패키지: streamlit, pandas, numpy, altair

import os
import io
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

st.set_page_config(page_title="데이터 시각화 도구", layout="wide")
st.title("📈 데이터 시각화 도구 (Streamlit)")

with st.sidebar:
    st.header("① 데이터 불러오기")
    default_path = "/mnt/data/ph.csv"
    enc = st.selectbox("CSV 인코딩", ["utf-8", "cp949", "euc-kr", "latin1"], index=0)
    uploaded = st.file_uploader("CSV 파일 업로드", type=["csv"])

    df = None
    load_msg = ""
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded, encoding=enc)
            load_msg = "✅ 업로드한 CSV를 불러왔습니다."
        except Exception as e:
            st.error(f"업로드 파일을 읽는 중 오류: {e}")
    elif os.path.exists(default_path):
        try:
            df = pd.read_csv(default_path, encoding=enc)
            load_msg = f"✅ 기본 파일을 불러왔습니다: {default_path}"
        except Exception as e:
            st.error(f"기본 파일을 읽는 중 오류: {e}")

    st.caption(load_msg if load_msg else "📂 CSV를 업로드하거나 기본 경로의 파일을 사용합니다.")

if df is None:
    st.info("왼쪽 사이드바에서 CSV를 업로드하거나 기본 경로(/mnt/data/ph.csv)에 파일을 두세요.")
    st.stop()

# ---- 가벼운 전처리 유틸 ----
def find_datetime_cols(data: pd.DataFrame):
    # dtype 기반 + 이름 휴리스틱
    candidates = []
    for c in data.columns:
        if np.issubdtype(data[c].dtype, np.datetime64):
            candidates.append(c)
        else:
            name = str(c).lower()
            if any(k in name for k in ["date", "time", "dt", "날짜", "일시"]):
                candidates.append(c)
    # 추가: 샘플 파싱 시도
    if not candidates:
        for c in data.columns:
            try:
                pd.to_datetime(data[c], errors="raise")
                candidates.append(c)
            except Exception:
                pass
    return list(dict.fromkeys(candidates))  # 중복 제거

def find_numeric_cols(data: pd.DataFrame):
    num_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    if num_cols:
        return num_cols
    # 숫자형 강제 변환 시도
    tmp = []
    for c in data.columns:
        s = pd.to_numeric(data[c], errors="coerce")
        if s.notna().sum() > 0:
            tmp.append(c)
    return tmp

def find_categorical_cols(data: pd.DataFrame, max_unique=50):
    cats = []
    for c in data.columns:
        if data[c].dtype == "object" or str(data[c].dtype) == "category":
            if data[c].nunique(dropna=True) <= max_unique:
                cats.append(c)
    return cats

# ---- 사이드바: 컬럼 선택 ----
with st.sidebar:
    st.header("② 컬럼 선택 & 옵션")

date_cols = find_datetime_cols(df)
num_cols  = find_numeric_cols(df)
cat_cols  = find_categorical_cols(df)

col1, col2 = st.columns([2, 1])
with col1:
    st.subheader("데이터 미리보기")
    st.dataframe(df.head(50), use_container_width=True)
with col2:
    st.metric("행 수", len(df))
    st.metric("열 수", df.shape[1])

st.divider()

# 날짜 컬럼 선택
date_col = st.selectbox("날짜/시간 컬럼 (선택 시 기간 필터 가능)", ["(선택 안 함)"] + date_cols)
if date_col != "(선택 안 함)":
    # 파싱
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    min_dt, max_dt = df[date_col].min(), df[date_col].max()
    st.caption(f"감지된 기간: {min_dt} → {max_dt}")

    # 기간 필터
    date_range = st.slider(
        "표시할 기간",
        min_value=min_dt.to_pydatetime(),
        max_value=max_dt.to_pydatetime(),
        value=(min_dt.to_pydatetime(), max_dt.to_pydatetime()),
        step=None,
        format="YYYY-MM-DD",
    )
    df = df[(df[date_col] >= pd.to_datetime(date_range[0])) & (df[date_col] <= pd.to_datetime(date_range[1]))]

# 그룹(범주) 컬럼
group_col = st.selectbox("그룹(범주) 컬럼 (선택 시 색상/격자 분할)", ["(선택 안 함)"] + cat_cols)

# 수치 컬럼들
default_y = num_cols[:1] if num_cols else []
y_cols = st.multiselect("시각화할 수치 컬럼 선택 (복수 선택 가능)", options=num_cols, default=default_y)
if not y_cols:
    st.warning("최소 1개 이상의 수치 컬럼을 선택하세요.")
    st.stop()

# 차트 타입과 옵션
chart_type = st.radio("차트 유형", ["선(line)", "산점도(scatter)", "막대(bar)", "영역(area)"], horizontal=True)

with st.expander("고급 옵션", expanded=False):
    agg = st.selectbox("집계 방식 (막대/영역에서 유용)", ["없음", "mean", "sum", "median", "max", "min"], index=0)
    smooth = st.checkbox("이동평균(rolling) 적용", value=False)
    if smooth:
        window = st.slider("이동창 길이(데이터 포인트 개수)", 2, 60, 7)
    add_trend = st.checkbox("추세선 추가", value=False)
    trend_kind = st.selectbox("추세선 종류", ["linear", "loess"], index=0, help="loess는 비선형 평활")
    facet = st.checkbox("그룹별 격자(facet) 분할", value=False)
    max_cols = st.slider("격자 열 개수", 1, 6, 2)

# ---- 데이터 롱포맷 변환(여러 y 지원) ----
plot_df = df.copy()
value_label = "value"
series_label = "series"

if smooth:
    if date_col != "(선택 안 함)":
        sort_keys = [date_col]
        if group_col != "(선택 안 함)":
            plot_df = plot_df.sort_values([group_col] + sort_keys)
            for y in y_cols:
                plot_df[y] = plot_df.groupby(group_col, dropna=False)[y].transform(lambda s: s.rolling(window, min_periods=1).mean())
        else:
            plot_df = plot_df.sort_values(sort_keys)
            for y in y_cols:
                plot_df[y] = plot_df[y].rolling(window, min_periods=1).mean()
    else:
        # 날짜가 없으면 단순 이동평균(행 인덱스 기준)
        if group_col != "(선택 안 함)":
            for y in y_cols:
                plot_df[y] = plot_df.groupby(group_col, dropna=False)[y].transform(lambda s: s.rolling(window, min_periods=1).mean())
        else:
            for y in y_cols:
                plot_df[y] = plot_df[y].rolling(window, min_periods=1).mean()

long_df = plot_df.melt(
    id_vars=[c for c in plot_df.columns if c not in y_cols],
    value_vars=y_cols,
    var_name=series_label,
    value_name=value_label
).dropna(subset=[value_label])

# ---- 집계 옵션 처리 ----
if agg != "없음":
    by_keys = []
    if date_col != "(선택 안 함)":
        by_keys.append(date_col)
    if group_col != "(선택 안 함)":
        by_keys.append(group_col)
    by_keys.append(series_label)
    # 선택한 집계 함수
    func = agg
    long_df = long_df.groupby(by_keys, dropna=False, as_index=False)[value_label].agg(func)

# ---- 차트 구성 ----
st.subheader("시각화")

x_enc = alt.X(date_col + ":T", title=date_col) if date_col != "(선택 안 함)" else alt.X(series_label + ":N", title=series_label)
y_enc = alt.Y(value_label + ":Q", title=", ".join(y_cols))
color_enc = alt.Color(series_label + ":N", title="시리즈")

tooltip_cols = []
if date_col != "(선택 안 함)":
    tooltip_cols.append(alt.Tooltip(date_col + ":T", title=date_col))
tooltip_cols += [
    alt.Tooltip(series_label + ":N", title="시리즈"),
    alt.Tooltip(value_label + ":Q", title="값", format=",.4f")
]
if group_col != "(선택 안 함)":
    tooltip_cols.append(alt.Tooltip(group_col + ":N", title=group_col))

base = alt.Chart(long_df).properties(width=800, height=420)

# mark 선택
if chart_type == "선(line)":
    mark = base.mark_line(point=True)
elif chart_type == "산점도(scatter)":
    mark = base.mark_point(filled=True, size=60)
elif chart_type == "막대(bar)":
    mark = base.mark_bar()
elif chart_type == "영역(area)":
    mark = base.mark_area(opacity=0.6)
else:
    mark = base.mark_line(point=True)

encodings = {
    "x": x_enc,
    "y": y_enc,
    "color": color_enc,
    "tooltip": tooltip_cols
}

if group_col != "(선택 안 함)":
    encodings["detail"] = alt.Detail(group_col + ":N")  # 포인트 겹침 방지

chart = mark.encode(**encodings)

# 추세선 추가 (series 단위, 필요 시 groupby)
if add_trend:
    # temporal x가 아니면 series 인덱스를 숫자로 변환하여 회귀할 수도 있지만,
    # 여기서는 (날짜 존재 시) 날짜 기준 회귀, 없으면 단순 series 순서 인덱스 회귀
    if date_col != "(선택 안 함)":
        trend = base.transform_regression(
            on=date_col,
            regression=value_label,
            groupby=[series_label] + ([group_col] if group_col != "(선택 안 함)" else []),
            method=trend_kind
        ).mark_line(strokeDash=[6, 4])
    else:
        # 날짜가 없으면 임의의 인덱스 축을 만들어 회귀
        tmp = long_df.copy()
        tmp["_idx_"] = tmp.groupby(series_label).cumcount()
        trend = alt.Chart(tmp).transform_regression(
            on="_idx_",
            regression=value_label,
            groupby=[series_label] + ([group_col] if group_col != "(선택 안 함)" else []),
            method=trend_kind
        ).mark_line(strokeDash=[6, 4]).encode(
            x=alt.X("_idx_:Q", title="index"),
            y=y_enc,
            color=color_enc
        )
    chart = chart + trend

# facet 옵션
if facet and group_col != "(선택 안 함)":
    chart = chart.facet(
        facet=alt.Facet(group_col + ":N", title=group_col, columns=max_cols)
    )

st.altair_chart(chart.resolve_scale(y='independent') if facet else chart, use_container_width=True)

st.divider()
st.subheader("🔽 필터/변환 적용된 데이터 다운로드")
csv = long_df.to_csv(index=False).encode("utf-8-sig")
st.download_button("CSV 다운로드", data=csv, file_name="filtered_long_format.csv", mime="text/csv")

with st.expander("ℹ️ 힌트"):
    st.write(
        """
- 날짜열을 지정하면 기간 슬라이더가 활성화됩니다.
- 여러 수치열을 선택하면 자동으로 롱포맷으로 변환되어 색상(시리즈)으로 구분됩니다.
- **이동평균**은 시계열이 있으면 시간순서로, 없으면 행 인덱스 순서로 적용됩니다.
- **추세선**은 `linear`(직선) 또는 `loess`(부드러운 곡선) 중 선택할 수 있습니다.
- **facet**를 켜면 그룹별로 격자 분할되어 비교가 쉬워집니다.
        """
    )
