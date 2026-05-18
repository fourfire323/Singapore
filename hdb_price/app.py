import streamlit as st
import pandas as pd
import plotly.express as px
import warnings
warnings.filterwarnings('ignore')

# 工具类导入
from utils.data_loader import load_all_data
from utils.feature_eng import create_features
from utils.geo_utils import get_nearby_mrt, haversine
from utils.model import train_models, predict_price
from utils.analysis import (
    plot_price_factors, plot_mature_vs_non_mature,
    verify_strategy, analyze_questions
)

# 页面配置
st.set_page_config(page_title="新加坡HDB组屋价格分析", layout="wide")
st.title("🏠 新加坡HDB组屋转售价格分析与预测系统")

# ---------------------- 加载数据 ----------------------
@st.cache_data
def load_data():
    df, town_loc, mrt, schools = load_all_data()
    df = create_features(df)
    return df, town_loc, mrt, schools

df, town_loc, mrt, schools = load_data()
df = df.merge(town_loc, on='town')

# 成熟区/非成熟区定义
MATURE_TOWNS = ['QUEENSTOWN', 'TOA PAYOH', 'ANG MO KIO', 'BEDOK', 'TAMPINES', 'CLEMENTI']
df['is_mature'] = df['town'].apply(lambda x: 1 if x in MATURE_TOWNS else 0)

# ---------------------- 侧边栏筛选 ----------------------
st.sidebar.header("🔍 数据筛选")
all_towns = sorted(df['town'].unique())
selected_towns = st.sidebar.multiselect("选择镇区", all_towns, default=['TAMPINES', 'BEDOK'])
year_range = st.sidebar.slider("年份范围", 2020, 2025, (2020, 2025))
flat_type = st.sidebar.selectbox("房型", ["不限", "3 ROOM", "4 ROOM", "5 ROOM", "EXECUTIVE"])
area_range = st.sidebar.slider("面积范围(㎡)", 30, 200, (60, 130))

# 数据筛选
filtered = df.copy()
filtered = filtered[(filtered['year'] >= year_range[0]) & (filtered['year'] <= year_range[1])]
filtered = filtered[(filtered['floor_area_sqm'] >= area_range[0]) & (filtered['floor_area_sqm'] <= area_range[1])]
if flat_type != "不限":
    filtered = filtered[filtered['flat_type'] == flat_type]
filtered = filtered[filtered['town'].isin(selected_towns)]

# ---------------------- 多标签页布局 ----------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 数据总览", "🗺️ 地图可视化", "📈 影响因素分析",
    "🤖 价格预测", "💡 分析思考", "🏆 策略验证"
])

# ==================== Tab1 数据总览 ====================
with tab1:
    st.subheader("数据概览与统计")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("成交套数", f"{len(filtered):,} 套")
    col2.metric("平均单价", f"S${filtered['unit_price'].mean():.0f}/㎡")
    col3.metric("平均总价", f"S${filtered['resale_price'].mean():.0f}")
    col4.metric("均价波动", f"{filtered['unit_price'].std():.0f}")

    st.dataframe(filtered[['month', 'town', 'flat_type', 'floor_area_sqm',
                           'remaining_years', 'resale_price', 'unit_price']].head(500),
                 use_container_width=True)

# ==================== Tab2 地图可视化 ====================
with tab2:
    st.subheader("镇区房价热力图 & 配套设施")
    view_year = st.select_slider("选择年份", options=list(range(2020, 2026)))
    map_data = filtered[filtered['year'] == view_year].groupby(['town', 'latitude', 'longitude']).agg(
        unit_price=('unit_price', 'mean')
    ).reset_index()

    # 叠加层
    show_mrt = st.checkbox("显示MRT", True)
    show_school = st.checkbox("显示学校", True)

    # 热力图
    st.pydeck_chart({
        "initialViewState": {"latitude": 1.35, "longitude": 103.8, "zoom": 11, "pitch": 40},
        "layers": [
            {
                "type": "HeatmapLayer",
                "data": map_data,
                "getPosition": ["longitude", "latitude"],
                "getWeight": "unit_price",
                "radiusPixels": 30,
            },
            *([{"type": "ScatterplotLayer", "data": mrt, "getPosition": ["longitude", "latitude"],
                "getRadius": 100, "getColor": [0, 100, 255], "pickable": True}] if show_mrt else []),
            *([{"type": "ScatterplotLayer", "data": schools, "getPosition": ["longitude", "latitude"],
                "getRadius": 80, "getColor": [255, 0, 100], "pickable": True}] if show_school else [])
        ]
    })

# ==================== Tab3 影响因素分析 ====================
with tab3:
    st.subheader("房价关键影响因素")
    plot_price_factors(filtered)
    st.divider()
    plot_mature_vs_non_mature(filtered, MATURE_TOWNS)

# ==================== Tab4 价格预测模型 ====================
with tab4:
    st.subheader("🤖 组屋价格预测模型")
    model_choice = st.selectbox("选择模型", ["随机森林", "线性回归", "梯度提升树"])
    model, X_test, y_test, y_pred, metrics = train_models(filtered, model_choice)

    # 模型指标
    m1, m2, m3 = st.columns(3)
    m1.metric("平均绝对误差(MAE)", f"{metrics['mae']:.0f}")
    m2.metric("决定系数(R²)", f"{metrics['r2']:.2f}")
    m3.metric("均方根误差(RMSE)", f"{metrics['rmse']:.0f}")

    # 预测vs真实值
    fig = px.scatter(x=y_test, y=y_pred, labels={'x':'真实单价', 'y':'预测单价'},
                     title="真实价格 vs 预测价格")
    fig.add_shape(type="line", x0=y_test.min(), y0=y_test.min(),
                  x1=y_test.max(), y1=y_test.max(), line=dict(color='red'))
    st.plotly_chart(fig, use_container_width=True)

    # 分房型精度
    st.subheader("📊 分房型/类型预测精度")
    test_df = X_test.copy()
    test_df['y_true'] = y_test.values
    test_df['y_pred'] = y_pred
    test_df['error'] = abs(test_df['y_true'] - test_df['y_pred'])

    type_acc = test_df.merge(filtered[['flat_type', 'remaining_years']],
                             left_index=True, right_index=True)
    st.dataframe(type_acc.groupby('flat_type')['error'].mean().reset_index(), use_container_width=True)

    # 价格预估器
    st.subheader("🏷️ 价格预估器")
    col_a, col_b = st.columns(2)
    with col_a:
        area = st.number_input("面积(㎡)", 40, 180, 90)
        ftype = st.selectbox("房型", ["3 ROOM", "4 ROOM", "5 ROOM", "EXECUTIVE"])
        storey = st.slider("楼层", 1, 50, 8)
    with col_b:
        lease = st.slider("剩余租约", 40, 99, 75)
        town_p = st.selectbox("镇区", selected_towns)

    if st.button("开始预估"):
        price = predict_price(model, area, ftype, storey, lease, town_p, town_loc)
        st.success(f"预估单价：S${price:.0f} / ㎡ | 预估总价：S${price*area:.0f}")

# ==================== Tab5 分析思考 ====================
with tab5:
    st.subheader("💡 深度分析思考题")
    analyze_questions(filtered, MATURE_TOWNS)

# ==================== Tab6 策略验证 ====================
with tab6:
    st.subheader("🏆 购房策略与保值验证")
    verify_strategy(filtered)