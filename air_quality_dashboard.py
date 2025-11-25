# air_quality_dashboard.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, classification_report
from scipy import stats
import os
import warnings

# Configuration
st.set_page_config(page_title="🌫️ Air Quality Dashboard", layout="wide")
warnings.filterwarnings("ignore")

st.title("🌫️ Advanced Air Quality Dashboard")
st.markdown("Analyze air pollution trends, run ML models, and view insights from Indian Air Quality data.")

DATA_PATH = "air_quality_data.csv"

# Utility function to classify AQI
def categorize_aqi(avg):
    if avg <= 50:
        return "Good"
    elif avg <= 100:
        return "Moderate"
    elif avg <= 200:
        return "Unhealthy"
    else:
        return "Very Unhealthy"

# Load and preprocess data
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    df['last_update'] = pd.to_datetime(df['last_update'])
    df['hour'] = df['last_update'].dt.hour
    df['month'] = df['last_update'].dt.month
    df['day'] = df['last_update'].dt.day_name()
    df.dropna(inplace=True)
    df['aqi_category'] = df['pollutant_avg'].apply(categorize_aqi)
    df['is_weekend'] = df['day'].isin(['Saturday', 'Sunday']).astype(int)
    df['is_peak'] = df['hour'].isin([7, 8, 9, 17, 18]).astype(int)
    return df

# Machine learning training
def train_models(df):
    features = ['hour', 'month', 'is_weekend', 'is_peak']
    X = df[features]
    y_reg = df['pollutant_avg']
    y_cls = df['aqi_category']

    # Regression model
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X, y_reg, test_size=0.3, random_state=42)
    model_r = LinearRegression()
    model_r.fit(X_train_r, y_train_r)
    preds_r = model_r.predict(X_test_r)

    # Classification model
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y_cls, test_size=0.3, random_state=42)
    model_c = RandomForestClassifier(n_estimators=100, random_state=42)
    model_c.fit(X_train_c, y_train_c)
    preds_c = model_c.predict(X_test_c)

    return {
        'reg_model': model_r,
        'reg_mse': mean_squared_error(y_test_r, preds_r),
        'reg_r2': r2_score(y_test_r, preds_r),
        'cls_model': model_c,
        'cls_report': classification_report(y_test_c, preds_c, output_dict=True),
        'features': X.columns.tolist()
    }

# Load data
if not os.path.exists(DATA_PATH):
    st.error("❌ File `air_quality_data.csv` not found.")
    st.stop()

with st.spinner("Loading and processing data..."):
    df = load_data()
    models = train_models(df)
    st.success("Data and models loaded successfully!")

# Sidebar filters
with st.sidebar:
    st.header("🔍 Filters")
    city_filter = st.multiselect("City", options=df['city'].unique(), default=list(df['city'].unique()))
    pollutant_filter = st.multiselect("Pollutant", options=df['pollutant_id'].unique(), default=list(df['pollutant_id'].unique()))
    date_range = st.date_input("Date Range", [df['last_update'].min().date(), df['last_update'].max().date()])

filtered = df[
    (df['city'].isin(city_filter)) &
    (df['pollutant_id'].isin(pollutant_filter)) &
    (df['last_update'].dt.date >= date_range[0]) &
    (df['last_update'].dt.date <= date_range[1])
]

# KPIs
st.subheader("📊 Key Metrics")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Records", len(filtered))
col2.metric("Avg AQI", f"{filtered['pollutant_avg'].mean():.2f}")
col3.metric("Max AQI", f"{filtered['pollutant_avg'].max():.2f}")
col4.metric("Cities", filtered['city'].nunique())

# AQI Category Pie
st.subheader("🍩 AQI Category Distribution")
fig_pie = px.pie(filtered, names='aqi_category', title="AQI Classification", hole=0.4)
st.plotly_chart(fig_pie, use_container_width=True)

# Time series trend
st.subheader("📈 AQI Trend Over Time")
selected_city = st.selectbox("City", options=filtered['city'].unique())
granularity = st.radio("Select Time Granularity", ['Daily', 'Weekly', 'Monthly'], horizontal=True)
city_df = filtered[filtered['city'] == selected_city]

if granularity == 'Daily':
    time_df = city_df.resample("D", on='last_update')['pollutant_avg'].mean().reset_index()
elif granularity == 'Weekly':
    time_df = city_df.resample("W", on='last_update')['pollutant_avg'].mean().reset_index()
else:
    time_df = city_df.resample("M", on='last_update')['pollutant_avg'].mean().reset_index()

fig_line = px.line(time_df, x='last_update', y='pollutant_avg', title=f"{selected_city} AQI Trend ({granularity})")
st.plotly_chart(fig_line, use_container_width=True)

# City and Pollutant Analysis
st.subheader("🏙️ AQI by City & Pollutant")
col1, col2 = st.columns(2)

with col1:
    city_avg = filtered.groupby("city")["pollutant_avg"].mean().sort_values()
    fig1 = px.bar(city_avg, x=city_avg.values, y=city_avg.index, orientation="h", title="Avg AQI by City")
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    pol_avg = filtered.groupby("pollutant_id")["pollutant_avg"].mean().sort_values()
    fig2 = px.bar(pol_avg, x=pol_avg.values, y=pol_avg.index, orientation="h", title="Avg AQI by Pollutant")
    st.plotly_chart(fig2, use_container_width=True)

# Statistical Analysis
st.subheader("📚 Statistical Summary")
with st.expander("🔍 Summary Stats"):
    st.write(filtered.describe())

with st.expander("🧪 Normality Test"):
    sample = filtered['pollutant_avg'].sample(min(5000, len(filtered)))
    stat, p = stats.shapiro(sample)
    st.write(f"Shapiro-Wilk Statistic = {stat:.4f}, p-value = {p:.4f}")
    st.success("✅ Normally Distributed") if p > 0.05 else st.error("❌ Not Normally Distributed")

# Correlation Matrix
st.subheader("📉 Correlation Between Pollutants")
pivot = df.pivot_table(index='last_update', columns='pollutant_id', values='pollutant_avg', aggfunc='mean')
corr = pivot.corr()
fig_corr = px.imshow(corr, color_continuous_scale="RdBu", zmin=-1, zmax=1, title="Pollutant Correlation")
st.plotly_chart(fig_corr, use_container_width=True)

# Machine Learning Output
st.subheader("🤖 Machine Learning Insights")
col1, col2 = st.columns(2)

with col1:
    st.markdown("### Regression Model (AQI Prediction)")
    st.write(f"R² Score: {models['reg_r2']:.3f}")
    st.write(f"MSE: {models['reg_mse']:.2f}")

with col2:
    st.markdown("### Classification Report")
    rep_df = pd.DataFrame(models['cls_report']).transpose()
    st.dataframe(rep_df.style.background_gradient(cmap='Blues'), height=200)

# Download
@st.cache_data
def get_csv_buffer(dataframe):
    from io import BytesIO
    buffer = BytesIO()
    dataframe.to_csv(buffer, index=False)
    buffer.seek(0)
    return buffer

st.sidebar.download_button(
    label="📅 Download Filtered Data",
    data=get_csv_buffer(filtered),
    file_name="filtered_air_quality.csv",
    mime="text/csv"
)