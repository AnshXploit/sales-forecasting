import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from prophet import Prophet
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Sales Forecasting Dashboard", layout="wide")

@st.cache_data
def load_data():
    import os
    # Works both locally and on Streamlit Cloud
    base_dir = os.path.dirname(os.path.abspath(__file__))
    df = pd.read_csv(os.path.join(base_dir, 'train.csv'))
    df['Order Date'] = pd.to_datetime(df['Order Date'], format='%d/%m/%Y')
    df['Ship Date'] = pd.to_datetime(df['Ship Date'], format='%d/%m/%Y')
    df['Year'] = df['Order Date'].dt.year
    df['Month'] = df['Order Date'].dt.month
    return df

df = load_data()

page = st.sidebar.selectbox("Navigate", [
    "Page 1 — Sales Overview",
    "Page 2 — Forecast Explorer",
    "Page 3 — Anomaly Report",
    "Page 4 — Product Demand Segments"
])

# ── PAGE 1 ──────────────────────────────────────────────────────────────────
if page == "Page 1 — Sales Overview":
    st.title("Sales Overview Dashboard")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Total Sales by Year")
        yearly = df.groupby('Year')['Sales'].sum()
        fig, ax = plt.subplots()
        yearly.plot(kind='bar', ax=ax, color='steelblue')
        ax.set_ylabel('Total Sales')
        st.pyplot(fig)

    with col2:
        st.subheader("Monthly Sales Trend")
        monthly = df.groupby(df['Order Date'].dt.to_period('M'))['Sales'].sum()
        monthly.index = monthly.index.to_timestamp()
        fig2, ax2 = plt.subplots(figsize=(8,4))
        monthly.plot(ax=ax2)
        ax2.set_ylabel('Sales')
        st.pyplot(fig2)

    st.subheader("Sales by Region & Category")
    region_filter = st.multiselect("Filter by Region", df['Region'].unique(), default=list(df['Region'].unique()))
    cat_filter = st.multiselect("Filter by Category", df['Category'].unique(), default=list(df['Category'].unique()))
    filtered = df[df['Region'].isin(region_filter) & df['Category'].isin(cat_filter)]

    pivot = filtered.groupby(['Region','Category'])['Sales'].sum().unstack(fill_value=0)
    fig3, ax3 = plt.subplots(figsize=(10,4))
    pivot.plot(kind='bar', ax=ax3)
    ax3.set_ylabel('Sales')
    st.pyplot(fig3)

# ── PAGE 2 ──────────────────────────────────────────────────────────────────
elif page == "Page 2 — Forecast Explorer":
    st.title("Forecast Explorer")

    segment_type = st.selectbox("Forecast by", ["Category", "Region"])
    if segment_type == "Category":
        selected = st.selectbox("Select Category", df['Category'].unique())
        data = df[df['Category'] == selected]
    else:
        selected = st.selectbox("Select Region", df['Region'].unique())
        data = df[df['Region'] == selected]

    horizon = st.slider("Forecast horizon (months ahead)", 1, 3, 3)

    ts = data.groupby(data['Order Date'].dt.to_period('M'))['Sales'].sum()
    ts.index = ts.index.to_timestamp()
    prophet_df = ts.reset_index()
    prophet_df.columns = ['ds','y']

    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    m.fit(prophet_df)
    future = m.make_future_dataframe(periods=horizon, freq='MS')
    fc = m.predict(future)

    # Metrics on last 3 months
    actual = ts[-3:].values
    predicted = fc['yhat'].values[-3-horizon:-horizon] if horizon < 3 else fc['yhat'].values[-3:]
    mae = np.mean(np.abs(actual - predicted[:3]))
    rmse = np.sqrt(np.mean((actual - predicted[:3])**2))

    st.subheader(f"Forecast for {selected} — next {horizon} month(s)")
    fig, ax = plt.subplots(figsize=(10,5))
    ax.plot(ts.index, ts.values, label='Actual')
    ax.plot(fc['ds'].tail(horizon), fc['yhat'].tail(horizon), 'r--o', label='Forecast')
    ax.fill_between(fc['ds'].tail(horizon), fc['yhat_lower'].tail(horizon),
                    fc['yhat_upper'].tail(horizon), alpha=0.2, color='red')
    ax.legend()
    st.pyplot(fig)
    st.metric("MAE", f"{mae:,.0f}")
    st.metric("RMSE", f"{rmse:,.0f}")

# ── PAGE 3 ──────────────────────────────────────────────────────────────────
elif page == "Page 3 — Anomaly Report":
    st.title("Anomaly Report")

    weekly_ts = df.groupby(df['Order Date'].dt.to_period('W'))['Sales'].sum()
    weekly_ts.index = weekly_ts.index.to_timestamp()
    weekly_df = weekly_ts.reset_index()
    weekly_df.columns = ['date','sales']

    iso = IsolationForest(contamination=0.05, random_state=42)
    weekly_df['anomaly'] = iso.fit_predict(weekly_df[['sales']]) == -1

    fig, ax = plt.subplots(figsize=(14,5))
    ax.plot(weekly_df['date'], weekly_df['sales'], label='Weekly Sales')
    ax.scatter(weekly_df[weekly_df['anomaly']]['date'],
               weekly_df[weekly_df['anomaly']]['sales'],
               color='red', zorder=5, label='Anomaly', s=80)
    ax.legend()
    st.pyplot(fig)

    st.subheader("Detected Anomaly Dates")
    st.dataframe(weekly_df[weekly_df['anomaly']][['date','sales']].reset_index(drop=True))

# ── PAGE 4 ──────────────────────────────────────────────────────────────────
elif page == "Page 4 — Product Demand Segments":
    st.title("Product Demand Segments")

    features = pd.DataFrame()
    features['total_sales'] = df.groupby('Sub-Category')['Sales'].sum()
    features['avg_order_value'] = df.groupby('Sub-Category')['Sales'].mean()
    features['volatility'] = df.groupby('Sub-Category')['Sales'].std()
    subcat_yr = df.groupby(['Sub-Category','Year'])['Sales'].sum().unstack(fill_value=0)
    features['growth_rate'] = ((subcat_yr.iloc[:,-1] - subcat_yr.iloc[:,0]) / (subcat_yr.iloc[:,0] + 1)) * 100
    features = features.dropna()

    scaled = StandardScaler().fit_transform(features)
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    features['Cluster'] = km.fit_predict(scaled)

    pca = PCA(n_components=2)
    pca_res = pca.fit_transform(scaled)
    features['PCA1'] = pca_res[:,0]
    features['PCA2'] = pca_res[:,1]

    cluster_labels = {0:'High Volume, Stable', 1:'Low Volume, High Volatility',
                      2:'Growing Demand', 3:'Declining/Niche'}
    features['Segment'] = features['Cluster'].map(cluster_labels)

    fig, ax = plt.subplots(figsize=(10,7))
    for c, label in cluster_labels.items():
        mask = features['Cluster'] == c
        ax.scatter(features[mask]['PCA1'], features[mask]['PCA2'], label=label, s=100)
        for idx, row in features[mask].iterrows():
            ax.annotate(idx, (row['PCA1'], row['PCA2']), fontsize=7)
    ax.legend()
    st.pyplot(fig)

    st.subheader("Sub-Category to Demand Segment Mapping")
    st.dataframe(features[['Segment']].reset_index().rename(columns={'Sub-Category':'Sub-Category','Segment':'Demand Segment'}))
