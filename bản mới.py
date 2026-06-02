import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

# ==========================================================
# CẤU HÌNH GIAO DIỆN
# ==========================================================

st.set_page_config(
    page_title="Financial Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# ==========================================================
# CSS DASHBOARD
# ==========================================================

st.markdown("""
<style>

.main{
    background-color:#f8fafc;
}

[data-testid="metric-container"]{
    background:white;
    padding:15px;
    border-radius:15px;
    box-shadow:0px 2px 8px rgba(0,0,0,0.1);
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# HEADER
# ==========================================================

st.markdown("""
# 💳 HỆ THỐNG PHÁT HIỆN GIAN LẬN TÀI CHÍNH

Ứng dụng sử dụng:

- 📊 PCA (Principal Component Analysis)
- 🌲 Isolation Forest

để phát hiện các giao dịch bất thường trong dữ liệu tài chính.
""")

# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.header("⚙️ Cấu hình")

    uploaded_file = st.file_uploader(
        "Tải file CSV",
        type=["csv"]
    )

    contamination = st.slider(
        "Tỷ lệ bất thường",
        0.001,
        0.05,
        0.01
    )

# ==========================================================
# HÀM ĐỌC DỮ LIỆU
# ==========================================================

@st.cache_data
def load_data(file):

    df = pd.read_csv(file)

    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"],
        format="%d-%m-%Y %H:%M",
        errors="coerce"
    )

    df["Amount"] = pd.to_numeric(
        df["Amount"],
        errors="coerce"
    )

    df.dropna(inplace=True)

    # Tạo thuộc tính thời gian

    df["Hour"] = df["Timestamp"].dt.hour
    df["DayOfWeek"] = df["Timestamp"].dt.dayofweek

    return df.reset_index(drop=True)

# ==========================================================
# TIỀN XỬ LÝ DỮ LIỆU
# ==========================================================

def preprocess(df):

    cat_cols = [
        "TransactionType",
        "Location",
        "Merchant"
    ]

    num_cols = [
        "Amount",
        "Hour",
        "DayOfWeek"
    ]

    X_cat = pd.get_dummies(
        df[cat_cols],
        drop_first=True
    )

    X_num = StandardScaler().fit_transform(
        df[num_cols]
    )

    return np.hstack([X_num, X_cat])

# ==========================================================
# CHƯƠNG TRÌNH CHÍNH
# ==========================================================

if uploaded_file:

    try:

        # --------------------------------------------------
        # Đọc dữ liệu
        # --------------------------------------------------

        df = load_data(uploaded_file)

        st.subheader("📋 1. Tổng quan dữ liệu")

        col1,col2,col3 = st.columns(3)

        col1.metric(
            "Tổng giao dịch",
            f"{len(df):,}"
        )

        col2.metric(
            "Amount lớn nhất",
            f"${df['Amount'].max():,.2f}"
        )

        if "AccountID" in df.columns:
            col3.metric(
                "Số tài khoản",
                df["AccountID"].nunique()
            )

        st.dataframe(
            df.head(),
            use_container_width=True
        )

        # --------------------------------------------------
        # Giải thích thuật toán
        # --------------------------------------------------

        with st.expander("📚 Giải thích mô hình"):

            st.markdown("""
### PCA

PCA giúp giảm chiều dữ liệu xuống 2 chiều
để dễ trực quan hóa.

### Isolation Forest

Isolation Forest phát hiện các điểm bất thường.

Các giao dịch càng dễ bị cô lập
thì càng có khả năng là gian lận.
""")

        # --------------------------------------------------
        # Tiền xử lý
        # --------------------------------------------------

        X = preprocess(df)

        # --------------------------------------------------
        # PCA
        # --------------------------------------------------

        pca = PCA(n_components=2)

        X_pca = pca.fit_transform(X)

        # --------------------------------------------------
        # Isolation Forest
        # --------------------------------------------------

        model = IsolationForest(
            contamination=contamination,
            random_state=42
        )

        preds = model.fit_predict(X)

        df["Prediction"] = np.where(
            preds==-1,
            "Fraud",
            "Normal"
        )

        # --------------------------------------------------
        # KPI
        # --------------------------------------------------

        fraud_count = (preds==-1).sum()
        normal_count = (preds==1).sum()

        st.subheader("📈 2. Kết quả phát hiện gian lận")

        k1,k2,k3 = st.columns(3)

        k1.metric(
            "Bình thường",
            f"{normal_count:,}"
        )

        k2.metric(
            "Nghi ngờ gian lận",
            f"{fraud_count:,}"
        )

        k3.metric(
            "Tỷ lệ gian lận",
            f"{fraud_count/len(df)*100:.2f}%"
        )

        # --------------------------------------------------
        # PCA VISUALIZATION
        # --------------------------------------------------

        st.subheader("📊 3. Trực quan PCA")

        pca_df = pd.DataFrame({
            "PCA1":X_pca[:,0],
            "PCA2":X_pca[:,1],
            "Prediction":df["Prediction"],
            "Amount":df["Amount"]
        })

        fig_pca = px.scatter(
            pca_df,
            x="PCA1",
            y="PCA2",
            color="Prediction",
            size="Amount",
            title="Phân bố giao dịch sau PCA"
        )

        st.plotly_chart(
            fig_pca,
            use_container_width=True
        )

        # --------------------------------------------------
        # HISTOGRAM
        # --------------------------------------------------

        st.subheader("💰 4. Phân phối Amount")

        fig_hist = px.histogram(
            pca_df,
            x="Amount",
            color="Prediction",
            nbins=40
        )

        st.plotly_chart(
            fig_hist,
            use_container_width=True
        )

        # --------------------------------------------------
        # TOP MERCHANT
        # --------------------------------------------------

        st.subheader("🏪 5. Merchant có nhiều giao dịch bất thường")

        fraud_df = df[
            df["Prediction"]=="Fraud"
        ]

        if not fraud_df.empty:

            merchant = (
                fraud_df["Merchant"]
                .value_counts()
                .head(10)
                .reset_index()
            )

            merchant.columns = [
                "Merchant",
                "Fraud Cases"
            ]

            fig_mer = px.bar(
                merchant,
                x="Merchant",
                y="Fraud Cases",
                title="Top Merchant nghi ngờ"
            )

            st.plotly_chart(
                fig_mer,
                use_container_width=True
            )

        # --------------------------------------------------
        # BẢNG GIAO DỊCH GIAN LẬN
        # --------------------------------------------------

        st.subheader("🚨 6. Danh sách giao dịch nghi ngờ")

        st.dataframe(
            fraud_df.head(100),
            use_container_width=True
        )

    except Exception as e:

        st.error(f"Lỗi xử lý dữ liệu: {e}")

else:

    st.info("Vui lòng tải file CSV để bắt đầu.")
