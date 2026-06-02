# =========================================================
# 📊 ỨNG DỤNG PHÁT HIỆN GIAN LẬN TÀI CHÍNH
# Sử dụng:
# - PCA (Giảm chiều dữ liệu)
# - Isolation Forest (Phát hiện bất thường)
# Framework:
# - Streamlit + Plotly
# =========================================================

# =========================
# 1. IMPORT THƯ VIỆN
# =========================
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

# =========================
# 2. CẤU HÌNH GIAO DIỆN
# =========================
st.set_page_config(
    page_title="Financial Fraud Detection",
    layout="wide"
)

st.title("📊 HỆ THỐNG PHÁT HIỆN GIAN LẬN TÀI CHÍNH")

st.markdown("""
Ứng dụng sử dụng:
- **PCA** để giảm chiều dữ liệu phục vụ hiển thị trực quan.
- **Isolation Forest** để chủ động cô lập và phát hiện giao dịch bất thường (Gian lận).
""")

# =========================
# 3. SIDEBAR - THIẾT LẬP
# =========================
st.sidebar.header("⚙️ Cấu hình hệ thống")

uploaded_file = st.sidebar.file_uploader(
    "Tải file CSV",
    type=["csv"]
)

contamination = st.sidebar.slider(
    "Tỷ lệ gian lận dự kiến (Contamination)",
    0.001, 0.05, 0.01, step=0.001
)

test_size = st.sidebar.slider(
    "Tỷ lệ dữ liệu Test",
    0.1, 0.5, 0.2
)

# =========================
# 4. LOAD DATA
# =========================
@st.cache_data
def load_data(file):
    """
    Đọc và tiền xử lý dữ liệu tin cậy
    """
    df = pd.read_csv(file)

    # ĐÃ SỬA: Bổ sung AccountID và TransactionID vào kiểm tra bắt buộc để tránh KeyError phía sau
    required_cols = [
        'TransactionID',
        'AccountID',
        'Timestamp',
        'Amount',
        'TransactionType',
        'Location',
        'Merchant'
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"File CSV thiếu các cột bắt buộc sau: {missing}")

    # Chuyển kiểu dữ liệu chỉn chu
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce')

    # Xóa dữ liệu lỗi / khuyết thiếu
    df.dropna(subset=required_cols, inplace=True)

    # Tạo feature thời gian từ Timestamp
    df['Hour'] = df['Timestamp'].dt.hour
    df['DayOfWeek'] = df['Timestamp'].dt.dayofweek

    return df


# =========================
# 5. CHỌN NGUỒN DỮ LIỆU
# =========================
default_path = Path("financial_anomaly_data.csv")

if uploaded_file:
    source = uploaded_file
elif default_path.exists():
    source = default_path
else:
    st.info("💡 Vui lòng tải lên file dữ liệu CSV từ Sidebar để bắt đầu phân tích.")
    st.stop()

# =========================
# 6. ĐÒNG VÀ XỬ LÝ DỮ LIỆU
# =========================
try:
    with st.spinner("⏳ Đang xử lý dữ liệu và huấn luyện mô hình..."):
        df = load_data(source)

    # =========================
    # 7. HIỂN THỊ THÔNG TIN TỔNG QUAN
    # =========================
    st.subheader("📌 Tổng quan dữ liệu")

    col1, col2, col3 = st.columns(3)
    col1.metric("Tổng số giao dịch", f"{len(df):,}")
    col2.metric("Số tài khoản duy nhất", f"{df['AccountID'].nunique():,}")
    col3.metric("Giao dịch có giá trị lớn nhất", f"${df['Amount'].max():,.2f}")

    st.dataframe(df.head(10), use_container_width=True)

    # =========================
    # 8. FEATURE ENGINEERING
    # =========================
    cat_cols = ['TransactionType', 'Location', 'Merchant']
    num_cols = ['Amount', 'Hour', 'DayOfWeek']

    # ĐÃ SỬA: Thêm dtype=int để ép dữ liệu One-Hot về dạng 0/1 thay vì True/False (gây lỗi mô hình ở pandas mới)
    df_cat = pd.get_dummies(df[cat_cols], drop_first=True, dtype=int)

    # Chuẩn hóa dữ liệu số (đưa về phân phối có Mean=0, Std=1)
    scaler = StandardScaler()
    X_num = scaler.fit_transform(df[num_cols])

    # Ghép mảng dữ liệu số và dữ liệu phân loại sau mã hóa
    X = np.hstack([X_num, df_cat.values])

    # =========================
    # 9. TRAIN / TEST SPLIT
    # =========================
    # Giữ lại chỉ mục (index) gốc để mapping ngược lại dataframe ban đầu
    X_train, X_test, idx_train, idx_test = train_test_split(
        X,
        np.arange(len(df)),
        test_size=test_size,
        random_state=42
    )

    st.toast(f"Phân tách dữ liệu thành công! Test size: {len(X_test):,}", icon="✅")

    # =========================
    # 10. PCA GIẢM CHIỀU (Để trực quan hóa đồ thị 2D)
    # =========================
    pca = PCA(n_components=2)
    # Fit trên train và transform trên cả 2 tập
    pca.fit(X_train)
    X_test_pca = pca.transform(X_test)

    # =========================
    # 11. ISOLATION FOREST
    # =========================
    model = IsolationForest(
        contamination=contamination,
        random_state=42,
        n_estimators=100
    )
    model.fit(X_train)
    
    # Dự đoán trên tập Test
    preds = model.predict(X_test)

    # Định dạng nhãn rõ ràng: -1 là bất thường (Gian lận), 1 là Bình thường
    labels = np.where(preds == -1, "Gian lận", "Bình thường")

    # =========================
    # 12. TẠO DATAFRAME KẾT QUẢ
    # =========================
    results = df.iloc[idx_test].copy()
    results['PCA1'] = X_test_pca[:, 0]
    results['PCA2'] = X_test_pca[:, 1]
    results['Prediction'] = labels

    # =========================
    # 13. THỐNG KÊ KẾT QUẢ
    # =========================
    st.subheader("🚨 Kết quả phát hiện thực tế trên tập Test")

    fraud_count = (results['Prediction'] == 'Gian lận').sum()
    normal_count = (results['Prediction'] == 'Bình thường').sum()
    fraud_rate = (fraud_count / len(results)) * 100

    c1, c2, c3 = st.columns(3)
    c1.metric("Giao dịch Bình thường", f"{normal_count:,}")
    c2.metric("Giao dịch nghi ngờ Gian lận", f"{fraud_count:,}", delta=f"{fraud_count} ca", delta_color="inverse")
    c3.metric("Tỷ lệ phát hiện thực tế", f"{fraud_rate:.2f}%")

    # =========================
    # 14. BIỂU ĐỒ PCA VISUALIZATION
    # =========================
    st.subheader("📉 Không gian giảm chiều dữ liệu (PCA)")
    
    fig_pca = px.scatter(
        results,
        x='PCA1',
        y='PCA2',
        color='Prediction',
        size='Amount',
        hover_data=['AccountID', 'Amount', 'Location', 'Merchant'],
        color_discrete_map={
            'Bình thường': '#3B82F6', # Xanh dương
            'Gian lận': '#EF4444'     # Đỏ cảnh báo
        },
        title="Trực quan hóa các điểm giao dịch bằng PCA"
    )
    st.plotly_chart(fig_pca, use_container_width=True)

    # =========================
    # 15. PHÂN TÍCH AMOUNT (BIỂU ĐỒ ĐÃ ĐƯỢC SỬA)
    # =========================
    st.subheader("💰 Phân phối giá trị giao dịch (Amount)")

    # ĐÃ SỬA: Đổi barmode sang 'group' và thêm log_y=True để thấy được cột 'Gian lận' (vì số lượng ít)
    fig_hist = px.histogram(
        results,
        x='Amount',
        color='Prediction',
        nbins=50,
        barmode='group',
        log_y=True,
        color_discrete_map={'Bình thường': '#3B82F6', 'Gian lận': '#EF4444'},
        title="So sánh phân phối số tiền giao dịch (Trục Y Logarithm để dễ quan sát nhóm thiểu số)"
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    # =========================
    # 16. TOP MERCHANT GIAN LẬN
    # =========================
    st.subheader("🏪 Các điểm chấp nhận thẻ (Merchant) có rủi ro cao nhất")

    fraud_df = results[results['Prediction'] == 'Gian lận']

    if not fraud_df.empty:
        merchant_stats = (
            fraud_df['Merchant']
            .value_counts()
            .head(10)
            .reset_index()
        )
        merchant_stats.columns = ['Merchant', 'Fraud Count']

        fig_merchant = px.bar(
            merchant_stats,
            x='Merchant',
            y='Fraud Count',
            color='Fraud Count',
            color_continuous_scale='Reds',
            title="Top 10 Merchant xuất hiện nhiều giao dịch gian lận nhất"
        )
        st.plotly_chart(fig_merchant, use_container_width=True)
    else:
        st.success("🎉 Tuyệt vời! Không phát hiện điểm giao dịch nào có dấu hiệu gian lận.")

    # =========================
    # 17. BẢNG GIAO DỊCH NGHI NGỜ
    # =========================
    st.subheader("📋 Chi tiết danh sách các giao dịch bị gắn cờ đỏ (Max 100 dòng)")
    
    if not fraud_df.empty:
        display_cols = ['Timestamp', 'TransactionID', 'AccountID', 'Amount', 'Merchant', 'Location']
        st.dataframe(
            fraud_df[display_cols].sort_values(by='Amount', ascending=False).head(100),
            use_container_width=True
        )
    else:
        st.info("Không có dữ liệu gian lận để hiển thị.")

# =========================
# 18. XỬ LÝ LỖI TOÀN CỤC
# =========================
except Exception as e:
    st.error(f"❌ Lỗi hệ thống: {str(e)}")
    st.warning("⚠️ Vui lòng kiểm tra lại cấu trúc file CSV của bạn xem có khớp với các trường dữ liệu yêu cầu hay không.")