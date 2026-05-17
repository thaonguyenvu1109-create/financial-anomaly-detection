import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder
import plotly.express as px

# Cấu hình giao diện rộng cho ứng dụng
st.set_page_config(page_title="Hệ Thống Phân Tích Dữ Liệu Bất Thường", layout="wide")

st.title("📊 Hệ Thống Phân Tích Dữ Liệu Tài Chính Quản Lý Thông Minh")
st.write("Ứng dụng đã sửa lỗi giữ bộ nhớ: Đưa bộ điều khiển ra Sidebar để bảo toàn kết quả khi đổi Tabs.")

# 1. KHỐI SIDEBAR: NƠI NHẬP FILE VÀ ĐIỀU KHIỂN THUẬT TOÁN (Giữ trạng thái vĩnh viễn)
st.sidebar.header("📁 1. Nhập Dữ Liệu Đầu Vào")
uploaded_file = st.sidebar.file_uploader("Tải lên file dữ liệu của bạn (CSV hoặc Excel)", type=["csv", "xlsx"])

# Hàm đọc dữ liệu an toàn có bộ nhớ đệm
@st.cache_data
def load_data(file):
    if file.name.endswith('.csv'):
        data = pd.read_csv(file)
    else:
        data = pd.read_excel(file)
    
    # Chuẩn hóa cột thời gian ngay từ đầu
    if 'Timestamp' in data.columns:
        data['Timestamp_Clean'] = pd.to_datetime(data['Timestamp'], errors='coerce')
        data['Timestamp_Clean'] = data['Timestamp_Clean'].ffill().bfill()
    return data

if uploaded_file is not None:
    df = load_data(uploaded_file)
    
    # --- CẤU HÌNH SIDEBAR BỔ SUNG ĐỂ ĐIỀU KHIỂN MÔ HÌNH ---
    st.sidebar.markdown("---")
    st.sidebar.header("⚙️ 2. Cấu Hình Thuật Toán")
    
    task_option = st.sidebar.selectbox(
        "Chọn phương thức/mô hình toán học:",
        [
            "Phân lớp & Phát hiện bất thường (Anomaly/Classification)", 
            "Hồi quy tuyến tính (Linear Regression)", 
            "Dự đoán phân loại loại giao dịch (Logistic Regression)"
        ]
    )
    
    # Kiểm tra nếu người dùng đổi thuật toán thì mới làm sạch bộ nhớ kết quả cũ
    if 'current_task' not in st.session_state or st.session_state['current_task'] != task_option:
        st.session_state['current_task'] = task_option
        if 'result_df' in st.session_state:
            del st.session_state['result_df']
            
    processed_df = df.copy()
    
    # Hiển thị các nút tinh chỉnh động trên Sidebar tùy theo mô hình được chọn
    if task_option == "Phân lớp & Phát hiện bất thường (Anomaly/Classification)":
        algo_choice = st.sidebar.radio("Chọn thuật toán cụ thể:", ["Isolation Forest (Học Máy)", "IQR (Phương pháp Thống kê)"])
        
        if algo_choice == "Isolation Forest (Học Máy)":
            contamination = st.sidebar.slider("Tỷ lệ bất thường dự kiến (Contamination):", 0.001, 0.05, 0.01, step=0.001)
            if st.sidebar.button("🚀 Khởi Chạy Isolation Forest"):
                X = processed_df[['Amount']].values
                model = IsolationForest(contamination=contamination, random_state=42)
                preds = model.fit_predict(X)
                processed_df['Ket_Qua_Phan_Lop'] = np.where(preds == -1, 'Bất Thường', 'Bình Thường')
                processed_df['Muc_Do_Bat_Thuong_Score'] = model.decision_function(X)
                st.session_state['result_df'] = processed_df
                st.sidebar.success("Thực thi thành công!")
                
        elif algo_choice == "IQR (Phương pháp Thống kê)":
            iqr_factor = st.sidebar.slider("Hệ số độ nhạy K (IQR):", 1.5, 5.0, 3.0, step=0.1)
            if st.sidebar.button("🚀 Khởi Chạy Thuật Toán IQR"):
                Q1 = processed_df['Amount'].quantile(0.25)
                Q3 = processed_df['Amount'].quantile(0.75)
                IQR = Q3 - Q1
                upper_bound = Q3 + iqr_factor * IQR
                lower_bound = Q1 - iqr_factor * IQR
                processed_df['Ket_Qua_Phan_Lop'] = np.where(
                    (processed_df['Amount'] < lower_bound) | (processed_df['Amount'] > upper_bound),
                    'Bất Thường', 'Bình Thường'
                )
                st.session_state['result_df'] = processed_df
                st.sidebar.success("Thực thi thành công!")

    elif task_option == "Hồi quy tuyến tính (Linear Regression)":
        control_bias = st.sidebar.slider("Tùy chỉnh sai số chủ quan (%):", -50, 50, 0)
        if st.sidebar.button("🚀 Khởi Chạy Hồi Quy"):
            processed_df['Time_Index'] = (processed_df['Timestamp_Clean'] - processed_df['Timestamp_Clean'].min()).dt.total_seconds()
            le_loc = LabelEncoder()
            processed_df['Location_Code'] = le_loc.fit_transform(processed_df['Location'])
            X = processed_df[['Time_Index', 'Location_Code']]
            y = processed_df['Amount']
            
            model = LinearRegression()
            model.fit(X, y)
            y_pred = model.predict(X) * (1 + control_bias / 100)
            processed_df['Amount_Du_Bao'] = y_pred
            processed_df['Sai_So_Thuc_Te'] = processed_df['Amount'] - y_pred
            
            std_error = processed_df['Sai_So_Thuc_Te'].std()
            processed_df['Ket_Qua_Phan_Lop'] = np.where(np.abs(processed_df['Sai_So_Thuc_Te']) > 3 * std_error, 'Bất Thường', 'Bình Thường')
            st.session_state['result_df'] = processed_df
            st.sidebar.success("Thực thi thành công!")

    elif task_option == "Dự đoán phân loại loại giao dịch (Logistic Regression)":
        if st.sidebar.button("🚀 Khởi Chạy Mô Hình Phân Loại"):
            le_merch = LabelEncoder()
            processed_df['Merchant_Code'] = le_merch.fit_transform(processed_df['Merchant'])
            X = processed_df[['Amount', 'Merchant_Code']]
            y = processed_df['TransactionType']
            
            model = LogisticRegression(max_iter=1000)
            model.fit(X, y)
            processed_df['Du_Doan_Loai_Hanh_Vi'] = model.predict(X)
            processed_df['Ket_Qua_Phan_Lop'] = np.where(processed_df['TransactionType'] != processed_df['Du_Doan_Loai_Hanh_Vi'], 'Bất Thường', 'Bình Thường')
            st.session_state['result_df'] = processed_df
            st.sidebar.success("Thực thi thành công!")

    # 3. HỆ THỐNG TABS CHÍNH Ở GIỮA MÀN HÌNH (Chỉ dùng để hiển thị nội dung)
    tab1, tab2 = st.tabs([
        "📋 Tổng Quan Dữ Liệu & Thống Kê", 
        "🚨 Kết Quả Tính Toán & Biểu Đồ Phân Lớp"
    ])
    
    # TAB 1: THỐNG KÊ TỔNG QUAN FILE GỐC
    with tab1:
        st.header("📋 Thống Kê Mô Tả Chi Tiết (Descriptive Statistics)")
        st.success(f"⚡ Quy mô dữ liệu đang tải: {df.shape[0]:,} dòng và {df.shape[1]} cột.")
        
        col_stat1, col_stat2 = st.columns([1, 2])
        with col_stat1:
            st.write("Các chỉ số phân phối của biến số tiền (`Amount`):")
            stats_df = df['Amount'].describe().to_frame().rename(columns={'Amount': 'Chỉ số tài chính'})
            st.dataframe(stats_df, use_container_width=True)
            
        with col_stat2:
            st.write("📊 **Biểu đồ hộp kiểm tra vùng biên dữ liệu (Box Plot):**")
            fig_box = px.box(df, y='Amount', title="Phân phối giá trị Số tiền & Điểm dị biệt gốc", template="plotly_white")
            st.plotly_chart(fig_box, use_container_width=True)
            
        st.subheader("👀 Xem trước dữ liệu thô ban đầu:")
        st.dataframe(df.head(15), use_container_width=True)

    # TAB 2: HIỂN THỊ KẾT QUẢ KHI BẤM NÚT CHẠY Ở SIDEBAR
    with tab2:
        if 'result_df' in st.session_state:
            res_df = st.session_state['result_df']
            
            st.header("🎯 KẾT QUẢ PHÂN TÍCH THEO MÔ HÌNH ĐÃ CHỌN")
            
            # Tính toán số liệu nhanh
            anomaly_df = res_df[res_df['Ket_Qua_Phan_Lop'] == 'Bất Thường']
            total_anomalies = len(anomaly_df)
            anomaly_ratio = (total_anomalies / len(res_df)) * 100
            
            col_m1, col_m2 = st.columns(2)
            col_m1.metric("Tổng số giao dịch Bất Thường tìm thấy", f"{total_anomalies:,} dòng")
            col_m2.metric("Tỷ lệ lỗi Bất Thường tương ứng", f"{anomaly_ratio:.3f} %")
            
            # Vẽ các đồ thị trực quan phân lớp dễ hiểu
            st.markdown("### 📊 Biểu đồ trực quan kết quả phân lớp")
            col_graph1, col_graph2 = st.columns(2)
            
            with col_graph1:
                st.write("📌 **Tỷ lệ cơ cấu lỗi toàn hệ thống (Pie Chart):**")
                fig_pie = px.pie(
                    res_df, 
                    names='Ket_Qua_Phan_Lop', 
                    color='Ket_Qua_Phan_Lop',
                    color_discrete_map={'Bình Thường': '#2b6cb0', 'Bất Thường': '#e53e3e'},
                    hole=0.4,
                    title="Cơ cấu phần trăm giữa Giao dịch Bình thường & Bất thường"
                )
                st.plotly_chart(fig_pie, use_container_width=True)
                
            with col_graph2:
                st.write("📌 **Biểu đồ so sánh lỗi phân bổ theo Khu vực (Stacked Bar Chart):**")
                sample_bar_df = res_df.sample(n=min(15000, len(res_df)), random_state=42)
                bar_data = sample_bar_df.groupby(['Location', 'Ket_Qua_Phan_Lop']).size().reset_index(name='Số lượng giao dịch')
                
                fig_bar = px.bar(
                    bar_data, 
                    x='Location', 
                    y='Số lượng giao dịch', 
                    color='Ket_Qua_Phan_Lop',
                    color_discrete_map={'Bình Thường': '#2b6cb0', 'Bất Thường': '#e53e3e'},
                    barmode='stack',
                    title="So sánh trực quan mức độ bất thường ở từng địa điểm"
                )
                st.plotly_chart(fig_bar, use_container_width=True)
            
            # Hiển thị bảng chi tiết dữ liệu lỗi
            st.subheader("📋 Chi tiết danh sách các dòng dữ liệu bất thường (Tối đa 200 dòng):")
            if total_anomalies > 0:
                st.dataframe(anomaly_df.head(200), use_container_width=True)
            else:
                st.info("Hệ thống hoàn hảo! Không phát hiện điểm dữ liệu bất thường nào.")
                
            # Tải file CSV kết quả sạch
            st.subheader("💾 Tải dữ liệu báo cáo")
            csv_data = res_df.to_csv(index=False, encoding='utf-8-sig')
            st.download_button(
                label=f"📥 TẢI XUỐNG TOÀN BỘ KẾT QUẢ ĐÃ PHÂN LỚP ({len(res_df):,} dòng)",
                data=csv_data,
                file_name="Bao_Cao_Phan_Tich_Phan_Lop.csv",
                mime="text/csv"
            )
        else:
            st.warning("⚠️ Chưa kích hoạt mô hình tính toán! Vui lòng nhìn sang thanh bên trái (Sidebar), nhấn nút màu xám '🚀 Khởi Chạy...' để hệ thống xuất dữ liệu ra đây.")
else:
    st.info("💡 Vui lòng kéo và thả file dữ liệu của bạn vào ô 'Tải lên file' ở Sidebar bên trái để bắt đầu.")