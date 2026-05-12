import pandas as pd

# 1. Đọc dữ liệu từ file CSV
# Hãy đảm bảo file 'financial_anomaly_data.csv' nằm cùng thư mục với file code này
df = pd.read_csv('financial_anomaly_data.csv')

# 2. Xem nhanh 5 dòng đầu tiên để kiểm tra dữ liệu đã vào chưa
print("--- 5 dòng dữ liệu đầu tiên ---")
print(df.head())

# 3. Xem thông tin tổng quan (số cột, số dòng, kiểu dữ liệu)
print("\n--- Thông tin dữ liệu ---")
print(df.info())

# 4. Tính toán một vài chỉ số cơ bản để đánh giá
print("\n--- Thống kê số tiền giao dịch (Amount) ---")
print(df['Amount'].describe())

# 5. Tìm các giao dịch có số tiền lớn bất thường (Ví dụ trên 90,000)
# Đây là một cách đơn giản để đánh giá kết quả mà không cần biểu đồ
threshold = 90000
anomalies = df[df['Amount'] > threshold]

print(f"\n--- Các giao dịch lớn hơn {threshold} ---")
if anomalies.empty:
    print("Không có giao dịch nào vượt ngưỡng.")
else:
    print(anomalies)