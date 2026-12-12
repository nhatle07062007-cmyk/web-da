# Unified Python Web App

Ứng dụng web hợp nhất 4 bài thực hành vào một FastAPI Web Service duy nhất:

1. **Mô phỏng CLT** (`/clt`): Trình bày video MP4 mô phỏng Định lí Giới hạn Trung tâm.
2. **Dashboard Điểm Sinh viên** (`/dashboard`): Thống kê điểm với Pandas, Seaborn (PNG) và Plotly.
3. **Dự đoán Điểm thi** (`/regression`): Ứng dụng hồi quy tuyến tính (scikit-learn).
4. **Thống kê CSV** (`/csv-stats`): Upload CSV, xem bảng, tính thống kê mô tả và vẽ biểu đồ.

## Chạy cục bộ

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Mở trình duyệt tại `http://127.0.0.1:8000`.
# web-da
