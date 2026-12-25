# Rainwatch Đà Nẵng

Dashboard React và API Python cho dự báo mưa giờ tiếp theo tại sáu grid. Inference tải artifact đã huấn luyện một lần khi API khởi động, không gọi training code và không huấn luyện lại.

## Model và dữ liệu

API dùng hai artifact LightGBM đang có trong `ml/outputs/rainfall/`:

- `stage1_wet_classification/wet_lgbm.joblib`
- `stage2_rainfall_regression/lgbm_gamma_weighted_log1p_model.joblib`
- Ngưỡng classifier đã calibration được đọc từ bundle Stage 1; config Stage 2 là fallback.

Nếu clone từ Git, đặt/copy các artifact tương ứng vào đúng đường dẫn trên trước khi chạy API. Thư mục `ml/outputs/` đang được `.gitignore` bỏ qua. API dùng `ml.training.selected_models.add_features` cùng các hàm feature hiện hữu để tạo 52 R18 features. Chỉ sử dụng các hàng tới giờ đầu vào; không đưa hàng giờ mục tiêu hay giờ sau đó vào model.

API tải ECMWF IFS forecast trực tiếp tại sáu tọa độ grid cố định của dataset train. Nhờ vậy, bước chọn cell của forecast API không làm gộp các grid thành ít điểm hơn model được huấn luyện. API chỉ chạy inference khi đủ dữ liệu hữu hạn cho cả sáu grid. Một lượt dự báo được lưu vào `rainfall_predictions`; cảnh báo từ 5 mm/h được lưu vào `rainfall_alerts`. Các bảng mới được tạo bằng `Base.metadata.create_all()` lúc backend khởi động; PostgreSQL đang có cần được truy cập bằng `DATABASE_URL` hoặc cấu hình hiện hữu trong `.env`.

Bản đồ hiển thị tám vị trí hành chính trên OpenStreetMap. Mỗi vị trí được ghép với grid theo `location_name` trong dataset train; các vị trí cùng grid nhận cùng một dự báo. Lịch sử lưu theo lượt chạy: một lần inference tạo sáu dòng grid cho cùng `target_datetime`. Chọn 24 giờ, 7 ngày hoặc 30 ngày chỉ thay khoảng lọc theo `created_at`; nếu khoảng đó mới có một lần chạy thì kết quả vẫn là một lần chạy. Mỗi giá trị là cường độ mm/h ở giờ mục tiêu, không phải tổng mưa của cả ngày.

`rain` được lấy từ weather model, không phải đo mưa độc lập tại trạm. Kết quả hiển thị là dự báo mô hình, không phải cảnh báo ngập. Mốc MAE 0,1696 mm/h trong báo cáo là kết quả đánh giá test lịch sử hiện có; nó không xác nhận chất lượng forecast live khi dữ liệu đầu vào đến từ forecast endpoint.

## Chạy local

Ở thư mục gốc, cài dependencies Python và khởi chạy API:

```bash
python -m pip install -r requirements.txt
uvicorn app.api.main:app --reload --host 0.0.0.0 --port 8000
```

Trong terminal khác:

```bash
cd web
npm install
npm run dev
```

Mặc định web gọi `http://localhost:8000`. Đổi backend URL bằng `web/.env`:

```env
VITE_API_URL=http://localhost:8000
```

Mở `http://localhost:5173`; backend cũng tự tạo lượt dự báo vào phút thứ 5 của mỗi giờ. Nút **Cập nhật dự báo** chạy thêm một lượt ngay lập tức. Backend cần mạng để gọi Open-Meteo. Chạy API bằng một worker khi scheduler bật; đặt `ENABLE_FORECAST_SCHEDULER=false` nếu quản lý lịch chạy từ hệ thống khác hoặc chạy nhiều worker.

## API

- `GET /api/health` — trạng thái API/model.
- `POST /api/predictions/run` — lấy forecast đầu vào, dự báo giờ tiếp theo và lưu kết quả.
- `GET /api/predictions/latest` — sáu grid mới nhất.
- `GET /api/history?days=7&grid_id=...` — lịch sử theo lượt chạy; mỗi item có giờ input, giờ mục tiêu và danh sách dự báo từng grid. Tham số `days` chỉ lọc những lượt đã lưu theo thời điểm tạo.
- `GET /api/areas` — tám địa điểm trên bản đồ và grid model tương ứng.
- `GET /api/alerts?limit=100` — lịch sử cảnh báo lượng mưa.
- `GET /api/runs?limit=50` — log các lượt inference thành công/thất bại.
- `GET /api/status` — phiên bản model và lần chạy collector gần nhất.

Lượt forecast tự động chạy cùng tiến trình FastAPI bằng APScheduler. Thu thập archive hằng ngày hiện vẫn do tiến trình `python -m app.scheduler.scheduler` riêng đảm nhiệm.

Lịch sử lượng mưa thực tế và kiểm tra sai số forecast so với quan trắc chưa có vì project hiện chưa có nguồn quan trắc mưa độc lập.
