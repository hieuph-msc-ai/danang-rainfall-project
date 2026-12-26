# Rainwatch Đà Nẵng

Tài liệu này hướng dẫn cài đặt, chạy và hiểu ứng dụng dashboard dự báo mưa Đà Nẵng. Ứng dụng gồm giao diện React, API FastAPI/Python, PostgreSQL và model LightGBM đã huấn luyện sẵn.

## 1. Ứng dụng làm gì?

- Dự báo cường độ mưa cho **giờ kế tiếp** tại sáu grid của model.
- Hiển thị kết quả trên bản đồ OpenStreetMap ở tám địa điểm. Hai địa điểm dùng chung một grid sẽ dùng chung một kết quả dự báo.
- Lưu các lượt forecast và cảnh báo vào PostgreSQL.
- Đọc chuỗi ECMWF IFS Historical Weather API vào `weather_data` để xem lịch sử archive và so sánh forecast với archive.

Giá trị forecast là mm/h tại giờ mục tiêu, không phải tổng mưa trong ngày. Dữ liệu `weather_data` hiện là ECMWF archive/reanalysis, **không phải mưa đo độc lập tại trạm**. Vì vậy API so sánh giữ `actual_rain_mm_h` và `absolute_error_mm_h` là `null`; nó trả chênh lệch archive riêng. Dự án chưa tích hợp mạng trạm Vrain.

## 2. Luồng dữ liệu

```mermaid
flowchart LR
  A[Open-Meteo ECMWF forecast] --> B[RainfallInference]
  C[Model artifacts LightGBM] --> B
  B --> D[rainfall_predictions]
  B --> E[rainfall_alerts]
  F[Open-Meteo Historical Weather API] --> G[WeatherDataValidator]
  G --> H[weather_data]
  D --> I[FastAPI]
  E --> I
  H --> I
  I --> J[React dashboard]
```

Model dùng hai stage: classifier ước lượng xác suất có mưa và regressor ước lượng lượng mưa dương. Pipeline tạo feature dùng lại code trong `ml/`; inference chỉ dùng dữ liệu tới giờ đầu vào, không dùng dữ liệu giờ mục tiêu hoặc tương lai.

Forecast target kế tiếp còn nằm trong tương lai nên Historical Weather API chưa thể trả archive cho chính giờ đó ngay lúc inference. Ở lượt inference sau, backend tìm target gần nhất đã trôi qua, tải archive theo ngày chứa target, chuẩn hóa timestamp/giá trị và upsert các hàng đúng giờ vào `weather_data`. Response `POST /api/predictions/run` có trường `archive_update` cho biết trạng thái thao tác này. Luồng này vẫn là archive ECMWF, không biến thành quan trắc trạm.

## 3. Cấu trúc thư mục chính

| Đường dẫn | Nội dung |
| --- | --- |
| `app/api/main.py` | FastAPI routes, chạy inference, lưu forecast, backfill archive đã qua |
| `app/api/inference.py` | Nạp model artifacts và tạo forecast giờ kế tiếp |
| `app/database/models.py` | SQLAlchemy models: locations, weather, predictions, alerts, run logs |
| `app/repositories/` | Query database cho API |
| `app/collector/` | Open-Meteo Historical API client và chuẩn hóa dữ liệu |
| `app/scheduler/` | Thu thập archive hằng ngày |
| `app/config/locations.py` | Tám địa điểm hiển thị và ánh xạ vào sáu grid model |
| `ml/` | Feature pipeline và code huấn luyện/đánh giá |
| `ml/outputs/rainfall/` | Model artifacts và kết quả đánh giá |
| `web/src/App.jsx` | React dashboard và gọi API |
| `web/src/styles.css` | Giao diện dashboard |
| `README_DATA_COLLECTION.md` | Hướng dẫn collector, backfill và các script dữ liệu |

## 4. Yêu cầu

- Python và dependencies trong `requirements.txt`.
- Node.js **20.19 trở lên** theo `web/package.json`.
- PostgreSQL 17 (có thể chạy bằng Docker Compose).
- Model artifacts dưới `ml/outputs/rainfall/`.
- Kết nối mạng để gọi Open-Meteo.

Các artifacts cần có:

```text
ml/outputs/rainfall/stage1_wet_classification/wet_lgbm.joblib
ml/outputs/rainfall/stage2_rainfall_regression/lgbm_gamma_weighted_log1p_model.joblib
```

Thư mục `ml/outputs/` bị Git ignore. Nếu clone repo mà thiếu hai file trên, xin artifacts từ người giữ model của dự án và đặt đúng đường dẫn. Backend không tự huấn luyện model khi khởi động.

## 5. Cài đặt và chạy local

Chạy các lệnh từ thư mục gốc repo.

### 5.1. Cài Python dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Trên Windows PowerShell, kích hoạt môi trường bằng:

```powershell
.venv\Scripts\Activate.ps1
```

### 5.2. Cấu hình PostgreSQL

Tạo `.env` ở thư mục gốc. Có thể bắt đầu từ `.env.example`, nhưng cần sửa các giá trị cho database bạn đang chạy. Nếu dùng `docker-compose.yml`, cấu hình tối thiểu có dạng:

```env
POSTGRES_PASSWORD=replace_with_a_local_password
DATABASE_URL=postgresql+psycopg://rainfall_app:replace_with_a_local_password@localhost:5433/danang_rainfall
ENABLE_FORECAST_SCHEDULER=true
WEB_ORIGINS=http://localhost:5173
```

Sau đó khởi chạy PostgreSQL và tạo bảng/địa điểm:

```bash
docker compose up -d db
python -m scripts.init_db
python -m scripts.seed_locations
```

Nếu dùng PostgreSQL đã có sẵn, đặt `DATABASE_URL` đúng host, port, database, username và password; không cần chạy Docker Compose. Không commit `.env` hoặc credentials lên Git.

### 5.3. Chạy backend

```bash
uvicorn app.api.main:app --reload --host 0.0.0.0 --port 8000
```

Kiểm tra API tại:

- Health check: `http://localhost:8000/api/health`
- Swagger UI: `http://localhost:8000/docs`

### 5.4. Chạy frontend

Mở terminal khác:

```bash
cd web
npm install
npm run dev
```

Mặc định FE gọi `http://localhost:8000`. Nếu backend ở địa chỉ khác, tạo `web/.env`:

```env
VITE_API_URL=http://localhost:8000
```

Mở `http://localhost:5173`.

## 6. Khởi tạo dữ liệu và lịch chạy

- Nút **Cập nhật dự báo** gọi `POST /api/predictions/run` để chạy inference ngay.
- Nếu `ENABLE_FORECAST_SCHEDULER=true`, FastAPI tự chạy forecast vào phút thứ 5 mỗi giờ. Chỉ bật scheduler trong một backend worker.
- Thu thập ECMWF archive cho ngày trước đó bằng tiến trình riêng:

```bash
python -m app.scheduler.scheduler --run-once
```

- Muốn tải một khoảng lịch sử, xem `README_DATA_COLLECTION.md`. Ví dụ:

```bash
python -m scripts.backfill --start-date 2025-01-01 --end-date 2025-01-07
```

Database mới sẽ chưa có lịch sử forecast hoặc archive. Hãy chạy inference để tạo forecast; chạy collector/backfill nếu muốn có dữ liệu archive để xem. Archive có thể rỗng nếu khoảng ngày chọn chưa có record.

## 7. API chính

| Endpoint | Mục đích |
| --- | --- |
| `GET /api/health` | Health check và phiên bản model |
| `GET /api/dashboard/summary` | Tóm tắt dashboard và trạng thái run/collector |
| `POST /api/predictions/run` | Chạy inference, lưu kết quả, thử backfill archive của target đã qua |
| `GET /api/predictions/latest` | Forecast mới nhất |
| `GET /api/history?days=7&limit=20&offset=0` | Lịch sử theo lượt forecast, có filter grid/date/model version |
| `GET /api/weather/history?days=30&model=ecmwf_ifs&limit=20&offset=0` | Archive từ `weather_data`, gom theo grid |
| `GET /api/predictions/compare?days=30&limit=20&offset=0` | Ghép forecast với archive cùng grid và target time |
| `GET /api/grids/{grid_id}` | Forecast mới nhất, archive gần nhất và cảnh báo của grid |
| `GET /api/areas` | Tám địa điểm bản đồ và grid model tương ứng |
| `GET /api/alerts?limit=20&offset=0` | Lịch sử cảnh báo, có filter grid/severity/date |
| `GET /api/runs?limit=50` | Log lượt inference |
| `GET /api/status` | Trạng thái tổng quát model/collector |

FE hiển thị 20 record mỗi trang trong ba tab lịch sử. Với `/api/history`, một record là một lượt forecast và có tối đa sáu dự đoán grid bên trong.

## 8. Đọc kết quả đúng cách

- Tám địa điểm trên map được quy về sáu grid. Hai địa điểm cùng grid nhận cùng dự báo.
- Mỗi forecast là cường độ mưa của giờ mục tiêu, tính bằng mm/h.
- `weather_data.rain` đến từ ECMWF Historical Weather API. Đây là model archive/reanalysis, không phải mưa đo ở trạm.
- So sánh với archive không phải đánh giá sai số forecast so với thực tế. Khi chưa tích hợp nguồn trạm độc lập, API để `actual_rain_mm_h` và `absolute_error_mm_h` là `null`.
- Cảnh báo rainfall được tạo từ forecast khi lượng mưa đạt ngưỡng 2,5 mm/h. Đây không phải cảnh báo ngập.
- Các metric MAE/RMSE/F1 hiển thị trên dashboard là kết quả đánh giá lịch sử đã lưu; không chứng minh độ chính xác của live forecast.

## 9. Một số lỗi thường gặp

**Backend báo thiếu model artifact:** đặt hai file `.joblib` vào đúng đường dẫn ở mục 4.

**Database connection refused:** kiểm tra PostgreSQL đang chạy và `DATABASE_URL` dùng đúng port. Docker Compose map port máy host `5433` vào port `5432` của container.

**FE không gọi được API:** kiểm tra `VITE_API_URL`, `WEB_ORIGINS`, và chạy backend tại port cấu hình tương ứng.

**Tab lịch sử không có dữ liệu:** kiểm tra khoảng lọc, sau đó xem response endpoint tương ứng trong `http://localhost:8000/docs`. Lịch sử forecast chỉ có record sau khi inference đã chạy; archive cần được collect/backfill.

**Muốn tắt forecast scheduler:** đặt `ENABLE_FORECAST_SCHEDULER=false` trong `.env` rồi khởi động lại backend.
