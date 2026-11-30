# Autoencoder

Issue #7 dùng cùng bảng 35 đặc trưng và timeline của #3. Code có thể phát triển
với `examples/` từ #1. Huấn luyện chính thức và bàn giao score cho #9 cần bảng
feature đã được chốt từ #3.

## Cấu hình

Mạng fully connected `35 → 24 → 8 → 24 → 35` dùng `MLPRegressor` của
scikit-learn. Ba lớp ẩn dùng ReLU, đầu ra tuyến tính. Hàm mục tiêu là sai số
tái tạo bình phương, optimizer Adam, learning rate `0.001`, batch tối đa `256`,
`alpha=0`, seed `42`. Chạy CPU với một luồng BLAS để có kết quả lặp lại.

Chọn train tham chiếu bằng `split=train`, `is_valid=1`, `label=0`, và loại
cửa sổ `[t-5min,t)` giao E01/E02, tính cả hai đầu mút sự cố. CLI kiểm tra
`feature_summary.json` nằm cạnh CSV nếu có và yêu cầu cửa sổ 5 phút, stride
1 phút. Bảng CSV được cung cấp riêng phải tuân theo cùng giao thức này.

Giữ thứ tự thời gian của train tham chiếu. Dùng 80% đầu để fit StandardScaler
và cập nhật trọng số. 20% cuối dùng riêng cho early stopping theo MSE trên
dữ liệu đã chuẩn hóa. Calibration và validation dùng để xuất score sau fit.
Mặc định tối đa 200 epoch, dừng sau 15 epoch không cải thiện ít nhất `1e-6`.
Khôi phục trọng số có MSE holdout thấp nhất. `config.json` lưu lịch sử MSE,
epoch được chọn, số dòng và timestamp ranh giới của hai phần train.

Score là trung bình bình phương sai số của 35 đặc trưng trong không gian đã
chuẩn hóa. Điểm càng cao thì càng bất thường. Sai số từng cảm biến là trung
bình của 5 đặc trưng tương ứng. Trung bình của 7 sai số cảm biến bằng score.
Các cột hằng có scale bằng 1 theo StandardScaler.

## Chạy

Cài Python 3.13 và `requirements.txt` theo README. Autoencoder dùng các
dependencies chung đã có trong repo. Chạy từ thư mục gốc, với môi trường ảo
đã kích hoạt.

```bash
python -m src.autoencoder fit --features data/processed/features.csv --timeline data/processed/timeline.csv --model-dir artifacts/autoencoder
python -m src.autoencoder export --features data/processed/features.csv --timeline data/processed/timeline.csv --model-dir artifacts/autoencoder --out-dir outputs/autoencoder
python -m src.autoencoder score --features examples/features.csv --model-dir artifacts/autoencoder --out outputs/autoencoder/example_scores.csv
python -m src.autoencoder explain --features examples/features.csv --model-dir artifacts/autoencoder --out outputs/autoencoder/example_sensor_errors.csv
```

`fit` có thể nhận `--max-epochs` và `--patience` cho kiểm tra nhanh.
`export` ghi một dòng cho mỗi timestamp hợp lệ của calibration/validation,
theo thứ tự tăng dần. Tập rỗng tạo CSV chỉ có tiêu đề. `explain` xuất sai số
của 7 cảm biến cho dòng đầu tiên của bảng đầu vào để dùng trong demo #12.
`score` có thể chấm bảng test sau khi cấu hình được khóa trong #9.

`examples/timeline.csv` chỉ có validation nên khi kiểm tra fit, dùng fixture
train tổng hợp của test hoặc bảng train thực từ #3.

## Artifact và bàn giao

`artifacts/autoencoder/config.json` trỏ đến một file `model-<id>.joblib` chứa
trọng số được chọn và scaler. Config lưu SHA256 artifact và đầu vào,
git commit, phiên bản thư viện, kiến trúc, tham số và lệnh chấm. Việc ghi
config diễn ra cuối cùng bằng thay thế atomic. Các phiên bản model cũ trong
cùng thư mục được giữ lại khi fit lại.

Để chuyển model cho Long, cung cấp `config.json` cùng file joblib mà nó trỏ
tới, hai bảng score và vị trí lưu bộ feature. Giữ nguyên config và artifact
đó khi xuất calibration, validation và test. Chỉ nạp artifact từ nguồn tin
cậy vì joblib dùng pickle. CLI yêu cầu cùng phiên bản scikit-learn đã fit.

Hiện phần triển khai được kiểm tra bằng train tổng hợp và bảng mẫu #1.
Bàn giao dữ liệu thật vẫn cần #3 hoàn tất, chạy fit/export, đối chiếu mọi
timestamp hợp lệ và ghi nơi tải artifact trong PR #7.

```bash
python -m pytest -q
```
