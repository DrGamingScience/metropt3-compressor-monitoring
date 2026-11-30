# Autoencoder

Issue #7 dùng cùng bảng 35 đặc trưng và timeline của #3 đã merge qua PR #15.
Huấn luyện và xuất score bằng cùng model được lưu để bàn giao cho #9.

## Cấu hình

Mạng `torch.nn.Module` tách rõ `encoder` (`35 → 24 → 8`) và `decoder`
(`8 → 24 → 35`). Ba lớp ẩn dùng ReLU, đầu ra tuyến tính. Hàm mục tiêu là sai số
tái tạo bình phương, optimizer Adam, learning rate `0.001`, batch tối đa `256`,
weight decay bằng 0, seed `42`. Vòng train gọi `zero_grad`, forward,
`MSELoss`, `backward` và `optimizer.step` cho từng batch được xáo trộn bằng
generator có seed cố định. Dùng CPU, float64, một luồng và thuật toán
deterministic. Trạng thái RNG và số luồng của chương trình gọi được khôi phục
sau fit hoặc score. Score lặp lại chính xác trong cùng môi trường đã ghi.

Chọn train tham chiếu bằng `split=train`, `is_valid=1`, `label=0`, và loại
cửa sổ `[t-5min,t)` giao E01/E02, tính cả hai đầu mút sự cố. CLI kiểm tra
`feature_summary.json` nằm cạnh CSV nếu có và yêu cầu cửa sổ 5 phút, stride
1 phút. Bảng CSV được cung cấp riêng phải tuân theo cùng giao thức này.

Giữ thứ tự thời gian của train tham chiếu. Dùng 80% đầu để fit StandardScaler
và cập nhật trọng số. 20% cuối dùng riêng cho early stopping theo MSE trên
dữ liệu đã chuẩn hóa. Calibration và validation dùng để xuất score sau fit.
Mặc định tối đa 200 epoch, dừng sau 15 epoch không cải thiện quá `1e-6`.
Khôi phục trọng số có MSE holdout thấp nhất. `config.json` lưu lịch sử MSE,
epoch được chọn, số dòng và timestamp ranh giới của hai phần train.

Score là trung bình bình phương sai số của 35 đặc trưng trong không gian đã
chuẩn hóa. Điểm càng cao thì càng bất thường. Sai số từng cảm biến là trung
bình của 5 đặc trưng tương ứng. Trung bình của 7 sai số cảm biến bằng score.
Các cột hằng có scale bằng 1 theo StandardScaler.

## Chạy

Cài Python 3.13 và `requirements.txt` theo README, bao gồm PyTorch `2.10.0`.
Chạy từ thư mục gốc, với môi trường ảo đã kích hoạt. CPU đủ để chạy cấu hình
này. Dùng môi trường ảo mới nếu Python toàn cục có các bản OpenMP xung đột.

```bash
python scripts/build_features.py --csv-path "PATH/MetroPT3(AirCompressor).csv"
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

`artifacts/autoencoder/config.json` trỏ đến `weights-<id>.pt` chứa
`state_dict` của epoch tốt nhất và `scaler-<id>.json` chứa các thống kê đã fit.
Weights được nạp bằng `torch.load(weights_only=True, map_location='cpu')`.
Config lưu SHA256 của cả hai artifact và đầu vào,
git commit, phiên bản thư viện, kiến trúc, tham số và lệnh chấm. Việc ghi
config diễn ra cuối cùng bằng thay thế atomic. Các phiên bản model cũ trong
cùng thư mục được giữ lại khi fit lại.

Để chuyển model cho Long, cung cấp `config.json`, hai file weights/scaler mà
nó trỏ tới, hai bảng score và vị trí lưu bộ feature. Giữ nguyên config và
artifact đó khi xuất calibration, validation và test. CLI yêu cầu cùng phiên
bản PyTorch đã ghi trong config, chấp nhận build CPU/CUDA của cùng release và
luôn chấm trên CPU. Tính lặp lại chính xác được kiểm tra trong cùng môi trường.
Các artifact thử nghiệm từ bản scikit-learn cũ
cần được fit lại bằng bản PyTorch.

PR #17 ghi nơi tải artifact của lần train trên dữ liệu thật, checksum và số
dòng bàn giao. Tập train tham chiếu có 140.362 mốc. Calibration có 5.005 mốc
hợp lệ và validation có 31.542 mốc hợp lệ. Các mốc này phải khớp chính xác với
timeline và `train_reference_features.csv` của #3. Chấm test bằng model này
sau khi #9 khóa cấu hình và ngưỡng.

```bash
python -m pytest -q
```

## Kết quả bàn giao ngày 2026-11-30

Bộ model và score chính thức cho #9 nằm trong
[Autoencoder issue #7 v1](https://github.com/DrGamingScience/metropt3-compressor-monitoring/releases/tag/autoencoder-issue-7-v1).
Tải ZIP và file SHA256 đi kèm, kiểm tra checksum rồi giải nén tại gốc repo.
Đây là release bàn giao riêng của Autoencoder, chưa phải kết quả benchmark.

Model được fit tại commit `cc31c564ae0b5acd639a836d75098c8b8e154de6`,
seed 42, trên 140.362 mốc train tham chiếu: 112.289 mốc optimization và
28.073 mốc holdout. Dừng tại epoch 77, khôi phục epoch 62 có holdout MSE
`0.020702509471404066`. Không dùng calibration/validation để fit hoặc early stop.

Kiểm chứng lại sau khi nạp artifact:

- Train tham chiếu khớp toàn bộ timestamp và giá trị của
  `data/processed/train_reference_features.csv` từ #3.
- Calibration: 5.005 score; validation: 31.542 score, hữu hạn và khớp chính xác
  các timestamp `is_valid=1` của split tương ứng.
- Xuất lại bằng CLI tạo hai CSV giống từng byte với bộ bàn giao.
- SHA256 đầu vào, weights, scaler và score khớp `verification.json` trong ZIP.
- Trung bình 7 sai số cảm biến của dòng ví dụ khớp score tái tạo.
- Toàn bộ 32 test pass; `pip check` không báo dependency hỏng.

ZIP gồm config, weights, scaler, hai CSV score, ví dụ giải thích cảm biến,
training log, feature summary, verification và danh sách phiên bản thư viện.
File feature/timeline đầy đủ được tái tạo bằng lệnh build ở trên; checksum
được ghi trong config. Sau khi giải nén, dùng lệnh `export` ở trên để kiểm tra
lại score. #9 chọn ngưỡng từ calibration và khóa cấu hình trước khi chấm test.
