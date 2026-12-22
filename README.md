# MetroPT-3 Compressor Monitoring

Đồ án IT3190 về phát hiện bất thường trong tín hiệu máy nén khí MetroPT-3. Nhóm so sánh MAD, Isolation Forest, ECOD và Autoencoder trên cùng dữ liệu và giao thức đánh giá.

- [Đặc tả dự án](docs/project-spec.md) là nơi tra quy ước chung và các quyết định cần chốt.
- [Kế hoạch triển khai](docs/execution-plan.md) ghi thứ tự thực hiện theo đợt, biểu đồ đường găng và phân công theo từng thành viên.
- [Tài liệu thuật toán](papers/README.md) có bài báo gốc, DOI và ghi chú đọc cho bốn mô hình.
- [Backlog GitHub](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues) ghi người phụ trách và tiêu chí nghiệm thu.

## Demo Streamlit

Chạy tại thư mục gốc trong PowerShell trên máy đã chuẩn bị môi trường demo.

```powershell
.\.venv\metro-demo\Scripts\python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

1. **Dữ liệu** — Chọn sự cố và cảm biến. Mở bảng đặc trưng để xem 35 giá trị tính từ các cửa sổ năm phút.
2. **Fold 1** — Tra cứu 12 cặp phân vị và persistence từ kết quả thẩm định đã lưu. Việc đổi cấu hình ở đây chỉ ảnh hưởng bảng tra cứu.
3. **Fold 2** — Chọn E04 và bấm **Chạy dự đoán**. So sánh ECOD (6 phút) với Isolation Forest (146 phút ở seed 42), sau đó thử E03 hoặc tháng 8. Có thể chọn khoảng ngày riêng, đổi mô hình, phóng to biểu đồ và tải CSV từng phút.
4. **So sánh & giải thích** — Đối chiếu kết quả đã lưu từ hai fold, Bảng 9–10 của báo cáo và đóng góp cảm biến của MAD hoặc Autoencoder trong bốn sự cố.

Ứng dụng phát lại dữ liệu lịch sử, lọc flatline ngoại tuyến, dựng đặc trưng từ CSV gốc và tính điểm bằng mô hình đã huấn luyện. Fold 2 có mô hình và ngưỡng hiệu chỉnh riêng, kế thừa quy tắc q = 0,90 và 5/10 từ Fold 1. Tháng 8 dùng lại mô hình và ngưỡng Fold 2. Nhãn sự cố dùng để đối chiếu. Cảnh báo tính cả lịch sử trước khoảng chọn, còn thống kê đợt chỉ tính trong khoảng chọn. Ứng dụng không huấn luyện lại hoặc kết nối máy nén trực tiếp.

### Chuẩn bị trên máy mới

Dùng Python 3.13 và môi trường riêng với PyTorch 2.10.0. Tải bốn gói `*-issue-24-2fold-v1.zip` cho MAD, ECOD, Isolation Forest và Autoencoder từ [Releases](https://github.com/DrGamingScience/metropt3-compressor-monitoring/releases) vào `outputs/releases/`. Lệnh `unpack()` xác minh SHA256 theo phiên bản đã khóa trước khi giải nén vào `outputs/issue9/`.

```powershell
python -m venv .venv/metro-demo
$python = ".\.venv\metro-demo\Scripts\python.exe"
& $python -m pip install -r requirements-demo.txt
& $python -m scripts.download_data
& $python -c "from scripts.issue9_validation import unpack; unpack()"
& $python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

CSV mặc định nằm ở `data/raw/extracted/MetroPT3(AirCompressor).csv`. Lệnh `python -m scripts.build_features --protocol all-folds` tạo thêm bảng thống kê làm sạch cho tab đầu. Khi thiếu CSV hoặc mô hình, vẫn có thể xem các bảng thực nghiệm đã lưu.

Để kiểm thử tích hợp, chuẩn bị thêm các tệp điểm kiểm thử theo `scripts/issue9_fold2.py`, đặt `$env:METRO_REPLAY="1"` rồi chạy `& $python -m pytest tests/test_dashboard.py -q`. Kiểm thử đối chiếu từng phút hợp lệ Fold 2, độ trễ E01–E04, báo giả tháng 8 và thao tác trên giao diện.

## Cài đặt và kiểm tra

Dùng Python 3.13 và chạy các lệnh tại thư mục gốc của repo.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
```

Trên Linux/macOS, dùng `.venv/bin/python` thay cho `.venv\Scripts\python`.
Các phiên bản thư viện dùng chung được cố định trong `requirements.txt`.
Khi #6 hoặc #7 chọn thư viện bổ sung, cập nhật dependencies và chạy lại kiểm thử.

`src/` chứa module, `scripts/` chứa pipeline dữ liệu, `tests/` chứa kiểm thử,
và `examples/` chứa bảng mẫu để phát triển detector và bộ đánh giá.
Quy ước lệnh và artifact của detector nằm trong [đặc tả dự án](docs/project-spec.md#quy-ước-cli-và-artifact).

MAD #4 có hướng dẫn cấu hình, công thức và bàn giao trong
[docs/mad.md](docs/mad.md).

Isolation Forest #5 có hướng dẫn cấu hình, chạy và bàn giao trong
[docs/isolation_forest.md](docs/isolation_forest.md).

Hình EDA và timeline bất thường #11 có lệnh tái tạo và cách đọc trong
[docs/visualization.md](docs/visualization.md).

ECOD #6 có hướng dẫn cấu hình, công thức và bàn giao trong
[docs/ecod.md](docs/ecod.md).

Autoencoder #7 có hướng dẫn cấu hình, huấn luyện và bàn giao trong
[docs/autoencoder.md](docs/autoencoder.md).
