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

### Kịch bản trình diễn trong 5 phút

Mở **Hướng dẫn demo · Bắt đầu tại đây** trên đầu ứng dụng để xem các bước trong lúc trình bày.

1. **01 · Dữ liệu (45 giây)** — Chọn E04 và TP3. Vùng vàng đánh dấu sự cố đã ghi nhận. Mở bảng đặc trưng để giới thiệu cách 7 cảm biến tạo 35 giá trị mỗi phút.
2. **02 · Fold 1 (45 giây)** — Giữ q = 0,90 rồi chuyển từ 1/1 sang 5/10. So sánh FA/ngày trong bảng tra cứu. Cấu hình đã khóa cho Fold 2 luôn là q = 0,90 và 5/10.
3. **03 · Fold 2 (2 phút)** — Chọn **Fold 2 · Kiểm thử tháng 6–7**, giữ bốn mô hình và nhấn **Chạy dự đoán**. Kiểm tra 67.912 phút hợp lệ trên 87.840 phút. So sánh F1 và số sự cố phát hiện được. Trong **Phạm vi biểu đồ**, chọn **E04** và đổi mô hình hiển thị từ ECOD sang Isolation Forest. ECOD báo sau 6 phút, Isolation Forest sau 146 phút ở seed 42. Chọn **E03** để đối chiếu, lần này ECOD trễ 44 phút và Isolation Forest báo ngay. Có thể chọn khoảng ngày hoặc kéo chuột để phóng to. Bảng và CSV vẫn chứa kết quả toàn tập.
4. **03 · Tháng 8 (45 giây)** — Chọn **Tháng 8 · Kiểm tra báo giả** rồi chạy lại. Tập này có 36.450 phút hợp lệ và không có sự cố được ghi nhận. So sánh số đợt báo giả và FA/ngày. Một đợt gồm các phút cảnh báo liên tiếp. Mẫu số của FA/ngày là số phút hợp lệ chia cho 1.440.
5. **04 · So sánh & giải thích (45 giây)** — Mở bảng theo seed, sau đó chọn E04 và Autoencoder để xem đóng góp của từng cảm biến. Kết thúc bằng câu hỏi vì sao mô hình có F1 cao nhất vẫn có thể báo muộn trên sự cố ngắn.

Ứng dụng phát lại dữ liệu lịch sử, lọc flatline ngoại tuyến, dựng đặc trưng từ CSV gốc và tính điểm bằng mô hình đã huấn luyện. Fold 2 có mô hình và ngưỡng hiệu chỉnh riêng, kế thừa quy tắc q = 0,90 và 5/10 từ Fold 1. Tháng 8 dùng lại mô hình và ngưỡng Fold 2. Nhãn sự cố dùng để đối chiếu. Chỉ khi thay đổi tập hoặc danh sách mô hình mới cần chạy lại. Đổi phạm vi biểu đồ chỉ lọc kết quả đã tính. Ứng dụng không huấn luyện lại hoặc kết nối máy nén trực tiếp.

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
