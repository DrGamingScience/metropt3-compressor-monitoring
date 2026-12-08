# MetroPT-3 Compressor Monitoring

Đồ án IT3190 về phát hiện bất thường trong tín hiệu máy nén khí MetroPT-3. Nhóm so sánh MAD, Isolation Forest, ECOD và Autoencoder trên cùng dữ liệu và giao thức đánh giá.

- [Đặc tả dự án](docs/project-spec.md) là nơi tra quy ước chung và các quyết định cần chốt.
- [Kế hoạch triển khai](docs/execution-plan.md) ghi thứ tự thực hiện theo đợt, biểu đồ đường găng và phân công theo từng thành viên.
- [Tài liệu thuật toán](papers/README.md) có bài báo gốc, DOI và ghi chú đọc cho bốn mô hình.
- [Backlog GitHub](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues) ghi người phụ trách và tiêu chí nghiệm thu.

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
