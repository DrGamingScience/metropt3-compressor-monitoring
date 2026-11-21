# Đặc tả dự án MetroPT-3

Đây là tài liệu chuẩn của nhóm cho giao diện giữa dữ liệu, mô hình và benchmark. Cập nhật tài liệu khi nhóm chốt một quyết định ảnh hưởng đến nhiều người. GitHub Issues ghi đầu việc và người phụ trách. Kết quả thí nghiệm được đối chiếu với cấu hình và phiên bản mã của lần chạy.

**Mục tiêu** là phát hiện bất thường trong vận hành máy nén. Mỗi mô hình đọc một hàng đặc trưng, trả một điểm bất thường tại mốc chấm, và bộ đánh giá dùng ngưỡng để phát cảnh báo. Bốn mô hình dùng chung các mốc hợp lệ và quy tắc đánh giá. Dữ liệu UCI có các khoảng sự cố được ghi nhận để đối chiếu kết quả. [MetroPT-3 trên UCI](https://archive.ics.uci.edu/dataset/791/metropt3%2Bdataset)

## Dữ liệu và đặc trưng

- Mỗi hàng chấm tại thời điểm `t` dùng các phép đo trong `[t − W, t)`. Bước trượt là một phút. Cấu hình **đề xuất** dùng `W = 5 phút`.
- Đầu vào đề xuất gồm **35 đặc trưng**, tính `mean`, `std`, `min`, `max` và `slope` cho từng cảm biến trong danh sách `TP2`, `TP3`, `H1`, `DV_pressure`, `Reservoirs`, `Oil_temperature`, `Motor_current`. Tính `slope` theo thời gian đo thực tế với đơn vị trên phút. #3 công bố tên, thứ tự cột và quy ước tính `std`.
- Giữ cửa sổ trong biên tập tương ứng. Giữ các số đo cực đoan hợp lệ. Ghi số mẫu tối thiểu và điều kiện loại cửa sổ thiếu dữ liệu sau khi #2 kiểm tra nhịp lấy mẫu. Giữ cờ hợp lệ trên timeline để bộ chấm nhận diện các khoảng trống.
- Cửa sổ train giao E01 hoặc E02 bị loại khỏi tập tham chiếu. Cờ sự cố tại mốc chấm được suy ra từ bảng khoảng sự cố. Timestamp, split, cờ hợp lệ và nhãn thuộc phần đối chiếu. Mô hình nhận các cột feature số.

[Audit dữ liệu](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/2) · [Bảng đặc trưng](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/3)

## Chia tập theo thời gian

| Tập | Ranh giới dự kiến trong năm 2020 | Vai trò |
|---|---|---|
| Train tham chiếu | 01/02 đến hết 31/05 | Fit model và bộ tiền xử lý nếu dùng |
| Hiệu chỉnh | 01/06 đến hết 04/06 | Chấm bằng model đã fit để tính ngưỡng |
| Validation | 05/06 đến hết 30/06 | Đánh giá E03 và chọn cấu hình |
| Test | Từ 01/07 đến hết dữ liệu | Đánh giá E04 bằng model và ngưỡng đã khóa |

Ranh giới trên là **đề xuất**. Nhóm xác nhận ở #1 sau khi kiểm tra độ phủ ở #2. Khi tạo bảng thật, #3 báo số mốc hợp lệ từng tập và kiểm tra cửa sổ ở biên. [Giao thức thí nghiệm](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/1)

## Giao diện và bàn giao

#1 chuẩn bị một bảng feature mẫu, một bảng score mẫu và timeline có cả sự cố lẫn khoảng thiếu dữ liệu. Bộ chấm và bốn mô hình có thể phát triển song song từ các bảng này.

| Đầu ra | Quy ước |
|---|---|
| Bảng đặc trưng và timeline | Timestamp theo quy ước chung, cột feature có thứ tự cố định, split, nhãn sự cố và cờ hợp lệ |
| `calibration_scores.csv` và `validation_scores.csv` | Mỗi detector xuất hai cột `timestamp, score`. Mỗi mốc hợp lệ xuất hiện đúng một lần. Score hữu hạn và càng cao thì mẫu càng bất thường. Hai bảng dùng cùng một model đã fit và cùng bộ tiền xử lý. |
| Model có thể nạp lại | Nơi lấy model và bộ tiền xử lý đi kèm, cấu hình, seed nếu có, phiên bản thư viện, và lệnh nạp model để chấm bảng feature mới |
| `test_scores.csv` | Long tạo cho từng detector ở #9 sau khi khóa model, bộ tiền xử lý, ngưỡng và quy tắc cảnh báo |

- **Linh** phụ trách audit, bảng feature và MAD. [#2](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/2) · [#3](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/3) · [#4](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/4)
- **Khải** phụ trách Isolation Forest và hình minh họa timeline. [#5](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/5) · [#11](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/11)
- **Long** phụ trách ECOD, bộ chấm và lượt chạy test của #9. [#6](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/6) · [#8](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/8) · [#9](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/9)
- **Hiếu** phụ trách giao thức, Autoencoder, chốt cấu hình validation và tái lập. [#1](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/1) · [#7](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/7) · [#9](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/9) · [#12](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/12)

Công thức tham khảo và các quyết định của từng mô hình nằm trong [danh mục bài báo](../papers/README.md).

## Hiệu chỉnh và đánh giá

1. **Tính ngưỡng.** Bộ chấm nhận bảng score, timeline nhãn và ngưỡng. Trong #9, áp dụng cùng quy tắc trên bảng score hiệu chỉnh của từng detector để lấy ngưỡng số riêng. Nhóm chốt phân vị, cách xử lý score bằng ngưỡng và quy tắc gộp cảnh báo qua khoảng trống trước khi chạy test. Q99 là một ví dụ.
2. **Chấm validation.** So sánh bốn detector trên cùng mốc hợp lệ. Báo AP từ score liên tục và precision, recall, F1 tại ngưỡng. Báo thêm sự cố được phát hiện, độ trễ và số đợt cảnh báo ngoài báo cáo mỗi ngày quan sát hợp lệ.
3. **Khóa cấu hình.** Lưu bộ feature, phiên bản mã, model đã fit, bộ tiền xử lý, lệnh chấm, ngưỡng số và quy tắc cảnh báo.
4. **Chấm test.** Nạp đúng bộ đã khóa để tạo score. Báo bảng chung, timeline, độ phủ E04 và kết quả phát hiện trên một sự cố được báo cáo. Số đợt ngoài khoảng báo cáo đo gánh nặng cảnh báo theo dữ liệu đối chiếu hiện có.

[Bộ chấm](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/8) · [Benchmark](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/9)

## Quyết định cần chốt

| Quyết định | Nơi xác nhận |
|---|---|
| Ranh giới tập, quy ước timestamp và nhãn tại biên | [#1](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/1) sau audit [#2](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/2) |
| Danh sách cột, độ dài cửa sổ, số mẫu tối thiểu và xử lý gap | [#1](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/1) và [#3](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/3) |
| Biến thể, công thức và cấu hình mỗi detector | [#4](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/4) · [#5](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/5) · [#6](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/6) · [#7](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/7) |
| Quy tắc đặt ngưỡng, gộp đợt và cấu hình khóa cho test | [#8](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/8) và [#9](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/9) |
