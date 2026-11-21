# Đặc tả dự án MetroPT-3

Đây là tài liệu chuẩn của nhóm cho giao diện giữa dữ liệu, mô hình và benchmark. Cập nhật tài liệu khi nhóm chốt một quyết định ảnh hưởng đến nhiều người. GitHub Issues ghi đầu việc và người phụ trách. Kết quả thí nghiệm được đối chiếu với cấu hình và phiên bản mã của lần chạy.

**Mục tiêu** là phát hiện bất thường trong vận hành máy nén. Mỗi mô hình đọc một hàng đặc trưng, trả một điểm bất thường tại mốc chấm, và bộ đánh giá dùng ngưỡng để phát cảnh báo. Bốn mô hình dùng chung các mốc hợp lệ và quy tắc đánh giá. Dữ liệu UCI có các khoảng sự cố được ghi nhận để đối chiếu kết quả. [MetroPT-3 trên UCI](https://archive.ics.uci.edu/dataset/791/metropt3%2Bdataset)

## Dữ liệu và đặc trưng

- Dùng cửa sổ lùi **5 phút** và bước trượt **1 phút** cho benchmark chính. Mốc chấm `t` là điểm kết thúc của cửa sổ `[t − 5 phút, t)`. Ví dụ, mốc `10:05` dùng các phép đo từ `10:00` đến trước `10:05`.
- Mỗi hàng có **35 đặc trưng**. Dùng thứ tự cảm biến `TP2`, `TP3`, `H1`, `DV_pressure`, `Reservoirs`, `Oil_temperature`, `Motor_current`. Với mỗi cảm biến, xuất lần lượt `mean`, `std`, `min`, `max`, `slope` theo tên cột `<sensor>_<stat>`. Tính độ lệch chuẩn mẫu (`ddof=1`) và độ dốc hồi quy tuyến tính theo thời gian đo thực tế, tính trên mỗi phút.
- Gán tập theo mốc `t`. Một mốc hợp lệ cần có cả cửa sổ nằm trong tập tương ứng và đủ số đo để tính đặc trưng. Giữ các số đo cực đoan hợp lệ. Sau audit #2, #3 ghi số mẫu tối thiểu và điều kiện loại cửa sổ qua gap. Trong timeline, giữ hàng của mốc bị loại với `is_valid=0`.
- Nhãn sự cố tại `t` bằng `1` khi `t` thuộc khoảng báo cáo, tính cả hai đầu mút. Để lập tập train tham chiếu, chọn các mốc hợp lệ thuộc `train` có nhãn `0` và cửa sổ không giao E01 hoặc E02. Ví dụ, nếu sự cố kết thúc lúc `06:00`, mốc `06:02` có nhãn `0` nhưng vẫn bị loại vì cửa sổ `[05:57, 06:02)` chứa thời điểm sự cố.
- Cả bốn detector và bộ tiền xử lý tương ứng đều được fit trên cùng tập train tham chiếu đã lọc. Đầu vào khi fit chỉ gồm 35 cột đặc trưng cảm biến.

[Audit dữ liệu](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/2) · [Bảng đặc trưng](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/3)

## Chia tập theo thời gian

| Tập | Bắt đầu (gồm mốc này) | Kết thúc (đến trước mốc này) | Vai trò |
|---|---|---|---|
| `train` | 2020-02-01 00:00 | 2020-06-01 00:00 | Fit model và bộ tiền xử lý nếu dùng |
| `calibration` | 2020-06-01 00:00 | 2020-06-05 00:00 | Tính ngưỡng từ phân bố score của các mốc hợp lệ |
| `validation` | 2020-06-05 00:00 | 2020-07-01 00:00 | Đánh giá E03 và chọn cấu hình |
| `test` | 2020-07-01 00:00 | Hết dữ liệu | Đánh giá E04 bằng model và ngưỡng đã khóa |

#1 công bố các mốc chia tập trong bảng trên. #2 kiểm tra độ phủ theo các mốc này và báo số phút có dữ liệu mỗi ngày, đặc biệt trong tập hiệu chỉnh. Nếu cần đổi mốc, #2 ghi rõ khoảng bị ảnh hưởng và lý do để nhóm cập nhật đặc tả trước khi #3 tạo bảng đặc trưng. #3 kiểm tra cửa sổ ở biên và báo số mốc hợp lệ từng tập. [Giao thức thí nghiệm](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/1) · [Audit dữ liệu](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/2)

## Giao diện và bàn giao

Dùng timestamp dạng `YYYY-MM-DDTHH:MM:SS` với mốc giờ từ CSV gốc. Sắp xếp các bảng tăng dần theo timestamp và giữ một dòng cho mỗi mốc trong từng bảng. Model và bộ chấm có thể phát triển song song từ ba bảng giả lập của #1.

| Bảng mẫu | Cột và cách dùng |
|---|---|
| [`features.csv`](../examples/features.csv) | `timestamp` và 35 đặc trưng theo thứ tự đã ghi. Chỉ chứa các mốc hợp lệ |
| [`scores.csv`](../examples/scores.csv) | `timestamp, score`. Một score hữu hạn cho mỗi mốc hợp lệ, điểm cao hơn thể hiện mẫu bất thường hơn |
| [`timeline.csv`](../examples/timeline.csv) | `timestamp, split, is_valid, label, event_id`. `is_valid` và `label` dùng `0/1`. `event_id` có giá trị ở các mốc thuộc sự cố, kể cả khi mốc đó thiếu dữ liệu để chấm. |

Ví dụ có chín mốc phút giả lập trên timeline. Mốc `10:09` có nhãn sự cố nhưng thiếu dữ liệu để chấm, nên chỉ xuất hiện trong timeline. Ghép bảng score với timeline theo `timestamp` và tính metric theo phút trên các mốc hợp lệ.

| Đầu ra | Quy ước |
|---|---|
| Bảng đặc trưng và timeline | Cùng schema và thứ tự cột với các bảng mẫu ở trên |
| `calibration_scores.csv` và `validation_scores.csv` | Mỗi detector xuất hai cột `timestamp, score`. Mỗi mốc hợp lệ xuất hiện đúng một lần. Score hữu hạn và càng cao thì mẫu càng bất thường. Hai bảng dùng cùng một model đã fit và cùng bộ tiền xử lý. |
| Model có thể nạp lại | Nơi lấy model và bộ tiền xử lý đi kèm, cấu hình, seed nếu có, phiên bản thư viện, và lệnh nạp model để chấm bảng feature mới |
| `test_scores.csv` | Long tạo cho từng detector ở #9 sau khi khóa model, bộ tiền xử lý, ngưỡng và quy tắc cảnh báo |

- **Linh** phụ trách audit, bảng feature và MAD. [#2](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/2) · [#3](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/3) · [#4](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/4)
- **Khải** phụ trách Isolation Forest và hình minh họa timeline. [#5](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/5) · [#11](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/11)
- **Long** phụ trách ECOD, bộ chấm và lượt chạy test của #9. [#6](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/6) · [#8](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/8) · [#9](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/9)
- **Hiếu** phụ trách giao thức, Autoencoder, chốt cấu hình validation và tái lập. [#1](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/1) · [#7](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/7) · [#9](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/9) · [#12](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/12)

Công thức tham khảo và các quyết định của từng mô hình nằm trong [danh mục bài báo](../papers/README.md).

## Hiệu chỉnh và đánh giá

1. **Tính ngưỡng.** Bộ chấm nhận bảng score, timeline nhãn và ngưỡng. Trong #9, áp dụng cùng một quy tắc phân vị trên bảng score hiệu chỉnh của từng detector để lấy ngưỡng số riêng. Q99 là một phương án để nhóm chốt ở #9. Cảnh báo khi `score > threshold`. Gộp các phút cảnh báo liên tiếp thành một đợt. Một phút mất dữ liệu hoặc có score dưới hay bằng ngưỡng sẽ ngắt đợt.
2. **Chấm validation.** So sánh bốn detector trên cùng mốc hợp lệ. Báo AP từ score liên tục và precision, recall, F1 tại ngưỡng. Sự cố được phát hiện nếu có một phút cảnh báo hợp lệ trong khoảng báo cáo. Đo độ trễ từ đầu khoảng báo cáo đến phút cảnh báo đầu tiên trong khoảng. Chia số đợt nằm hoàn toàn ngoài mọi khoảng sự cố cho số phút hợp lệ quy đổi ra ngày.
3. **Khóa cấu hình.** Lưu bộ feature, phiên bản mã, model đã fit, bộ tiền xử lý, lệnh chấm, ngưỡng số và quy tắc cảnh báo.
4. **Chấm test.** Nạp đúng bộ đã khóa để tạo score. Báo bảng chung, timeline, độ phủ E04 và kết quả phát hiện trên một sự cố được báo cáo. Số đợt ngoài khoảng báo cáo đo gánh nặng cảnh báo theo dữ liệu đối chiếu hiện có.

Với bảng mẫu và ngưỡng `0.80`, các phút `10:06`, `10:08`, `10:10` và `10:11` phát cảnh báo. Kỳ vọng `TP=3`, `FP=1`, `FN=1`, `TN=3`, `AP=11/12`, và precision, recall, F1 đều bằng `0.75`. Sự cố được phát hiện sau **1 phút**. Có **ba đợt cảnh báo**, trong đó một đợt nằm ngoài khoảng sự cố.

[Bộ chấm](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/8) · [Benchmark](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/9)

## Quyết định cần chốt

| Quyết định | Nơi xác nhận |
|---|---|
| Số mẫu tối thiểu và điều kiện loại cửa sổ qua gap | [#3](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/3) sau audit [#2](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/2) |
| Biến thể, công thức và cấu hình mỗi detector | [#4](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/4) · [#5](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/5) · [#6](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/6) · [#7](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/7) |
| Quy tắc phân vị và cấu hình khóa cho test | [#9](https://github.com/DrGamingScience/metropt3-compressor-monitoring/issues/9) |
