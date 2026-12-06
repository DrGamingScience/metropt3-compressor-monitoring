# Báo cáo ba thí nghiệm tuning độc lập

## Phạm vi chung

Ba branch xuất phát từ `3f261ca`, chỉ thay đổi một nhóm yếu tố mỗi lần.
Validation là `[2020-06-05, 2020-06-22)`: 21.078 mốc hợp lệ, 14,6375 ngày
hợp lệ, toàn bộ E03 (2.861 phút hợp lệ trên 3.151 phút timeline).
Calibration giữ 5.005 mốc; train/features/scaler đầu vào giữ nguyên.
Không tạo score hoặc metric test. Đoạn analog đứng giá trị ngày 12/06 vẫn
được giữ; chưa áp dụng quy tắc chất lượng dữ liệu mới.

Các ngân sách 1/5/10 đợt ngoài sự cố/ngày hợp lệ chỉ là tình huống tham khảo,
chưa phải yêu cầu vận hành đã thống nhất. Số đợt ngoài sự cố được đo theo nhãn
báo cáo bảo trì hiện có, không khẳng định mọi cảnh báo đó đều là lỗi detector.

## So sánh AP của cả ba branch

AP dưới đây tính từ score liên tục trên cùng 21.078 phút validation hợp lệ.
AP không phụ thuộc phân vị cảnh báo; không dùng quyết định cảnh báo nhị phân
để thay thế score khi tính AP.

| Branch | Score/model được đối chiếu | AP | Số seed |
|---|---|---:|---:|
| `experiment/tune-alerts` | Model và raw mean gốc; chỉ đổi ngưỡng/quy tắc cảnh báo | **0,763512** (không đổi qua 35 cấu hình) | 1 (42) |
| `experiment/tune-score` | Raw mean vẫn tốt nhất trong 7 cách tính score | **0,763512**; biến đổi tốt nhất là tail mean: **0,693503** | 1 (42) |
| `experiment/tune-autoencoder` | Latent 4, weight decay 0,0001 | **0,889943 +/- 0,012802** | 3 (42, 7, 123) |

Nhánh cảnh báo cải thiện precision/recall/F1 nhưng không đổi thứ tự score nên
AP giữ nguyên. Nhánh score chưa tìm được biến đổi tốt hơn raw mean. Nhánh
mạng thay đổi score do model khác; AP theo từng seed lần lượt là 0,902348,
0,872321 và 0,895159. Giá trị trung bình ba seed không phải một model ensemble
và chưa chứng minh ưu thế thống kê so với baseline chỉ chạy seed 42.

## 1. Ngưỡng và cảnh báo: có cải thiện trên validation

Branch `experiment/tune-alerts`. 35 cấu hình = 7 phân vị × 5 quy tắc.
Giữ model/score gốc. Quy tắc m/k chỉ dùng k phút hợp lệ liên tiếp trong quá
khứ và hiện tại, yêu cầu ít nhất m phút vượt ngưỡng và phút hiện tại cũng
vượt ngưỡng. Ngắt lịch sử khi mất dữ liệu; không nhìn trước tương lai.

| Cấu hình | AP score gốc | Precision | Recall | F1 | Trễ E03 (phút) | Đợt ngoài sự cố/ngày |
|---|---:|---:|---:|---:|---:|---:|
| Baseline Q95, 1/1 | 0,763512 | 0,7678 | 0,7511 | 0,7594 | 0 | 26,7122 |
| F1 lớn nhất: Q90, 5/10 | 0,763512 | 0,9293 | 0,9927 | 0,9599 | 0 | 5,6704 |
| Ngân sách ≤5: Q92,5, 5/10 | 0,763512 | 0,9484 | 0,9630 | 0,9556 | 0 | 2,9377 |
| Ngân sách ≤1: Q97,5, 3/5 | 0,763512 | 0,8980 | 0,2768 | 0,4232 | 0 | 0,4782 |

AP từ score liên tục giữ nguyên **0,763512**; cải thiện là ở quyết định cảnh
báo. Độ trễ bằng 0 tại một số cấu hình do trước E03 đã có các phút vượt
ngưỡng hợp lệ trong cửa sổ lịch sử; không phải bỏ qua warmup hoặc dùng nhãn.
Mỗi lần bắt đầu/gap phải đủ k phút liên tiếp mới có thể cảnh báo.

## 2. Cách tính score: các biến đổi thử thêm chưa cải thiện

Branch `experiment/tune-score`. Giữ network/scaler. Chỉ fit thống kê sai số
trên 28.073 mốc holdout bình thường từ train; không fit trên calibration hoặc
validation. Thử raw mean, tỷ số so với Q95 holdout và empirical tail surprise,
với các phép gộp mean/top-two mean/max. Tổng cộng 7 score × 5 phân vị.

| Score | AP | F1 lớn nhất trong grid | Phân vị | Đợt ngoài sự cố/ngày |
|---|---:|---:|---|---:|
| Raw mean gốc | 0,7635 | 0,7800 | Q90 | 66,8147 |
| Biến đổi tốt nhất: empirical tail mean | 0,6935 | 0,7744 | Q90 | 66,7464 |

Cả sáu biến đổi đều giảm AP và F1 cao nhất so với raw mean trên cùng grid.
Không có lý do từ thí nghiệm này để thay raw mean. So sánh cùng Q90 quan trọng:
không lấy F1 của một score ở Q90 để tuyên bố tốt hơn baseline ở Q95.

## 3. Tham số mạng trên GPU: latent 4 là ứng viên tốt hơn trong bộ thử

Branch `experiment/tune-autoencoder`. Sweep latent 4/8/16 với weight decay
0/0,0001 ở seed 42, rồi lặp lại cả hai cấu hình có AP cao nhất ở seed 7 và
123. Tổng cộng 10 lượt đánh giá, 9 lượt fit mới trên RTX 5060 Ti, mất tổng
403,1 giây training; bộ baseline seed 42 được kiểm chứng và dùng lại.
Giữ float64, Adam lr 0,001, batch 256, max 200 epoch, early stopping như cũ.

| Cấu hình | AP seed 42 | AP seed 7 | AP seed 123 | AP trung bình +/- SD |
|---|---:|---:|---:|---:|
| Latent 4, decay 0,0001 | 0,9023 | 0,8723 | 0,8952 | **0,8899 +/- 0,0128** |
| Latent 4, decay 0 | 0,9172 | 0,9019 | 0,8230 | 0,8807 +/- 0,0413 |

SD là độ lệch chuẩn quần thể của ba lần chạy, không phải khoảng tin cậy.
Hai cấu hình latent 16 không cải thiện tại seed 42. Baseline latent 8/decay 0
chỉ có seed 42 (AP 0,7635); chưa lặp baseline qua ba seed, nên chưa kết luận
ưu thế thống kê trên phân bố seed hoặc ngoài sự cố E03.

Giữ cố định **Q97,5** cho latent 4/decay 0,0001 ở cả ba seed:

| Metric | Seed 42 | Seed 7 | Seed 123 | Trung bình +/- SD |
|---|---:|---:|---:|---:|
| AP score liên tục | 0,9023 | 0,8723 | 0,8952 | **0,8899 +/- 0,0128** |
| F1 | 0,9698 | 0,9628 | 0,9661 | **0,9662 +/- 0,0029** |
| Recall | 1,0000 | 1,0000 | 1,0000 | 1,0000 +/- 0,0000 |
| Trễ E03 (phút) | 0 | 0 | 0 | 0 |
| Đợt ngoài sự cố/ngày hợp lệ | 3,2109 | 5,1238 | 3,3476 | **3,8941 +/- 0,8713** |

Đây là so sánh cùng phân vị, không lấy một phân vị tốt nhất khác nhau cho
mỗi seed. Phân vị giữ cố định nhưng ngưỡng số của mỗi model vẫn lấy từ score
calibration riêng của model đó. Cả ba dùng cảnh báo từng phút nguyên gốc,
chưa kết hợp persistence 5/10 của branch ngưỡng/cảnh báo.

## Khuyến nghị từ bộ thử

- Giữ raw mean MSE; các biến đổi score thử thêm chưa đem lại lợi ích.
- Giữ latent 4/decay 0,0001 và Q97,5 làm ứng viên cho bước xác nhận tiếp theo,
  với đầy đủ seed/artifact thay vì chọn riêng seed có F1 lớn nhất.
- Quy tắc 5/10 trên model gốc là hướng độc lập hữu ích: Q92,5 đạt F1 0,9556
  với 2,94 đợt ngoài sự cố/ngày và độ trễ 0 phút trên E03.
- Nếu chỉ chấp nhận tối đa 1 đợt/ngày, phải xem cả recall và độ trễ, không chỉ
  một lần phát hiện sự cố. Chưa có ngân sách vận hành cuối cùng được thống nhất.

## Branch và tài liệu tái lập

| Branch | Worktree | Tài liệu |
|---|---|---|
| `experiment/tune-alerts` (`4602fa6`) | `outputs/tuning_worktrees/alerts` | [Báo cáo ngưỡng/cảnh báo](../outputs/tuning_worktrees/alerts/docs/tuning-alerts.md) |
| `experiment/tune-score` (`4f500f2`) | `outputs/tuning_worktrees/scoring` | [Báo cáo cách tính score](../outputs/tuning_worktrees/scoring/docs/tuning-score.md) |
| `experiment/tune-autoencoder` (`ff3be47`) | `outputs/tuning_worktrees/model` | [Báo cáo tham số mạng](../outputs/tuning_worktrees/model/docs/tuning-autoencoder.md) |

Mỗi tài liệu nằm trong branch/worktree của nó. Branch `experiment/tuning-summary`
chỉ chứa kế hoạch và báo cáo tổng hợp, không gộp mã của ba thí nghiệm.

Snapshot tổng hợp: [tuning-summary.json](experiments/tuning-summary.json), gồm
hash của từng snapshot nguồn, commit branch, metric và số liệu theo seed.
Đã đối chiếu cùng vector 21.078 timestamp hợp lệ giữa cả ba thí nghiệm.

Các liên kết worktree/output là đường dẫn cục bộ trong checkout này. Dữ liệu
chi tiết: [35 cấu hình cảnh báo](../outputs/tuning_worktrees/alerts/outputs/alert_tuning_gpu_20261205/alert_tuning.json),
[calibration score đã chọn](../outputs/tuning_worktrees/scoring/outputs/tune-score/selected_calibration_scores.csv),
[validation score đã chọn](../outputs/tuning_worktrees/scoring/outputs/tune-score/selected_validation_scores.csv),
[toàn bộ lượt mạng và artifact provenance](../outputs/tuning_worktrees/model/outputs/model_tuning/sweep/results.json).
[Biểu đồ tổng hợp](../outputs/independent_tuning_20261205/comparison.png).

## Kiểm chứng

| Branch | Full suite |
|---|---:|
| Ngưỡng/cảnh báo | 136 passed |
| Cách tính score | 134 passed |
| Tham số Autoencoder, CUDA | 129 passed |
| Tham số Autoencoder, CPU | 128 passed, 1 CUDA-only test skipped |

Cả mười artifact mạng được nạp lại bằng bản PyTorch CPU: 365.470 score
calibration/validation khớp chính xác với score đã xuất. Các branch giữ độc
lập và lưu cục bộ; chưa merge, push hoặc chấm test.

Sau review, branch mạng sửa đường gọi trực tiếp `fit(device='cuda:0')` rồi
`score()`: tensor inference chạy trên cùng thiết bị với weights, đầu ra được
chuyển về CPU cho NumPy. Kiểm thử hồi quy chạy thật trên CUDA; score của các
artifact cũ vẫn khớp. Snapshot thí nghiệm giữ nguồn tại `0a5d34e`; bản sửa
inference nằm ở `ff3be47`, không thay dữ liệu, training hoặc metric đã đo.

Các góp ý nhỏ còn để cải tiến: thêm ca test current-score dưới ngưỡng riêng,
guard chống inference thừa trên test trong kiểm thử score tuning, xuất artifact
atomic khi chạy lại bị ngắt, và đưa phép tổng hợp theo phân vị vào runner mạng.
Các kiểm tra đọc lại xác nhận artifact và số liệu đang lưu nhất quán.
Review độc lập từng branch và review tổng hợp chấp thuận bàn giao thí nghiệm
cục bộ; không còn lỗi Critical/Important. Các góp ý nhỏ bên trên được ghi lại,
chưa dùng kết quả này để chốt cấu hình test.

## Giới hạn và cách dùng kết quả

Đây là lựa chọn/thăm dò trên một sự cố validation, chưa phải kết quả test.
Các mức F1/AP cao không chứng minh độ tổng quát. Giảm cảnh báo bằng persistence
có thể bỏ sót bất thường ngắn hoặc tăng độ trễ khi triển khai.
Ba thí nghiệm độc lập; chưa có bằng chứng cho hiệu quả của việc ghép model mới
với quy tắc cảnh báo tốt nhất. Chưa khóa cấu hình hoặc ngưỡng cho test.

Mỗi branch có script, test, tài liệu và snapshot riêng; các model/log/score lớn
nằm trong output/artifact được Git bỏ qua và giữ ở worktree tương ứng.
