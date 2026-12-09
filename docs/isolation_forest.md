# Isolation Forest

Issue #5 dùng bảng 35 đặc trưng và timeline của #3 (PR #15). Mô hình là
`IsolationForest` của scikit-learn với một cấu hình và seed cố định, fit trên
tập train tham chiếu và bàn giao score cho #9.

## Cấu hình

Thuật toán theo Liu, Ting và Zhou (2008), *Isolation Forest*
([DOI](https://doi.org/10.1109/ICDM.2008.17)). Mỗi cây được dựng trên một mẫu
con ngẫu nhiên, chọn ngẫu nhiên một đặc trưng và một ngưỡng tách nằm đều trong
`[min, max]` của đặc trưng đó tại nút. Điểm càng bị cô lập sớm (đường đi ngắn)
thì càng bất thường.

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| `n_estimators` | `100` | t = 100 theo khuyến nghị của bài báo |
| `max_samples` | `256` | ψ = 256 theo khuyến nghị của bài báo |
| `max_features` | `1.0` | mỗi cây thấy đủ 35 đặc trưng |
| `bootstrap` | `False` | lấy mẫu con không hoàn lại |
| `contamination` | `"auto"` | chỉ ảnh hưởng `predict()`, dự án không dùng |
| `random_state` | `42` | seed cố định |

- **Score**: `-IsolationForest.score_samples(X)`. `score_samples` trả về số đối
  của điểm bất thường trong bài báo, nên score bàn giao là
  $s(x, n) = 2^{-E[h(x)] / c(n)} \in (0, 1]$, càng cao càng bất thường.
  Ngưỡng do #9 lấy từ `calibration_scores.csv`.
- **Tiền xử lý**: không dùng. Ngưỡng tách được chọn đều trong khoảng giá trị
  của từng đặc trưng, nên phép co giãn tuyến tính trên từng cột không đổi cây
  và không đổi score.
- **Tập train tham chiếu**: `split=train`, `is_valid=1`, `label=0`, và cửa sổ
  `[t-5min, t)` không chạm E01/E02, tính cả hai đầu mút sự cố. Dùng chung hàm
  `src.features.get_reference_train_mask`.
- **Kiểm tra giao thức**: nếu `feature_summary.json` nằm cạnh bảng feature,
  CLI yêu cầu cửa sổ 5 phút và bước trượt 1 phút, nếu không thì dừng trước khi
  fit. Nếu `train_reference_features.csv` nằm cạnh bảng feature, `fit` đối chiếu
  từng timestamp của tập tham chiếu với file này và dừng khi lệch.

## Chạy

Cài Python 3.13 và `requirements.txt` theo README, rồi chạy từ thư mục gốc:

```bash
.venv/bin/python scripts/download_data.py --skip-download
.venv/bin/python scripts/build_features.py --report-path data/processed/feature-table-report.md
.venv/bin/python -m src.isolation_forest fit --features data/processed/features.csv --timeline data/processed/timeline.csv --model-dir artifacts/isolation_forest
.venv/bin/python -m src.isolation_forest export --features data/processed/features.csv --timeline data/processed/timeline.csv --model-dir artifacts/isolation_forest --out-dir outputs/isolation_forest
.venv/bin/python -m src.isolation_forest score --features examples/features.csv --model-dir artifacts/isolation_forest --out outputs/isolation_forest/example_scores.csv
```

Sau khi #9 khóa cấu hình và ngưỡng, Long chấm tập `test` bằng đúng artifact đã
bàn giao:

```bash
.venv/bin/python -m src.isolation_forest score --features data/processed/test_features.csv --model-dir artifacts/isolation_forest --out outputs/isolation_forest/test_scores.csv
```

`export` ghi một dòng cho mỗi mốc hợp lệ của `calibration` và `validation`
theo thứ tự tăng dần; tập rỗng tạo CSV chỉ có tiêu đề. `score` chấm mọi dòng
của bảng feature đầu vào.

## Artifact

`artifacts/isolation_forest/config.json` trỏ đến `model-<id>.joblib`. Config
ghi tham số, seed, thứ tự 35 cột, độ dài cửa sổ, chiều score, phiên bản thư
viện, git commit, SHA256 của model và các file đầu vào, số dòng và khoảng thời
gian train, và lệnh chấm. Config được ghi sau cùng bằng thay thế atomic.

`load` kiểm tra detector, phiên bản định dạng, schema cột, độ dài cửa sổ và
SHA256 của model trước khi nạp, và cảnh báo khi phiên bản scikit-learn khác bản
đã fit. File `.joblib` là pickle: chỉ nạp file có checksum khớp `config.json`
từ release bàn giao.

## Kết quả bàn giao ngày 2026-12-06

Gói bàn giao nằm trong pre-release
[`isolation-forest-issue-5-v1`](https://github.com/DrGamingScience/metropt3-compressor-monitoring/releases/tag/isolation-forest-issue-5-v1).
Tải `isolation-forest-issue-5-v1.zip` và file `.sha256` đi kèm, chạy
`sha256sum -c isolation-forest-issue-5-v1.zip.sha256`, rồi giải nén tại gốc
repo. ZIP gồm 8 file: `artifacts/isolation_forest/config.json`,
`artifacts/isolation_forest/model-67ab8c6593c24668a987b16ddd5486e3.joblib`,
và `calibration_scores.csv`, `validation_scores.csv`, `example_scores.csv`,
`validation_eval_q99.json`, `verification.json`, `environment.txt` trong
`outputs/isolation_forest/`.

- **Git commit huấn luyện**: `d9f80f534b2a03bc5034d2a83eb8c34263bbf9f2`
- **Môi trường**: Python `3.13.18`, scikit-learn `1.7.2`, NumPy `2.3.5`, pandas `2.3.3`, joblib `1.5.2`
- **Tập train tham chiếu**: `140,362` dòng, `2020-02-01T00:05:00` → `2020-05-31T23:51:00`, khớp từng timestamp với `train_reference_features.csv`
- **Thời gian**: fit khoảng 13 giây, export khoảng 11 giây trên CPU

| Tập | Dòng hợp lệ / phút timeline | Khoảng thời gian | min | median | q99 | max |
|---|---|---|---:|---:|---:|---:|
| `calibration` | 5,005 / 5,760 | `2020-06-01T00:36:00` → `2020-06-04T23:59:00` | 0.3541 | 0.4132 | 0.6273 | 0.6986 |
| `validation` | 31,542 / 37,440 | `2020-06-05T00:05:00` → `2020-06-30T23:59:00` | 0.3542 | 0.4790 | 0.6462 | 0.7398 |

Tập `test` không được chấm hay đánh giá trong #5.

### Checksum SHA256

| File | SHA256 |
|---|---|
| `isolation-forest-issue-5-v1.zip` | `ef09f8197180686b1abda3bbe3cd8e7e95c257975519fa1c1d8087ebed90b503` |
| `artifacts/isolation_forest/config.json` | `9d058cdc8886f16a8b650d4542dca95c5c653978a20739c81829a5f98606ce52` |
| `artifacts/isolation_forest/model-67ab8c6593c24668a987b16ddd5486e3.joblib` | `6a2d08827e6d1fb5b1c6a3c6e4e65d27572498a84c3588f8234b25196116ff85` |
| `outputs/isolation_forest/calibration_scores.csv` | `aa2caf722d520ead85cea330032c13011c6f7a76cfbd0ce60a0339b820fcdcf3` |
| `outputs/isolation_forest/validation_scores.csv` | `56dfd06c5bc453ce72f1035ef6ede598d12b9590c64c81db1dffbb3e66bf3fdc` |
| `outputs/isolation_forest/example_scores.csv` | `a24090b969e96d66dbe0a05bc3bd15b3f78d2bbecd157561fb64d0ae66edff5d` |
| `data/processed/features.csv` | `b2ffa27a97e74f3115ed546f00aa86b7ee432e395e3f31ef6a98ceb0f06e1c0d` |
| `data/processed/timeline.csv` | `a8230e0d8a953d2b47dcddb131820f7e42f6f3bfa2782885c93141781b00654a` |
| `data/processed/train_reference_features.csv` | `acaad52ab7d9a4104b473a6f25b377a28f2f2f7cf798cac20b9dd7c472457d28` |

### Kiểm chứng

- **Khớp bộ chấm**: `src.evaluate.align_split` nhận cả hai bảng. Mỗi mốc hợp
  lệ trên timeline có đúng một score hữu hạn, theo thứ tự tăng dần.
- **Tái lập từng byte**: fit lại từ đầu vào thư mục mới rồi export, và export
  hai lần từ cùng artifact, đều cho `calibration_scores.csv` và
  `validation_scores.csv` có SHA256 giống bảng trên.
- **Đánh giá tham khảo trên `validation` ở phân vị `q=0.99`**
  (`validation_eval_q99.json`). Chỉ để kiểm tra đường ống, chưa phải ngưỡng
  khóa của #9:
  - Ngưỡng từ `calibration`: `0.627327`
  - Theo phút: `TP=1,472`, `FP=134`, `FN=1,389`, `TN=28,547`; `AP=0.8700`,
    `Precision=0.9166`, `Recall=0.5145`, `F1=0.6591`
  - Phát hiện `1/1` sự cố: `E03` có cảnh báo đầu tiên lúc
    `2020-06-05T10:00:00`, độ trễ `0` phút
  - `159` đợt cảnh báo, trong đó `20` đợt ngoài sự cố trên `21.9042` ngày
    hợp lệ (`0.9131` đợt/ngày)
