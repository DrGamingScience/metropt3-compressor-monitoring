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
| `random_state` | `42` | seed cố định; đổi bằng `fit --seed N` (#24 chạy `42`, `7`, `123`) |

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

## Bàn giao giao thức 2-Fold Expanding-Window (#24, 2026-12-11)

Refit và export Isolation Forest trên bảng feature/timeline 2-fold của #22
(PR #25). Thuật toán và tham số giữ nguyên như bảng cấu hình ở trên. Thay đổi
duy nhất trong mã là thêm tùy chọn `fit --seed`, mặc định `42` nên lệnh cũ cho
kết quả như trước. Theo #24:

- Fold 1 chạy đúng 3 seed `42`, `7`, `123`.
- Fold 2 refit một lần bằng seed `42`, chốt trước, không chọn theo kết quả.
- Fold 2 `test` **chưa** được chấm. Việc chấm chờ #9 khóa `(q, m/k)` trên Fold 1.

### Lệnh tái lập

```bash
.venv/bin/python scripts/build_features.py --protocol all-folds
for s in 42 7 123; do
  .venv/bin/python -m src.isolation_forest fit --features data/processed/fold1/features.csv --timeline data/processed/fold1/timeline.csv --model-dir artifacts/isolation_forest/fold1/seed$s --seed $s
  .venv/bin/python -m src.isolation_forest export --features data/processed/fold1/features.csv --timeline data/processed/fold1/timeline.csv --model-dir artifacts/isolation_forest/fold1/seed$s --out-dir outputs/isolation_forest/fold1/seed$s
done
.venv/bin/python -m src.isolation_forest fit --features data/processed/fold2/features.csv --timeline data/processed/fold2/timeline.csv --model-dir artifacts/isolation_forest/fold2/seed42 --seed 42
.venv/bin/python -m src.isolation_forest export --features data/processed/fold2/features.csv --timeline data/processed/fold2/timeline.csv --model-dir artifacts/isolation_forest/fold2/seed42 --out-dir outputs/isolation_forest/fold2/seed42
```

Sau khi #9 khóa cấu hình, Long chấm Fold 2 `test` bằng đúng artifact đã bàn giao
(`score` chấm mọi dòng của bảng feature; lọc theo `split=test` trên timeline):

```bash
.venv/bin/python -m src.isolation_forest score --features data/processed/fold2/features.csv --model-dir artifacts/isolation_forest/fold2/seed42 --out outputs/isolation_forest/fold2/seed42/all_scores.csv
```

- **Git commit huấn luyện**: `a707f76a97cf0fcd3ad1b6ff438ce565d7851f2a` (thêm `--seed`, trên nền `main` `abffb5d` sau #25)
- **Môi trường**: Python `3.13.18`, scikit-learn `1.7.2`, NumPy `2.3.5`, pandas `2.3.3`, joblib `1.5.2` (đủ danh sách trong `issue-24-environment.txt`)
- **Đầu vào**: 6 file `data/processed/fold{1,2}/{features,timeline,train_reference_features}.csv` có SHA256 khớp bảng ở `docs/feature-table.md`
- **Thời gian**: mỗi lần fit 4–7 giây, export 4–7 giây trên CPU

| Fold | Train tham chiếu | Khoảng thời gian | Khớp `train_reference_features.csv` |
|---|---:|---|---|
| Fold 1 | 73,482 | `2020-02-01T00:05:00` → `2020-03-31T23:59:00` | có, từng timestamp |
| Fold 2 | 118,854 | `2020-02-01T00:05:00` → `2020-05-14T23:47:00` | có, từng timestamp |

| Bảng score | Dòng | min | median | q95 | q99 | max |
|---|---:|---:|---:|---:|---:|---:|
| Fold 1 seed 42 `calibration` | 15,533 | 0.3560 | 0.4154 | 0.6153 | 0.6316 | 0.7241 |
| Fold 1 seed 42 `validation` | 48,487 | 0.3546 | 0.4314 | 0.6343 | 0.6597 | 0.7260 |
| Fold 1 seed 7 `calibration` | 15,533 | 0.3536 | 0.4110 | 0.6087 | 0.6241 | 0.7150 |
| Fold 1 seed 7 `validation` | 48,487 | 0.3527 | 0.4286 | 0.6249 | 0.6428 | 0.7268 |
| Fold 1 seed 123 `calibration` | 15,533 | 0.3542 | 0.4101 | 0.6304 | 0.6433 | 0.6995 |
| Fold 1 seed 123 `validation` | 48,487 | 0.3531 | 0.4285 | 0.6429 | 0.6611 | 0.7133 |
| Fold 2 seed 42 `calibration` | 13,378 | 0.3525 | 0.4897 | 0.6509 | 0.6659 | 0.7319 |

Lệnh `export` trên Fold 2 tạo thêm `validation_scores.csv` 0 dòng vì Fold 2
không có tập `validation`. File rỗng này không có trong gói ZIP.

### Kiểm chứng trên Fold 1 `validation`

Chạy bằng evaluator của #23 (PR #26). Đây chỉ là kiểm tra đường ống. Việc chọn
`(q, m/k)` vẫn thuộc về #9.

| Seed | AP | `q=0.99`, `1/1`: F1 | FA/ngày | Delay `E01` / `E02` | Cấu hình `BEST` của `--grid` |
|---|---:|---:|---:|---|---|
| 42 | 0.2391 | 0.1301 | 3.92 | 27 / 21 phút | `q=0.95`, `5/10`: F1 `0.5432`, `1.69` FA/ngày |
| 7 | 0.2264 | 0.1006 | 7.54 | 27 / 23 phút | `q=0.95`, `5/10`: F1 `0.4908`, `2.35` FA/ngày |
| 123 | 0.2503 | 0.1056 | 4.01 | 27 / 21 phút | `q=0.95`, `5/10`: F1 `0.5115`, `1.37` FA/ngày |

- **Kết quả nhất quán giữa 3 seed:** đều phát hiện `2/2` sự cố ở `q=0.99`, và cả
  3 seed đều chọn cùng một cấu hình `BEST` trong lưới mặc định (budget `≤ 5`
  FA/ngày, đủ `2/2`).
- **Ngưỡng ở đuôi phân bố nhạy với seed:** ở `q=0.99`, `1/1`, seed 7 có `7.54`
  FA/ngày, gần gấp đôi hai seed còn lại. #9 nên báo cáo theo cả 3 seed.
- **Không so được với #5:** AP thấp hơn bản #5 (`0.87`) vì Fold 1 chấm `E01` +
  `E02`, còn #5 chấm `E03`. Hai kết quả dùng tập sự cố khác nhau.
- **Tái lập từng byte:**
  - Fit lại seed 123 từ đầu vào một thư mục mới rồi export: cho
    `calibration_scores.csv` và `validation_scores.csv` có SHA256 giống bảng dưới.
  - Export hai lần từ cùng artifact: cũng cho SHA256 giống bảng dưới.
- **Mỗi seed có tệp kết quả riêng:** `validation_eval_q99.json` (báo cáo
  `q=0.99`, `1/1`) và `validation_grid.csv` (12 cấu hình của lưới), tạo bằng:

```bash
O=outputs/isolation_forest/fold1/seed42
.venv/bin/python -m src.evaluate --scores $O/validation_scores.csv --calibration-scores $O/calibration_scores.csv --timeline data/processed/fold1/timeline.csv --split validation --quantile 0.99 --out $O/validation_eval_q99.json
.venv/bin/python -m src.evaluate --scores $O/validation_scores.csv --calibration-scores $O/calibration_scores.csv --timeline data/processed/fold1/timeline.csv --split validation --grid --out $O/validation_grid.csv
```

### Gói bàn giao và checksum SHA256

Pre-release
[`isolation-forest-issue-24-2fold-v1`](https://github.com/DrGamingScience/metropt3-compressor-monitoring/releases/tag/isolation-forest-issue-24-2fold-v1).
Tải `isolation-forest-issue-24-2fold-v1.zip` cùng file `.sha256` đi kèm và chạy
`sha256sum -c isolation-forest-issue-24-2fold-v1.zip.sha256`. Sau đó giải nén
tại gốc repo: ZIP gồm 22 file theo đường dẫn tương đối.

| File | SHA256 |
|---|---|
| `isolation-forest-issue-24-2fold-v1.zip` (3,718,429 bytes) | `b8880db2a12f18a18bde1b4626c49f0ed815aa1511a0b822e1d5f9998c242b2d` |
| `artifacts/isolation_forest/fold1/seed123/config.json` | `f79e72bba01e90d07a52a314886ba016b37d0ef4f00f90420be8627a29862465` |
| `artifacts/isolation_forest/fold1/seed123/model-22e701e7b9ba4630b6203f9d3046f20a.joblib` | `bb97e97218f0d5d6c26e05a41f089a595d6421300dba339cbc2dd137cda0d538` |
| `artifacts/isolation_forest/fold1/seed42/config.json` | `01669555d32b2b52dffa48d9ca17181eaca58309d787a0fec388b6b66fac56bd` |
| `artifacts/isolation_forest/fold1/seed42/model-831a8a1c355a49fc9b1e90a3f5ea23ee.joblib` | `3a5a3c7ef9ac86aa7052e5f11646f0b8c5657ab2a916815c13f7a4f5e8ad2a7b` |
| `artifacts/isolation_forest/fold1/seed7/config.json` | `24028c6da3fcf9cca58b982e0f2d58d4ec1d82b2a8057ea21de57bc0c636aef5` |
| `artifacts/isolation_forest/fold1/seed7/model-2ea730b317df4e9698ece6eb309c942d.joblib` | `2d14b659ce4ed5ee20d777597ec454d14658a0ef3d36e51bda1e042f792b5b64` |
| `artifacts/isolation_forest/fold2/seed42/config.json` | `7da25094886652e79f4f9a4b3b3cd2f1a5c0d6baf8396a0bdd18a205f533cb8e` |
| `artifacts/isolation_forest/fold2/seed42/model-9b2959317f3a44ff86d2a4c23b2d4925.joblib` | `e86ea4aeed03841d6c028a4c393536da4ce09e973a06b3e50a0b8dd795e3d012` |
| `outputs/isolation_forest/fold1/seed123/calibration_scores.csv` | `59740729379af0593271a158b26690ddc856b1cd0ba7d00658ba13214d5f0955` |
| `outputs/isolation_forest/fold1/seed123/validation_eval_q99.json` | `229ff1b27fb663dd55532a86303f1c1aa6c06e9ee70108687246bb95718c5c1f` |
| `outputs/isolation_forest/fold1/seed123/validation_grid.csv` | `49abaca3b89ee7bfda486f673063ff8a3552828d4a2dd5e285b28a4259dafa7d` |
| `outputs/isolation_forest/fold1/seed123/validation_scores.csv` | `dc914cb12e86159f1f83858a4d5e6443db8b0eb5818bca360baac69f5fe9354a` |
| `outputs/isolation_forest/fold1/seed42/calibration_scores.csv` | `902d07390c59c2bc8b46234d3e60be35a647f782db65c18debf647f23fa98468` |
| `outputs/isolation_forest/fold1/seed42/validation_eval_q99.json` | `a7bdf930d3deb999991ab219ce037525030e5eaf66152d282942463a6d273cf1` |
| `outputs/isolation_forest/fold1/seed42/validation_grid.csv` | `042755a428b7db34aa83f4b1e802fe194591014b7552dd2134c9f1b71a5eb5d2` |
| `outputs/isolation_forest/fold1/seed42/validation_scores.csv` | `a7044e6d55c861dac198aec8e0047c423d3ab69d287a20bf120eaeda1399a560` |
| `outputs/isolation_forest/fold1/seed7/calibration_scores.csv` | `2d9bd95cd0cd47e4a905d9a086e35a575c999b40edf637a7457b82cb0faff930` |
| `outputs/isolation_forest/fold1/seed7/validation_eval_q99.json` | `f02d23cee9bf8266387e891460a7c46dd8c5bf4c3670f83bba9414f9935782da` |
| `outputs/isolation_forest/fold1/seed7/validation_grid.csv` | `7501ae68f110140f50bf9941a33b638ad03d79f86bc66fbc6819d067e4e00eab` |
| `outputs/isolation_forest/fold1/seed7/validation_scores.csv` | `d167a0ec703bda6336c062653a39230427a3aac27eb6d71e77e84c3e44cb3682` |
| `outputs/isolation_forest/fold2/seed42/calibration_scores.csv` | `5f92346560fd013f21b52bf64c6c5e497e56651b9bbe93ff1c64d83a83b0e2c9` |
| `outputs/isolation_forest/issue-24-environment.txt` | `5a6408cb046282e334778f8ca35b83d98d201af98da8ddc84a794ef30b2c6b05` |
