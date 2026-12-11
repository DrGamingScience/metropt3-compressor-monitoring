# ECOD

Issue #6 dùng cùng bảng 35 đặc trưng và timeline của #3 đã merge qua PR #15.
Mô hình dùng ECOD với tập tham chiếu cố định từ `train` để giữ bất biến điểm
theo từng mốc và bàn giao cho #9.

## Cấu hình

Thuật toán dựa trên Li, Zhao, Hu, Botta, Ionescu và Chen (2022), *ECOD:
Unsupervised Outlier Detection Using Empirical Cumulative Distribution
Functions* ([DOI](https://doi.org/10.1109/TKDE.2022.3159580) ·
[arXiv v3](https://arxiv.org/abs/2201.00382v3)). Khác với phiên bản tính ECDF
trên từng batch truy vấn, bản triển khai trong `src/ecod.py` đóng băng phân
phối tham chiếu từ tập `train` lúc `fit` và chấm độc lập từng dòng ở `score`,
`export`, `explain` (một mốc cho đúng một score bất kể kích thước batch).

Chọn train tham chiếu bằng `split=train`, `is_valid=1`, `label=0`, và loại
cửa sổ `[t-5min,t)` giao E01/E02, tính cả hai đầu mút sự cố. CLI kiểm tra
`feature_summary.json` nằm cạnh CSV nếu có và yêu cầu cửa sổ 5 phút, stride
1 phút. Bảng CSV được cung cấp riêng phải tuân theo cùng giao thức này.

Giả sử ma trận train tham chiếu sau lọc là $X_{\text{ref}} \in \mathbb{R}^{N \times 35}$
(`float64`), được sắp xếp tăng dần theo từng cột để lưu thành `sorted_ref`.
Tại mỗi chiều đặc trưng $j \in \{1, \dots, 35\}$ của một điểm truy vấn $x \in \mathbb{R}^{35}$:

1. **ECDF hai đuôi (inclusive tie handling qua `np.searchsorted`)**:
   $$\hat{F}_{\text{left}, j}(x_j) = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}\!\left(x_{\text{ref}, i, j} \le x_j\right) = \frac{\operatorname{searchsorted}(\text{sorted\_ref}_{:, j},\, x_j,\, \text{side}=\text{"right"})}{N}$$
   $$\hat{F}_{\text{right}, j}(x_j) = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}\!\left(x_{\text{ref}, i, j} \ge x_j\right) = \frac{N - \operatorname{searchsorted}(\text{sorted\_ref}_{:, j},\, x_j,\, \text{side}=\text{"left"})}{N}$$
2. **Sàn xác suất $\varepsilon = \frac{1}{N+1}$ để tránh $-\ln(0)$**:
   $$L_j(x_j) = -\ln \max\!\left(\hat{F}_{\text{left}, j}(x_j),\, \varepsilon\right) + 0.0, \qquad R_j(x_j) = -\ln \max\!\left(\hat{F}_{\text{right}, j}(x_j),\, \varepsilon\right) + 0.0$$
   (cộng `0.0` để chuẩn hóa `-0.0` thành `+0.0` khi xác suất bằng 1). Với $N = 140\,362$, $\varepsilon = \frac{1}{140\,363} \approx 7.124384631277473 \times 10^{-6}$.
3. **Chọn nhánh theo độ lệch mẫu $\gamma_j$ trên tập tham chiếu (`ddof=1`)**:
   $$m_{3,j} = \frac{1}{N}\sum_{i=1}^{N}\left(x_{\text{ref},i,j} - \bar{x}_{\text{ref},j}\right)^3, \qquad s_j^2 = \frac{1}{N - 1}\sum_{i=1}^{N}\left(x_{\text{ref},i,j} - \bar{x}_{\text{ref},j}\right)^2$$
   $$\gamma_j = \begin{cases} 0 & \text{nếu cột hằng } (\operatorname{ptp} = 0 \text{ hoặc } s_j^2 \le 0) \\ \dfrac{m_{3,j}}{(s_j^2)^{3/2}} & \text{ngược lại} \end{cases}$$
   $$A_j(x_j) = \begin{cases} L_j(x_j) & \text{nếu } \gamma_j < 0 \\ R_j(x_j) & \text{nếu } \gamma_j \ge 0 \end{cases}$$
4. **Gộp ba nhánh và điểm bất thường cuối cùng**:
   $$O_{\text{left}}(x) = \sum_{j=1}^{35} L_j(x_j), \qquad O_{\text{right}}(x) = \sum_{j=1}^{35} R_j(x_j), \qquad O_{\text{auto}}(x) = \sum_{j=1}^{35} A_j(x_j)$$
   $$O(x) = \max\!\left\{O_{\text{left}}(x),\, O_{\text{right}}(x),\, O_{\text{auto}}(x)\right\}$$
   Điểm càng cao thì mẫu càng bất thường.
5. **Phân rã theo 7 cảm biến (`explain` / `sensor_contributions`)**: với mỗi
   dòng, chọn nhánh thắng cuộc (ưu tiên khi bằng nhau: `auto`, rồi `left`,
   rồi `right`) và cộng đóng góp của 5 thống kê (`mean`, `std`, `min`, `max`,
   `slope`) cho từng cảm biến trong 7 cảm biến tương tự (`TP2`, `TP3`, `H1`,
   `DV_pressure`, `Reservoirs`, `Oil_temperature`, `Motor_current`). Tổng 7 đóng
   góp cảm biến bằng chính xác $O(x)$.

- **Tiền xử lý (`preprocessing`)**: `none` (`"none (univariate ECDFs are invariant to strictly increasing feature transformations)"`). ECDF đơn biến chỉ phụ thuộc vào thứ tự hạng trong từng cột, nên mọi phép biến đổi đơn điệu tăng như chuẩn hóa tuyến tính (`StandardScaler`) hay dịch/chia tỷ lệ đều không làm thay đổi score.
- **Tính tất định (`seed = null`)**: không sử dụng bộ sinh số ngẫu nhiên (RNG); phép sắp xếp tham chiếu, tìm kiếm nhị phân `searchsorted`, tính độ lệch mẫu và phép cộng `float64` hoàn toàn tất định và lặp lại từng byte.

## Chạy

Cài Python 3.13 và `requirements.txt` theo README. Chạy từ thư mục gốc với môi
trường ảo đã kích hoạt:

```bash
.venv/bin/python scripts/download_data.py --skip-download
.venv/bin/python scripts/build_features.py --report-path data/processed/feature-table-report.md
.venv/bin/python -m src.ecod fit --features data/processed/features.csv --timeline data/processed/timeline.csv --model-dir artifacts/ecod
.venv/bin/python -m src.ecod export --features data/processed/features.csv --timeline data/processed/timeline.csv --model-dir artifacts/ecod --out-dir outputs/ecod
.venv/bin/python -m src.ecod score --features examples/features.csv --model-dir artifacts/ecod --out outputs/ecod/example_scores.csv
.venv/bin/python -m src.ecod explain --features examples/features.csv --model-dir artifacts/ecod --out outputs/ecod/example_sensor_scores.csv
```

Sau khi #9 khóa cấu hình và ngưỡng, Long chạy `score` trên tập `test` bằng
đúng artifact đã bàn giao:

```bash
.venv/bin/python -m src.ecod score --features data/processed/test_features.csv --model-dir artifacts/ecod --out outputs/ecod/test_scores.csv
```

`export` ghi một dòng cho mỗi timestamp hợp lệ (`is_valid=1`) của
`calibration` và `validation` theo thứ tự tăng dần; tập rỗng tạo CSV chỉ có
tiêu đề. `score` chấm mọi dòng của bảng feature đầu vào. `explain` xuất đóng
góp của 7 cảm biến cho dòng đầu tiên của bảng đầu vào để dùng trong demo #12.

Chạy bộ kiểm thử toàn repo:

```bash
.venv/bin/python -m pytest -v
```

## Artifact và bàn giao

`artifacts/ecod/config.json` trỏ đến `reference-47a158a36bbe4c22bfdf566fd2c180ad.npz`
chứa hai mảng `float64` là `sorted_ref` (`(140362, 35)`) và `skewness` (`(35,)`),
được nạp bằng `np.load(..., allow_pickle=False)` kèm kiểm tra SHA256. Config
lưu git commit huấn luyện, SHA256 đầu vào, tham số, phiên bản thư viện, khoảng
thời gian tham chiếu và lệnh chấm; việc ghi `config.json` thực hiện cuối cùng
bằng thay thế atomic. Các file `reference-*.npz` cũ trong cùng thư mục được
giữ lại khi fit lại.

Thông số lần fit chính thức trên dữ liệu MetroPT-3 thật:

- **Git commit mã huấn luyện**: `8adb59ae2d2fb1e0a14dc7ad572e045c58f3a58e`
- **Phiên bản thư viện**: Python `3.13.16`, NumPy `2.3.5`, pandas `2.3.3`, SciPy `1.16.3`, scikit-learn `1.7.2`
- **Tập train tham chiếu**: `140,362` dòng, từ `2020-02-01T00:05:00` đến `2020-05-31T23:51:00`
- **Các tập bàn giao cho #9**:
  - `calibration`: `5,005` dòng hợp lệ (trên `5,760` phút timeline), từ `2020-06-01T00:36:00` đến `2020-06-04T23:59:00`
  - `validation`: `31,542` dòng hợp lệ (trên `37,440` phút timeline), từ `2020-06-05T00:05:00` đến `2020-06-30T23:59:00`
  - Tập `test` (`2020-07-01` trở đi) **không** được chấm hay đánh giá trong #6.

## Kết quả bàn giao ngày 2026-12-02

Gói bàn giao cục bộ cho GitHub Release `ecod-issue-6-v1` (sẵn sàng tải lên từ PR/handoff của #6, không commit vào Git) được đóng gói tại:

- `outputs/ecod/ecod-issue-6-v1.zip` (`8,347,991` bytes)
- `outputs/ecod/ecod-issue-6-v1.zip.sha256`: `9150eaa1ff642d2a07c11f866bf303a69c2e5b3e5924cfd01a4f60b537c3f584`

Gói ZIP gồm 7 tệp theo đường dẫn tương đối từ gốc repo:
`artifacts/ecod/config.json`, `artifacts/ecod/reference-47a158a36bbe4c22bfdf566fd2c180ad.npz`,
`outputs/ecod/calibration_scores.csv`, `outputs/ecod/validation_scores.csv`,
`outputs/ecod/example_sensor_scores.csv`, `outputs/ecod/verification.json`, và
`outputs/ecod/environment.txt`. Khi giải nén tại gốc repo, kiểm tra checksum bằng
`sha256sum -c ecod-issue-6-v1.zip.sha256` trước khi giải nén.

### Checksum SHA256 đã xác minh (`outputs/ecod/verification.json`)

| Tệp | SHA256 |
|---|---|
| `artifacts/ecod/config.json` | `7e3298cc4b3cf4d9e678f12813644595b57c886a4d99f0f4986527efaf98e31d` |
| `artifacts/ecod/reference-47a158a36bbe4c22bfdf566fd2c180ad.npz` | `c7b63ea3a43c28427fe1b28937aef3cbfe6a461371ef7f70a4c38171b21a3dd2` |
| `outputs/ecod/calibration_scores.csv` | `21c2b350bc0ca95d3ee0b8f2b80b07f845751f11ebf964ed7d3fdf7ffaef2211` |
| `outputs/ecod/validation_scores.csv` | `7608c5fbb31f800d175fc34dc235ffc7adfda571c46d74724bf8884b15f56a9b` |
| `outputs/ecod/example_scores.csv` | `b1a87dd0ddff54284c42e678cce44d77b34d36d593cc6d1df135ab235ba86013` |
| `outputs/ecod/example_sensor_scores.csv` | `276ff8dfb0b7aee4951839b301e141a4e78048a111b5a05a0d9bd6c4a31daaa1` |
| `outputs/ecod/environment.txt` | `785362a0ca688b472aec48a6745de93d7a2c84fe5d249d3fef654ccbcdb04f35` |
| `data/processed/features.csv` | `b2ffa27a97e74f3115ed546f00aa86b7ee432e395e3f31ef6a98ceb0f06e1c0d` |
| `data/processed/timeline.csv` | `a8230e0d8a953d2b47dcddb131820f7e42f6f3bfa2782885c93141781b00654a` |
| `data/processed/train_reference_features.csv` | `acaad52ab7d9a4104b473a6f25b377a28f2f2f7cf798cac20b9dd7c472457d28` |

### Kiểm chứng sau khi nạp artifact

- **Khớp tập train tham chiếu**: `reference_rows` khớp 100% timestamp và giá trị `float64` với `data/processed/train_reference_features.csv` (`140,362` dòng, `2020-02-01T00:05:00` → `2020-05-31T23:51:00`).
- **Khớp bộ đánh giá (`src.evaluate.align_split`)**: `calibration` có `5,005` score hữu hạn (`5,760` phút timeline); `validation` có `31,542` score hữu hạn (`37,440` phút timeline). Phân bố score trên `calibration`: min `24.791170948869063`, median `38.12606255672938`, q99 `94.23264522972674`, max `109.53606179245992`.
- **Tái lập từng byte**: chạy lại `python -m src.ecod export` hai lần vào thư mục tạm tạo `calibration_scores.csv` (`21c2b350bc0ca95d3ee0b8f2b80b07f845751f11ebf964ed7d3fdf7ffaef2211`) và `validation_scores.csv` (`7608c5fbb31f800d175fc34dc235ffc7adfda571c46d74724bf8884b15f56a9b`) giống hệt từng byte.
- **Giải thích 7 cảm biến (`examples/features.csv`)**: tại dòng đầu tiên `2020-06-10T10:05:00`, tổng đóng góp 7 cảm biến trong `example_sensor_scores.csv` bằng `81.05807433643717`, khớp chính xác dòng 0 của `example_scores.csv` (`abs_diff = 0.0`).
- **Đánh giá tham khảo trên `validation` ở phân vị hiệu chỉnh `q=0.99`** (`outputs/ecod/validation_eval_q99.json`, chỉ dùng để kiểm tra đường ống trên `validation`, chưa chốt ngưỡng cuối cùng của #9 và không chạm tập `test`):
  - Ngưỡng từ `calibration` (`q=0.99`): `94.23264522972674`
  - Điểm theo phút: `TP=419`, `FP=129`, `FN=2,442`, `TN=28,552`; `AP = 0.841954`, `Precision = 0.7646`, `Recall = 0.1465`, `F1 = 0.2458`
  - Sự cố và cảnh báo: phát hiện `1/1` sự cố (`E03`, độ trễ `59.0` phút, cảnh báo đầu tiên lúc `2020-06-05T10:59:00`); tổng `94` đợt cảnh báo, trong đó `19` đợt báo giả trên `21.9042` ngày hợp lệ (`0.8674` đợt/ngày).

File feature và timeline đầy đủ được tái tạo bằng lệnh build ở trên; checksum
được ghi trong `config.json` và `outputs/ecod/verification.json`. #9 chọn ngưỡng
từ `calibration` và khóa cấu hình cho cả bốn detector trước khi chấm `test`.

---

## Bàn giao giao thức 2-Fold Expanding-Window (#24, 2026-12-10)

Refit và export ECOD (model tất định, chạy 1 lần, không đổi thuật toán cốt lõi) trên bộ feature/timeline 2-fold từ #22 (PR #25) để phục vụ #9.

### Lệnh tái lập

```bash
.venv/bin/python scripts/build_features.py --protocol all-folds
.venv/bin/python -m src.ecod fit --features data/processed/fold1/features.csv --timeline data/processed/fold1/timeline.csv --model-dir artifacts/ecod/fold1
.venv/bin/python -m src.ecod export --features data/processed/fold1/features.csv --timeline data/processed/fold1/timeline.csv --model-dir artifacts/ecod/fold1 --out-dir outputs/ecod/fold1
.venv/bin/python -m src.ecod fit --features data/processed/fold2/features.csv --timeline data/processed/fold2/timeline.csv --model-dir artifacts/ecod/fold2
.venv/bin/python -m src.ecod export --features data/processed/fold2/features.csv --timeline data/processed/fold2/timeline.csv --model-dir artifacts/ecod/fold2 --out-dir outputs/ecod/fold2
```

- **Git commit mã huấn luyện**: `abffb5d63470f8784908795022c5d5e773b95818`
- **Fold 1**:
  - Train tham chiếu: `73,482` dòng (`2020-02-01T00:05:00` → `2020-03-31T23:59:00`), khớp 100% `data/processed/fold1/train_reference_features.csv`.
  - `calibration_scores.csv`: `15,533` dòng hợp lệ (min `24.908888`, median `42.520690`, q95 `84.114955`, q99 `90.138945`, max `123.582371`).
  - `validation_scores.csv`: `48,487` dòng hợp lệ (min `24.467117`, median `42.349248`, q95 `95.105713`, q99 `115.105792`, max `146.704427`).
  - Kiểm chứng nhanh trên Fold 1 `validation` ở `q=0.99`, `1/1` (`threshold=90.138945`): `AP=0.236603`, `Precision=0.1463`, `Recall=0.2306`, `F1=0.1790`, `125` đợt báo giả (`3.7123` đợt/ngày), phát hiện `2/2` sự cố (`E01` delay `27.0m`, `E02` delay `2.0m`).
- **Fold 2**:
  - Train tham chiếu: `118,854` dòng (`2020-02-01T00:05:00` → `2020-05-14T23:47:00`), khớp 100% `data/processed/fold2/train_reference_features.csv`.
  - `calibration_scores.csv`: `13,378` dòng hợp lệ (min `25.097035`, median `46.610965`, q95 `95.463482`, q99 `99.028830`, max `135.549701`). *(Lệnh `ecod export` tạo thêm `validation_scores.csv` rỗng 0 dòng cục bộ do Fold 2 không có tập `validation`; tệp rỗng này không đưa vào gói ZIP.)*
  - Tập Fold 2 `test` (`2020-06-01` → `<2020-08-01`) **chưa** được chấm theo quy ước của #24 (chỉ chấm 1 lần sau khi #9 khóa `(q, m/k)` trên Fold 1).

### Gói bàn giao và Checksum SHA256

- Gói ZIP cục bộ: `outputs/ecod/ecod-issue-24-2fold-v1.zip` (`12,692,915` bytes)
- `outputs/ecod/ecod-issue-24-2fold-v1.zip.sha256`: `de23d60d6a605f870831115c9aa5afb69c2c1d16c6aeda230276d84ce8e4bf6b`

| Tệp | SHA256 |
|---|---|
| `artifacts/ecod/fold1/config.json` | `8197ac7f4924e6722bab72d30d095b56def6c32556a0748cc5547f0e5c9b08fb` |
| `artifacts/ecod/fold1/reference-f720a284c8d141ad98d1b489598a98d1.npz` | `fc122770f246d001c5ffbfe91f862d89b7d48d0c08de35977f856bfefa12109e` |
| `outputs/ecod/fold1/calibration_scores.csv` | `98670171c3d9b71cb8401e43a8f0b57c71ae5749c4d95658e1bdbfa2d014c47d` |
| `outputs/ecod/fold1/validation_scores.csv` | `b876680efbb3446be26241e9cc9c00416326fe7b75bf4686116380b21de56915` |
| `artifacts/ecod/fold2/config.json` | `bdc11d84a7bc40f2d6bc6cc6078802ad04b0db5e556462c6ecaf01dceaf95b03` |
| `artifacts/ecod/fold2/reference-e83ab138df3d41dea8d129293c426abc.npz` | `c082aa93794f295bd3abad2264ed749e32ba55fc0279ec3d2741e79e7c129139` |
| `outputs/ecod/fold2/calibration_scores.csv` | `e36dad32e6066808b65ee0fb723e5fe01ea0a54fc77d477467037b43ed48249b` |
