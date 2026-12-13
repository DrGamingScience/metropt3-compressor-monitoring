# MAD Baseline (Median Absolute Deviation)

Issue #4 triển khai mô hình thống kê đường cơ sở **MAD (Median Absolute Deviation)** trên bảng 35 đặc trưng và timeline dùng chung từ `#3` (PR #15), làm mốc đối chiếu dễ diễn giải cho Isolation Forest (`#5`), ECOD (`#6`) và Autoencoder (`#7`) trong benchmark `#9`.

## Cấu hình và công thức

Thuật toán dựa trên Leys, Ley, Klein, Bernard và Licata (2013), *Detecting outliers: Do not use standard deviation around the mean, use absolute deviation around the median* ([DOI](https://doi.org/10.1016/j.jesp.2013.03.013)).

Chọn tập train tham chiếu bằng `split=train`, `is_valid=1`, `label=0`, và loại các cửa sổ `[t - 5 min, t)` giao `E01` hoặc `E02` (tính cả hai đầu mút sự cố). CLI kiểm tra `feature_summary.json` nằm cạnh CSV nếu có và yêu cầu cửa sổ 5 phút, bước trượt 1 phút.

Giả sử ma trận train tham chiếu sau lọc là $X_{\text{ref}} \in \mathbb{R}^{N \times 35}$ (`float64`). Tại mỗi đặc trưng $j \in \{1, \dots, 35\}$:

1. **Median và MAD có hệ số chuẩn hóa ($b = 1.4826$)**:
   $$m_j = \operatorname{median}_i\!\left(x_{\text{ref}, i, j}\right), \qquad \text{MAD}_{\text{raw}, j} = \operatorname{median}_i\!\left|x_{\text{ref}, i, j} - m_j\right|, \qquad \text{MAD}_j = 1.4826 \cdot \text{MAD}_{\text{raw}, j}$$
2. **Xử lý cột hằng ($\text{MAD}_j = 0$)**:
   - Tập đặc trưng hoạt động là $\mathcal{A} = \{j \in \{1, \dots, 35\} : \text{MAD}_j > 0\}$.
   - Các cột hằng ($\text{MAD}_j = 0$) được **loại khỏi tập hoạt động** (đóng góp bằng `0.0`) thay vì chia cho một hằng số $\varepsilon$ nhỏ dễ gây nổ điểm khi xuất hiện nhiễu số nhỏ. Nếu mọi cột đều có $\text{MAD}_j = 0$ ($\mathcal{A} = \varnothing$), điểm trả về là `0.0` (hữu hạn).
   - Trên tập train tham chiếu MetroPT-3 (`140,362` dòng), cả **35/35** đặc trưng đều có $\text{MAD}_j > 0$.
3. **Điểm lệch chuẩn hóa và quy tắc gộp (`log1p_mean_active`)**:
   $$z_j(x) = \begin{cases} \dfrac{|x_j - m_j|}{\text{MAD}_j} & \text{nếu } j \in \mathcal{A} \\ 0 & \text{nếu } j \notin \mathcal{A} \end{cases}$$
   $$c_j(x) = \frac{\ln\!\left(1 + z_j(x)\right)}{|\mathcal{A}|}, \qquad O(x) = \sum_{j \in \mathcal{A}} c_j(x) = \frac{1}{|\mathcal{A}|} \sum_{j \in \mathcal{A}} \ln\!\left(1 + z_j(x)\right)$$
   - **Lý do chọn `log1p_mean_active`**: Trong MetroPT-3, máy nén nghỉ hơn 50% thời gian nên một số kênh như `TP2_std` ($\text{MAD} \approx 2.8 \times 10^{-4}$) hay `DV_pressure_std` ($\text{MAD} \approx 1.4 \times 10^{-4}$) có MAD rất nhỏ. Nếu lấy trung bình tuyến tính `mean(z)`, một nhịp bật máy bình thường tạo $z_j \sim 10^4$ sẽ lấn át hoàn toàn 34 đặc trưng còn lại (`validation AP = 0.1362`, bỏ sót `E03`). Phép biến đổi đồng biến lõm $\ln(1 + z_j)$ kìm hãm xung nhất thời trên một kênh đơn lẻ, tăng `validation AP` lên **`0.5886`** và phát hiện được `E03` ở `q=0.99`, đồng thời giữ nguyên tính cộng chính xác (`sum(c_j) = O(x)`).
   - **Chiều điểm**: hữu hạn, không âm, **càng cao càng bất thường**.
4. **Giải thích cho demo `#12` (`explain` / `top_contributing_features`)**:
   - Xuất bảng đóng góp cộng tính theo 7 cảm biến tương tự (`TP2`, `TP3`, `H1`, `DV_pressure`, `Reservoirs`, `Oil_temperature`, `Motor_current`) với tổng 7 cảm biến bằng chính xác $O(x)$, đồng thời in ra top-$k$ đặc trưng đóng góp cao nhất tại mốc cần giải thích.

- **Tiền xử lý (`preprocessing`)**: `none` (tính trực tiếp median và MAD theo từng đặc trưng trên tập train tham chiếu).
- **Tính tất định (`seed`)**: `null` (không dùng bộ sinh số ngẫu nhiên; tái lập từng byte).
- **Thư viện phụ thuộc**: Thuần `numpy` và `pandas` (`float64`), không thêm dependency mới vào `requirements.txt`.

## Lệnh chạy và tái lập

Chạy từ thư mục gốc repo:

```bash
# 1. Fit trên tập train tham chiếu từ #3
python -m src.mad fit \
  --features data/processed/features.csv \
  --timeline data/processed/timeline.csv \
  --model-dir artifacts/mad

# 2. Xuất calibration_scores.csv và validation_scores.csv cho #9
python -m src.mad export \
  --features data/processed/features.csv \
  --timeline data/processed/timeline.csv \
  --model-dir artifacts/mad \
  --out-dir outputs/mad

# 3. Chấm bảng feature mới (lệnh bàn giao để Long chạy test trong #9 sau khi khóa ngưỡng)
python -m src.mad score \
  --features data/processed/test_features.csv \
  --model-dir artifacts/mad \
  --out outputs/mad/test_scores.csv

# 4. Giải thích đóng góp 7 cảm biến và top-5 đặc trưng (phục vụ demo #12)
python -m src.mad explain \
  --features examples/features.csv \
  --model-dir artifacts/mad \
  --out outputs/mad/example_sensor_scores.csv \
  --top-k 5
```

## Kết quả bàn giao cho #9 (2026-12-07)

- **Git commit huấn luyện**: `56cde06777e79f29f194498122762862b46f300f` (các commit sau chỉ cập nhật `docs/mad.md` và `README.md`; `src/mad.py` và `tests/test_mad.py` giữ nguyên từng byte).
- **Môi trường chạy**: Python `3.14.8`, NumPy `2.5.4`, pandas `3.0.6`. Do artifact lưu mảng thuần `float64`/`bool` trong `.npz` (`allow_pickle=False`) và xuất CSV chuẩn LF (`\n`) với đường dẫn POSIX, artifact nạp và tái lập chính xác trên môi trường dùng chung Python `3.13` (`requirements.txt`) ở cả Windows lẫn Linux/macOS.
- **Tập train tham chiếu**: `140,362` dòng (`2020-02-01T00:05:00` → `2020-05-31T23:51:00`), đối chiếu khớp 100% timestamp với `data/processed/train_reference_features.csv` từ `#3`, `35/35` đặc trưng hoạt động (`constant_features = []`).
- **Gói bàn giao cục bộ / GitHub Release `mad-issue-4-v1`** (không commit vào Git):
  - `outputs/mad/mad-issue-4-v1.zip` (`410,166` bytes)
  - `outputs/mad/mad-issue-4-v1.zip.sha256`: `722c59fb4113d8bb2033431676739d1e8361c9f51829156d243d793d0fbe434e`
  - Gồm 8 tệp theo đường dẫn tương đối từ gốc repo: `artifacts/mad/config.json`, `artifacts/mad/stats-3b797bea2a4f4f4e9fd59266424cd741.npz`, `outputs/mad/calibration_scores.csv`, `outputs/mad/validation_scores.csv`, `outputs/mad/example_scores.csv`, `outputs/mad/example_sensor_scores.csv`, `outputs/mad/verification.json`, `outputs/mad/environment.txt`.
- **Tập `test` (`2020-07-01` trở đi)**: **không** được chấm hay đánh giá trong `#4`.

### Checksum SHA256 đã xác minh (`outputs/mad/verification.json`)

| Tệp | SHA256 |
|---|---|
| `artifacts/mad/config.json` | `72279e554ad97413a93635445c67cf27c32e5c1eef788de4c08ac83ad0414209` |
| `artifacts/mad/stats-3b797bea2a4f4f4e9fd59266424cd741.npz` | `fd177a127046f468c6a13592265f54884d9ece7281a071c07d96f02ef85cd205` |
| `outputs/mad/calibration_scores.csv` | `8ac208df62254593dbc6165205874b03ac7ecb989198b438b589f6a10bcdf958` |
| `outputs/mad/validation_scores.csv` | `39d3cc4706e33c4e9eaa1ef70651a9fb0ba3cc93517f9ddebcf9bc0869ba757b` |
| `outputs/mad/example_scores.csv` | `5e42b0d10a6fa174ce832fe5833706e94aa59451bf61bf8034e4836b10393dc0` |
| `outputs/mad/example_sensor_scores.csv` | `98e4dd8ffd3ee459e1f6a45febd65754129015ac274ee520be9bd6922170f607` |
| `outputs/mad/environment.txt` | `26202d6f70e67daf367e05ced099e941595027a7a652ca2e1d95f604cdac4ead` |

### Kiểm chứng sau khi nạp artifact

- **Khớp bộ đánh giá (`src.evaluate.align_split`)**:
  - `calibration_scores.csv`: `5,005` mốc hợp lệ tăng dần (`min = 0.2364`, `median = 0.6702`, `q99 = 3.0012`, `max = 3.1502`).
  - `validation_scores.csv`: `31,542` mốc hợp lệ tăng dần, 100% hữu hạn.
- **Tái lập từng byte**: Chạy lại `export` vào thư mục tạm tạo SHA256 của cả hai file score khớp 100%.
- **Giải thích 7 cảm biến (`examples/features.csv`)**: Tại dòng đầu tiên `2020-06-10T10:05:00`, tổng 7 cảm biến = `2.718946218623128` (khớp `example_scores.csv`, `abs_diff = 4.44e-16`). Top-5 đặc trưng đóng góp: `TP2_max`, `TP2_min`, `TP2_mean`, `Motor_current_min`, `TP2_std`.
- **Đánh giá tham khảo trên `validation` ở `q=0.99`** (chỉ để kiểm tra đường ống, chưa khóa ngưỡng của `#9`, không chạm `test`):
  - Ngưỡng `calibration` (`q=0.99`): `3.0012088191954405`
  - Theo phút: `TP = 23`, `FP = 130`, `FN = 2,838`, `TN = 28,551`; `AP = 0.5886`, `Precision = 0.1503`, `Recall = 0.0080`, `F1 = 0.0153`.
  - Sự cố & cảnh báo: phát hiện `1/1` sự cố (`E03`, cảnh báo đầu lúc `2020-06-06T19:46:00`, độ trễ `2,026.0` phút); tổng `117` đợt cảnh báo, trong đó `115` đợt báo giả trên `21.9042` ngày hợp lệ (`5.25` đợt/ngày).

## Bàn giao 2-fold cho #24

MAD chạy tất định một lần mỗi fold với thuật toán và CLI hiện có tại commit
`ebdbfb6` (Python 3.13.9, NumPy 2.3.5, pandas 2.3.3). SHA-256 của feature
và timeline trùng với các gói ECOD, Isolation Forest và Autoencoder. Ba file
score khớp từng timestamp với timeline và các gói còn lại.

| Fold | Train tham chiếu | Calibration | Validation |
|---|---:|---:|---:|
| Fold 1 | 73.482 | 15.533 | 48.487 |
| Fold 2 | 118.854 | 13.378 | — |

Cả hai artifact đã nạp lại thành công với 35/35 đặc trưng hoạt động.
Gói ZIP gồm hai artifact, ba CSV score và `verification.json` ghi checksum
cho đầu vào và các tệp bàn giao.

```powershell
foreach ($fold in 'fold1', 'fold2') {
    $data = "data/processed/$fold"
    $model = "artifacts/mad/$fold"
    python -m src.mad fit --features "$data/features.csv" --timeline "$data/timeline.csv" --model-dir $model
    if ($LASTEXITCODE -ne 0) { throw "MAD fit failed for $fold" }
    python -m src.mad export --features "$data/features.csv" --timeline "$data/timeline.csv" --model-dir $model --out-dir "outputs/mad/$fold"
    if ($LASTEXITCODE -ne 0) { throw "MAD export failed for $fold" }
}
```

Lệnh export tạo một CSV validation rỗng ở Fold 2 vì fold này không có split
validation. Gói bàn giao bỏ CSV rỗng đó. Fold 2 test dành cho #9 sau khi khóa
cấu hình.

**Kiểm tra nhanh trên Fold 1 validation** với `q=0.90`, `m/k=5/10`: AP
0,1732, F1 0,4112, precision 0,3196, recall 0,5765 và 10,10 đợt báo giả
mỗi ngày hợp lệ. Phát hiện 2/2 sự cố, trễ E01 31 phút và E02 0 phút.
Đây là một cấu hình minh họa cho bước kiểm tra đầu ra của #24.

- [Pre-release MAD #24](https://github.com/DrGamingScience/metropt3-compressor-monitoring/releases/tag/mad-issue-24-2fold-v1)
- SHA-256 của ZIP là `a97227bc9ec00575e44e117e39b3bdc2438ed7293d1687114131b85d75f41b3f`.
