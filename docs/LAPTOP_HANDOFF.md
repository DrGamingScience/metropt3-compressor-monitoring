# Laptop Handoff Catalog (`hieu/exp-*`)

Tài liệu hướng dẫn nhanh để tiếp tục làm việc trên laptop (nhánh `main` của nhóm vẫn giữ sạch 100%).

---

## 1. Bản đồ 5 nhánh thử nghiệm trên GitHub (`hieu/exp-*`)

Đặt tên theo prefix `hieu/exp-*` để tách biệt hoàn toàn với nhánh `issue-*` của các thành viên khác:

| Nhánh trên `origin` | Nguồn local | Nội dung chính | Khi nào cần checkout |
|---|---|---|---|
| **`hieu/exp-rolling-regime-eval`** *(nhánh chính ngày mai)* | `experiment/rolling-regime-eval` | Toàn bộ báo cáo, file JSON kết quả 2-Fold + Rolling 14D + Regime + Event Lead-Time (`scripts/run_rolling_regime_eval.py`) | **Checkout nhánh này đầu tiên** để đọc tài liệu & viết tiếp |
| **`hieu/exp-tune-alerts`** | `experiment/tune-alerts` | `src/alert_tuning.py` chứa hàm `apply_persistence(m, k)` nhân quả + `src/evaluate.py` hỗ trợ `alerts=` | Khi làm **Issue `#23`** (hợp nhất `m/k` vào `src/evaluate.py`) |
| **`hieu/exp-tune-score`** | `experiment/tune-score` | `src/score_tuning.py` (`ResidualReference` / `tail_mean` fit trên 20% holdout) | Khi đối chiếu biến đổi score cho Autoencoder |
| **`hieu/exp-tune-autoencoder`** | `experiment/tune-autoencoder` | `src/model_tuning.py` (sweep kiến trúc latent 4/8/16 × decay trên GPU) | Khi xem lại thí nghiệm kiến trúc Autoencoder |
| **`hieu/exp-tuning-summary`** | `experiment/tuning-summary` | Tổng hợp so sánh 3 thí nghiệm tuning độc lập trước đó (`docs/tuning-summary.md`) | Khi đối chiếu số liệu bản `legacy` với 2-Fold mới |

---

## 2. Thứ tự đọc tài liệu & số liệu ngày mai

1. **Đọc đầu tiên (Báo cáo tổng hợp đầy đủ)**:
   - [`docs/experiments/2fold_handoff/metropt3_benchmark_report.md`](experiments/2fold_handoff/metropt3_benchmark_report.md)
   - Gồm: mô tả dataset MetroPT-3, rule lọc flatline 30 phút, công thức toán học 2-Fold Expanding-Window & chống leakage, mô tả 4 thuật toán + Unsupervised Ensemble, và bảng kết quả đầy đủ.
2. **Xem số liệu JSON chi tiết từng thí nghiệm**:
   - [`ensemble_summary.json`](experiments/2fold_handoff/ensemble_summary.json): 4 model gốc + 4 Unsupervised ECDF Ensembles ở `Q = 0.90, 5/10` và `Best F1 Fold 1`.
   - [`benchmark_2fold_v2_summary.json`](experiments/2fold_handoff/benchmark_2fold_v2_summary.json): Kết quả 3 seed (`42, 7, 123`) trên Fold 1 + track ngân sách báo giả cố định (`<= 1.0`, `<= 5.0` FA/ngày) + provenance 9 SHA256.
   - [`rolling_regime_summary.json`](experiments/2fold_handoff/rolling_regime_summary.json): `Rolling 14D` + `Regime Conditioning` (`Motor_current_mean > 0.5 A`) + cảnh báo sớm 2 giờ trên Fold 2 & Tháng 8.
   - [`fold1_rolling_selection.json`](experiments/2fold_handoff/fold1_rolling_selection.json): Kiểm chứng `Rolling 14D` trên Fold 1 (giải thích vì sao bảng chính vẫn giữ `Static Q = 0.90, 5/10` để tránh test-peeking).
   - [`window_ablation_summary.json`](experiments/2fold_handoff/window_ablation_summary.json): So sánh độ dài cửa sổ `W ∈ {3, 5, 10, 15}` phút.
3. **Đọc code cốt lõi**:
   - [`src/audit.py`](../src/audit.py) & [`src/features.py`](../src/features.py): Định nghĩa split 2-Fold và rule lọc flatline.
   - [`scripts/run_rolling_regime_eval.py`](../scripts/run_rolling_regime_eval.py): Script chạy Rolling 14D, Regime, và Event Lead-Time.

---

## 3. Lệnh dựng lại môi trường & dữ liệu trên Laptop (`data/` không lên Git)

```bash
git fetch origin
git checkout -b hieu/exp-rolling-regime-eval origin/hieu/exp-rolling-regime-eval

# Tạo venv & cài thư viện (dùng PyTorch CPU nếu laptop không có GPU NVIDIA)
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Tải dữ liệu thô & tạo lại 3 bộ 2-Fold khớp 100% SHA256
python scripts/download_data.py
python scripts/build_features.py --csv data/raw/extracted/MetroPT3(AirCompressor).csv --protocol all-folds
```

*(Lưu ý: Nếu dùng laptop không có GPU, `MAD`, `ECOD`, `Isolation Forest` chạy rất nhanh trên CPU trong vài giây; chỉ `Autoencoder` mất ~30–40 giây mỗi lần fit trên CPU.)*

---

## 4. Việc đang dở / Checklist ngày mai

- [ ] **Issue `#23`**: Lấy logic `apply_persistence(m, k)` từ `hieu/exp-tune-alerts` (`src/alert_tuning.py`) hợp nhất vào `src/evaluate.py` trên nhánh mới từ `main` + bổ sung unit test cho trường hợp gap/invalid (`warm = valid.rolling(k).sum().eq(k)`).
- [ ] **Issue `#24` & `#9`**: Phối hợp với nhóm chạy lại baseline 4 detector trên `main` (với 3 seed `42, 7, 123` trên Fold 1) và tổng hợp bảng đánh giá chính thức.
- [ ] **Chuẩn bị slide / báo cáo bảo vệ**:
  - Đặt **2-Fold Static (`Q = 0.90, 5/10`)** làm bảng kết quả chính thức (`IF AP=0.756, F1=0.853, Aug=0.00`; `ECOD F1=0.797, FA=0.25`; `ens_if_ecod_max/mean` cắt trễ `E04` từ `146m` xuống `6m`).
  - Đặt **`Rolling 14D + Regime`** ở mục *Phân tích độ nhạy & Hướng cải tiến* (kèm trích dẫn Gibbs & Candès 2021 *Adaptive Conformal Inference*, Clark et al. 2018, Bifet & Gavaldà 2006 *ADWIN*, Veloso et al. 2022).
