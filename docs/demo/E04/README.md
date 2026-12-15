# Demo E04: từ dữ liệu thô đến cảnh báo

Air Leak 4, `2020-07-15T14:30:00` → `2020-07-15T19:00:00` (nhãn trên timeline, gồm cả hai đầu mút). Split `test`, ngưỡng phân vị calibration `q=0.9`, persistence `5/10`. Baseline là 360 phút hợp lệ gần nhất trước sự cố (`2020-07-15T08:30:00` → `2020-07-15T14:29:00`).

## 1. Dữ liệu thô

![raw](raw_sensors_E04.png)

## 2. Đặc trưng theo phút (trung vị)

| Đặc trưng | Baseline | Trong sự cố | Thay đổi |
|---|---:|---:|---:|
| `TP2_mean` | 4.668 | 8.538 | +3.87 |
| `TP2_std` | 4.515 | 0.2167 | -4.298 |
| `TP3_mean` | 9.171 | 8.228 | -0.9434 |
| `TP3_std` | 0.5341 | 0.06584 | -0.4683 |
| `H1_mean` | 4.584 | -0.002262 | -4.586 |
| `H1_std` | 4.279 | 0.001282 | -4.278 |
| `DV_pressure_mean` | -0.01193 | -0.0088 | +0.003133 |
| `DV_pressure_std` | 0.000999 | 0.001015 | +1.6e-05 |
| `Reservoirs_mean` | 9.173 | 8.225 | -0.9475 |
| `Reservoirs_std` | 0.5326 | 0.06575 | -0.4668 |
| `Oil_temperature_mean` | 74.62 | 84.63 | +10.01 |
| `Oil_temperature_std` | 1.593 | 0.2259 | -1.367 |
| `Motor_current_mean` | 4.749 | 5.54 | +0.7913 |
| `Motor_current_std` | 1.052 | 0.0819 | -0.97 |

## 3. Score của bốn detector

![compare](compare.png)

## 4. Cảnh báo

| Detector | Ngưỡng | Phát hiện | Cảnh báo đầu tiên | Độ trễ (phút) | Phút cảnh báo trong khung | Đợt trong khung |
|---|---:|---|---|---:|---:|---:|
| MAD | 2.86192 | không | — | — | 34 | 16 |
| ECOD | 91.3442 | có | 2020-07-15T14:36:00 | 6.0 | 204 | 6 |
| Isolation Forest | 0.633242 | có | 2020-07-15T16:56:00 | 146.0 | 109 | 4 |
| Autoencoder | 0.0600572 | có | 2020-07-15T14:30:00 | 0.0 | 514 | 49 |

## 5. Cảm biến nào gây bất thường

![attribution](attribution.png)

| Mô hình | Cảm biến | Baseline | Trong sự cố | Tỉ lệ |
|---|---|---:|---:|---:|
| MAD contribution | TP2 | 0.9713 | 0.9719 | 1.00× |
| MAD contribution | TP3 | 0.1631 | 0.1223 | 0.75× |
| MAD contribution | H1 | 0.3575 | 0.2687 | 0.75× |
| MAD contribution | DV_pressure | 0.2583 | 0.173 | 0.67× |
| MAD contribution | Reservoirs | 0.1631 | 0.1224 | 0.75× |
| MAD contribution | Oil_temperature | 0.1924 | 0.1858 | 0.97× |
| MAD contribution | Motor_current | 0.4623 | 0.327 | 0.71× |
| Autoencoder error | TP2 | 0.2013 | 0.159 | 0.79× |
| Autoencoder error | TP3 | 0.1045 | 0.1626 | 1.56× |
| Autoencoder error | H1 | 0.1449 | 0.1392 | 0.96× |
| Autoencoder error | DV_pressure | 0.04607 | 0.1146 | 2.49× |
| Autoencoder error | Reservoirs | 0.1092 | 0.1488 | 1.36× |
| Autoencoder error | Oil_temperature | 0.06329 | 0.2435 | 3.85× |
| Autoencoder error | Motor_current | 0.3289 | 0.0706 | 0.21× |

## Lệnh tái tạo

```bash
python -m scripts.demo_incident --features data/processed/fold2/features.csv --timeline data/processed/fold2/timeline.csv --split test --detector MAD outputs/issue9/mad/test_scores.csv outputs/issue9/outputs/mad/fold2/calibration_scores.csv --detector ECOD outputs/issue9/ecod/test_scores.csv outputs/issue9/outputs/ecod/fold2/calibration_scores.csv --detector "Isolation Forest" outputs/issue9/isolation_forest/test_scores.csv outputs/issue9/outputs/isolation_forest/fold2/seed42/calibration_scores.csv --detector Autoencoder outputs/issue9/autoencoder/test_scores.csv outputs/issue9/outputs/autoencoder/fold2/seed42/calibration_scores.csv --log-scale Autoencoder --quantile 0.90 --persistence 5/10 --mad-model outputs/issue9/artifacts/mad/fold2 --ae-model outputs/issue9/artifacts/autoencoder/fold2/seed42 --incident E04 --out-dir docs/demo/E04
```
