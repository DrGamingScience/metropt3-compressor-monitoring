# Demo E03: từ dữ liệu thô đến cảnh báo

Air Leak 3, `2020-06-05T10:00:00` → `2020-06-07T14:30:00` (nhãn trên timeline, gồm cả hai đầu mút). Split `test`, ngưỡng phân vị calibration `q=0.9`, persistence `5/10`. Baseline là 360 phút hợp lệ gần nhất trước sự cố (`2020-06-05T04:00:00` → `2020-06-05T09:59:00`).

## 1. Dữ liệu thô

![raw](raw_sensors_E03.png)

## 2. Đặc trưng theo phút (trung vị)

| Đặc trưng | Baseline | Trong sự cố | Thay đổi |
|---|---:|---:|---:|
| `TP2_mean` | -0.0123 | 7.915 | +7.927 |
| `TP2_std` | 0.001226 | 0.6049 | +0.6037 |
| `TP3_mean` | 9.006 | 8.079 | -0.927 |
| `TP3_std` | 0.1597 | 0.01224 | -0.1474 |
| `H1_mean` | 8.628 | -0.007677 | -8.636 |
| `H1_std` | 0.1669 | 0.001095 | -0.1658 |
| `DV_pressure_mean` | -0.02153 | 2.06 | +2.081 |
| `DV_pressure_std` | 0.001138 | 0.1971 | +0.196 |
| `Reservoirs_mean` | 9.006 | 8.081 | -0.9251 |
| `Reservoirs_std` | 0.1594 | 0.01224 | -0.1472 |
| `Oil_temperature_mean` | 64.06 | 75.54 | +11.48 |
| `Oil_temperature_std` | 1.213 | 0.1191 | -1.094 |
| `Motor_current_mean` | 1.761 | 5.497 | +3.736 |
| `Motor_current_std` | 0.8566 | 0.1432 | -0.7134 |

## 3. Score của bốn detector

![compare](compare.png)

## 4. Cảnh báo

| Detector | Ngưỡng | Phát hiện | Cảnh báo đầu tiên | Độ trễ (phút) | Phút cảnh báo trong khung | Đợt trong khung |
|---|---:|---|---|---:|---:|---:|
| MAD | 2.86192 | có | 2020-06-05T10:00:00 | 0.0 | 1,694 | 186 |
| ECOD | 91.3442 | có | 2020-06-05T10:44:00 | 44.0 | 2,070 | 56 |
| Isolation Forest | 0.633242 | có | 2020-06-05T10:00:00 | 0.0 | 2,371 | 88 |
| Autoencoder | 0.0600572 | có | 2020-06-05T10:00:00 | 0.0 | 1,180 | 127 |

## 5. Cảm biến nào gây bất thường

![attribution](attribution.png)

| Mô hình | Cảm biến | Baseline | Trong sự cố | Tỉ lệ |
|---|---|---:|---:|---:|
| MAD contribution | TP2 | 0.3745 | 1.009 | 2.69× |
| MAD contribution | TP3 | 0.09901 | 0.132 | 1.33× |
| MAD contribution | H1 | 0.1652 | 0.2684 | 1.62× |
| MAD contribution | DV_pressure | 0.1384 | 0.8611 | 6.22× |
| MAD contribution | Reservoirs | 0.099 | 0.1321 | 1.33× |
| MAD contribution | Oil_temperature | 0.12 | 0.1624 | 1.35× |
| MAD contribution | Motor_current | 0.2278 | 0.3296 | 1.45× |
| Autoencoder error | TP2 | 0.01536 | 0.08668 | 5.64× |
| Autoencoder error | TP3 | 0.009791 | 0.02774 | 2.83× |
| Autoencoder error | H1 | 0.01441 | 0.06611 | 4.59× |
| Autoencoder error | DV_pressure | 0.08306 | 0.2396 | 2.88× |
| Autoencoder error | Reservoirs | 0.009643 | 0.02743 | 2.85× |
| Autoencoder error | Oil_temperature | 0.01442 | 0.04888 | 3.39× |
| Autoencoder error | Motor_current | 0.02139 | 0.03063 | 1.43× |

## Lệnh tái tạo

```bash
python -m scripts.demo_incident --features data/processed/fold2/features.csv --timeline data/processed/fold2/timeline.csv --split test --detector MAD outputs/issue9/mad/test_scores.csv outputs/issue9/outputs/mad/fold2/calibration_scores.csv --detector ECOD outputs/issue9/ecod/test_scores.csv outputs/issue9/outputs/ecod/fold2/calibration_scores.csv --detector "Isolation Forest" outputs/issue9/isolation_forest/test_scores.csv outputs/issue9/outputs/isolation_forest/fold2/seed42/calibration_scores.csv --detector Autoencoder outputs/issue9/autoencoder/test_scores.csv outputs/issue9/outputs/autoencoder/fold2/seed42/calibration_scores.csv --log-scale Autoencoder --quantile 0.90 --persistence 5/10 --mad-model outputs/issue9/artifacts/mad/fold2 --ae-model outputs/issue9/artifacts/autoencoder/fold2/seed42 --incident E03 --out-dir docs/demo/E03
```
