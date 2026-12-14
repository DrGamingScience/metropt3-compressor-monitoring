# Demo E02: từ dữ liệu thô đến cảnh báo

Air Leak 2, `2020-05-29T23:30:00` → `2020-05-30T06:00:00` (nhãn trên timeline, gồm cả hai đầu mút). Split `validation`, ngưỡng phân vị calibration `q=0.9`, persistence `5/10`. Baseline là 360 phút hợp lệ gần nhất trước sự cố (`2020-05-29T17:30:00` → `2020-05-29T23:29:00`).

## 1. Dữ liệu thô

![raw](raw_sensors_E02.png)

## 2. Đặc trưng theo phút (trung vị)

| Đặc trưng | Baseline | Trong sự cố | Thay đổi |
|---|---:|---:|---:|
| `TP2_mean` | -0.01085 | 8.251 | +8.262 |
| `TP2_std` | 0.001016 | 0.644 | +0.643 |
| `TP3_mean` | 8.936 | 8.375 | -0.5603 |
| `TP3_std` | 0.1347 | 0.01208 | -0.1226 |
| `H1_mean` | 8.618 | -0.008516 | -8.627 |
| `H1_std` | 0.1368 | 0.001008 | -0.1358 |
| `DV_pressure_mean` | -0.01993 | 1.956 | +1.976 |
| `DV_pressure_std` | 0.001008 | 0.1953 | +0.1943 |
| `Reservoirs_mean` | 8.937 | 8.377 | -0.5592 |
| `Reservoirs_std` | 0.1344 | 0.01192 | -0.1225 |
| `Oil_temperature_mean` | 64.43 | 76.11 | +11.67 |
| `Oil_temperature_std` | 1.014 | 0.1096 | -0.904 |
| `Motor_current_mean` | 1.526 | 5.578 | +4.052 |
| `Motor_current_std` | 0.6601 | 0.1529 | -0.5072 |

## 3. Score của bốn detector

![compare](compare.png)

## 4. Cảnh báo

| Detector | Ngưỡng | Phát hiện | Cảnh báo đầu tiên | Độ trễ (phút) | Phút cảnh báo trong khung | Đợt trong khung |
|---|---:|---|---|---:|---:|---:|
| MAD | 2.70273 | có | 2020-05-29T23:30:00 | 0.0 | 316 | 29 |
| ECOD | 71.4779 | có | 2020-05-29T23:30:00 | 0.0 | 402 | 2 |
| Isolation Forest | 0.548389 | có | 2020-05-29T23:30:00 | 0.0 | 409 | 4 |
| Autoencoder | 0.0269693 | có | 2020-05-29T23:30:00 | 0.0 | 407 | 4 |

## 5. Cảm biến nào gây bất thường

![attribution](attribution.png)

| Mô hình | Cảm biến | Baseline | Trong sự cố | Tỉ lệ |
|---|---|---:|---:|---:|
| MAD contribution | TP2 | 0.3671 | 1.002 | 2.73× |
| MAD contribution | TP3 | 0.08903 | 0.1047 | 1.18× |
| MAD contribution | H1 | 0.1501 | 0.2615 | 1.74× |
| MAD contribution | DV_pressure | 0.1189 | 0.8027 | 6.75× |
| MAD contribution | Reservoirs | 0.08902 | 0.1047 | 1.18× |
| MAD contribution | Oil_temperature | 0.1182 | 0.1643 | 1.39× |
| MAD contribution | Motor_current | 0.2207 | 0.3287 | 1.49× |
| Autoencoder error | TP2 | 0.4058 | 12.61 | 31.08× |
| Autoencoder error | TP3 | 0.09698 | 3.502 | 36.12× |
| Autoencoder error | H1 | 0.3584 | 9.727 | 27.14× |
| Autoencoder error | DV_pressure | 0.5069 | 11.76 | 23.21× |
| Autoencoder error | Reservoirs | 0.09622 | 3.44 | 35.75× |
| Autoencoder error | Oil_temperature | 0.08978 | 1.699 | 18.92× |
| Autoencoder error | Motor_current | 0.07344 | 1.819 | 24.76× |

## Lệnh tái tạo

```bash
python -m scripts.demo_incident --incident E02 --features data/processed/fold1/features.csv --timeline data/processed/fold1/timeline.csv --split validation --quantile 0.90 --persistence 5/10 --detector MAD outputs/mad/fold1/validation_scores.csv outputs/mad/fold1/calibration_scores.csv --detector ECOD outputs/ecod/fold1/validation_scores.csv outputs/ecod/fold1/calibration_scores.csv --detector "Isolation Forest" outputs/isolation_forest/fold1/seed42/validation_scores.csv outputs/isolation_forest/fold1/seed42/calibration_scores.csv --detector Autoencoder outputs/autoencoder/fold1/seed42/validation_scores.csv outputs/autoencoder/fold1/seed42/calibration_scores.csv --log-scale Autoencoder --mad-model artifacts/mad/fold1 --ae-model artifacts/autoencoder/fold1/seed42 --out-dir docs/demo/E02
```
