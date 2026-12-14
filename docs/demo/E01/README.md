# Demo E01: từ dữ liệu thô đến cảnh báo

Air Leak 1, `2020-04-18T00:00:00` → `2020-04-18T23:59:00` (nhãn trên timeline, gồm cả hai đầu mút). Split `validation`, ngưỡng phân vị calibration `q=0.9`, persistence `5/10`. Baseline là 360 phút hợp lệ gần nhất trước sự cố (`2020-04-16T23:17:00` → `2020-04-17T09:22:00`).

## 1. Dữ liệu thô

![raw](raw_sensors_E01.png)

## 2. Đặc trưng theo phút (trung vị)

| Đặc trưng | Baseline | Trong sự cố | Thay đổi |
|---|---:|---:|---:|
| `TP2_mean` | -0.01472 | 8.624 | +8.638 |
| `TP2_std` | 0.001137 | 0.6628 | +0.6617 |
| `TP3_mean` | 8.982 | 8.835 | -0.1473 |
| `TP3_std` | 0.1025 | 0.0136 | -0.08892 |
| `H1_mean` | 8.742 | -0.007533 | -8.749 |
| `H1_std` | 0.104 | 0.001287 | -0.1027 |
| `DV_pressure_mean` | -0.0248 | 1.904 | +1.929 |
| `DV_pressure_std` | 0.001112 | 0.1927 | +0.1916 |
| `Reservoirs_mean` | 8.982 | 8.836 | -0.146 |
| `Reservoirs_std` | 0.1023 | 0.01368 | -0.08863 |
| `Oil_temperature_mean` | 53.22 | 74.24 | +21.02 |
| `Oil_temperature_std` | 0.7098 | 0.2431 | -0.4667 |
| `Motor_current_mean` | 0.04238 | 5.665 | +5.623 |
| `Motor_current_std` | 0.001602 | 0.1634 | +0.1618 |

## 3. Score của bốn detector

![compare](compare.png)

## 4. Cảnh báo

| Detector | Ngưỡng | Phát hiện | Cảnh báo đầu tiên | Độ trễ (phút) | Phút cảnh báo trong khung | Đợt trong khung |
|---|---:|---|---|---:|---:|---:|
| MAD | 2.70273 | có | 2020-04-18T00:31:00 | 31.0 | 804 | 101 |
| ECOD | 71.4779 | có | 2020-04-18T00:31:00 | 31.0 | 1,545 | 6 |
| Isolation Forest | 0.548389 | có | 2020-04-18T00:31:00 | 31.0 | 1,539 | 4 |
| Autoencoder | 0.0269693 | có | 2020-04-18T00:31:00 | 31.0 | 1,540 | 3 |

## 5. Cảm biến nào gây bất thường

![attribution](attribution.png)

| Mô hình | Cảm biến | Baseline | Trong sự cố | Tỉ lệ |
|---|---|---:|---:|---:|
| MAD contribution | TP2 | 0.2819 | 1.013 | 3.59× |
| MAD contribution | TP3 | 0.07891 | 0.07686 | 0.97× |
| MAD contribution | H1 | 0.1175 | 0.2604 | 2.22× |
| MAD contribution | DV_pressure | 0.1281 | 0.8052 | 6.29× |
| MAD contribution | Reservoirs | 0.07891 | 0.07692 | 0.97× |
| MAD contribution | Oil_temperature | 0.1117 | 0.1521 | 1.36× |
| MAD contribution | Motor_current | 0.1808 | 0.3304 | 1.83× |
| Autoencoder error | TP2 | 0.009745 | 11.21 | 1149.93× |
| Autoencoder error | TP3 | 0.005349 | 4.056 | 758.35× |
| Autoencoder error | H1 | 0.01228 | 8.738 | 711.79× |
| Autoencoder error | DV_pressure | 0.01191 | 10.37 | 870.42× |
| Autoencoder error | Reservoirs | 0.005626 | 3.954 | 702.70× |
| Autoencoder error | Oil_temperature | 0.01601 | 1.918 | 119.82× |
| Autoencoder error | Motor_current | 0.007673 | 1.701 | 221.76× |

## Lệnh tái tạo

```bash
python -m scripts.demo_incident --incident E01 --features data/processed/fold1/features.csv --timeline data/processed/fold1/timeline.csv --split validation --quantile 0.90 --persistence 5/10 --detector MAD outputs/mad/fold1/validation_scores.csv outputs/mad/fold1/calibration_scores.csv --detector ECOD outputs/ecod/fold1/validation_scores.csv outputs/ecod/fold1/calibration_scores.csv --detector "Isolation Forest" outputs/isolation_forest/fold1/seed42/validation_scores.csv outputs/isolation_forest/fold1/seed42/calibration_scores.csv --detector Autoencoder outputs/autoencoder/fold1/seed42/validation_scores.csv outputs/autoencoder/fold1/seed42/calibration_scores.csv --log-scale Autoencoder --mad-model artifacts/mad/fold1 --ae-model artifacts/autoencoder/fold1/seed42 --out-dir docs/demo/E01
```
