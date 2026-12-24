# FraudWatch — Hệ thống Phát hiện Gian lận Tài chính
> **Stack:** Python (Keras/TensorFlow) · Java 11 · Spring Boot 2.7 · Deeplearning4j 1.0.0-M2.1 · ND4J

---

## 📁 Cấu trúc project

```
bigdata/
├── kaggle-notebooks/                  # Train model trên Kaggle
│   ├── notebook_1_mlp.py              # MLP Binary Classifier
│   ├── notebook_2_autoencoder_FIXED.py# Autoencoder Anomaly Detection
│   └── notebook_3_multiclass.py       # Multi-class Fraud Type Classifier
│
└── java-app/                          # Spring Boot backend + giao diện
    ├── pom.xml
    ├── models/
    │   ├── fraud_mlp.h5               # Weights MLP (29 features)
    │   ├── fraud_ae.h5                # Weights Autoencoder (30 features)
    │   ├── fraud_mc.h5                # Weights Multiclass (29 features)
    │   └── scalers.json               # MEAN + STD của 3 scaler
    └── src/main/java/com/frauddetection/
        ├── config/ModelConfig.java    # Load model + scaler lúc khởi động
        ├── service/FraudDetectorService.java  # Pipeline inference
        ├── controller/FraudController.java    # REST API
        └── model/TransactionRequest.java      # Request DTO
```

---

## ⚙️ Yêu cầu môi trường

| Công cụ | Phiên bản | Ghi chú |
|---------|-----------|---------|
| Java    | 11        | Không dùng Java 17+ (DL4J chưa hỗ trợ tốt) |
| Maven   | 3.6+      | `mvn -version` để kiểm tra |
| Python  | 3.8+      | Chỉ cần nếu export scaler |
| RAM     | ≥ 4GB     | DL4J cần tối thiểu 2GB cho 3 model |

---

## 🚀 Các bước chạy ứng dụng

### Bước 1 — Chuẩn bị thư mục models

Đặt các file sau vào `java-app/models/`:

```
models/
├── fraud_mlp.h5       ✅ (hoặc fraud_mlp_best.h5)
├── fraud_ae.h5        ✅ (hoặc fraud_ae_best.h5)
├── fraud_mc.h5        ✅ (hoặc fraud_mc_best.h5)
└── scalers.json       ✅ (xem Bước 2 nếu chưa có)
```

> File `.h5` đã có sẵn trong RAR gốc tại `java-app/models/`.  
> File `scalers.json` đã được export sẵn từ các `.pkl` trong `models/Clone/`.

---

### Bước 2 — Export scalers.json (chỉ cần làm 1 lần)

Nếu `scalers.json` chưa có, chạy Python sau (cần `scikit-learn`, `joblib`, `numpy`):

```bash
pip install scikit-learn joblib numpy
```

```python
import joblib, numpy as np, json

s_mlp  = joblib.load('models/Clone/MLP/scaler_mlp.pkl')
s_ae   = joblib.load('models/Clone/AE/scaler_ae.pkl')
s_mc   = joblib.load('models/Clone/MC/scaler_mc.pkl')
thresh = np.load('models/Clone/AE/ae_threshold.npy')

json.dump({
    "mlp": {"mean": s_mlp.mean_.tolist(), "std": s_mlp.scale_.tolist()},
    "ae":  {"mean": s_ae.mean_.tolist(),  "std": s_ae.scale_.tolist()},
    "mc":  {"mean": s_mc.mean_.tolist(),  "std": s_mc.scale_.tolist()},
    "ae_threshold": float(thresh[0])
}, open('models/scalers.json', 'w'), indent=2)

print("✅ scalers.json created")
print(f"   MLP: {s_mlp.mean_.shape[0]} features")
print(f"   AE:  {s_ae.mean_.shape[0]} features")
print(f"   MC:  {s_mc.mean_.shape[0]} features")
print(f"   AE threshold: {float(thresh[0]):.6f}")
```

---

### Bước 3 — Build project

```bash
cd java-app

# Download dependencies và build JAR (~500MB lần đầu, cần internet)
mvn clean package -DskipTests
```

Kết quả thành công:
```
[INFO] BUILD SUCCESS
[INFO] -------------------------------
[INFO] Total time: 3-5 min (lần đầu)
```

---

### Bước 4 — Chạy ứng dụng

> ⚠️ **Quan trọng:** phải chạy từ thư mục `java-app/` để app tìm được `models/`

```bash
# Đứng tại java-app/
java -Xmx4g -jar target/fraud-detection-dl4j-1.0.0.jar
```

Log khởi động thành công:
```
🔄 Loading DL4J models...
✅ MLP loaded: models/fraud_mlp.h5
✅ Autoencoder loaded: models/fraud_ae.h5
✅ Multiclass loaded: models/fraud_mc.h5
✅ Scalers loaded — MLP:29 AE:30 MC:29
✅ AE threshold: 0.077198
Started FraudApplication in 18.3 seconds
```

---

### Bước 5 — Mở giao diện

Sau khi app chạy, mở trình duyệt:

| URL | Mô tả |
|-----|-------|
| `http://localhost:8080` | Giao diện chính (HTML demo) |
| `http://localhost:8080/api/health` | Kiểm tra app đang chạy |
| `http://localhost:8080/api/model/info` | Xem model đã load chưa |
| `http://localhost:8080/api/stats` | Thống kê realtime |
| `http://localhost:8080/api/predict` | POST inference (JSON) |

---

## 🖥️ Hướng dẫn sử dụng giao diện

### Tab PREDICT — Phân tích 1 giao dịch

1. Nhập thông tin giao dịch vào form bên trái
2. Nhấn **✅ PHÂN TÍCH** để gửi lên model thật
3. Nhấn **🚨 INJECT FRAUD** để test nhanh với case gian lận (Tor IP + Crypto + 99M)
4. Kết quả hiện bên phải: MLP score, AE MSE, loại fraud, risk level

### Tab CSV BATCH — Chạy hàng loạt từ file CSV

1. Chuyển sang tab **📂 CSV BATCH**
2. Upload file CSV (kéo thả hoặc click)
3. Chỉnh tốc độ phát (slider ms/giao dịch)
4. Nhấn **▶ PLAY** → từng dòng CSV được gửi qua model và hiển thị kết quả

**Cột CSV được nhận:**

| Cột | Tên chấp nhận |
|-----|--------------|
| Số tiền | `transaction_amount`, `amount`, `Amount` |
| Nhãn thật | `is_fraud`, `fraud` |
| Danh mục merchant | `merchant_category` |
| IP type | `ip_address_type` |
| CVV | `cvv_match_status` |
| Tuổi tài khoản | `account_age_days` |
| Geo velocity | `geo_velocity_kmh` |
| Segment | `segment` |
| *(và nhiều hơn)* | |

Nếu CSV có cột `is_fraud`, bảng sẽ hiện thêm cột **ACTUAL** và **✓/✗** để so sánh với kết quả model, đồng thời tính **Accuracy**.

### Tab STREAM — Giám sát realtime

- Tự động sinh giao dịch mô phỏng mỗi 2.8 giây (12% fraud rate)
- Nhấn **⏸ PAUSE** để dừng
- Biểu đồ bar hiện anomaly score 20 giao dịch gần nhất
- Ring chart hiện MLP score giao dịch cuối

---

## 🔌 REST API

### POST /api/predict

```bash
curl -X POST http://localhost:8080/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "amount": 95000000,
    "ipAddressType": "tor",
    "cvvMatchStatus": "mismatch",
    "geoVelocityKmh": 850,
    "merchantCategory": "crypto",
    "failedAttemptsBeforeSuccess": 4,
    "segment": "D",
    "accountAge": 3,
    "chargebackHistoryCount": 5
  }'
```

Response:
```json
{
  "transaction_id": "TX-1748123456789",
  "is_fraud": true,
  "risk_level": "CRITICAL",
  "mlp_score": 0.9312,
  "autoencoder_mse": 0.08741,
  "ae_threshold": 0.077198,
  "fraud_type": "Account-Takeover",
  "class_probs": {
    "Account-Takeover": 0.6821,
    "Bot-Card-Testing": 0.1203,
    "Card-Not-Present": 0.0891,
    "Geo-Velocity": 0.0742,
    "Normal": 0.0343
  },
  "reasons": [
    "MLP confidence: 93.1%",
    "AE MSE: 0.08741 > threshold 0.07720",
    "IP type đáng ngờ: TOR",
    "CVV không khớp",
    "Geo velocity bất thường: 850 km/h",
    "Nhiều lần thử thất bại: 4",
    "Lịch sử chargeback cao: 5"
  ],
  "processing_ms": 23,
  "models_used": ["MLP", "Autoencoder", "MultiClass"]
}
```

---

## 🧠 Kiến trúc pipeline inference

```
TransactionRequest (JSON)
         │
         ▼
  extractFeatures()
  ─────────────────────────────────────────
  Numeric  [0-8]  : amount, deviation, geo_velocity, geo_distance,
                    session_sec, cards_on_device, failed_attempts,
                    account_age, chargeback_count
  Categorical [9-28]: amount_bin, merchant_cat, merchant_risk,
                    merchant_vs_history, geo_vel_bin, geo_dist_bin,
                    merchant_location, country_consistency, ip_type,
                    device_fingerprint, session_bin, network_carrier,
                    cvv, 3ds, tokenization, velocity_1h, time_of_day,
                    credential_change, card_present, shipping_speed
  AE extra [29]  : segment
  ─────────────────────────────────────────
         │ raw[30]
         ├──────────────────────┐──────────────────┐
         │                     │                  │
   copyOf(raw,29)           raw[30]          copyOf(raw,29)
   normalize(meanMlp,stdMlp) normalize(meanAe,stdAe) normalize(meanMc,stdMc)
         │                     │                  │
    MLP model             Autoencoder          Multiclass
    output: [1]           output: [30]         output: [5]
    mlpScore 0-1          → MSE vs input       classProbs[]
         │                     │                  │
         └──────────┬──────────┘                  │
                    │ Ensemble                     │
              isFraud = mlpFraud || aeFraud        │
                    │                              │
                    └──────────────────────────────┘
                                 │
                          JSON Response
```

---

## 🔧 Các thay đổi đã thực hiện so với code gốc

| # | Vấn đề gốc | Fix |
|---|------------|-----|
| 1 | `MEAN[]=0`, `STD[]=1` (không normalize) | Load từ `scalers.json` — MEAN/STD thật từ training |
| 2 | 1 scaler dùng chung cho 3 model | 3 scaler riêng: `meanMlp/stdMlp`, `meanAe/stdAe`, `meanMc/stdMc` |
| 3 | Feature count hardcode 31, thực tế MLP/MC=29, AE=30 | `Arrays.copyOf(raw, 29)` cho MLP/MC, `raw[30]` cho AE |
| 4 | `encodeAmountBin` dùng sai `merchantRiskScore` làm proxy | Tính bin từ `amount` thật theo ngưỡng VNĐ |
| 5 | CSV batch chỉ map 8/29 features | `rowToPayload()` map đầy đủ, tên cột linh hoạt |
| 6 | Không so sánh được với nhãn thật | Thêm cột ACTUAL + ✓/✗ + Accuracy nếu CSV có `is_fraud` |
| 7 | AE threshold hardcode 0.025 | Load từ `scalers.json` = `0.077198` (giá trị thật từ training) |

---

## ❓ Troubleshooting

**App khởi động nhưng model không load:**
```
⚠️ Model not found: models/fraud_mlp.h5
```
→ Kiểm tra lại đang chạy đúng thư mục `java-app/`, không phải thư mục con.

**OutOfMemoryError khi khởi động:**
```
java.lang.OutOfMemoryError: Java heap space
```
→ Tăng heap: `java -Xmx6g -jar ...`

**Browser hiện "API OFFLINE (DEMO MODE)":**
→ App chưa khởi động hoặc port 8080 bị chiếm. Kiểm tra: `curl http://localhost:8080/api/health`

**CSV upload không nhận kết quả đúng:**
→ Kiểm tra tên cột trong CSV khớp với danh sách trên. Dùng `console.log` trong browser để xem columns được parse.
