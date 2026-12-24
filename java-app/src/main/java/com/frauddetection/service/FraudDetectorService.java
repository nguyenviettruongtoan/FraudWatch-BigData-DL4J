package com.frauddetection.service;

import com.frauddetection.config.ModelConfig;
import com.frauddetection.model.TransactionRequest;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

import java.util.*;

@Service
public class FraudDetectorService {

    private static final String[] FRAUD_TYPES = {
        "Account-Takeover", "Bot-Card-Testing",
        "Card-Not-Present", "Geo-Velocity", "Normal"
    };

    private long totalTransactions = 0;
    private long fraudCount        = 0;
    private long normalCount       = 0;
    private final List<Map<String, Object>> recentTransactions = new ArrayList<>();

    @Autowired
    private ModelConfig modelConfig;

    // ─────────────────────────────────────────────────────────
    // MAIN PREDICT
    // ─────────────────────────────────────────────────────────
    public Map<String, Object> predict(TransactionRequest req) {
        long t0 = System.currentTimeMillis();

        double[] raw = extractFeatures(req);  // 30 features (AE base)

        // ── 1. MLP — 29 features (không có segment) ──────────
        // FIX 2: dùng -1 thay 0.5 khi model null → tránh sai ensemble
        double mlpScore = -1;
        boolean mlpAvailable = false;
        if (modelConfig.getMlpModel() != null) {
            double[] featMlp  = Arrays.copyOf(raw, 29);
            double[] normMlp  = normalize(featMlp, modelConfig.getMeanMlp(), modelConfig.getStdMlp());
            INDArray inputMlp = Nd4j.create(normMlp, new int[]{1, normMlp.length});
            mlpScore = modelConfig.getMlpModel().output(inputMlp).getDouble(0);
            mlpAvailable = true;
        }

        // ── 2. Autoencoder — 30 features ─────────────────────
        double aeMse = 0.0;
        if (modelConfig.getAutoencoderModel() != null) {
            try {
                double[] normAe  = normalize(raw, modelConfig.getMeanAe(), modelConfig.getStdAe());
                INDArray inputAe = Nd4j.create(normAe, new int[]{1, normAe.length});
                INDArray[] outs  = modelConfig.getAutoencoderModel().output(inputAe);
                INDArray diff    = inputAe.sub(outs[0]);
                aeMse = diff.mul(diff).meanNumber().doubleValue();
            } catch (Exception e) {
                System.err.println("⚠️ AE error: " + e.getMessage());
            }
        }

        // ── 3. Multiclass — 29 features ──────────────────────
        String   fraudType  = "Normal";
        double[] classProbs = new double[FRAUD_TYPES.length];
        if (modelConfig.getMulticlassModel() != null) {
            try {
                double[] featMc  = Arrays.copyOf(raw, 29);
                double[] normMc  = normalize(featMc, modelConfig.getMeanMc(), modelConfig.getStdMc());
                INDArray inputMc = Nd4j.create(normMc, new int[]{1, normMc.length});
                INDArray mcOut   = modelConfig.getMulticlassModel().output(inputMc);
                int maxIdx = 0;
                for (int i = 0; i < Math.min(FRAUD_TYPES.length, (int) mcOut.length()); i++) {
                    classProbs[i] = mcOut.getDouble(i);
                    if (classProbs[i] > classProbs[maxIdx]) maxIdx = i;
                }
                fraudType = FRAUD_TYPES[maxIdx];
            } catch (Exception e) {
                System.err.println("⚠️ MC error: " + e.getMessage());
            }
        }

        // ── 4. Ensemble decision ──────────────────────────────
        // FIX 2: mlpAvailable = true khi MLP model đã chạy thành công
        boolean mlpFraud = mlpAvailable && mlpScore > 0.5;
        boolean aeFraud  = aeMse > modelConfig.getAeThreshold();
        boolean isFraud  = mlpFraud || aeFraud;

        // ── 5. Risk level ─────────────────────────────────────
        String riskLevel;
        if      ((mlpAvailable && mlpScore > 0.8) || aeMse > modelConfig.getAeThreshold() * 2) riskLevel = "CRITICAL";
        else if (isFraud)                                                                        riskLevel = "HIGH";
        else if (mlpAvailable && mlpScore > 0.3)                                                 riskLevel = "MEDIUM";
        else if (aeMse > modelConfig.getAeThreshold() * 0.7)                                    riskLevel = "MEDIUM";
        else                                                                                     riskLevel = "LOW";

        List<String> reasons = buildReasons(mlpScore, aeMse, req, modelConfig.getAeThreshold());
        updateStats(isFraud, req, mlpScore, aeMse, fraudType);

        // ── 6. Response ───────────────────────────────────────
        Map<String, Object> result = new LinkedHashMap<>();
        double amountUsd = req.getAmount() * USD_PER_VND;
        result.put("transaction_id",  "TX-" + System.currentTimeMillis());
        result.put("amount_vnd",      req.getAmount());
        result.put("amount_usd",      Math.round(amountUsd * 100.0) / 100.0);
        result.put("is_fraud",        isFraud);
        result.put("risk_level",      riskLevel);
        result.put("mlp_score",       mlpAvailable ? round4(mlpScore) : null);
        result.put("autoencoder_mse", round5(aeMse));
        result.put("ae_threshold",    modelConfig.getAeThreshold());
        result.put("fraud_type",      isFraud ? fraudType : "Normal");
        result.put("class_probs",     buildClassProbsMap(classProbs));
        result.put("reasons",         reasons);
        result.put("processing_ms",   System.currentTimeMillis() - t0);
        result.put("models_used",     getModelsUsed());
        return result;
    }

    // ─────────────────────────────────────────────────────────
    // FEATURE EXTRACTION — 30 features (AE base)
    //
    // Thứ tự khớp với notebook Python:
    // Numeric (9):     transaction_amount, avg_amount_deviation_sigma,
    //                  geo_velocity_kmh, geo_distance_km, session_duration_sec,
    //                  cards_on_device_30d, failed_attempts_before_success,
    //                  account_age_days, chargeback_history_count
    // Categorical (20): transaction_amount_bin, merchant_category,
    //                   merchant_risk_score, merchant_category_vs_history,
    //                   geo_velocity_bin, geo_distance_bin, merchant_location,
    //                   country_consistency, ip_address_type,
    //                   device_fingerprint_match, session_duration_bin,
    //                   network_carrier_type, cvv_match_status,
    //                   three_ds_auth_result, tokenization_used,
    //                   transaction_velocity_1h, time_of_transaction,
    //                   account_credential_change_recency, card_present_cnp,
    //                   order_shipping_speed
    // Extra (1, AE only): segment  → index 29
    //
    // MLP/MC dùng 29 đầu (Arrays.copyOf(raw, 29))
    // ─────────────────────────────────────────────────────────
    // Tỷ giá USD/VND — dataset CreditTransAct dùng USD
    private static final double USD_PER_VND = 1.0 / 25500.0;

    private double[] extractFeatures(TransactionRequest r) {
        // ── Convert amount VND → USD (dataset train bằng USD) ─
        double amountUsd = r.getAmount() * USD_PER_VND;

        // ── Convert km/h → bin (scaler mean=1.31 → expect bin 0-3) ──
        double velKmh  = r.getGeoVelocityKmh();
        double velBin  = velKmh < 50 ? 0 : velKmh < 200 ? 1 : velKmh < 500 ? 2 : 3;

        // ── Features thứ tự khớp CHÍNH XÁC với CSV CreditTransAct ──
        // Xác định từ scalers.json: mean[6]=43.58(timeSinceLastTx), mean[8]=89.71(geoDistKm)
        return new double[]{
            // ── Numeric 0-8 (thứ tự khớp CSV) ───────────────
            amountUsd,                                               // [0] mean=158 USD ✓
            r.getSpendingDeviationScore(),                           // [1] mean=1.50 sigma ✓
            velBin,                                                  // [2] mean=1.31 bin ✓
            r.getGeoDistanceKm(),                                    // [3] mean=4.30 km thật ✓
            encodeSessionBinNum(r.getSessionDurationSec()),          // [4] mean=1.27 bin ✓
            r.getCardsOnDevice30d(),                                 // [5] mean=1.09 count ✓
            r.getTimeSinceLastTransaction(),                         // [6] mean=43.58 seconds ✓
            encodeAccountAgeBin(r.getAccountAge()),                  // [7] mean=1.79 bin ✓
            r.getGeoDistanceKm(),                                    // [8] mean=89.71 → dùng km thật (AE)
            // ── Categorical 9-28 (encoded) ───────────────────
            encodeAmountBinUsd(amountUsd),                           // [9]  bin từ USD
            encodeMerchantCategory(r.getMerchantCategory()),         // [10]
            encodeMerchantRisk(r.getMerchantRiskScore()),            // [11]
            encodeMerchantVsHistory(r.getMerchantCategoryVsHistory()),// [12]
            encodeGeoVelocityBin(r.getGeoVelocityBin()),             // [13]
            encodeGeoDistanceBin(r.getGeoDistanceBin()),             // [14]
            encodeMerchantLocation(r.getMerchantLocation()),         // [15]
            encodeCountryConsistency(r.getCountryConsistency()),     // [16]
            encodeIpType(r.getIpAddressType()),                      // [17]
            encodeDeviceFingerprint(r.getDeviceFingerPrintMatch()),  // [18]
            encodeSessionBin(r.getSessionDurationBin()),             // [19]
            encodeNetworkCarrier(r.getNetworkCarrierType()),         // [20]
            encodeCvv(r.getCvvMatchStatus()),                        // [21]
            encode3ds(r.getThreeDsAuthResult()),                     // [22]
            encodeTokenization(r.getTokenizationUsed()),             // [23]
            encodeVelocity1h(r.getTransactionVelocity1h()),          // [24]
            encodeTimeOfDay(r.getTimeOfTransaction()),               // [25]
            encodeCredentialChange(r.getAccountCredentialChangeRecency()), // [26]
            encodeCardPresent(r.getCardPresentCnp()),                // [27]
            encodeShipping(r.getOrderShippingSpeed()),               // [28]
            encodeSegment(r.getSegment())                            // [29] AE only
        };
    }

    // Session duration (giây) → bin 0-3
    private double encodeSessionBinNum(double sec) {
        if      (sec < 30)   return 0; // very_short
        else if (sec < 120)  return 1; // short
        else if (sec < 600)  return 2; // medium
        else                 return 3; // long
    }

    // Account age (ngày) → bin 0-3
    private double encodeAccountAgeBin(int days) {
        if      (days < 30)   return 0; // new
        else if (days < 180)  return 1; // recent
        else if (days < 730)  return 2; // established
        else                  return 3; // veteran
    }

    // Amount bin từ USD
    private double encodeAmountBinUsd(double usd) {
        if      (usd < 20)   return 0; // low      (~500k VND)
        else if (usd < 200)  return 1; // medium   (~5M VND)
        else if (usd < 2000) return 2; // high     (~50M VND)
        else                 return 3; // very_high
    }

    // ─────────────────────────────────────────────────────────
    // NORMALIZE — dùng scaler thật từ scalers.json
    // Nếu scaler null (chưa load) → identity (không normalize)
    // ─────────────────────────────────────────────────────────
    // FIX 3: normalize với kiểm tra feature count — log warn nếu mismatch
    private double[] normalize(double[] f, double[] mean, double[] std) {
        if (mean != null && f.length != mean.length) {
            System.err.printf("⚠️ Feature count mismatch: input=%d, scaler=%d — sẽ normalize %d đầu%n",
                f.length, mean.length, Math.min(f.length, mean.length));
        }
        double[] out = new double[f.length];
        for (int i = 0; i < f.length; i++) {
            if (mean == null || std == null || i >= mean.length) {
                out[i] = f[i];  // không có scaler → giữ nguyên
            } else {
                out[i] = std[i] != 0 ? (f[i] - mean[i]) / std[i] : 0.0;
            }
        }
        return out;
    }

    // ─────────────────────────────────────────────────────────
    // ENCODE HELPERS
    // ─────────────────────────────────────────────────────────
    private String safe(String v) { return v == null ? "" : v.trim().toLowerCase(); }

    // Đã thay bằng encodeAmountBinUsd() và encodeSessionBinNum() ở trên

    private double encodeMerchantCategory(String v) {
        String s = safe(v);
        if (s.equals("grocery"))       return 0;
        else if (s.equals("travel"))        return 1;
        else if (s.equals("entertainment")) return 2;
        else if (s.equals("retail"))        return 3;
        else if (s.equals("online"))        return 4;
        else if (s.equals("crypto"))        return 5;
        else if (s.equals("gaming"))        return 6;
        else if (s.equals("electronics"))   return 7;
        else                                return 0;
    }

    private double encodeMerchantRisk(String v) {
        String s = safe(v);
        if (s.equals("low"))    return 0;
        else if (s.equals("medium")) return 1;
        else if (s.equals("high"))   return 2;
        else                     return 0;
    }

    private double encodeMerchantVsHistory(String v) {
        String s = safe(v);
        if (s.equals("consistent")) return 0;
        else if (s.equals("new"))        return 1;
        else if (s.equals("unusual"))    return 2;
        else                             return 0;
    }

    private double encodeGeoVelocityBin(String v) {
        String s = safe(v);
        if (s.equals("normal"))    return 0;
        else if (s.equals("fast"))      return 1;
        else if (s.equals("very_fast")) return 2;
        else if (s.equals("extreme"))   return 3;
        else                            return 0;
    }

    private double encodeGeoDistanceBin(String v) {
        String s = safe(v);
        if (s.equals("local"))         return 0;
        else if (s.equals("regional"))      return 1;
        else if (s.equals("national"))      return 2;
        else if (s.equals("international")) return 3;
        else                                return 0;
    }

    private double encodeMerchantLocation(String v) {
        return safe(v).equals("foreign") ? 1 : 0;
    }

    private double encodeCountryConsistency(String v) {
        return safe(v).equals("inconsistent") ? 1 : 0;
    }

    private double encodeIpType(String v) {
        String s = safe(v);
        if (s.equals("residential")) return 0;
        else if (s.equals("datacenter"))  return 1;
        else if (s.equals("vpn"))         return 2;
        else if (s.equals("tor"))         return 3;
        else                              return 0;
    }

    private double encodeDeviceFingerprint(String v) {
        String s = safe(v);
        if (s.equals("match"))    return 0;
        else if (s.equals("partial"))  return 1;
        else if (s.equals("mismatch")) return 2;
        else if (s.equals("new"))      return 3;
        else                           return 0;
    }

    private double encodeSessionBin(String v) {
        String s = safe(v);
        if (s.equals("very_short")) return 0;
        else if (s.equals("short"))      return 1;
        else if (s.equals("medium"))     return 2;
        else if (s.equals("long"))       return 3;
        else                             return 0;
    }

    private double encodeNetworkCarrier(String v) {
        String s = safe(v);
        if (s.equals("mobile"))    return 0;
        else if (s.equals("wifi"))      return 1;
        else if (s.equals("corporate")) return 2;
        else if (s.equals("unknown"))   return 3;
        else                            return 0;
    }

    private double encodeCvv(String v) {
        String s = safe(v);
        if (s.equals("match"))        return 0;
        else if (s.equals("mismatch"))     return 1;
        else if (s.equals("not_provided")) return 2;
        else                               return 0;
    }

    private double encode3ds(String v) {
        String s = safe(v);
        if (s.equals("success"))       return 0;
        else if (s.equals("failed"))        return 1;
        else if (s.equals("not_attempted")) return 2;
        else                                return 0;
    }

    private double encodeTokenization(String v) {
        return safe(v).equals("yes") ? 1 : 0;
    }

    private double encodeVelocity1h(String v) {
        String s = safe(v);
        if (s.equals("normal"))    return 0;
        else if (s.equals("elevated"))  return 1;
        else if (s.equals("high"))      return 2;
        else if (s.equals("very_high")) return 3;
        else if (s.equals("extreme"))   return 4;
        else                            return 0;
    }

    private double encodeTimeOfDay(String v) {
        String s = safe(v);
        if (s.equals("morning"))    return 0;
        else if (s.equals("afternoon"))  return 1;
        else if (s.equals("evening"))    return 2;
        else if (s.equals("night"))      return 3;
        else if (s.equals("late_night")) return 4;
        else                             return 0;
    }

    private double encodeCredentialChange(String v) {
        String s = safe(v);
        if (s.equals("never"))       return 0;
        else if (s.equals("old"))         return 1;
        else if (s.equals("recent"))      return 2;
        else if (s.equals("very_recent")) return 3;
        else                              return 0;
    }

    private double encodeCardPresent(String v) {
        return safe(v).equals("cnp") ? 1 : 0;
    }

    private double encodeShipping(String v) {
        String s = safe(v);
        if (s.equals("standard"))  return 0;
        else if (s.equals("express"))   return 1;
        else if (s.equals("overnight")) return 2;
        else if (s.equals("digital"))   return 3;
        else                            return 0;
    }

    private double encodeSegment(String v) {
        String s = safe(v);
        if (s.equals("a")) return 0;
        else if (s.equals("b")) return 1;
        else if (s.equals("c")) return 2;
        else if (s.equals("d")) return 3;
        else                     return 0;
    }

    // ─────────────────────────────────────────────────────────
    // REASONS
    // ─────────────────────────────────────────────────────────
    private List<String> buildReasons(double mlpScore, double aeMse,
                                      TransactionRequest r, double threshold) {
        List<String> reasons = new ArrayList<>();
        if (mlpScore > 0.5)
            reasons.add(String.format("MLP confidence: %.1f%%", mlpScore * 100));
        if (aeMse > threshold)
            reasons.add(String.format("AE MSE: %.5f > threshold %.5f", aeMse, threshold));
        if (r.getGeoVelocityKmh() > 500)
            reasons.add(String.format("Geo velocity bất thường: %.0f km/h", r.getGeoVelocityKmh()));
        if ("tor".equalsIgnoreCase(r.getIpAddressType()) || "vpn".equalsIgnoreCase(r.getIpAddressType()))
            reasons.add("IP type đáng ngờ: " + r.getIpAddressType().toUpperCase());
        if ("mismatch".equalsIgnoreCase(r.getCvvMatchStatus()))
            reasons.add("CVV không khớp");
        if ("mismatch".equalsIgnoreCase(r.getDeviceFingerPrintMatch()))
            reasons.add("Device fingerprint không khớp");
        if ("failed".equalsIgnoreCase(r.getThreeDsAuthResult()))
            reasons.add("3DS Authentication thất bại");
        if (r.getFailedAttemptsBeforeSuccess() > 2)
            reasons.add("Nhiều lần thử thất bại: " + r.getFailedAttemptsBeforeSuccess());
        if ("very_recent".equalsIgnoreCase(r.getAccountCredentialChangeRecency()))
            reasons.add("Thông tin tài khoản vừa thay đổi gần đây");
        if ("extreme".equalsIgnoreCase(r.getTransactionVelocity1h()))
            reasons.add("Velocity giao dịch cực cao trong 1 giờ");
        if (r.getChargebackHistoryCount() > 2)
            reasons.add("Lịch sử chargeback cao: " + r.getChargebackHistoryCount());
        if ("inconsistent".equalsIgnoreCase(r.getCountryConsistency()))
            reasons.add("Quốc gia giao dịch không nhất quán");
        if (r.getSpendingDeviationScore() > 3.0)
            reasons.add(String.format("Spending deviation cao: %.2fσ", r.getSpendingDeviationScore()));
        if (reasons.isEmpty())
            reasons.add("Không có dấu hiệu bất thường");
        return reasons;
    }

    // ─────────────────────────────────────────────────────────
    // STATS
    // ─────────────────────────────────────────────────────────
    private void updateStats(boolean isFraud, TransactionRequest req,
                             double mlpScore, double aeMse, String fraudType) {
        totalTransactions++;
        if (isFraud) fraudCount++; else normalCount++;

        Map<String, Object> tx = new LinkedHashMap<>();
        tx.put("id",         "TX-" + totalTransactions);
        tx.put("amount",     req.getAmount());
        tx.put("is_fraud",   isFraud);
        tx.put("mlp_score",  round4(mlpScore));
        tx.put("ae_mse",     round5(aeMse));
        tx.put("fraud_type", fraudType);
        tx.put("segment",    req.getSegment());
        tx.put("timestamp",  System.currentTimeMillis());

        recentTransactions.add(0, tx);
        if (recentTransactions.size() > 100)
            recentTransactions.remove(recentTransactions.size() - 1);
    }

    public Map<String, Object> getStats() {
        Map<String, Object> stats = new LinkedHashMap<>();
        stats.put("total",      totalTransactions);
        stats.put("fraud",      fraudCount);
        stats.put("normal",     normalCount);
        stats.put("fraud_rate", totalTransactions > 0
                               ? round4((double) fraudCount / totalTransactions * 100) : 0.0);
        stats.put("recent",     recentTransactions.subList(0, Math.min(20, recentTransactions.size())));
        return stats;
    }

    public Map<String, Object> getModelInfo() {
        Map<String, Object> info = new LinkedHashMap<>();
        info.put("mlp_loaded",        modelConfig.getMlpModel()         != null);
        info.put("autoencoder_loaded", modelConfig.getAutoencoderModel() != null);
        info.put("multiclass_loaded",  modelConfig.getMulticlassModel()  != null);
        info.put("scaler_loaded",      modelConfig.getMeanMlp()          != null);
        info.put("ae_threshold",       modelConfig.getAeThreshold());
        info.put("mlp_features",       29);
        info.put("ae_features",        30);
        info.put("mc_features",        29);
        info.put("fraud_types",        FRAUD_TYPES);
        info.put("framework",          "Deeplearning4j 1.0.0-M2.1");
        return info;
    }

    // ── UTILS ─────────────────────────────────────────────────
    private double round4(double v) { return Math.round(v * 10000.0)  / 10000.0; }
    private double round5(double v) { return Math.round(v * 100000.0) / 100000.0; }

    private List<String> getModelsUsed() {
        List<String> used = new ArrayList<>();
        if (modelConfig.getMlpModel()         != null) used.add("MLP");
        if (modelConfig.getAutoencoderModel() != null) used.add("Autoencoder");
        if (modelConfig.getMulticlassModel()  != null) used.add("MultiClass");
        return used;
    }

    private Map<String, Double> buildClassProbsMap(double[] probs) {
        Map<String, Double> map = new LinkedHashMap<>();
        for (int i = 0; i < Math.min(probs.length, FRAUD_TYPES.length); i++)
            map.put(FRAUD_TYPES[i], round4(probs[i]));
        return map;
    }
}
