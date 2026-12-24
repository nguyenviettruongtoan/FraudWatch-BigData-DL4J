package com.frauddetection.controller;

import com.frauddetection.model.TransactionRequest;
import com.frauddetection.service.FraudDetectorService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.Map;

@RestController
@CrossOrigin(origins = "*")   // HTML demo gọi được từ localhost
@RequestMapping("/api")
public class FraudController {

    @Autowired
    private FraudDetectorService detector;

    // ── POST /api/predict ────────────────────────────────────
    // HTML gửi transaction → trả kết quả fraud
    @PostMapping("/predict")
    public ResponseEntity<Map<String, Object>> predict(
            @RequestBody TransactionRequest request) {
        try {
            Map<String, Object> result = detector.predict(request);
            return ResponseEntity.ok(result);
        } catch (Exception e) {
            return ResponseEntity.internalServerError()
                .body(Map.of("error", e.getMessage()));
        }
    }

    // ── GET /api/stats ───────────────────────────────────────
    // Thống kê realtime: tổng fraud/normal, recent transactions
    @GetMapping("/stats")
    public ResponseEntity<Map<String, Object>> stats() {
        return ResponseEntity.ok(detector.getStats());
    }

    // ── GET /api/model/info ──────────────────────────────────
    // Thông tin model đang load
    @GetMapping("/model/info")
    public ResponseEntity<Map<String, Object>> modelInfo() {
        return ResponseEntity.ok(detector.getModelInfo());
    }

    // ── GET /api/health ──────────────────────────────────────
    @GetMapping("/health")
    public ResponseEntity<Map<String, Object>> health() {
        return ResponseEntity.ok(Map.of(
            "status",  "UP",
            "message", "FraudWatch DL4J đang chạy"
        ));
    }
}
