package com.frauddetection.model;

import lombok.Data;
import java.util.Map;

@Data
public class TransactionRequest {

    // ── Identity ──────────────────────────────────────────────
    private String transactionId;

    // ── Numeric features ──────────────────────────────────────
    private double amount;                      // was: transaction_amount
    private double timeSinceLastTransaction;    // seconds since last tx
    private double spendingDeviationScore;      // was: avg_amount_deviation_sigma
    private double geoVelocityKmh;
    private double geoDistanceKm;
    private double sessionDurationSec;
    private int    cardsOnDevice30d;
    private int    failedAttemptsBeforeSuccess;
    private int    accountAge;                  // was: account_age_days
    private int    chargebackHistoryCount;
    private int    transactionHour;

    // ── Categorical features ──────────────────────────────────
    private String merchantCategory;           // grocery/travel/...
    private String merchantRiskScore;          // low/medium/high
    private String merchantCategoryVsHistory;  // consistent/new/unusual
    private String geoVelocityBin;
    private String geoDistanceBin;
    private String merchantLocation;           // domestic/foreign
    private String countryConsistency;
    private String ipAddressType;              // residential/datacenter/vpn/tor
    private String deviceFingerPrintMatch;
    private String sessionDurationBin;
    private String networkCarrierType;
    private String cvvMatchStatus;
    private String threeDsAuthResult;
    private String tokenizationUsed;
    private String transactionVelocity1h;
    private String timeOfTransaction;          // morning/afternoon/evening/night
    private String accountCredentialChangeRecency;
    private String cardPresentCnp;             // present/cnp
    private String orderShippingSpeed;
    private String segment;                    // A/B/C/D
    private String customerType;               // established/regular/new/guest

    // ── Device / Network / Auth ───────────────────────────────
    private String deviceType;                 // mobile/desktop/tablet/atm
    private String networkType;                // wifi/4g/5g/vpn/tor
    private String authMethod;                 // pin/biometric/otp/password/none

    // ── Extra raw numeric features (optional) ─────────────────
    private Map<String, Double> rawFeatures;
}
