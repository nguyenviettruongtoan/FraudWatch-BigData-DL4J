package com.frauddetection.config;

import org.deeplearning4j.nn.modelimport.keras.KerasModelImport;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.nn.graph.ComputationGraph;
import org.deeplearning4j.ui.api.UIServer;
import org.deeplearning4j.ui.model.storage.InMemoryStatsStorage;
import org.springframework.context.annotation.Configuration;

import javax.annotation.PostConstruct;
import java.io.File;
import java.nio.file.Files;

@Configuration
public class ModelConfig {

    // ── Models ──────────────────────────────────────────────────────────────
    private MultiLayerNetwork mlpModel;
    private MultiLayerNetwork multiclassModel;
    private ComputationGraph  autoencoderModel;
    private double aeThreshold = AE_THRESHOLD_DEFAULT;

    // ── Scaler values từ Python StandardScaler (nhúng cứng, không cần file pkl) ─
    // MLP — 29 features
    private static final double[] MEAN_MLP = {158.31115862462727, 1.4964946, 1.3122974382451904, 4.2954702, 1.2675657333333334, 1.0888032, 43.58573055249966, 1.7862499333333333, 89.71327203695323, 1.0300496666666668, 1.5326264, 2.336362333333333, 2.5158968, 1.3655301333333334, 160.87763502709106, 1.3652584, 2.134461133333333, 2.0366414666666666, 0.5500592666666667, 2.523925333333333, 1.9268452666666667, 0.41195106666666664, 2.4041664, 1.3139661333333332, 2.7761369333333334, 2.1563592666666667, 2.438645, 1029.8790377333332, 0.15286286666666668};
    private static final double[] STD_MLP  = {361.65821317741, 0.6055569162659332, 1.8650116002735937, 2.499152195094424, 0.9223849042992467, 1.589791178636278, 216.23057150007693, 0.6029528801379601, 643.5743079099045, 0.2562517333922945, 0.9356875821321847, 1.1169277717834856, 1.3846498324184444, 0.8575634407777941, 155.50353661887894, 0.6120355391882405, 0.9756948311960634, 1.8187228310696102, 0.9665739167220795, 1.0381266999222951, 1.4552356687690127, 1.0326911374359997, 1.0954624842706262, 1.1959710979449782, 0.8889954597086529, 1.7165949181623468, 1.6744353368548828, 1100.1174625953388, 0.48683269952601005};

    // AE — 30 features (thêm 1 feature so với MLP/MC)
    private static final double[] MEAN_AE  = {158.31115862462727, 1.4964946, 1.3122974382451904, 4.2954702, 1.2675657333333334, 1.0888032, 43.58573055249966, 1.7862499333333333, 89.71327203695323, 1.0300496666666668, 1.5326264, 2.336362333333333, 2.5158968, 1.3655301333333334, 160.87763502709106, 1.3652584, 2.134461133333333, 2.0366414666666666, 0.5500592666666667, 2.523925333333333, 1.9268452666666667, 0.41195106666666664, 2.4041664, 1.3139661333333332, 2.7761369333333334, 2.1563592666666667, 2.438645, 1029.8790377333332, 0.15286286666666668, 0.1};
    private static final double[] STD_AE   = {361.65821317741, 0.6055569162659332, 1.8650116002735937, 2.499152195094424, 0.9223849042992467, 1.589791178636278, 216.23057150007693, 0.6029528801379601, 643.5743079099045, 0.2562517333922945, 0.9356875821321847, 1.1169277717834856, 1.3846498324184444, 0.8575634407777941, 155.50353661887894, 0.6120355391882405, 0.9756948311960634, 1.8187228310696102, 0.9665739167220795, 1.0381266999222951, 1.4552356687690127, 1.0326911374359997, 1.0954624842706262, 1.1959710979449782, 0.8889954597086529, 1.7165949181623468, 1.6744353368548828, 1100.1174625953388, 0.48683269952601005, 0.3000000000000001};

    // MC — 29 features (giống MLP)
    private static final double[] MEAN_MC  = {158.31115862462727, 1.4964946, 1.3122974382451904, 4.2954702, 1.2675657333333334, 1.0888032, 43.58573055249966, 1.7862499333333333, 89.71327203695323, 1.0300496666666668, 1.5326264, 2.336362333333333, 2.5158968, 1.3655301333333334, 160.87763502709106, 1.3652584, 2.134461133333333, 2.0366414666666666, 0.5500592666666667, 2.523925333333333, 1.9268452666666667, 0.41195106666666664, 2.4041664, 1.3139661333333332, 2.7761369333333334, 2.1563592666666667, 2.438645, 1029.8790377333332, 0.15286286666666668};
    private static final double[] STD_MC   = {361.65821317741, 0.6055569162659332, 1.8650116002735937, 2.499152195094424, 0.9223849042992467, 1.589791178636278, 216.23057150007693, 0.6029528801379601, 643.5743079099045, 0.2562517333922945, 0.9356875821321847, 1.1169277717834856, 1.3846498324184444, 0.8575634407777941, 155.50353661887894, 0.6120355391882405, 0.9756948311960634, 1.8187228310696102, 0.9665739167220795, 1.0381266999222951, 1.4552356687690127, 1.0326911374359997, 1.0954624842706262, 1.1959710979449782, 0.8889954597086529, 1.7165949181623468, 1.6744353368548828, 1100.1174625953388, 0.48683269952601005};

    private static final double AE_THRESHOLD_DEFAULT = 0.077000;

    // ── Load ────────────────────────────────────────────────────────────────
    @PostConstruct
    public void loadModels() {
        System.out.println("╔══════════════════════════════════════════════════╗");
        System.out.println("║    FraudWatch — Loading DL4J Models              ║");
        System.out.println("╚══════════════════════════════════════════════════╝");
        System.out.println("📁 Working dir: " + new File(".").getAbsolutePath());

        // ── 1. MLP ──────────────────────────────────────────────────────────
        try {
            // fraud_mlp_best.h5 trong Clone/MLP/ là Keras 3 — DL4J không đọc được
            // fraud_mlp.h5 ở thư mục gốc là Keras 2 đã patch — dùng cái này
            String path = resolve("models/fraud_mlp.h5");
            if (path != null) {
                System.out.println("🔄 Loading MLP: " + path);
                mlpModel = KerasModelImport.importKerasSequentialModelAndWeights(path, false);
                System.out.println("✅ MLP loaded — layers: " + mlpModel.getLayers().length);
            } else {
                System.err.println("❌ MLP: file not found");
            }
        } catch (Exception e) {
            System.err.println("❌ MLP FAILED: " + e.getMessage());
            printCause(e);
        }

        // ── 2. Autoencoder ──────────────────────────────────────────────────
        try {
            String path = resolve("models/fraud_ae_best.h5", "models/fraud_ae.h5");
            if (path != null) {
                System.out.println("🔄 Loading Autoencoder: " + path);
                autoencoderModel = KerasModelImport.importKerasModelAndWeights(path, false);
                System.out.println("✅ Autoencoder loaded — layers: " + autoencoderModel.getLayers().length);
            } else {
                System.err.println("❌ Autoencoder: file not found");
            }
        } catch (Exception e) {
            System.err.println("❌ Autoencoder FAILED: " + e.getMessage());
            printCause(e);
        }

        // ── 3. Multi-class ──────────────────────────────────────────────────
        try {
            String path = resolve("models/fraud_mc_best.h5", "models/fraud_mc.h5");
            if (path != null) {
                System.out.println("🔄 Loading Multi-class: " + path);
                multiclassModel = KerasModelImport.importKerasSequentialModelAndWeights(path, false);
                System.out.println("✅ Multi-class loaded — layers: " + multiclassModel.getLayers().length);
            } else {
                System.err.println("❌ Multi-class: file not found");
            }
        } catch (Exception e) {
            System.err.println("❌ Multi-class FAILED: " + e.getMessage());
            printCause(e);
        }

        // ── 4. AE Threshold ─────────────────────────────────────────────────
        try {
            File tf = new File("models/ae_threshold.txt");
            if (tf.exists()) {
                aeThreshold = Double.parseDouble(
                    new String(Files.readAllBytes(tf.toPath())).trim());
                System.out.println("✅ AE threshold (from file): " + aeThreshold);
            } else {
                aeThreshold = AE_THRESHOLD_DEFAULT;
                System.out.println("⚠️  ae_threshold.txt not found → using default: " + aeThreshold);
            }
        } catch (Exception e) {
            System.err.println("⚠️  Threshold error: " + e.getMessage());
        }

        // ── 5. DL4J UI ──────────────────────────────────────────────────────
        try {
            UIServer ui = UIServer.getInstance();
            ui.attach(new InMemoryStatsStorage());
            System.out.println("✅ DL4J UI: http://localhost:9000");
        } catch (Exception e) {
            System.out.println("⚠️  DL4J UI skipped: " + e.getMessage());
        }

        // ── Summary ─────────────────────────────────────────────────────────
        System.out.println("══════════════════════════════════════════");
        System.out.printf("  MLP:         %s%n", mlpModel         != null ? "✅ OK" : "❌ null");
        System.out.printf("  Autoencoder: %s%n", autoencoderModel != null ? "✅ OK" : "❌ null");
        System.out.printf("  Multi-class: %s%n", multiclassModel  != null ? "✅ OK" : "❌ null");
        System.out.printf("  AE Threshold: %.6f%n", aeThreshold);
        System.out.println("══════════════════════════════════════════");
    }

    // ── Helpers ─────────────────────────────────────────────────────────────
    private String resolve(String... candidates) {
        for (String p : candidates) {
            File f = new File(p);
            System.out.println("   Check: " + f.getAbsolutePath()
                + " → " + (f.exists() ? "FOUND (" + f.length()/1024 + " KB)" : "not found"));
            if (f.exists()) return p;
        }
        return null;
    }

    private void printCause(Throwable e) {
        Throwable c = e.getCause();
        while (c != null) {
            System.err.println("   Caused by: " + c.getClass().getSimpleName() + ": " + c.getMessage());
            c = c.getCause();
        }
        e.printStackTrace();
    }

    // ── Getters: models ─────────────────────────────────────────────────────
    public MultiLayerNetwork getMlpModel()         { return mlpModel; }
    public ComputationGraph  getAutoencoderModel() { return autoencoderModel; }
    public MultiLayerNetwork getMulticlassModel()  { return multiclassModel; }
    public double            getAeThreshold()      { return aeThreshold; }
    public boolean           isReady()             { return mlpModel != null; }

    // ── Getters: scalers (dùng trong FraudDetectorService.normalize()) ──────
    public double[] getMeanMlp() { return MEAN_MLP; }
    public double[] getStdMlp()  { return STD_MLP;  }
    public double[] getMeanAe()  { return MEAN_AE;  }
    public double[] getStdAe()   { return STD_AE;   }
    public double[] getMeanMc()  { return MEAN_MC;  }
    public double[] getStdMc()   { return STD_MC;   }
}
