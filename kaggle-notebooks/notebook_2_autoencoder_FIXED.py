# ============================================================
# NOTEBOOK 2 — AUTOENCODER ANOMALY DETECTION  (FIXED)
# Dataset: CreditTransAct — credit_card_fraud.parquet
# Source:  https://data.mendeley.com/datasets/y64bbnm2s3/1
# Chạy trên Kaggle GPU T4 — TK riêng, song song với NB 1+3
# ============================================================

# ── CELL 1: Import ──────────────────────────────────────────
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, confusion_matrix,
                             classification_report, f1_score)
import matplotlib.pyplot as plt
import joblib, os, gc

print("TF version:", tf.__version__)
print("GPU:", tf.config.list_physical_devices('GPU'))

# ── CELL 2: Load Dataset ────────────────────────────────────
# ✅ FIX: thống nhất dùng parquet (nhanh hơn CSV)
FILE = '/kaggle/input/dataset/credit_card_fraud.parquet'
# Nếu chỉ có CSV thì dùng:
# FILE = '/kaggle/input/dataset/credit_card_fraud.csv'

print("Loading dataset...")
if FILE.endswith('.parquet'):
    df = pd.read_parquet(FILE)
else:
    df = pd.read_csv(FILE)

print(f"Total rows:  {len(df):,}")
print(f"Columns:     {df.columns.tolist()}")
print(f"Fraud rate:  {df['is_fraud'].mean()*100:.2f}%")
print(f"\nSegment distribution:")
print(df['segment'].value_counts())

# ── CELL 3: Preprocessing ───────────────────────────────────
DROP_COLS = ['transaction_id', 'customer_id', 'segment']
df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
cat_cols = [c for c in cat_cols if c != 'is_fraud']
print(f"Categorical cols ({len(cat_cols)}): {cat_cols}")

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))

df.fillna(df.median(numeric_only=True), inplace=True)

y = df['is_fraud'].values.astype(np.int32)
X = df.drop(columns=['is_fraud']).values.astype(np.float32)
print(f"X shape: {X.shape}")
del df; gc.collect()

# Normalize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, '/kaggle/working/scaler_ae.pkl')
del X; gc.collect()

# ── CELL 4: Split normal vs fraud ───────────────────────────
X_normal = X_scaled[y == 0]
X_fraud  = X_scaled[y == 1]

print(f"Normal transactions: {len(X_normal):,}")
print(f"Fraud transactions:  {len(X_fraud):,}")

X_train, X_val = train_test_split(X_normal, test_size=0.1, random_state=42)

# Test set: 100K normal + tất cả fraud
X_test = np.vstack([X_normal[:100_000], X_fraud])
y_test = np.array([0]*100_000 + [1]*len(X_fraud))

print(f"Train: {X_train.shape}")
print(f"Val:   {X_val.shape}")
print(f"Test:  {X_test.shape}")
del X_scaled, X_normal; gc.collect()

# ── CELL 5: Build Autoencoder ───────────────────────────────
input_dim = X_train.shape[1]

inputs  = keras.layers.Input(shape=(input_dim,), name='input')
x       = keras.layers.Dense(128, activation='relu')(inputs)
x       = keras.layers.BatchNormalization()(x)
x       = keras.layers.Dense(64,  activation='relu')(x)
x       = keras.layers.Dense(32,  activation='relu')(x)
encoded = keras.layers.Dense(16,  activation='relu', name='bottleneck')(x)

x       = keras.layers.Dense(32,  activation='relu')(encoded)
x       = keras.layers.Dense(64,  activation='relu')(x)
x       = keras.layers.Dense(128, activation='relu')(x)
decoded = keras.layers.Dense(input_dim, activation='linear', name='output')(x)

autoencoder = keras.Model(inputs, decoded, name='fraud_autoencoder')

autoencoder.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='mse',
    metrics=['mae']
)
autoencoder.summary()

# ── CELL 6: Train ───────────────────────────────────────────
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=4,
        restore_best_weights=True
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=2
    ),
    keras.callbacks.ModelCheckpoint(
        '/kaggle/working/fraud_ae_best.h5',
        monitor='val_loss', save_best_only=True
    )
]

history = autoencoder.fit(
    X_train, X_train,
    epochs=30,
    batch_size=4096,
    validation_data=(X_val, X_val),
    callbacks=callbacks,
    verbose=1
)

# ── CELL 7: Tìm Threshold tối ưu ───────────────────────────
print("\n=== FINDING OPTIMAL THRESHOLD ===")
X_recon    = autoencoder.predict(X_test, batch_size=4096)
mse_scores = np.mean(np.power(X_test - X_recon, 2), axis=1)

print(f"MSE Normal — mean: {mse_scores[y_test==0].mean():.6f}")
print(f"MSE Fraud  — mean: {mse_scores[y_test==1].mean():.6f}")

best_f1, best_threshold = 0, 0
for pct in np.arange(90, 99.5, 0.5):
    thresh = np.percentile(mse_scores[y_test==0], pct)
    y_pred = (mse_scores > thresh).astype(int)
    f1 = f1_score(y_test, y_pred)
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = thresh

print(f"\nBest threshold: {best_threshold:.6f}")
print(f"Best F1 Score:  {best_f1:.4f}")

y_pred_final = (mse_scores > best_threshold).astype(int)
print(classification_report(y_test, y_pred_final, target_names=['Normal','Fraud']))
print(f"AUC-ROC: {roc_auc_score(y_test, mse_scores):.4f}")

# Save threshold dạng txt để Java đọc được
np.save('/kaggle/working/ae_threshold.npy', np.array([best_threshold]))
with open('/kaggle/working/ae_threshold.txt', 'w') as f:
    f.write(str(best_threshold))
print(f"Threshold saved: {best_threshold}")

# ── CELL 8: Plot ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history['loss'],     label='Train Loss')
axes[0].plot(history.history['val_loss'], label='Val Loss')
axes[0].set_title('Autoencoder Training Loss')
axes[0].legend()

axes[1].hist(mse_scores[y_test==0], bins=100, alpha=0.6,
             label='Normal', color='green', density=True)
axes[1].hist(mse_scores[y_test==1], bins=100, alpha=0.6,
             label='Fraud',  color='red',   density=True)
axes[1].axvline(best_threshold, color='black', linestyle='--',
                label=f'Threshold={best_threshold:.4f}')
axes[1].set_title('MSE Distribution: Normal vs Fraud')
axes[1].legend()
plt.tight_layout()
plt.savefig('/kaggle/working/ae_analysis.png')
plt.show()

# ── CELL 9: Save ────────────────────────────────────────────
autoencoder.save('/kaggle/working/fraud_ae.h5')
print("\n✅ Files saved — download từ Kaggle Output tab:")
print("  - /kaggle/working/fraud_ae.h5")
print("  - /kaggle/working/scaler_ae.pkl")
print("  - /kaggle/working/ae_threshold.txt   ← Java đọc cái này")
print("  - /kaggle/working/ae_threshold.npy")
print("  - /kaggle/working/ae_analysis.png")
