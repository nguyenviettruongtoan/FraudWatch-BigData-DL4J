# ============================================================
# NOTEBOOK 1 — MLP BINARY CLASSIFIER (is_fraud)
# Dataset: CreditTransAct 15M rows
# Chạy trên Kaggle GPU T4 — Full dataset
# ============================================================

# ── CELL 1: Import ──────────────────────────────────────────
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, roc_auc_score,
                             confusion_matrix, f1_score)
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import joblib, os, gc

print("TF version:", tf.__version__)
print("GPU:", tf.config.list_physical_devices('GPU'))

# ── CELL 2: Load Dataset ────────────────────────────────────
# Đường dẫn Kaggle sau khi upload CreditTransAct
BASE = '/kaggle/input/creditransact'   # chỉnh lại tên dataset thực tế

# Load từng segment rồi concat — tận dụng RAM 30GB Kaggle
print("Loading segments...")
dfs = []
for seg in ['A_Established', 'B_Regular', 'C_New', 'D_Guest']:
    path_parquet = f'{BASE}/segment_{seg}.parquet'
    path_csv     = f'{BASE}/segment_{seg}.csv'
    if os.path.exists(path_parquet):
        df_seg = pd.read_parquet(path_parquet)
    else:
        df_seg = pd.read_csv(path_csv)
    df_seg['segment'] = seg
    dfs.append(df_seg)
    print(f"  {seg}: {len(df_seg):,} rows")
    gc.collect()

df = pd.concat(dfs, ignore_index=True)
print(f"\nTotal: {len(df):,} rows | Columns: {df.columns.tolist()}")
print(f"Fraud rate: {df['is_fraud'].mean()*100:.2f}%")
del dfs; gc.collect()

# ── CELL 3: Kiểm tra cột ────────────────────────────────────
print(df.dtypes)
print(df.head(3))
print(df['is_fraud'].value_counts())

# ── CELL 4: Preprocessing ───────────────────────────────────
# Drop cột không cần cho MLP
DROP_COLS = ['transaction_id', 'timestamp', 'customer_id',
             'merchant_id', 'fraud_type']  # chỉnh nếu tên cột khác
df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

# Encode categorical
cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
cat_cols = [c for c in cat_cols if c != 'is_fraud']
print(f"Categorical columns: {cat_cols}")

le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    le_dict[col] = le

# Fill NaN
df.fillna(df.median(numeric_only=True), inplace=True)

# Features & Labels
y = df['is_fraud'].values.astype(np.int32)
X = df.drop(columns=['is_fraud']).values.astype(np.float32)
print(f"X shape: {X.shape}, y shape: {y.shape}")
del df; gc.collect()

# Normalize
scaler = StandardScaler()
X = scaler.fit_transform(X)
joblib.dump(scaler, '/kaggle/working/scaler_mlp.pkl')
print("Scaler saved!")

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")
del X; gc.collect()

# Class weights (xử lý imbalanced)
weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight = {0: weights[0], 1: weights[1]}
print(f"Class weights: {class_weight}")

# ── CELL 5: Build MLP Model ─────────────────────────────────
input_dim = X_train.shape[1]

mlp = keras.Sequential([
    keras.layers.Input(shape=(input_dim,)),

    keras.layers.Dense(256, activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.3),

    keras.layers.Dense(128, activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.25),

    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dropout(0.2),

    keras.layers.Dense(32, activation='relu'),

    keras.layers.Dense(1, activation='sigmoid', name='output')
], name='fraud_mlp')

mlp.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=[
        'accuracy',
        tf.keras.metrics.AUC(name='auc'),
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall')
    ]
)
mlp.summary()

# ── CELL 6: Train ───────────────────────────────────────────
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_auc', patience=4,
        restore_best_weights=True, mode='max'
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5,
        patience=2, min_lr=1e-6
    ),
    keras.callbacks.ModelCheckpoint(
        '/kaggle/working/fraud_mlp_best.h5',
        monitor='val_auc', save_best_only=True, mode='max'
    )
]

history = mlp.fit(
    X_train, y_train,
    epochs=30,
    batch_size=4096,        # batch lớn → nhanh hơn trên GPU
    validation_split=0.1,
    class_weight=class_weight,
    callbacks=callbacks,
    verbose=1
)

# ── CELL 7: Evaluate ────────────────────────────────────────
print("\n=== EVALUATION ===")
y_pred_prob = mlp.predict(X_test, batch_size=4096).flatten()
y_pred = (y_pred_prob > 0.5).astype(int)

print(classification_report(y_test, y_pred, target_names=['Normal', 'Fraud']))
print(f"AUC-ROC: {roc_auc_score(y_test, y_pred_prob):.4f}")
print(f"F1 Score: {f1_score(y_test, y_pred):.4f}")
print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

# Plot training history
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history['loss'], label='Train Loss')
axes[0].plot(history.history['val_loss'], label='Val Loss')
axes[0].set_title('Loss'); axes[0].legend()
axes[1].plot(history.history['auc'], label='Train AUC')
axes[1].plot(history.history['val_auc'], label='Val AUC')
axes[1].set_title('AUC'); axes[1].legend()
plt.savefig('/kaggle/working/mlp_training.png')
plt.show()

# ── CELL 8: Save Model ──────────────────────────────────────
mlp.save('/kaggle/working/fraud_mlp.h5')
print("✅ fraud_mlp.h5 saved!")
print("✅ scaler_mlp.pkl saved!")
print("\nDownload these files from Kaggle Output tab:")
print("  - /kaggle/working/fraud_mlp.h5")
print("  - /kaggle/working/scaler_mlp.pkl")
