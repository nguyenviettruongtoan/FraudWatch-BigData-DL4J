# ============================================================
# NOTEBOOK 3 — MULTI-CLASS CLASSIFIER (fraud_type)
# Dataset: CreditTransAct 15M rows
# Phân loại: Card-Not-Present / Bot-Card-Testing /
#            Account-Takeover / Geo-Velocity / Normal
# Chạy trên Kaggle GPU T4
# ============================================================

# ── CELL 1: Import ──────────────────────────────────────────
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, os, gc

print("TF version:", tf.__version__)
print("GPU:", tf.config.list_physical_devices('GPU'))

# ── CELL 2: Load Dataset ────────────────────────────────────
BASE = '/kaggle/input/creditransact'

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

df = pd.concat(dfs, ignore_index=True)
print(f"Total: {len(df):,} rows")
del dfs; gc.collect()

# ── CELL 3: Tạo multi-class label ───────────────────────────
# fraud_type = loại fraud nếu is_fraud=1, 'Normal' nếu is_fraud=0
print("fraud_type values:", df['fraud_type'].unique() if 'fraud_type' in df.columns else "N/A")

if 'fraud_type' in df.columns:
    df['label'] = df['fraud_type'].fillna('Normal')
    df.loc[df['is_fraud'] == 0, 'label'] = 'Normal'
else:
    # fallback nếu không có fraud_type
    df['label'] = df['is_fraud'].map({0: 'Normal', 1: 'Fraud'})

print("Label distribution:")
print(df['label'].value_counts())

# Encode label
le_label = LabelEncoder()
df['label_enc'] = le_label.fit_transform(df['label'])
num_classes = len(le_label.classes_)
print(f"\nClasses ({num_classes}): {le_label.classes_}")
joblib.dump(le_label, '/kaggle/working/label_encoder_mc.pkl')

# ── CELL 4: Preprocessing ───────────────────────────────────
DROP_COLS = ['transaction_id', 'timestamp', 'customer_id',
             'merchant_id', 'is_fraud', 'fraud_type', 'label']
df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

cat_cols = df.select_dtypes(include=['object','category']).columns.tolist()
cat_cols = [c for c in cat_cols if c != 'label_enc']

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))

df.fillna(df.median(numeric_only=True), inplace=True)

y = df['label_enc'].values.astype(np.int32)
X = df.drop(columns=['label_enc']).values.astype(np.float32)
print(f"X shape: {X.shape}, Classes: {num_classes}")
del df; gc.collect()

# Normalize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, '/kaggle/working/scaler_mc.pkl')
del X; gc.collect()

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
del X_scaled; gc.collect()

# Class weights
weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weight = {i: w for i, w in enumerate(weights)}
print(f"Class weights: {class_weight}")

# ── CELL 5: Build Multi-class MLP ───────────────────────────
input_dim = X_train.shape[1]

mc_model = keras.Sequential([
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

    keras.layers.Dense(num_classes, activation='softmax', name='output')
], name='fraud_multiclass')

mc_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy',
             tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name='top2_acc')]
)
mc_model.summary()

# ── CELL 6: Train ───────────────────────────────────────────
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_accuracy', patience=4,
        restore_best_weights=True, mode='max'
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=2
    ),
    keras.callbacks.ModelCheckpoint(
        '/kaggle/working/fraud_mc_best.h5',
        monitor='val_accuracy', save_best_only=True, mode='max'
    )
]

history = mc_model.fit(
    X_train, y_train,
    epochs=30,
    batch_size=4096,
    validation_split=0.1,
    class_weight=class_weight,
    callbacks=callbacks,
    verbose=1
)

# ── CELL 7: Evaluate ────────────────────────────────────────
print("\n=== EVALUATION ===")
y_pred = np.argmax(mc_model.predict(X_test, batch_size=4096), axis=1)
print(classification_report(y_test, y_pred,
      target_names=le_label.classes_))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le_label.classes_,
            yticklabels=le_label.classes_)
plt.title('Confusion Matrix — Fraud Type Classification')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('/kaggle/working/mc_confusion_matrix.png')
plt.show()

# Training history
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history['loss'], label='Train')
axes[0].plot(history.history['val_loss'], label='Val')
axes[0].set_title('Loss'); axes[0].legend()
axes[1].plot(history.history['accuracy'], label='Train')
axes[1].plot(history.history['val_accuracy'], label='Val')
axes[1].set_title('Accuracy'); axes[1].legend()
plt.savefig('/kaggle/working/mc_training.png')
plt.show()

# ── CELL 8: Save ────────────────────────────────────────────
mc_model.save('/kaggle/working/fraud_mc.h5')
print("\n✅ Files saved:")
print("  - fraud_mc.h5")
print("  - scaler_mc.pkl")
print("  - label_encoder_mc.pkl")
print(f"\nClass mapping: {dict(enumerate(le_label.classes_))}")
