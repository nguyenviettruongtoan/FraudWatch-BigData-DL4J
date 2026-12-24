# Models folder

Cần có các file sau:
├── fraud_mlp.h5        (hoặc fraud_mlp_best.h5)
├── fraud_ae.h5         (hoặc fraud_ae_best.h5)
├── fraud_mc.h5         (hoặc fraud_mc_best.h5)
└── scalers.json        ← Export từ Python sau khi train

## Cách tạo scalers.json (chạy Python 1 lần):

import joblib, numpy as np, json

s_mlp = joblib.load('scaler_mlp.pkl')
s_ae  = joblib.load('scaler_ae.pkl')
s_mc  = joblib.load('scaler_mc.pkl')
thresh = np.load('ae_threshold.npy')

json.dump({
    "mlp": {"mean": s_mlp.mean_.tolist(), "std": s_mlp.scale_.tolist()},
    "ae":  {"mean": s_ae.mean_.tolist(),  "std": s_ae.scale_.tolist()},
    "mc":  {"mean": s_mc.mean_.tolist(),  "std": s_mc.scale_.tolist()},
    "ae_threshold": float(thresh[0])
}, open('scalers.json','w'), indent=2)
