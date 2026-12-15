import os
"""hmof_min_co2_adsp final: recipe frozen on VAL (runs/gl_hmof_min_val.py): mean of Huber on log(y+0.01) and L2 on sqrt(y),
LightGBM 3000 trees, refit on TRAIN+VAL, predict TEST, write the csv, score ONCE. Test labels are read only after predictions exist."""
import sys, json, zipfile, numpy as np, time, lightgbm as lgb
R = os.environ.get("HMOF_DATA_DIR", "./data")
D = np.load(f"{R}/hmof/hmof_struct.npz"); ids = D["ids"]; pos = {k: i for i, k in enumerate(ids.tolist())}
ia, ib = np.load(f"{R}/hmof/idx_a.npy"), np.load(f"{R}/hmof/idx_b.npy"); Fa, Fb = np.load(f"{R}/hmof/f_a.npy"), np.load(f"{R}/hmof/f_b.npy")
X = np.full((len(ids), Fa.shape[1]), np.nan, np.float32); X[ia] = Fa; X[ib] = Fb
s = json.loads(zipfile.ZipFile(f"{R}/t6_dl/hmof_min_co2_adsp.json.zip").read("hmof_min_co2_adsp.json"))
rows = lambda k: np.array([pos[x] for x in s[k]]); lab = lambda k: np.array([float(v) for v in s[k].values()])
A = np.vstack([X[rows("train")], X[rows("val")]]); y = np.r_[lab("train"), lab("val")]; B = X[rows("test")]; t0 = time.time()
def fit(obj, fwd, inv, **kw):
    m = lgb.LGBMRegressor(objective=obj, n_estimators=3000, learning_rate=0.05, num_leaves=127, min_child_samples=10, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.5, reg_lambda=1.0, n_jobs=2, verbose=-1, **kw).fit(A, fwd(y))
    return np.clip(inv(m.predict(B)), 0, None)
p = 0.5*(fit("huber", lambda v: np.log(v + 0.01), lambda v: np.exp(v) - 0.01, alpha=0.3) + fit("l2", np.sqrt, np.square))
out = f"{R}/hmof/AI-SinglePropertyPrediction-min_co2_adsp-hmof-test-mae.csv"
with open(out, "w") as f:
    f.write("id,prediction\n"); [f.write(f"{k},{v:.6f}\n") for k, v in zip(s["test"].keys(), p)]
yt = lab("test"); print("RESULT TEST MAE", round(float(np.abs(p - yt).mean()), 5), "n", len(yt), "sec", round(time.time() - t0), flush=True)
