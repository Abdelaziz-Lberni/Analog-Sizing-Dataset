"""Step 3 - train one model for one (circuit, split, seed) and write its predictions for the eval set.

Output folder: runs/<circuit>/<split>/s<seed>/<model>[ _ordered]/
    pred_params.csv        full parameter vectors to be SPICE-simulated (eval set order)
    pred_params_k<j>.csv   extra WGAN samples for best-of-k (only with --gan-k > 1)
    meta.json, history.json

Models: gan, lstm, lstm_T1, dense_eq, mlp, kan_add, kan
Ablation flag --ordered (regressors only): train on rows sorted by the paper's Euclidean distance
WITHOUT shuffling, to test whether the ordering of the data matters.

Usage examples:
    python s03_train.py --circuit opamp --split random --seed 0 --model lstm
    python s03_train.py --circuit miller --split grouped --seed 3 --model gan --gan-k 10
    python s03_train.py --circuit opamp --split random --seed 0 --model lstm --ordered
    python s03_train.py ... --epochs 3        # quick smoke test
"""
import argparse
import json
import os
import time

import numpy as np

from common import CIRCUITS, MinMax, free_to_full, load_dataset, load_splits, run_dir, save_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", required=True, choices=list(CIRCUITS))
    ap.add_argument("--split", required=True, choices=["random", "grouped"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model", required=True, choices=["gan", "lstm", "lstm_T1", "dense_eq", "mlp", "kan_add", "kan"])
    ap.add_argument("--ordered", action="store_true", help="train on distance-sorted rows without shuffling")
    ap.add_argument("--gan-k", type=int, default=1, help="number of WGAN samples per target (best-of-k)")
    ap.add_argument("--epochs", type=int, default=None, help="override max epochs (smoke tests)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    name = a.model + ("_ordered" if a.ordered else "")
    out = run_dir(a.circuit, a.split, a.seed, name)
    if os.path.exists(os.path.join(out, "pred_params.csv")) and not a.overwrite:
        print(f"exists, skipping: {out}")
        return
    os.makedirs(out, exist_ok=True)

    import tensorflow as tf
    from tensorflow import keras
    import models as M

    keras.utils.set_random_seed(a.seed)          # python, numpy and TF seeds (weight init, dropout, shuffling)

    ds = load_dataset(a.circuit)
    sp = load_splits(a.circuit)[a.split][str(a.seed)]
    free = CIRCUITS[a.circuit]["free_idx"]
    X, Y = ds["specs"], ds["params"][:, free]
    tr, va, ev = np.array(sp["train"]), np.array(sp["val"]), np.array(sp["eval"])
    if a.ordered:
        tr = tr[np.argsort(ds["d"][tr], kind="stable")]

    sx, sy = MinMax(X[tr]), MinMax(Y[tr])        # training statistics only
    xtr, ytr = sx.fwd(X[tr]).astype("float32"), sy.fwd(Y[tr]).astype("float32")
    xva, yva = sx.fwd(X[va]).astype("float32"), sy.fwd(Y[va]).astype("float32")
    xev = sx.fwd(X[ev]).astype("float32")

    t0 = time.time()
    hist = {}
    if a.model == "gan":
        if a.ordered:
            raise SystemExit("--ordered is only defined for the regressors")
        G, hist = M.train_wgan(xtr, ytr, a.circuit, a.epochs or M.COMMON["epochs"], a.seed)
        cond = tf.convert_to_tensor(xev)
        preds = [G([tf.random.normal([len(xev), M.COMMON["z_dim"]]), cond], training=False).numpy()
                 for _ in range(a.gan_k)]
    else:
        net = M.build_regressor(a.model, a.circuit, X.shape[1], Y.shape[1])
        lr = 1e-3 if a.model == "kan" else M.COMMON["lr"]
        net.compile(optimizer=keras.optimizers.Adam(lr), loss=M.combined_loss)
        bs = M.COMMON["batch"]
        dtr = tf.data.Dataset.from_tensor_slices((xtr, ytr))
        if not a.ordered:
            dtr = dtr.shuffle(2048, seed=a.seed, reshuffle_each_iteration=True)
        dtr = dtr.batch(bs, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
        dva = tf.data.Dataset.from_tensor_slices((xva, yva)).batch(bs)
        max_ep = a.epochs or (M.HP[a.circuit]["lstm_epochs"] if a.model.startswith(("lstm", "dense"))
                              else M.COMMON["epochs"])
        h = net.fit(dtr, validation_data=dva, epochs=max_ep, callbacks=M.regressor_callbacks(a.model), verbose=2)
        hist = {k: [float(v) for v in vals] for k, vals in h.history.items()}
        preds = [net.predict(xev, batch_size=256, verbose=0)]
        hist["n_params"] = int(net.count_params())

    for j, p in enumerate(preds):
        full = free_to_full(a.circuit, sy.inv(np.clip(p, -1, 1)))
        save_csv(os.path.join(out, "pred_params.csv" if j == 0 else f"pred_params_k{j}.csv"), full)

    meta = dict(vars(a), name=name, train_seconds=round(time.time() - t0, 1), n_train=len(tr), n_val=len(va),
                n_eval=len(ev), epochs_run=len(hist.get("loss", hist.get("gen_loss", []))),
                tf_version=tf.__version__)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=2)
    json.dump(hist, open(os.path.join(out, "history.json"), "w"))
    print(f"done: {out}  ({meta['train_seconds']} s, {meta['epochs_run']} epochs)")


if __name__ == "__main__":
    main()
