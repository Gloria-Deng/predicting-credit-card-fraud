"""S6E11 credit-card fraud: one model per invocation, 5-fold OOF + test predictions.

Usage:
  python train_fraud.py --model lgbm_fe --threads 16 --data DIR --out DIR
Models: lgbm_fe, lgbm_raw, xgb_fe, cat_fe, hgb_fe
Writes {model}_oof.npy, {model}_test.npy, {model}_meta.json in --out.
"""
import argparse, json, os, time, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
TARGET = "is_fraud"
CAT_TOP = ["cvv_retry_count", "ip_country_mismatch", "is_foreign_transaction", "is_new_merchant",
           "billing_shipping_mismatch", "auth_method", "used_vpn", "is_ai_generated_scam_attempt",
           "merchant_category", "txn_count_last_24h"]
CONT = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]
DIGIT_COLS = ["merchant_risk_score", "velocity_score", "hours_since_last_txn", "amount_usd",
              "distance_from_home_km"]


def build_keys(both):
    """Factorised integer keys for target encoding (singles + pairs among the top-signal columns)."""
    P = {}
    for c in both.columns:
        if c in ("id",):
            continue
        codes, uniq = pd.factorize(both[c].astype(str))
        if len(uniq) <= len(both) // 2:
            P[c] = codes.astype("int32")
    for c in CONT:
        P[c + "_int"] = pd.factorize(np.round(both[c]).astype(int))[0].astype("int32")
        P[c + "_r10"] = pd.factorize(np.round(both[c] / 10).astype(int))[0].astype("int32")
    for c in ["merchant_risk_score", "velocity_score"]:
        P[c + "_int"] = pd.factorize(np.round(both[c]).astype(int))[0].astype("int32")
    for i, a in enumerate(CAT_TOP):
        for b in CAT_TOP[i + 1:]:
            P[a + "__" + b] = pd.factorize(both[a].astype(str) + "_" + both[b].astype(str))[0].astype("int32")
    return pd.DataFrame(P)


def digit_frame(d):
    return pd.DataFrame({("d1_" + c): (np.floor(d[c].values * 10 + 1e-6) % 10).astype("int8")
                         for c in DIGIT_COLS})


def orig_lookup(train, test, orig, prior):
    G = pd.DataFrame(index=train.index)
    GT = pd.DataFrame(index=test.index)
    for c in ["merchant_risk_score", "velocity_score", "customer_age"] + CAT_TOP:
        m = orig.groupby(orig[c].astype(str))[TARGET].agg(["sum", "size"])
        rate = (m["sum"] + 20 * prior) / (m["size"] + 20)
        G["orig_" + c] = train[c].astype(str).map(rate).fillna(prior).astype("float32").values
        GT["orig_" + c] = test[c].astype(str).map(rate).fillna(prior).astype("float32").values
    return G, GT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("lgbm_fe", "lgbm_raw", "xgb_fe", "cat_fe", "hgb_fe"), required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    train = pd.read_csv(os.path.join(args.data, "train.csv"))
    test = pd.read_csv(os.path.join(args.data, "test.csv"))
    y = train[TARGET].astype(int).values
    feats = [c for c in train.columns if c not in ("id", TARGET)]
    cat = train.select_dtypes("object").columns.tolist()
    boo = train.select_dtypes("bool").columns.tolist()
    print("train", train.shape, "test", test.shape, "cats", cat, "bools", boo, flush=True)

    X = train[feats].copy()
    XT = test[feats].copy()
    for d in (X, XT):
        d[boo] = d[boo].astype(int)
        for c in cat:
            d[c] = pd.Categorical(d[c], categories=sorted(train[c].unique()))
    D, DT = digit_frame(train), digit_frame(test)

    P = None
    G = GT = None
    orig_path = os.path.join(args.data, "orig", "credit_card_fraud_2026.csv")
    if os.path.exists(orig_path):
        orig = pd.read_csv(orig_path)
        orig = orig.rename(columns={"transaction_id": "id"})
        prior = float(orig[TARGET].mean())
        G, GT = orig_lookup(train, test, orig, prior)
        print("orig lookup cols", G.shape[1], "prior", round(prior, 4), flush=True)

    if args.model.endswith("_fe"):
        both = pd.concat([train[feats], test[feats]], ignore_index=True)
        P = build_keys(both)
        PT = P.iloc[len(train):].reset_index(drop=True)
        P = P.iloc[:len(train)].reset_index(drop=True)
        ENC = list(P.columns)
        print("target-encoding keys", len(ENC), flush=True)

    folds = list(StratifiedKFold(args.folds, shuffle=True, random_state=args.seed).split(X, y))
    oof = np.zeros(len(X))
    pred = np.zeros(len(XT))

    for k, (tr_i, va_i) in enumerate(folds):
        Xa, Xb = X.iloc[tr_i].reset_index(drop=True), X.iloc[va_i].reset_index(drop=True)
        Xt = XT.reset_index(drop=True)
        Da, Db, Dt = D.iloc[tr_i].reset_index(drop=True), D.iloc[va_i].reset_index(drop=True), DT.reset_index(drop=True)
        if G is not None:
            Ga, Gb, Gt = G.iloc[tr_i].reset_index(drop=True), G.iloc[va_i].reset_index(drop=True), GT.reset_index(drop=True)
        if P is not None:
            enc = TargetEncoder(target_type="binary", cv=5, random_state=0)
            A = enc.fit_transform(P.iloc[tr_i], y[tr_i])
            B = enc.transform(P.iloc[va_i])
            T = enc.transform(PT)
            A = pd.DataFrame(A, columns=["te_" + c for c in ENC]).astype("float32")
            B = pd.DataFrame(B, columns=["te_" + c for c in ENC]).astype("float32")
            T = pd.DataFrame(T, columns=["te_" + c for c in ENC]).astype("float32")
            Xa = pd.concat([Xa, A], axis=1)
            Xb = pd.concat([Xb, B], axis=1)
            Xt = pd.concat([Xt, T], axis=1)
        Xa = pd.concat([Xa, Da], axis=1); Xb = pd.concat([Xb, Db], axis=1); Xt = pd.concat([Xt, Dt], axis=1)
        if G is not None:
            Xa = pd.concat([Xa, Ga], axis=1); Xb = pd.concat([Xb, Gb], axis=1); Xt = pd.concat([Xt, Gt], axis=1)

        if args.model.startswith("lgbm"):
            import lightgbm as lgb
            m = lgb.LGBMClassifier(n_estimators=4000, learning_rate=0.03, num_leaves=63,
                                   min_child_samples=50, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.5, reg_lambda=1.0, n_jobs=args.threads,
                                   verbose=-1, random_state=args.seed + k)
            m.fit(Xa, y[tr_i], eval_set=[(Xb, y[va_i])], eval_metric="auc",
                  callbacks=[lgb.early_stopping(200, verbose=False)])
            vo = m.predict_proba(Xb)[:, 1]
            tp = m.predict_proba(Xt)[:, 1]
        elif args.model.startswith("xgb"):
            import xgboost as xgb
            m = xgb.XGBClassifier(n_estimators=4000, learning_rate=0.03, max_depth=6,
                                  min_child_weight=10, subsample=0.8, colsample_bytree=0.5,
                                  reg_lambda=1.0, tree_method="hist", n_jobs=args.threads,
                                  early_stopping_rounds=200, eval_metric="auc",
                                  random_state=args.seed + k, verbosity=0,
                                  enable_categorical=True, max_cat_to_onehot=1)
            m.fit(Xa, y[tr_i], eval_set=[(Xb, y[va_i])], verbose=False)
            vo = m.predict_proba(Xb)[:, 1]
            tp = m.predict_proba(Xt)[:, 1]
        elif args.model.startswith("cat"):
            from catboost import CatBoostClassifier, Pool
            cat_idx = [Xa.columns.get_loc(c) for c in cat if c in Xa.columns]
            pa = Pool(Xa, y[tr_i], cat_features=cat_idx)
            pb = Pool(Xb, y[va_i], cat_features=cat_idx)
            pt = Pool(Xt, cat_features=cat_idx)
            m = CatBoostClassifier(iterations=3000, learning_rate=0.04, depth=6, l2_leaf_reg=3,
                                   eval_metric="AUC", od_type="Iter", od_wait=200,
                                   thread_count=args.threads, random_seed=args.seed + k, verbose=200)
            m.fit(pa, eval_set=pb)
            vo = m.predict_proba(pb)[:, 1]
            tp = m.predict_proba(pt)[:, 1]
        elif args.model.startswith("hgb"):
            from sklearn.ensemble import HistGradientBoostingClassifier
            m = HistGradientBoostingClassifier(max_iter=2000, learning_rate=0.03, max_leaf_nodes=63,
                                               min_samples_leaf=50, l2_regularization=1.0,
                                               early_stopping=True, n_iter_no_change=100,
                                               validation_fraction=0.1, random_state=args.seed + k)
            num = Xa.select_dtypes(include=[np.number])
            m.fit(num, y[tr_i])
            vo = m.predict_proba(Xb.select_dtypes(include=[np.number]))[:, 1]
            tp = m.predict_proba(Xt.select_dtypes(include=[np.number]))[:, 1]
        else:
            raise SystemExit("unknown model " + args.model)
        oof[va_i] = vo
        pred += tp / len(folds)
        print("fold %d auc %.6f  (%.1f min elapsed)" % (
            k, roc_auc_score(y[va_i], vo), (time.time() - t0) / 60), flush=True)

    auc = roc_auc_score(y, oof)
    np.save(os.path.join(args.out, args.model + "_oof.npy"), oof.astype("float32"))
    np.save(os.path.join(args.out, args.model + "_test.npy"), pred.astype("float32"))
    json.dump({"model": args.model, "oof_auc": float(auc), "minutes": (time.time() - t0) / 60,
               "n_features": int(Xa.shape[1])},
              open(os.path.join(args.out, args.model + "_meta.json"), "w"), indent=1)
    print("OOF AUC %.6f  total %.1f min  (%d features)" % (auc, (time.time() - t0) / 60, Xa.shape[1]))


if __name__ == "__main__":
    main()
