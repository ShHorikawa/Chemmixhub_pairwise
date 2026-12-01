"""
PADRE-XGB experiments for DrugSolubilityData.csv.

Selectable data split:
  SPLIT_METHOD = "random"       : 70/10/20 row-wise random split
  SPLIT_METHOD = "temperature"  : hold out temperatures from train
  SPLIT_METHOD = "molecular"    : hold out compounds appearing in mixture components
  SPLIT_METHOD = "5fold"        : 5-fold CV; each fold has an internal validation set

Selectable feature representation:
  FEATURE_MODE = "component_concat"
      Current/original implementation: descriptor blocks for components 0, 1, 2
      are concatenated, and composition values are separate features.
  FEATURE_MODE = "drug_plus_weighted_solvent"
      Keep component 0 (drug) descriptor separately; create a composition-
      weighted average of component 1 and 2 descriptors using comp_1/comp_2.
      This assumes comp_1 and comp_2 are the relative composition values of
      the two solvents. Verify their physical definition before calling them
      mole fractions (the CSV alone does not establish molar vs mass basis).

The five PADRE factors remain selectable below.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, KFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import NearestNeighbors
from xgboost import XGBRegressor


# ============================ SETTINGS ============================
CSV_PATH = "chemixhub/datasets/drug-solubility/raw_data/DrugSolubilityData.csv"

# Data split: "random", "temperature", "molecular", "5fold"
SPLIT_METHOD = "5fold"

# Feature representation:
# "component_concat" or "drug_plus_weighted_solvent"
FEATURE_MODE = "component_concat"

# PADRE factors
TRAIN_PAIR_METHOD = "kNN+Random"       # "Random" / "kNN+Random"
INFERENCE_ANCHOR_METHOD = "hyb"        # "random" / "hyb" / "kNN"
N_ANCHORS = 50                         # 1..200
AGGREGATION_WEIGHT = "inverse_distance" # "uniform" / "inverse_distance"
PAIRS_PER_SAMPLE = 10                  # 10 / 50

RANDOM_STATE = 42
N_FOLDS = 5
MAX_TRAIN_PAIRS = 300_000
BATCH_SIZE = 128
# ==================================================================


def validate_settings():
    if SPLIT_METHOD not in {"random", "temperature", "molecular", "5fold"}:
        raise ValueError("SPLIT_METHOD must be random/temperature/molecular/5fold.")
    if FEATURE_MODE not in {"component_concat", "drug_plus_weighted_solvent"}:
        raise ValueError("Unknown FEATURE_MODE.")
    if TRAIN_PAIR_METHOD not in {"Random", "kNN+Random"}:
        raise ValueError("TRAIN_PAIR_METHOD must be Random or kNN+Random.")
    if INFERENCE_ANCHOR_METHOD not in {"random", "hyb", "kNN"}:
        raise ValueError("Unknown INFERENCE_ANCHOR_METHOD.")
    if not 1 <= N_ANCHORS <= 200:
        raise ValueError("N_ANCHORS must be in [1, 200].")
    if AGGREGATION_WEIGHT not in {"uniform", "inverse_distance"}:
        raise ValueError("Unknown AGGREGATION_WEIGHT.")
    if PAIRS_PER_SAMPLE not in {10, 50}:
        raise ValueError("PAIRS_PER_SAMPLE must be 10 or 50.")


def rdkit_descriptors(smiles: str) -> np.ndarray:
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from rdkit.ML.Descriptors import MoleculeDescriptors

    if pd.isna(smiles) or not str(smiles).strip():
        return np.full(200, np.nan, dtype=np.float32)
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return np.full(200, np.nan, dtype=np.float32)
    names = [name for name, _ in Descriptors.descList][:200]
    calc = MoleculeDescriptors.MolecularDescriptorCalculator(names)
    values = np.asarray(calc.CalcDescriptors(mol), dtype=np.float32)
    values[~np.isfinite(values)] = np.nan
    return values


def canonical_smiles(smiles):
    """Canonical molecular identity for molecular holdout splitting."""
    if pd.isna(smiles) or not str(smiles).strip():
        return None
    from rdkit import Chem
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return str(smiles).strip()
    return Chem.MolToSmiles(mol, canonical=True)


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    desc = {}
    for col, prefix in [
        ("SMILES_0", "component0"),
        ("SMILES_1", "component1"),
        ("SMILES_2", "component2"),
    ]:
        arr = np.vstack([rdkit_descriptors(s) for s in df[col]])
        desc[prefix] = pd.DataFrame(
            arr, index=df.index,
            columns=[f"{prefix}_rdkit_{i:03d}" for i in range(200)]
        )

    temperature = df[["Temperature, K"]].astype(float).rename(
        columns={"Temperature, K": "temperature_K"}
    )

    if FEATURE_MODE == "component_concat":
        # Three component descriptor blocks remain independent.
        composition = df[["comp_0", "comp_1", "comp_2"]].astype(float)
        composition.columns = ["composition_0", "composition_1", "composition_2"]
        return pd.concat(
            [desc["component0"], desc["component1"], desc["component2"],
             composition, temperature], axis=1
        )

    # Drug descriptor is kept separate; solvent descriptors are blended.
    # comp_1 and comp_2 are normalized to sum to 1 row-wise.
    c1 = df["comp_1"].to_numpy(dtype=float)
    c2 = df["comp_2"].to_numpy(dtype=float)
    denom = c1 + c2
    w1 = np.divide(c1, denom, out=np.full_like(c1, 0.5), where=denom != 0)
    w2 = np.divide(c2, denom, out=np.full_like(c2, 0.5), where=denom != 0)

    d1 = desc["component1"].to_numpy(dtype=np.float32)
    d2 = desc["component2"].to_numpy(dtype=np.float32)
    # Missing solvent SMILES occur in rows where that solvent's composition
    # is zero in this dataset. Replace its descriptor with zero before blending.
    d1 = np.nan_to_num(d1, nan=0.0)
    d2 = np.nan_to_num(d2, nan=0.0)
    weighted_solvent = w1[:, None] * d1 + w2[:, None] * d2
    weighted_df = pd.DataFrame(
        weighted_solvent, index=df.index,
        columns=[f"weighted_solvent_rdkit_{i:03d}" for i in range(200)]
    )
    composition = pd.DataFrame(
        {"solvent1_fraction": w1, "solvent2_fraction": w2}, index=df.index
    )
    return pd.concat(
        [desc["component0"], weighted_df, composition, temperature], axis=1
    )


def random_pairs(n, n_pairs, rng):
    i = rng.integers(0, n, size=n_pairs)
    j = rng.integers(0, n, size=n_pairs)
    same = i == j
    while same.any():
        j[same] = rng.integers(0, n, size=int(same.sum()))
        same = i == j
    return i, j


def make_training_pairs(X, y, method, pairs_per_sample, seed):
    rng = np.random.default_rng(seed)
    n = len(y)
    if n < 2:
        raise ValueError("At least two training rows are needed.")
    n_pairs = min(n * pairs_per_sample, MAX_TRAIN_PAIRS)

    if method == "Random":
        i, j = random_pairs(n, n_pairs, rng)
    else:
        n_knn = n_pairs // 2
        n_rand = n_pairs - n_knn
        nn = NearestNeighbors(n_neighbors=2, metric="euclidean", n_jobs=-1).fit(X)
        nearest = nn.kneighbors(X, return_distance=False)[:, 1]
        i_knn = rng.integers(0, n, size=n_knn)
        j_knn = nearest[i_knn]
        i_rand, j_rand = random_pairs(n, n_rand, rng)
        i = np.concatenate([i_knn, i_rand])
        j = np.concatenate([j_knn, j_rand])
        order = rng.permutation(len(i))
        i, j = i[order], j[order]

    return (X[i] - X[j]).astype(np.float32), (y[i] - y[j]).astype(np.float32)


def choose_splits(df):
    """
    Return list of (train_idx, val_idx, test_idx, fold_label).
    Temperature split uses disjoint temperature values.
    Molecular split holds out compounds in any of SMILES_0/1/2 from train.
    For molecular split, a row is assigned to test if it contains any test
    molecule; otherwise to validation if it contains any validation molecule;
    otherwise it is eligible for training.
    """
    n = len(df)
    all_idx = np.arange(n)

    if SPLIT_METHOD == "random":
        trainval, test = train_test_split(
            all_idx, test_size=0.20, random_state=RANDOM_STATE
        )
        train, val = train_test_split(
            trainval, test_size=0.125, random_state=RANDOM_STATE
        )
        return [(train, val, test, "random")]

    if SPLIT_METHOD == "5fold":
        splits = []
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        for fold, (trainval, test) in enumerate(kf.split(all_idx), start=1):
            train, val = train_test_split(
                trainval, test_size=0.125, random_state=RANDOM_STATE + fold
            )
            splits.append((train, val, test, f"fold_{fold}"))
        return splits

    if SPLIT_METHOD == "temperature":
        unique_t = np.array(sorted(df["Temperature, K"].dropna().unique()))
        trainval_t, test_t = train_test_split(
            unique_t, test_size=0.20, random_state=RANDOM_STATE
        )
        train_t, val_t = train_test_split(
            trainval_t, test_size=0.125, random_state=RANDOM_STATE
        )
        train = np.flatnonzero(df["Temperature, K"].isin(train_t).to_numpy())
        val = np.flatnonzero(df["Temperature, K"].isin(val_t).to_numpy())
        test = np.flatnonzero(df["Temperature, K"].isin(test_t).to_numpy())
        return [(train, val, test, "temperature")]

    # Molecular holdout: split unique canonical molecules into 70/10/20 pools.
    smiles_cols = ["SMILES_0", "SMILES_1", "SMILES_2"]
    molecule_rows = []
    all_molecules = set()
    for _, row in df[smiles_cols].iterrows():
        mols = {canonical_smiles(row[c]) for c in smiles_cols}
        mols.discard(None)
        molecule_rows.append(mols)
        all_molecules.update(mols)

    molecules = np.array(sorted(all_molecules), dtype=object)
    trainval_mols, test_mols = train_test_split(
        molecules, test_size=0.20, random_state=RANDOM_STATE
    )
    train_mols, val_mols = train_test_split(
        trainval_mols, test_size=0.125, random_state=RANDOM_STATE
    )
    test_set, val_set = set(test_mols), set(val_mols)

    train_list, val_list, test_list = [], [], []
    for i, mols in enumerate(molecule_rows):
        if mols & test_set:
            test_list.append(i)
        elif mols & val_set:
            val_list.append(i)
        else:
            train_list.append(i)

    if min(len(train_list), len(val_list), len(test_list)) == 0:
        raise ValueError(
            "Molecular split produced an empty partition. Try another seed "
            "or review the molecular grouping rule."
        )
    return [(np.asarray(train_list), np.asarray(val_list),
             np.asarray(test_list), "molecular")]


def select_anchors(X_train, X_query, method, n_anchors, seed):
    n_use = min(n_anchors, len(X_train))
    rng = np.random.default_rng(seed)
    fixed_random = rng.choice(len(X_train), size=n_use, replace=False)

    if method == "random":
        return np.tile(fixed_random, (len(X_query), 1))

    if method == "kNN":
        nn = NearestNeighbors(n_neighbors=n_use, metric="euclidean", n_jobs=-1).fit(X_train)
        return nn.kneighbors(X_query, return_distance=False)

    n_near = n_use // 2
    n_rand = n_use - n_near
    if n_near:
        nn = NearestNeighbors(n_neighbors=n_near, metric="euclidean", n_jobs=-1).fit(X_train)
        near = nn.kneighbors(X_query, return_distance=False)
    else:
        near = np.empty((len(X_query), 0), dtype=int)

    selected = np.empty((len(X_query), n_use), dtype=int)
    for r in range(len(X_query)):
        near_set = set(near[r].tolist())
        available = np.asarray([a for a in fixed_random if a not in near_set], dtype=int)
        if len(available) < n_rand:
            available = np.asarray([a for a in range(len(X_train)) if a not in near_set])
        selected[r] = np.concatenate([near[r], available[:n_rand]])
    return selected


def predict_with_anchors(model, X_train, y_train, X_query,
                         method, n_anchors, aggregation, seed):
    n_use = min(n_anchors, len(X_train))
    anchor_idx = select_anchors(X_train, X_query, method, n_use, seed)
    pred = np.empty(len(X_query), dtype=np.float32)

    for start in range(0, len(X_query), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(X_query))
        q = X_query[start:end]
        ids = anchor_idx[start:end]
        xa = X_train[ids]
        ya = y_train[ids]
        delta_x = q[:, None, :] - xa
        delta_hat = model.predict(
            delta_x.reshape(-1, X_train.shape[1])
        ).reshape(len(q), n_use)
        dist = np.linalg.norm(delta_x, axis=2)

        if aggregation == "uniform":
            weights = np.full_like(dist, 1.0 / n_use, dtype=np.float64)
        else:
            zero = dist <= 1e-12
            weights = 1.0 / np.maximum(dist, 1e-12)
            weights /= weights.sum(axis=1, keepdims=True)
            has_zero = zero.any(axis=1)
            if has_zero.any():
                weights[has_zero] = zero[has_zero] / zero[has_zero].sum(
                    axis=1, keepdims=True
                )

        pred[start:end] = np.sum(weights * (ya + delta_hat), axis=1)
    return pred


def metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


def fit_and_evaluate(df, X_df, split):
    train_idx, val_idx, test_idx, label = split
    y = df["LogS"].to_numpy(dtype=np.float32)

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(imputer.fit_transform(X_df.iloc[train_idx])).astype(np.float32)
    X_val = scaler.transform(imputer.transform(X_df.iloc[val_idx])).astype(np.float32)
    X_test = scaler.transform(imputer.transform(X_df.iloc[test_idx])).astype(np.float32)
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

    X_pair, y_pair = make_training_pairs(
        X_train, y_train, TRAIN_PAIR_METHOD, PAIRS_PER_SAMPLE, RANDOM_STATE
    )
    X_val_pair, y_val_pair = make_training_pairs(
        X_val, y_val, "Random", 10, RANDOM_STATE + 100
    )

    model = XGBRegressor(
        objective="reg:squarederror",
        max_depth=10,
        learning_rate=0.05,
        n_estimators=4000,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
        eval_metric="mae",
        early_stopping_rounds=100,
    )
    model.fit(X_pair, y_pair, eval_set=[(X_val_pair, y_val_pair)], verbose=False)

    val_pred = predict_with_anchors(
        model, X_train, y_train, X_val,
        INFERENCE_ANCHOR_METHOD, N_ANCHORS, AGGREGATION_WEIGHT,
        RANDOM_STATE + 200
    )
    test_pred = predict_with_anchors(
        model, X_train, y_train, X_test,
        INFERENCE_ANCHOR_METHOD, N_ANCHORS, AGGREGATION_WEIGHT,
        RANDOM_STATE + 300
    )

    result = df.iloc[test_idx].copy()
    result["Predicted_LogS_PADRE"] = test_pred
    result["Absolute_Error"] = np.abs(y_test - test_pred)
    result["split_fold"] = label
    return metrics(y_val, val_pred), metrics(y_test, test_pred), result, {
        "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
        "best_iteration": getattr(model, "best_iteration", None)
    }


def main():
    validate_settings()
    df = pd.read_csv(CSV_PATH).dropna(subset=["LogS"]).reset_index(drop=True)
    X_df = make_features(df).replace([np.inf, -np.inf], np.nan)

    splits = choose_splits(df)
    val_rows, test_rows, prediction_frames = [], [], []

    for split in splits:
        label = split[3]
        print(f"\n========== {label} ==========")
        val_m, test_m, pred_df, sizes = fit_and_evaluate(df, X_df, split)
        print("Rows:", sizes)
        print("Validation:", val_m)
        print("Test:", test_m)
        val_rows.append({"fold": label, **val_m})
        test_rows.append({"fold": label, **test_m})
        prediction_frames.append(pred_df)

    val_table = pd.DataFrame(val_rows)
    test_table = pd.DataFrame(test_rows)
    pred_all = pd.concat(prediction_frames, axis=0)

    val_table.to_csv("padre_validation_metrics.csv", index=False)
    test_table.to_csv("padre_test_metrics.csv", index=False)
    pred_all.to_csv("drug_solubility_padre_predictions.csv", index=False)

    print("\n=== Test metrics ===")
    print(test_table.to_string(index=False))
    if SPLIT_METHOD == "5fold":
        print("\n5-fold mean:")
        print(test_table[["MAE", "RMSE", "R2"]].mean().to_string())
        print("\n5-fold standard deviation:")
        print(test_table[["MAE", "RMSE", "R2"]].std().to_string())
    print("\nSaved:")
    print("- padre_validation_metrics.csv")
    print("- padre_test_metrics.csv")
    print("- drug_solubility_padre_predictions.csv")


if __name__ == "__main__":
    main()
