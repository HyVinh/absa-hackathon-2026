import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from absa_metrics import COLS, SCORED, SUBS, absa_f1, best_thresholds, enforce_nhac
from b3_ensemble import fit_bcts, fit_temperature, greedy_ensemble, score_tuned
from score_absa import paired, to_arrays

WEAK_LABELS = ["vi_tri_che", "tien_nghi_che", "gia_tri_che", "sach_se_che"]


def load_inputs(data_dir, outputs_dir, models):
    data_dir, outputs_dir = Path(data_dir), Path(outputs_dir)
    if len(set(models)) != len(models) or not models:
        raise ValueError("Danh sách model phải khác rỗng và không trùng tên")
    if any(Path(name).name != name or name in {".", ".."} for name in models):
        raise ValueError("Tên model phải là tên thư mục run trực tiếp dưới outputs")
    paths = [data_dir / "train.csv", data_dir / "folds.csv"]
    paths += [outputs_dir / model / "oof_logits.npy" for model in models]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Thiếu file:\n" + "\n".join(missing))
    train = pd.read_csv(paths[0], dtype={"id": str})
    folds = pd.read_csv(paths[1], dtype={"id": str})
    labels = [c for c in train.columns if c.endswith(("_nhac", "_khen", "_che"))]
    if labels != COLS or not {"id", "text"}.issubset(train.columns):
        raise ValueError("train.csv phải có id, text và 21 nhãn đúng thứ tự")
    if not {"id", "fold"}.issubset(folds.columns):
        raise ValueError("folds.csv phải có id và fold")
    for frame in (train, folds):
        if frame.id.isna().any() or not frame.id.is_unique:
            raise ValueError("id thiếu hoặc trùng trong train/folds")
    if set(train.id) != set(folds.id):
        raise ValueError("Tập id trong train và folds không khớp")
    if not train[COLS].isin([0, 1]).all().all():
        raise ValueError("Nhãn train phải là 0 hoặc 1")
    y = train[COLS].to_numpy(dtype=int)
    if not np.array_equal(y, enforce_nhac(y)):
        raise ValueError("Nhãn train vi phạm khen/chê => nhắc")
    fold_ids = pd.to_numeric(folds.set_index("id").loc[train.id, "fold"], errors="raise").to_numpy()
    if set(fold_ids) != set(range(5)):
        raise ValueError("Cần đủ fold 0, 1, 2, 3, 4")
    logits = []
    for path in paths[2:]:
        values = np.load(path, allow_pickle=False)
        if values.shape != y.shape or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
            raise ValueError(f"Logits sai shape/dtype hoặc chứa NaN/Inf: {path}")
        logits.append(values.astype(np.float64))
    provenance = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    return train, y, fold_ids.astype(int), np.stack(logits, axis=1), provenance


def calibrate_predictions(train_logits, y, target_logits, method):
    train_prob = np.empty_like(train_logits, dtype=float)
    target_prob = np.empty_like(target_logits, dtype=float)
    config = {}
    for offset, group in enumerate(SUBS):
        columns = np.arange(offset, len(COLS), 3)
        varying = columns[np.ptp(y[:, columns], axis=0) > 0]
        constant = columns[np.ptp(y[:, columns], axis=0) == 0]
        temperature, bias = 1.0, np.zeros(len(varying))
        if len(varying):
            if method == "bcts":
                temperature, bias = fit_bcts(train_logits[:, varying], y[:, varying], check=True)
            else:
                temperature = fit_temperature(train_logits[:, varying].ravel(), y[:, varying].ravel(), check=True)
            train_prob[:, varying] = expit(train_logits[:, varying] / temperature + bias)
            target_prob[:, varying] = expit(target_logits[:, varying] / temperature + bias)
        constant_prob = (y[:, constant].sum(axis=0) + 1.0) / (len(y) + 2.0)
        train_prob[:, constant] = constant_prob
        target_prob[:, constant] = constant_prob
        config[group] = {"columns": varying.tolist(), "temperature": temperature, "bias": bias.tolist(),
                         "constant_columns": constant.tolist(), "constant_prob": constant_prob.tolist()}
    if not np.isfinite(train_prob).all() or not np.isfinite(target_prob).all():
        raise RuntimeError("Calibration sinh xác suất không hữu hạn")
    return train_prob, target_prob, config


def fit_label_weights(prob, y, shared, penalty):
    weights = np.empty((len(COLS), prob.shape[1]))
    for j in range(len(COLS)):
        features = prob[:, :, j]

        def objective(w):
            p = np.clip(features @ w, 1e-12, 1 - 1e-12)
            loss = -np.mean(y[:, j] * np.log(p) + (1 - y[:, j]) * np.log1p(-p))
            return loss + penalty * np.sum((w - shared) ** 2)

        result = minimize(objective, shared, method="SLSQP", bounds=[(0, 1)] * len(shared),
                          constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                          options={"maxiter": 300, "ftol": 1e-9})
        if not result.success or not np.isfinite(result.x).all() or abs(result.x.sum() - 1) > 1e-5:
            raise RuntimeError(f"Trọng số nhãn {COLS[j]} không hội tụ: {result.message}")
        weights[j] = np.clip(result.x, 0, 1)
        weights[j] /= weights[j].sum()
    return weights


FIXED_WEIGHTS = None
SELECT = "greedy"


def equal_subset(y, oofs, tol, mode):
    names = list(oofs)
    avg = lambda S: sum(oofs[n] for n in S) / len(S)
    if mode == "eq-fwd":
        S, best = [], -1.0
        while True:
            cand = [(score_tuned(y, avg(S + [n]), tol), n) for n in names if n not in S]
            if not cand:
                break
            sc, n = max(cand)
            if S and sc <= best + 1e-5:
                break
            S.append(n); best = sc
    else:
        S = names[:]; best = score_tuned(y, avg(S), tol)
        while len(S) > 1:
            sc, n = max((score_tuned(y, avg([m for m in S if m != n]), tol), n) for n in S)
            if sc < best - 1e-5:
                break
            S.remove(n); best = max(best, sc)
    return {n: 1 / len(S) for n in S}


def fit_predict(logits, y, target_logits, models, method, parameter, calibration, smooth_tol):
    config = {"method": method, "parameter": parameter}
    if method == "stack":
        features = logits.reshape(len(logits), -1)
        target = target_logits.reshape(len(target_logits), -1)
        scaler = StandardScaler().fit(features)
        features, target = scaler.transform(features), scaler.transform(target)
        train_prob, target_prob = np.empty_like(y, dtype=float), np.empty((len(target), len(COLS)))
        heads = []
        for j in range(len(COLS)):
            if np.ptp(y[:, j]) == 0:
                p = float((y[:, j].sum() + 1) / (len(y) + 2))
                train_prob[:, j], target_prob[:, j] = p, p
                heads.append({"constant_prob": p})
                continue
            classifier = LogisticRegression(C=parameter, solver="lbfgs", max_iter=2000)
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                try:
                    classifier.fit(features, y[:, j])
                except ConvergenceWarning as error:
                    raise RuntimeError(f"Stacking {COLS[j]} không hội tụ") from error
            train_prob[:, j] = classifier.predict_proba(features)[:, 1]
            target_prob[:, j] = classifier.predict_proba(target)[:, 1]
            heads.append({"coef": classifier.coef_[0].tolist(), "intercept": float(classifier.intercept_[0])})
        config.update({"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "heads": heads})
    else:
        calibrated, targets, calibrators = [], [], {}
        for i, name in enumerate(models):
            source, target, fitted = calibrate_predictions(logits[:, i], y, target_logits[:, i], calibration)
            calibrated.append(source)
            targets.append(target)
            calibrators[name] = fitted
        oofs = dict(zip(models, calibrated))
        if FIXED_WEIGHTS:
            shared_dict = FIXED_WEIGHTS
        elif y[:, SCORED].any() and SELECT != "greedy":
            shared_dict = equal_subset(y, oofs, smooth_tol, SELECT)
        elif y[:, SCORED].any():
            shared_dict, _ = greedy_ensemble(y, oofs, smooth_tol)
        else:
            shared_dict = {name: 1 / len(models) for name in models}
            config["shared_weight_fallback"] = "uniform: no scored positives in fitting rows"
        shared = np.array([shared_dict.get(name, 0.0) for name in models])
        source, target = np.stack(calibrated, axis=1), np.stack(targets, axis=1)
        weights = np.tile(shared, (len(COLS), 1))
        if method == "per-label" and parameter is not None:
            weights = fit_label_weights(source, y, shared, parameter)
        train_prob = np.einsum("nmj,jm->nj", source, weights)
        target_prob = np.einsum("nmj,jm->nj", target, weights)
        config.update({"calibrators": calibrators, "weights": weights.tolist()})
    source_logit = logit(np.clip(train_prob, 1e-6, 1 - 1e-6))
    target_logit = logit(np.clip(target_prob, 1e-6, 1 - 1e-6))
    _, target_prob, final = calibrate_predictions(source_logit, y, target_logit, calibration)
    config["ensemble_calibration"] = final
    return target_prob, config


def crossfit_probabilities(logits, y, folds, models, method, parameter, calibration, smooth_tol):
    prob = np.empty_like(y, dtype=float)
    for fold in np.unique(folds):
        validation = folds == fold
        prob[validation], _ = fit_predict(logits[~validation], y[~validation], logits[validation], models,
                                         method, parameter, calibration, smooth_tol)
    return prob


def thresholds(y, prob, method, smooth_tol):
    if method != "f1-half":
        return best_thresholds(y, prob, smooth_tol=smooth_tol)
    result = np.full(len(COLS), 0.5)
    for j in SCORED:
        if y[:, j].sum() == 0:
            result[j] = 1.0
            continue
        order = np.argsort(-prob[:, j], kind="stable")
        sorted_prob = prob[order, j]
        counts = np.arange(1, len(y) + 1)
        tp = np.cumsum(y[order, j])
        endpoints = np.r_[sorted_prob[:-1] != sorted_prob[1:], True]
        f1 = 2 * tp / (counts + y[:, j].sum())
        result[j] = float(f1[endpoints].max() / 2)
    return result


def evaluate_fold(logits, y, folds, outer_fold, models, methods, c_grid, lambda_grid, calibration, smooth_tol):
    held_out = folds == outer_fold
    z_train, y_train, inner_folds = logits[~held_out], y[~held_out], folds[~held_out]
    greedy_inner = crossfit_probabilities(z_train, y_train, inner_folds, models, "greedy", None,
                                          calibration, smooth_tol)
    greedy_outer, greedy_config = fit_predict(z_train, y_train, logits[held_out], models, "greedy", None,
                                              calibration, smooth_tol)
    results = {}
    for method in ["baseline"] + methods:
        grid = [None]
        if method == "stack":
            grid = sorted(set(c_grid))
        if method == "per-label":
            grid = [None] + sorted(set(lambda_grid))
        best_score, selected, selected_threshold = -np.inf, None, None
        scores = []
        for parameter in grid:
            inner_prob = greedy_inner
            if method == "stack" or (method == "per-label" and parameter is not None):
                inner_prob = crossfit_probabilities(z_train, y_train, inner_folds, models, method, parameter,
                                                    calibration, smooth_tol)
            cutoff = thresholds(y_train, inner_prob, method, smooth_tol)
            score = absa_f1(y_train, enforce_nhac((inner_prob >= cutoff).astype(int)))
            scores.append({"parameter": parameter, "inner_selection_f1": finite_or_none(score)})
            ranking_score = score if np.isfinite(score) else -np.inf
            if selected_threshold is None or ranking_score > best_score:
                best_score, selected, selected_threshold = ranking_score, parameter, cutoff
        prob, config = greedy_outer, greedy_config
        if method == "stack" or (method == "per-label" and selected is not None):
            prob, config = fit_predict(z_train, y_train, logits[held_out], models, method, selected,
                                       calibration, smooth_tol)
        results[method] = {"prob": prob, "thresholds": selected_threshold,
                           "pred": enforce_nhac((prob >= selected_threshold).astype(int)),
                           "config": {"outer_fold": int(outer_fold), "selection": scores,
                                      "selected_parameter": selected, "fitted": config}}
    return results


def error_candidates(train, y, prob, pred, cutoffs, folds):
    rows, counts = [], []
    for label in WEAK_LABELS:
        j = COLS.index(label)
        for kind, truth, prediction in [("FN", 1, 0), ("FP", 0, 1)]:
            indices = np.flatnonzero((y[:, j] == truth) & (pred[:, j] == prediction))
            ranked = sorted(indices, key=lambda i: (prob[i, j] if kind == "FN" else -prob[i, j], str(train.id.iloc[i])))
            counts.append({"label": label, "kind": kind, "total": len(ranked), "selected": min(30, len(ranked))})
            for i in ranked[:30]:
                rows.append({"id": train.id.iloc[i], "fold": int(folds[i]), "label": label, "kind": kind,
                             "gold": truth, "probability": float(prob[i, j]), "threshold": float(cutoffs[i, j]),
                             "threshold_margin": float(prob[i, j] - cutoffs[i, j]),
                             "text": train.text.iloc[i], "cause": "chua_ro", "evidence": "", "reason": "", "suggested_label": ""})
    columns = ["id", "fold", "label", "kind", "gold", "probability", "threshold", "threshold_margin",
               "text", "cause", "evidence", "reason", "suggested_label"]
    return pd.DataFrame(rows, columns=columns), counts


def finite_or_none(value):
    return float(value) if np.isfinite(value) else None


def label_metrics(y, pred, prob):
    result = {}
    for j in SCORED:
        tp = int(((y[:, j] == 1) & (pred[:, j] == 1)).sum())
        fp = int(((y[:, j] == 0) & (pred[:, j] == 1)).sum())
        fn = int(((y[:, j] == 1) & (pred[:, j] == 0)).sum())
        result[COLS[j]] = {"tp": tp, "fp": fp, "fn": fn,
                           "precision": tp / (tp + fp) if tp + fp else None,
                           "recall": tp / (tp + fn) if tp + fn else None,
                           "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                           "average_precision": float(average_precision_score(y[:, j], prob[:, j])) if y[:, j].any() else None,
                           "brier": float(np.mean((prob[:, j] - y[:, j]) ** 2))}
        p = np.clip(prob[:, j], 1e-12, 1 - 1e-12)
        result[COLS[j]]["binary_log_loss"] = float(-np.mean(y[:, j] * np.log(p) + (1 - y[:, j]) * np.log1p(-p)))
    return result


def run_evaluation(args):
    global FIXED_WEIGHTS, SELECT
    SELECT = getattr(args, "select", "greedy")
    if args.weights:
        w = {k: float(v) for k, v in (x.split("=") for x in args.weights.split(","))}
        if set(w) != set(args.models):
            raise ValueError("--weights phải có đúng các model trong --models")
        FIXED_WEIGHTS = {k: v / sum(w.values()) for k, v in w.items()}
    if args.boot < 1 or args.seed < 0 or not np.isfinite(args.smooth_tol) or args.smooth_tol < 0:
        raise ValueError("--boot phải dương, --seed không âm, --smooth-tol hữu hạn và không âm")
    if any(not np.isfinite(x) or x <= 0 for x in args.stack_c + args.blend_lambda):
        raise ValueError("C và lambda phải hữu hạn và dương")
    outputs = Path(args.outputs) if args.outputs else Path(args.data) / "outputs"
    train, y, folds, logits, provenance = load_inputs(args.data, outputs, args.models)
    if not y[:, SCORED].any():
        raise ValueError("Cần ít nhất một nhãn khen/chê dương để chấm F1")
    methods = list(dict.fromkeys(args.oof_methods))
    names = ["baseline"] + methods
    probabilities = {name: np.empty_like(y, dtype=float) for name in names}
    predictions = {name: np.empty_like(y) for name in names}
    cutoffs = {name: np.empty_like(y, dtype=float) for name in names}
    configs = {name: [] for name in names}
    start = time.perf_counter()
    for outer_fold in range(5):
        print(f"OOF outer fold {outer_fold}: fit hậu xử lý trên 4 fold còn lại", flush=True)
        result = evaluate_fold(logits, y, folds, outer_fold, args.models, methods,
                               args.stack_c, args.blend_lambda, args.calib, args.smooth_tol)
        mask = folds == outer_fold
        for name in names:
            probabilities[name][mask] = result[name]["prob"]
            predictions[name][mask] = result[name]["pred"]
            cutoffs[name][mask] = result[name]["thresholds"]
            configs[name].append(result[name]["config"])
    gold = to_arrays(pd.DataFrame(y, columns=COLS))[1]
    baseline = to_arrays(pd.DataFrame(predictions["baseline"], columns=COLS))[1]
    baseline_score = absa_f1(y, predictions["baseline"])
    report = {"evaluation": "nested_postprocessing_fixed_oof", "rows": len(y), "models": args.models,
              "columns": COLS, "seed": args.seed, "bootstrap_samples": args.boot,
              "calibration": args.calib, "smooth_tol": args.smooth_tol,
              "stack_c": args.stack_c, "blend_lambda": args.blend_lambda, "input_sha256": provenance,
              "library_versions": {name: version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn"]},
              "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                for name in ["oof_ensemble.py", "b3_ensemble.py", "absa_metrics.py", "score_absa.py"]},
              "row_order_assumption": "Logits follow the original train.csv row order; npy has no ids.",
              "limitations": ["Base encoder training is not nested; cross-fold dependencies remain.",
                              "Inner pooled F1 tunes parameters and thresholds; only outer F1 is reported as evaluation.",
                              "Bootstrap conditions on fixed predictions; selecting among candidates adds selection bias."],
              "methods": {}}
    errors = {}
    for name in names:
        score = absa_f1(y, predictions[name])
        item = {"absa_f1": score, "delta_vs_baseline": score - baseline_score,
                "per_label": label_metrics(y, predictions[name], probabilities[name]),
                "fold_f1": [finite_or_none(absa_f1(y[folds == f], predictions[name][folds == f])) for f in range(5)]}
        if name != "baseline":
            converted = to_arrays(pd.DataFrame(predictions[name], columns=COLS))[1]
            probability, low, high = paired(gold, converted, baseline, args.boot, args.seed)
            valid_bootstrap = bool(np.isfinite([probability, low, high]).all())
            item.update({"bootstrap_probability_gt_baseline": probability if valid_bootstrap else None,
                         "delta_ci95": [finite_or_none(low), finite_or_none(high)],
                         "bootstrap_valid": valid_bootstrap,
                         "meets_prompt_criterion": bool(valid_bootstrap and score > baseline_score and probability >= 0.9)})
        errors[name], item["error_counts"] = error_candidates(train, y, probabilities[name], predictions[name], cutoffs[name], folds)
        report["methods"][name] = item
        print(f"{name}: F1={score:.6f}, delta={score - baseline_score:+.6f}", flush=True)
    report["elapsed_seconds"] = time.perf_counter() - start
    output_root = Path(args.oof_out) if args.oof_out else outputs / "ensemble_oof_eval"
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pending_", dir=output_root) as temporary:
        staging = Path(temporary)
        for name in names:
            np.save(staging / f"{name}_prob.npy", probabilities[name])
            np.save(staging / f"{name}_thresholds.npy", cutoffs[name])
            frame = pd.DataFrame(predictions[name], columns=COLS)
            frame.insert(0, "id", train.id.to_numpy())
            frame.to_csv(staging / f"{name}_predictions.csv", index=False)
            errors[name].to_csv(staging / f"{name}_errors.csv", index=False)
        (staging / "fold_config.json").write_text(json.dumps(configs, ensure_ascii=False, indent=2, allow_nan=False))
        (staging / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        destination = output_root / staging.name.replace(".pending_", "run_", 1)
        staging.rename(destination)
    print(f"Đã lưu đánh giá OOF: {destination.resolve()}", flush=True)
    return destination
