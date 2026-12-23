"""Benchmark evaluation suite for ECHO (Tables IV-XI, Q6 matched-FRR, Q7 splits, Q8 calibrators)."""

import argparse
import glob
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader

from models.echo_net import TrafficDataset, TrafficUnifiedEngine, calibrate_thresholds


def extract_scores(
    model: TrafficUnifiedEngine,
    loader: DataLoader,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference and return (max_cosines, predicted_classes, ground_truth_labels)."""
    model.eval()
    all_scores, all_preds, all_labels = [], [], []
    with torch.no_grad():
        for seq_x, stat_x, labels in loader:
            seq_x = seq_x.to(device, dtype=torch.float32)
            stat_x = stat_x.to(device, dtype=torch.float32)
            _, _, cosines = model(seq_x, stat_x, return_cos=True)
            max_cos, preds = torch.max(cosines, dim=1)
            all_scores.append(max_cos.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.numpy())
    if not all_scores:
        return np.array([]), np.array([]), np.array([])
    return (
        np.concatenate(all_scores),
        np.concatenate(all_preds),
        np.concatenate(all_labels),
    )


def evaluate_open_world(
    known_scores: np.ndarray,
    known_preds: np.ndarray,
    known_labels: np.ndarray,
    ood_scores: np.ndarray,
    ood_preds: np.ndarray,
    thresholds: Dict[int, float],
    tau_default: float = 0.50,
) -> Dict[str, float]:
    """Compute AC, Macro PR/RE/F1, TNR, and per-class false blocking (Mean / P95 FRR)."""
    known_taus = np.array([thresholds.get(int(p), tau_default) for p in known_preds])
    ood_taus = np.array([thresholds.get(int(p), tau_default) for p in ood_preds])

    known_accepted = known_scores >= known_taus
    ood_rejected = ood_scores < ood_taus

    acc_known = (
        float((known_preds[known_accepted] == known_labels[known_accepted]).mean() * 100.0)
        if known_accepted.any()
        else 0.0
    )
    if known_accepted.any():
        pr, re, f1, _ = precision_recall_fscore_support(
            known_labels[known_accepted],
            known_preds[known_accepted],
            average="macro",
            zero_division=0,
        )
    else:
        pr = re = f1 = 0.0

    tnr = float(ood_rejected.mean() * 100.0) if len(ood_rejected) > 0 else 0.0

    # Per-class false blocking rate (FRR) across all known classes
    per_class_frr = []
    for c in np.unique(known_labels):
        c_mask = known_labels == c
        if c_mask.sum() > 0:
            per_class_frr.append(float((~known_accepted[c_mask]).mean() * 100.0))

    return {
        "AC": acc_known,
        "PR": float(pr * 100.0),
        "RE": float(re * 100.0),
        "F1": float(f1 * 100.0),
        "TNR": tnr,
        "Overall_FRR": float((~known_accepted).mean() * 100.0),
        "PerClass_FRR_Mean": float(np.mean(per_class_frr)) if per_class_frr else 0.0,
        "PerClass_FRR_P95": float(np.percentile(per_class_frr, 95)) if per_class_frr else 0.0,
    }


def evaluate_matched_operating_points(
    val_scores: np.ndarray,
    val_labels: np.ndarray,
    test_known_scores: np.ndarray,
    test_known_preds: np.ndarray,
    test_ood_scores: np.ndarray,
    test_ood_preds: np.ndarray,
    alphas: Tuple[float, ...] = (0.01, 0.05),
) -> Dict[str, float]:
    """Q6: Evaluate AUROC, validation-tuned matched-FRR TNR, and exact test-set TNR@5%FRR."""
    y_true = np.concatenate([np.ones(len(test_known_scores)), np.zeros(len(test_ood_scores))])
    y_score = np.concatenate([test_known_scores, test_ood_scores])
    results: Dict[str, float] = {"AUROC": float(roc_auc_score(y_true, y_score) * 100.0)}

    for alpha in alphas:
        # Per-class validation quantile thresholds
        per_class_taus = {}
        global_tau = float(np.quantile(val_scores, alpha))
        for c in np.unique(val_labels):
            c_scores = val_scores[val_labels == c]
            per_class_taus[int(c)] = float(np.quantile(c_scores, alpha)) if len(c_scores) >= 5 else global_tau

        k_taus = np.array([per_class_taus.get(int(p), global_tau) for p in test_known_preds])
        o_taus = np.array([per_class_taus.get(int(p), global_tau) for p in test_ood_preds])

        tag = int(round(alpha * 100))
        results[f"ValTuned_{tag}FRR_TNR"] = float((test_ood_scores < o_taus).mean() * 100.0)
        results[f"ValTuned_{tag}FRR_RealizedFRR"] = float((test_known_scores < k_taus).mean() * 100.0)

    # Exact matched test-set TNR at 5% global FRR
    exact_tau5 = float(np.quantile(test_known_scores, 0.05))
    results["ExactMatched_5FRR_TNR"] = float((test_ood_scores < exact_tau5).mean() * 100.0)
    return results


def partition_homologous_files(
    data_dir: str,
    num_known: int = 140,
    seed: int = 42,
    withheld_classes: List[str] = None,
) -> Tuple[List[str], List[str]]:
    """Split .pt class files in data_dir into known and homologous unknown subsets (Q7)."""
    all_files = sorted([os.path.basename(f) for f in glob.glob(os.path.join(data_dir, "*.pt"))])
    if withheld_classes:
        withheld_set = set(withheld_classes)
        ood_files = [f for f in all_files if any(cls_name in f for cls_name in withheld_set)]
        known_files = [f for f in all_files if f not in set(ood_files)]
        return known_files, ood_files

    rng = random.Random(seed)
    num_ood = len(all_files) - num_known
    ood_set = set(rng.sample(all_files, num_ood))
    known_files = [f for f in all_files if f not in ood_set]
    ood_files = [f for f in all_files if f in ood_set]
    return known_files, ood_files


def main():
    parser = argparse.ArgumentParser(description="ECHO Open-World & Robustness Benchmark Evaluator")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained model .pth")
    parser.add_argument("--val_dir", type=str, required=True, help="Weeks 1-2 validation feature directory")
    parser.add_argument("--test_dir", type=str, required=True, help="Live test window feature directory")
    parser.add_argument("--ood_dir", type=str, default="", help="External OOD feature directory")
    parser.add_argument("--homologous_split", action="store_true", help="Run 140/40 homologous split on test_dir")
    parser.add_argument("--num_classes", type=int, default=180, help="Number of known classes in model head")
    parser.add_argument("--num_known", type=int, default=140, help="Known classes for homologous split")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for homologous partition")
    parser.add_argument("--withheld_classes", type=str, default="", help="Comma-separated withheld service names")
    parser.add_argument("--k_coef", type=float, default=3.0, help="Boundary coefficient K")
    parser.add_argument("--tau_min", type=float, default=0.50, help="Static safeguard floor tau_min")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model = TrafficUnifiedEngine(num_classes=args.num_classes).float().to(args.device)
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model.load_state_dict(state, strict=False)

    if args.homologous_split:
        withheld = [s.strip() for s in args.withheld_classes.split(",") if s.strip()]
        known_files, ood_files = partition_homologous_files(args.test_dir, args.num_known, args.seed, withheld)
        val_ds = TrafficDataset(args.val_dir, allowed_files=known_files)
        test_known_ds = TrafficDataset(args.test_dir, allowed_files=known_files)
        test_ood_ds = TrafficDataset(args.test_dir, allowed_files=ood_files)
    else:
        val_ds = TrafficDataset(args.val_dir)
        test_known_ds = TrafficDataset(args.test_dir)
        test_ood_ds = TrafficDataset(args.ood_dir)

    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    known_loader = DataLoader(test_known_ds, batch_size=args.batch_size, shuffle=False)
    ood_loader = DataLoader(test_ood_ds, batch_size=args.batch_size, shuffle=False)

    val_scores, _, val_labels = extract_scores(model, val_loader, args.device)
    k_scores, k_preds, k_labels = extract_scores(model, known_loader, args.device)
    o_scores, o_preds, _ = extract_scores(model, ood_loader, args.device)

    scores_by_class = {int(c): val_scores[val_labels == c] for c in np.unique(val_labels)}

    print("\n=== Open-World Evaluation: Mean/Std vs. Median/MAD (Q8) ===")
    for mode in ("mean_std", "median_mad"):
        taus, floor_rate = calibrate_thresholds(
            scores_by_class, args.num_classes, k_coef=args.k_coef, tau_min=args.tau_min, mode=mode
        )
        metrics = evaluate_open_world(k_scores, k_preds, k_labels, o_scores, o_preds, taus, args.tau_min)
        print(
            f"[{mode:10s}] AC={metrics['AC']:.2f}% | F1={metrics['F1']:.2f}% | TNR={metrics['TNR']:.2f}% | "
            f"PerClass FRR (Mean/P95)={metrics['PerClass_FRR_Mean']:.2f}%/{metrics['PerClass_FRR_P95']:.2f}% | "
            f"FloorHit={floor_rate:.2f}%"
        )

    print("\n=== Matched Operating Points & AUROC (Q6) ===")
    mop = evaluate_matched_operating_points(val_scores, val_labels, k_scores, k_preds, o_scores, o_preds)
    for k, v in mop.items():
        print(f"  {k}: {v:.2f}%")


if __name__ == "__main__":
    main()
