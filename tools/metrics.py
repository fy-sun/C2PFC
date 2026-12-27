import numpy as np


def _safe_divide(num, den):
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    out = np.full_like(num, np.nan, dtype=np.float64)
    np.divide(num, den, out=out, where=(den != 0))
    return out


def _compute_from_cm(cm, label_values, average_exclude_indices=None):
    num_classes = len(label_values)
    average_exclude_indices = set(average_exclude_indices or [])

    total = cm.sum().astype(np.float64)
    diag = np.diag(cm).astype(np.float64)
    row_sum = cm.sum(axis=1).astype(np.float64)  # GT count
    col_sum = cm.sum(axis=0).astype(np.float64)  # Pred count

    TP = diag
    FN = row_sum - TP
    FP = col_sum - TP
    TN = total - TP - FP - FN

    # -------- global metrics --------
    OA_total = float(diag.sum() / total) if total > 0 else np.nan

    recall = _safe_divide(TP, TP + FN)
    precision = _safe_divide(TP, TP + FP)
    specificity = _safe_divide(TN, TN + FP)
    f1 = _safe_divide(2 * TP, 2 * TP + FP + FN)
    iou = _safe_divide(TP, TP + FP + FN)

    # one-vs-rest per-class accuracy
    oa_per_class = _safe_divide(TP + TN, TP + TN + FP + FN)

    # global kappa
    if total > 0:
        po = diag.sum() / total
        pe = np.sum(row_sum * col_sum) / (total * total)
        global_kappa = float((po - pe) / (1 - pe)) if not np.isclose(1 - pe, 0.0) else np.nan
    else:
        global_kappa = np.nan

    # -------- mean metrics --------
    mean_indices = [i for i in range(num_classes) if i not in average_exclude_indices]
    if len(mean_indices) == 0:
        raise ValueError("No valid classes left for mean metrics.")

    macro_recall = float(np.nanmean(recall[mean_indices]))
    macro_precision = float(np.nanmean(precision[mean_indices]))
    macro_f1 = float(np.nanmean(f1[mean_indices]))
    macro_iou = float(np.nanmean(iou[mean_indices]))
    macro_specificity = float(np.nanmean(specificity[mean_indices]))
    macro_oa_per_class = float(np.nanmean(oa_per_class[mean_indices]))

    # -------- package results --------
    global_metrics = {
        'OA': OA_total,
        'Kappa': global_kappa,
        'mRecall': macro_recall,
        'mPrecision': macro_precision,
        'mF1': macro_f1,
        'mIoU': macro_iou,
        'mSpecificity': macro_specificity,
        'mClassOA': macro_oa_per_class,
        'TotalPixels': int(total)
    }

    per_class_metrics = {}
    for i, name in enumerate(label_values):
        per_class_metrics[name] = {
            'support': int(row_sum[i]),  # GT pixel count
            'pred_count': int(col_sum[i]),  # predicted pixel count
            'TP': int(TP[i]),
            'FP': int(FP[i]),
            'FN': int(FN[i]),
            'TN': int(TN[i]),
            'Recall': float(recall[i]) if np.isfinite(recall[i]) else np.nan,
            'Precision': float(precision[i]) if np.isfinite(precision[i]) else np.nan,
            'Specificity': float(specificity[i]) if np.isfinite(specificity[i]) else np.nan,
            'F1': float(f1[i]) if np.isfinite(f1[i]) else np.nan,
            'IoU': float(iou[i]) if np.isfinite(iou[i]) else np.nan,
            'OA': float(oa_per_class[i]) if np.isfinite(oa_per_class[i]) else np.nan,
        }

    return {
        'global': global_metrics,
        'per_class': per_class_metrics,
        'confusion_matrix': cm
    }


def metrics_from_confusion_matrix(cm, label_values, num_classes, average_exclude_indices=None):
    """Compute dataset metrics from an accumulated confusion matrix."""
    label_values = list(label_values[:num_classes])
    cm = np.asarray(cm, dtype=np.int64)
    if cm.shape != (num_classes, num_classes):
        raise ValueError(f"cm shape must be {(num_classes, num_classes)}, got {cm.shape}")
    return _compute_from_cm(
        cm,
        label_values=label_values,
        average_exclude_indices=average_exclude_indices
    )
