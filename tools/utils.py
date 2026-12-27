import random

import numpy as np
import torch


def fix_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def _fmt_float(x, digits=4):
    import numpy as np
    if x is None:
        return 'nan'
    try:
        if not np.isfinite(x):
            return 'nan'
    except Exception:
        pass
    return f'{float(x):.{digits}f}'


def _loss_to_float(loss_value):
    if isinstance(loss_value, torch.Tensor):
        loss_value = loss_value.detach().cpu()

        if loss_value.numel() != 1:
            loss_value = loss_value.mean()

        return float(loss_value.item())

    return float(loss_value)


def _format_losses(epoch_losses):
    return ', '.join([
        f'{loss_name}: {loss_value:.6f}'
        for loss_name, loss_value in epoch_losses.items()
    ])


def log_results(logger, results, title='Results'):
    g = results['global']
    per_class = results['per_class']

    logger.info(title)
    logger.info(
        "    Global: OA=%s | Kappa=%s | mRecall=%s | mPrecision=%s | mF1=%s | mIoU=%s | mSpecificity=%s | mClassOA=%s | Pixels=%s",
        _fmt_float(g.get('OA')),
        _fmt_float(g.get('Kappa')),
        _fmt_float(g.get('mRecall')),
        _fmt_float(g.get('mPrecision')),
        _fmt_float(g.get('mF1')),
        _fmt_float(g.get('mIoU')),
        _fmt_float(g.get('mSpecificity')),
        _fmt_float(g.get('mClassOA')),
        int(g.get('TotalPixels', 0)) if g.get('TotalPixels', None) is not None else 'nan'
    )

    logger.info("    Per-class metrics:")
    for cls_name, cls_res in per_class.items():
        logger.info(
            "        %-10s Recall=%s | Precision=%s | Specificity=%s | F1=%s | IoU=%s | OA=%s | support=%s",
            cls_name,
            _fmt_float(cls_res.get('Recall')),
            _fmt_float(cls_res.get('Precision')),
            _fmt_float(cls_res.get('Specificity')),
            _fmt_float(cls_res.get('F1')),
            _fmt_float(cls_res.get('IoU')),
            _fmt_float(cls_res.get('OA')),
            int(cls_res.get('support', 0)) if cls_res.get('support', None) is not None else 'nan'
        )
