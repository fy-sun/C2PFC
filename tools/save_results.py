def init_history(dataset_cfg, loss_names=('loss',)):
    history = {
        'round': [],
    }

    for loss_name in loss_names:
        history[loss_name] = []

    history.update({
        'OA': [],
        'Kappa': [],
        'mRecall': [],
        'mPrecision': [],
        'mF1': [],
        'mIoU': [],
        'mSpecificity': [],
        'mClassOA': [],
    })

    for label in dataset_cfg.labels:
        history[f'Recall_{label}'] = []
        history[f'Precision_{label}'] = []
        history[f'Specificity_{label}'] = []
        history[f'F1_{label}'] = []
        history[f'IoU_{label}'] = []
        history[f'OA_{label}'] = []

    return history


def update_history(dataset_cfg, history, epoch, epoch_losses, loss_names, results_val=None):
    history['round'].append(epoch)

    if not isinstance(epoch_losses, dict):
        epoch_losses = {'loss': epoch_losses}

    for loss_name in loss_names:
        history[loss_name].append(float(epoch_losses[loss_name]))

    if results_val is not None:
        g = results_val['global']
        pc = results_val['per_class']

        history['OA'].append(g.get('OA', 0.0))
        history['Kappa'].append(g.get('Kappa', 0.0))
        history['mRecall'].append(g.get('mRecall', 0.0))
        history['mPrecision'].append(g.get('mPrecision', 0.0))
        history['mF1'].append(g.get('mF1', 0.0))
        history['mIoU'].append(g.get('mIoU', 0.0))
        history['mSpecificity'].append(g.get('mSpecificity', 0.0))
        history['mClassOA'].append(g.get('mClassOA', 0.0))

        for label in dataset_cfg.labels:
            cls = pc[label]
            history[f'Recall_{label}'].append(cls.get('Recall', 0.0))
            history[f'Precision_{label}'].append(cls.get('Precision', 0.0))
            history[f'Specificity_{label}'].append(cls.get('Specificity', 0.0))
            history[f'F1_{label}'].append(cls.get('F1', 0.0))
            history[f'IoU_{label}'].append(cls.get('IoU', 0.0))
            history[f'OA_{label}'].append(cls.get('OA', 0.0))

    else:
        history['OA'].append(0.0)
        history['Kappa'].append(0.0)
        history['mRecall'].append(0.0)
        history['mPrecision'].append(0.0)
        history['mF1'].append(0.0)
        history['mIoU'].append(0.0)
        history['mSpecificity'].append(0.0)
        history['mClassOA'].append(0.0)

        for label in dataset_cfg.labels:
            history[f'Recall_{label}'].append(0.0)
            history[f'Precision_{label}'].append(0.0)
            history[f'Specificity_{label}'].append(0.0)
            history[f'F1_{label}'].append(0.0)
            history[f'IoU_{label}'].append(0.0)
            history[f'OA_{label}'].append(0.0)

    return history
