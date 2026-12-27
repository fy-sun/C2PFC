import logging
import os

import numpy as np
import pandas as pd
import torch
from skimage import io
from sklearn.metrics import confusion_matrix

from tools.datasets import convert_to_color, sliding_window
from tools.losses import CrossEntropy2d, pixel_kl_loss
from tools.metrics import metrics_from_confusion_matrix
from tools.missing_simulation import build_missing_map, apply_missing_mask
from tools.save_results import init_history, update_history
from tools.utils import _loss_to_float, _format_losses, log_results

logging.captureWarnings(True)
logger = logging.getLogger(__name__)


def _safe_name(name):
    return str(name).replace(os.sep, '_').replace('/', '_').replace('\\', '_')


def _save_prediction_maps(pred, batch_ids, palette, save_dir, gt=None, ignore_index=-1):
    os.makedirs(save_dir, exist_ok=True)
    palette = {int(k): tuple(v) for k, v in palette.items()}
    for b, sample_id in enumerate(batch_ids):
        pred_to_save = np.asarray(pred[b]).copy()

        if gt is not None and int(ignore_index) in palette:
            void_mask = np.asarray(gt[b]) == int(ignore_index)
            pred_to_save[void_mask] = int(ignore_index)

        color_pred = convert_to_color(pred_to_save, palette)

        out_path = os.path.join(save_dir, f'{_safe_name(sample_id)}.png')
        io.imsave(out_path, color_pred, check_contrast=False)


def _accumulate_confusion_matrix(cm, pred, gt, num_classes, ignore_index=-1):
    pred = np.asarray(pred).reshape(-1)
    gt = np.asarray(gt).reshape(-1)
    valid = gt != int(ignore_index)
    valid &= (gt >= 0) & (gt < num_classes)
    valid &= (pred >= 0) & (pred < num_classes)
    if valid.any():
        cm += confusion_matrix(
            gt[valid],
            pred[valid],
            labels=np.arange(num_classes),
        )
    return cm


def _sliding_inference(model, img, dsm, window_size, stride_size, num_classes, missing_mask=None):
    if img.shape[0] != 1:
        raise ValueError('Sliding inference expects batch_size=1.')

    window_size = tuple(window_size)
    _, _, height, width = img.shape
    logits_sum = torch.zeros((1, num_classes, height, width), dtype=torch.float32, device=img.device)
    count = torch.zeros((1, 1, height, width), dtype=torch.float32, device=img.device)

    canvas = np.empty((height, width), dtype=np.uint8)
    for x, y, h, w in sliding_window(canvas, step=int(stride_size), window_size=window_size):
        img_patch = img[:, :, x:x + h, y:y + w]
        if dsm.ndim == 3:
            dsm_patch = dsm[:, x:x + h, y:y + w]
        elif dsm.ndim == 4:
            dsm_patch = dsm[:, :, x:x + h, y:y + w]
        else:
            raise ValueError(f'Unsupported DSM/SAR tensor ndim: {dsm.ndim}')

        logits = model(img_patch, dsm_patch, missing_mask=missing_mask)
        logits_sum[:, :, x:x + h, y:y + w] += logits
        count[:, :, x:x + h, y:y + w] += 1.0

    return logits_sum / count.clamp_min(1.0)


def test(dataset_cfg, model, test_loader=None, results_dir=None, scenario=None, save_predictions=False):
    was_training = model.training
    model.eval()

    dataset = test_loader.dataset
    sample_ids = dataset.ids
    # {sample_id1: [m_rgb, m_sar], sample_id2: [m_rgb, m_sar], ...}
    # 0: no missing, 1: missing
    missing_map = build_missing_map(sample_ids, scenario)
    use_sliding = bool(dataset.sliding_inference)

    ignore_index = int(dataset_cfg.ignore_index)

    cm = np.zeros((dataset_cfg.n_classes, dataset_cfg.n_classes), dtype=np.int64)
    palette = {int(k): tuple(v) for k, v in dataset_cfg.palette.items()}
    pred_dir = os.path.join(results_dir, 'predictions') if (results_dir is not None and save_predictions) else None

    with torch.no_grad():
        for img, dsm, gt, batch_ids in test_loader:
            img, dsm = img.cuda(), dsm.cuda()
            batch_ids = list(batch_ids)
            mask = torch.tensor(
                [missing_map[sid] for sid in batch_ids],
                device=img.device,
                dtype=img.dtype
            )  # [B, 2]
            img_masked, dsm_masked = apply_missing_mask(img, dsm, mask)

            if use_sliding:
                outs = _sliding_inference(
                    model=model,
                    img=img_masked,
                    dsm=dsm_masked,
                    window_size=getattr(dataset, 'window_size'),
                    stride_size=getattr(dataset, 'stride_size'),
                    num_classes=dataset_cfg.n_classes,
                    missing_mask=mask,
                )
            else:
                outs = model(img_masked, dsm_masked, missing_mask=mask)

            pred = np.argmax(outs.detach().cpu().numpy(), axis=1)
            gt_np = gt.cpu().numpy() if isinstance(gt, torch.Tensor) else np.asarray(gt)

            for b in range(pred.shape[0]):
                cm = _accumulate_confusion_matrix(
                    cm,
                    pred[b],
                    gt_np[b],
                    dataset_cfg.n_classes,
                    ignore_index=ignore_index,
                )

            if pred_dir is not None:
                _save_prediction_maps(
                    pred,
                    batch_ids,
                    palette,
                    pred_dir,
                    gt=gt_np,
                    ignore_index=ignore_index,
                )

    if was_training:
        model.train()

    return metrics_from_confusion_matrix(cm, dataset_cfg.labels, dataset_cfg.n_classes)


def _sliding_inference_unimodal(model, x, window_size, stride_size, num_classes):
    if x.shape[0] != 1:
        raise ValueError('Sliding inference expects batch_size=1.')

    if x.ndim == 3:
        x = x.unsqueeze(1)
    elif x.ndim != 4:
        raise ValueError(f'Unsupported input tensor ndim: {x.ndim}')

    window_size = tuple(window_size)
    _, _, height, width = x.shape
    logits_sum = torch.zeros((1, num_classes, height, width), dtype=torch.float32, device=x.device)
    count = torch.zeros((1, 1, height, width), dtype=torch.float32, device=x.device)

    canvas = np.empty((height, width), dtype=np.uint8)
    for x0, y0, h, w in sliding_window(canvas, step=int(stride_size), window_size=window_size):
        x_patch = x[:, :, x0:x0 + h, y0:y0 + w]
        logits = model(x_patch)
        logits_sum[:, :, x0:x0 + h, y0:y0 + w] += logits
        count[:, :, x0:x0 + h, y0:y0 + w] += 1.0

    return logits_sum / count.clamp_min(1.0)


def test_unimodal(dataset_cfg, model, test_loader=None, modal='opt'):
    was_training = model.training
    model.eval()

    dataset = test_loader.dataset
    use_sliding = bool(dataset.sliding_inference)
    ignore_index = int(dataset_cfg.ignore_index)
    cm = np.zeros((dataset_cfg.n_classes, dataset_cfg.n_classes), dtype=np.int64)

    with torch.no_grad():
        for img, dsm, gt, _ in test_loader:
            if modal == 'opt':
                x = img.cuda()
            elif modal == 'sar':
                x = dsm.cuda()
            else:
                raise RuntimeError(f'Unsupported stage-1 modal: {modal}')

            if use_sliding:
                outs = _sliding_inference_unimodal(
                    model=model,
                    x=x,
                    window_size=getattr(dataset, 'window_size'),
                    stride_size=getattr(dataset, 'stride_size'),
                    num_classes=dataset_cfg.n_classes,
                )
            else:
                outs = model(x)

            pred = np.argmax(outs.detach().cpu().numpy(), axis=1)
            gt_np = gt.cpu().numpy() if isinstance(gt, torch.Tensor) else np.asarray(gt)

            for b in range(pred.shape[0]):
                cm = _accumulate_confusion_matrix(
                    cm,
                    pred[b],
                    gt_np[b],
                    dataset_cfg.n_classes,
                    ignore_index=ignore_index,
                )

    if was_training:
        model.train()

    return metrics_from_confusion_matrix(cm, dataset_cfg.labels, dataset_cfg.n_classes)


def train_unimodal_stage1(dataset_cfg, training_cfg, model, optimizer, scheduler, train_loader, weights, results_dir,
                          test_loader=None, modal='opt'):
    weights = weights.cuda()
    ignore_index = int(dataset_cfg.ignore_index)
    stage_cfg = getattr(training_cfg, 'two_stage', None)
    epochs = int(getattr(stage_cfg, 'stage1_epochs', training_cfg.epochs))
    save_epoch = int(getattr(stage_cfg, 'stage1_save_epoch', training_cfg.save_epoch))

    loss_names = ['train_loss', 'ce_loss']
    history = init_history(dataset_cfg, loss_names)

    mIoU_best = -float('inf')
    epoch_best = -1
    best_path = os.path.join(results_dir, f'stage1_{modal}_best_model_{dataset_cfg.name}')
    final_path = os.path.join(results_dir, f'stage1_{modal}_final_model_{dataset_cfg.name}')

    logger.info('Start stage-1 %s unimodal training...', modal)
    for epoch in range(1, epochs + 1):
        logger.info('Stage-1 %s train (epoch %d/%d)', modal, epoch, epochs)
        model.train()

        batch_losses = {loss_name: [] for loss_name in loss_names}
        for opt, dsm, target, _ in train_loader:
            if modal == 'opt':
                x, target = opt.cuda(), target.cuda()
            elif modal == 'sar':
                x, target = dsm.cuda(), target.cuda()
            else:
                raise RuntimeError(f'Unsupported stage-1 modal: {modal}')

            optimizer.zero_grad()
            output = model(x)
            loss = CrossEntropy2d(output, target, weight=weights, ignore_index=ignore_index)
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            batch_losses['train_loss'].append(_loss_to_float(loss))
            batch_losses['ce_loss'].append(_loss_to_float(loss))

            del x, target, output, loss

        epoch_losses = {loss_name: float(np.mean(batch_losses[loss_name])) for loss_name in loss_names}

        if epoch % save_epoch == 0:
            results = test_unimodal(dataset_cfg, model, test_loader=test_loader, modal=modal)
            history = update_history(
                dataset_cfg=dataset_cfg,
                history=history,
                epoch=epoch,
                epoch_losses=epoch_losses,
                loss_names=loss_names,
                results_val=results,
            )

            mIoU = results['global']['mIoU']
            if mIoU > mIoU_best:
                torch.save(model.state_dict(), best_path)
                mIoU_best = mIoU
                epoch_best = epoch

            logger.info('    Stage-1 %s Training Loss: %s', modal, _format_losses(epoch_losses))
            log_results(logger, results, title=f'    Stage-1 {modal} validation results:')
            logger.info('')
        else:
            history = update_history(
                dataset_cfg=dataset_cfg,
                history=history,
                epoch=epoch,
                epoch_losses=epoch_losses,
                loss_names=loss_names,
            )
            logger.info('    Stage-1 %s Training Loss: %s', modal, _format_losses(epoch_losses))

    logger.info('Stage-1 %s best epoch %d, MIoU best: %s', modal, epoch_best, mIoU_best)
    pd.DataFrame(history).to_csv(os.path.join(results_dir, f'stage1_{modal}_history.csv'), index=False)
    torch.save(model.state_dict(), final_path)
    return best_path, final_path


def train_unimodal_stage1_pair(dataset_cfg, training_cfg, opt_model, sar_model, opt_optimizer, sar_optimizer,
                               opt_scheduler, sar_scheduler, train_loader, weights, results_dir, test_loader=None):
    weights = weights.cuda()
    ignore_index = int(dataset_cfg.ignore_index)
    stage_cfg = getattr(training_cfg, 'two_stage', None)
    epochs = int(getattr(stage_cfg, 'stage1_epochs', training_cfg.epochs))
    save_epoch = int(getattr(stage_cfg, 'stage1_save_epoch', training_cfg.save_epoch))

    loss_names = ['train_loss', 'ce_loss']
    histories = {
        'opt': init_history(dataset_cfg, loss_names),
        'sar': init_history(dataset_cfg, loss_names),
    }
    best_mious = {'opt': -float('inf'), 'sar': -float('inf')}
    best_epochs = {'opt': -1, 'sar': -1}
    best_paths = {
        'opt': os.path.join(results_dir, f'stage1_opt_best_model_{dataset_cfg.name}'),
        'sar': os.path.join(results_dir, f'stage1_sar_best_model_{dataset_cfg.name}'),
    }
    final_paths = {
        'opt': os.path.join(results_dir, f'stage1_opt_final_model_{dataset_cfg.name}'),
        'sar': os.path.join(results_dir, f'stage1_sar_final_model_{dataset_cfg.name}'),
    }

    logger.info('Start stage-1 paired unimodal training...')
    for epoch in range(1, epochs + 1):
        logger.info('Stage-1 paired train (epoch %d/%d)', epoch, epochs)
        opt_model.train()
        sar_model.train()

        batch_losses = {
            'opt': {loss_name: [] for loss_name in loss_names},
            'sar': {loss_name: [] for loss_name in loss_names},
        }

        for opt, dsm, target, _ in train_loader:
            opt, dsm, target = opt.cuda(), dsm.cuda(), target.cuda()

            opt_optimizer.zero_grad()
            opt_output = opt_model(opt)
            opt_loss = CrossEntropy2d(opt_output, target, weight=weights, ignore_index=ignore_index)
            opt_loss.backward()
            opt_optimizer.step()
            if opt_scheduler is not None:
                opt_scheduler.step()

            sar_optimizer.zero_grad()
            sar_output = sar_model(dsm)
            sar_loss = CrossEntropy2d(sar_output, target, weight=weights, ignore_index=ignore_index)
            sar_loss.backward()
            sar_optimizer.step()
            if sar_scheduler is not None:
                sar_scheduler.step()

            batch_losses['opt']['train_loss'].append(_loss_to_float(opt_loss))
            batch_losses['opt']['ce_loss'].append(_loss_to_float(opt_loss))
            batch_losses['sar']['train_loss'].append(_loss_to_float(sar_loss))
            batch_losses['sar']['ce_loss'].append(_loss_to_float(sar_loss))

            del opt, dsm, target, opt_output, sar_output, opt_loss, sar_loss

        for modal, model in (('opt', opt_model), ('sar', sar_model)):
            epoch_losses = {
                loss_name: float(np.mean(batch_losses[modal][loss_name]))
                for loss_name in loss_names
            }

            if epoch % save_epoch == 0:
                results = test_unimodal(dataset_cfg, model, test_loader=test_loader, modal=modal)
                histories[modal] = update_history(
                    dataset_cfg=dataset_cfg,
                    history=histories[modal],
                    epoch=epoch,
                    epoch_losses=epoch_losses,
                    loss_names=loss_names,
                    results_val=results,
                )

                mIoU = results['global']['mIoU']
                if mIoU > best_mious[modal]:
                    torch.save(model.state_dict(), best_paths[modal])
                    best_mious[modal] = mIoU
                    best_epochs[modal] = epoch

                logger.info('    Stage-1 %s Training Loss: %s', modal, _format_losses(epoch_losses))
                log_results(logger, results, title=f'    Stage-1 {modal} validation results:')
                logger.info('')
            else:
                histories[modal] = update_history(
                    dataset_cfg=dataset_cfg,
                    history=histories[modal],
                    epoch=epoch,
                    epoch_losses=epoch_losses,
                    loss_names=loss_names,
                )
                logger.info('    Stage-1 %s Training Loss: %s', modal, _format_losses(epoch_losses))

    for modal, model in (('opt', opt_model), ('sar', sar_model)):
        logger.info('Stage-1 %s best epoch %d, MIoU best: %s', modal, best_epochs[modal], best_mious[modal])
        pd.DataFrame(histories[modal]).to_csv(os.path.join(results_dir, f'stage1_{modal}_history.csv'), index=False)
        torch.save(model.state_dict(), final_paths[modal])

    return best_paths, final_paths


def train(dataset_cfg, training_cfg, model, optimizer, scheduler, train_loader, weights, results_dir, test_loader=None,
          scenarios=None):
    weights = weights.cuda()
    ignore_index = int(dataset_cfg.ignore_index)
    epochs = training_cfg.epochs
    save_epoch = training_cfg.save_epoch

    missing_start_epoch = int(training_cfg.gmm.missing_start_epoch)
    missing_seg_weight = float(training_cfg.gmm.missing_seg_weight)
    missing_full_kl_weight = float(training_cfg.gmm.missing_full_kl_weight)
    missing_recon_weight = float(training_cfg.gmm.missing_recon_weight)
    unimodal_seg_weight = float(training_cfg.gmm.unimodal_seg_weight)

    decouple_shared_weight = float(training_cfg.gmm.decouple_shared_weight)
    decouple_private_weight = float(training_cfg.gmm.decouple_private_weight)

    loss_names = ['train_loss', 'ce_loss', 'decouple_shared_loss', 'decouple_private_loss', 'unimodal_seg_loss',
                  'missing_seg_loss_rgb', 'missing_seg_loss_sar', 'missing_full_kl_loss', 'missing_recon_loss']
    history = init_history(dataset_cfg, loss_names)

    MIoU_best = -float('inf')
    epoch_best = -1

    for epoch in range(1, epochs + 1):
        logger.info('Train (epoch {}/{})'.format(epoch, epochs))
        model.train()

        use_missing = (epoch >= missing_start_epoch)

        batch_losses = {loss_name: [] for loss_name in loss_names}

        for batch_idx, (opt, dsm, target, _) in enumerate(train_loader):
            opt, dsm, target = opt.cuda(), dsm.cuda(), target.cuda()
            optimizer.zero_grad()

            output, loss_dict = model(
                opt,
                dsm,
                target=target,
                update_gmm=True,
                return_loss_dict=True,
                use_missing=use_missing,
            )

            ce_loss = CrossEntropy2d(output, target, weight=weights, ignore_index=ignore_index)

            decouple_shared_loss = 0.0
            if decouple_shared_weight > 0.0 and 'loss_disentangle_shared_cos' in loss_dict:
                decouple_shared_loss = loss_dict['loss_disentangle_shared_cos'] * decouple_shared_weight
            decouple_private_loss = 0.0
            if decouple_private_weight > 0.0 and 'loss_disentangle_decor' in loss_dict:
                decouple_private_loss = loss_dict['loss_disentangle_decor'] * decouple_private_weight
            unimodal_seg_loss = 0.0
            if unimodal_seg_weight > 0.0 and 'rgb_pred' in loss_dict and 'e_pred' in loss_dict:
                unimodal_seg_loss = (CrossEntropy2d(loss_dict['rgb_pred'], target, weight=weights,
                                                    ignore_index=ignore_index) + CrossEntropy2d(loss_dict['e_pred'],
                                                                                                target, weight=weights,
                                                                                                ignore_index=ignore_index)) * unimodal_seg_weight
            missing_seg_loss_rgb = 0.0
            if missing_seg_weight > 0.0 and 'out_rgb_missing' in loss_dict:
                missing_seg_loss_rgb = CrossEntropy2d(loss_dict['out_rgb_missing'], target,
                                                      weight=weights, ignore_index=ignore_index) * missing_seg_weight
            missing_seg_loss_sar = 0.0
            if missing_seg_weight > 0.0 and 'out_e_missing' in loss_dict:
                missing_seg_loss_sar = CrossEntropy2d(loss_dict['out_e_missing'], target,
                                                      weight=weights, ignore_index=ignore_index) * missing_seg_weight
            missing_full_kl_loss = 0.0
            if missing_full_kl_weight > 0.0 and 'out_e_missing' in loss_dict and 'out_rgb_missing' in loss_dict:
                missing_full_kl_loss = (pixel_kl_loss(loss_dict['out_e_missing'], output, target=target,
                                                      ignore_index=ignore_index) + pixel_kl_loss(
                    loss_dict['out_rgb_missing'], output, target=target,
                    ignore_index=ignore_index)) * missing_full_kl_weight
            missing_recon_loss = 0.0
            if missing_recon_weight > 0.0 and 'joint_gmm_cond_loss' in loss_dict:
                missing_recon_loss = loss_dict['joint_gmm_cond_loss'] * missing_recon_weight

            loss = (ce_loss + decouple_shared_loss + decouple_private_loss + unimodal_seg_loss + missing_seg_loss_rgb +
                    missing_seg_loss_sar + missing_full_kl_loss + missing_recon_loss)

            loss_dict = {
                'train_loss': loss,
                'ce_loss': ce_loss,
                'decouple_shared_loss': decouple_shared_loss,
                'decouple_private_loss': decouple_private_loss,
                'unimodal_seg_loss': unimodal_seg_loss,
                'missing_seg_loss_rgb': missing_seg_loss_rgb,
                'missing_seg_loss_sar': missing_seg_loss_sar,
                'missing_full_kl_loss': missing_full_kl_loss,
                'missing_recon_loss': missing_recon_loss
            }

            loss.backward()
            optimizer.step()

            if scheduler is not None:
                scheduler.step()

            for loss_name in loss_names:
                batch_losses[loss_name].append(_loss_to_float(loss_dict[loss_name]))

            del opt, dsm, target, output, loss, loss_dict

        epoch_losses = {loss_name: float(np.mean(batch_losses[loss_name])) for loss_name in loss_names}

        if epoch % save_epoch == 0:
            model.eval()
            if scenarios is not None:
                results = dict()
                for scen in scenarios:
                    results[scen['name']] = test(dataset_cfg, model, test_loader=test_loader, scenario=scen)
                history = update_history(dataset_cfg=dataset_cfg, history=history, epoch=epoch,
                                         epoch_losses=epoch_losses,
                                         loss_names=loss_names, results_val=results['Full_Modality'])

                mIoU = (results['Full_Modality']['global']['mIoU'] + results['RGB_Missing_100']['global']['mIoU'] +
                        results['SAR_Missing_100']['global']['mIoU']) / 3.0
                if mIoU > MIoU_best:
                    torch.save(model.state_dict(), os.path.join(results_dir, f'best_model_{dataset_cfg.name}'))
                    MIoU_best = mIoU
                    epoch_best = epoch

                logger.info('    Training Loss: %s', _format_losses(epoch_losses))
                for scen_name, scen_results in results.items():
                    log_results(
                        logger,
                        scen_results,
                        title=f'    Validation results - {scen_name}:'
                    )
                logger.info('')
            else:
                results = test(dataset_cfg, model, test_loader=test_loader)
                history = update_history(dataset_cfg=dataset_cfg, history=history, epoch=epoch,
                                         epoch_losses=epoch_losses,
                                         loss_names=loss_names, results_val=results)

                mIoU = results['global']['mIoU']
                if mIoU > MIoU_best:
                    torch.save(model.state_dict(), os.path.join(results_dir, f'best_model_{dataset_cfg.name}'))
                    MIoU_best = mIoU
                    epoch_best = epoch

                logger.info('    Training Loss: %s', _format_losses(epoch_losses))
                log_results(logger, results, title='    Validation results:')
                logger.info('')

            model.train()
        else:
            history = update_history(dataset_cfg=dataset_cfg, history=history, epoch=epoch, epoch_losses=epoch_losses,
                                     loss_names=loss_names)
            logger.info('    Training Loss: %s', _format_losses(epoch_losses))

    logger.info('Best epoch {}, MIoU best: {}'.format(epoch_best, MIoU_best))

    df = pd.DataFrame(history)
    df.to_csv(os.path.join(results_dir, 'history.csv'), index=False)
    torch.save(model.state_dict(), os.path.join(results_dir, f'final_model_{dataset_cfg.name}'))

    logger.info('End of training !')
