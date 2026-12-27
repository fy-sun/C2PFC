import logging
import os
import time

import hydra
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

from models.model import Baseline, UniModalSegModel
from tools.datasets import build_datasets
from tools.utils import fix_random_seed, log_results
from train import train, train_unimodal_stage1_pair, test

logging.captureWarnings(True)
logger = logging.getLogger(__name__)


@hydra.main(config_path='conf', config_name='config', version_base=None)
def main(cfg: DictConfig):
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, cfg.cuda_visible_devices))
    fix_random_seed(cfg.seed)

    logger.info('Loaded configuration:')
    logger.info('--- training configuration:')
    logger.info('\n%s', OmegaConf.to_yaml(cfg.training, resolve=True))
    logger.info('--- model configuration:')
    logger.info('\n%s', OmegaConf.to_yaml(cfg.model, resolve=True))

    logger.info('Using GPUs: %s %d', os.environ['CUDA_VISIBLE_DEVICES'], len(cfg.cuda_visible_devices))
    logger.info('Using model: %s', cfg.training_model)
    logger.info('Using dataset: %s', cfg.training_dataset)

    cfg.training.batch_size = cfg.training.batch_size * len(cfg.cuda_visible_devices)
    cfg.training.learning_rate = cfg.training.learning_rate * len(cfg.cuda_visible_devices)

    logger.info('Real Training Configuration:')
    logger.info('batch size: %d', cfg.training.batch_size)
    logger.info('learning rate: %f', cfg.training.learning_rate)

    dataset_cfg = cfg.dataset.datasets[cfg.training_dataset]
    n_classes = int(dataset_cfg.n_classes)
    weights = torch.ones(n_classes)
    in_chans = list(dataset_cfg.in_chans)

    logger.info('training ids: %s', dataset_cfg.train_ids)
    logger.info('testing ids: %s', dataset_cfg.test_ids)
    logger.info('input channels: %s', in_chans)

    scenarios = OmegaConf.to_container(cfg.evaluation.scenarios, resolve=True)

    train_dataset, test_dataset = build_datasets(dataset_cfg, cfg.training)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.training.num_workers,
        pin_memory=True,
        worker_init_fn=lambda worker_id: fix_random_seed(cfg.seed + worker_id),
    )

    test_batch_size = 1 if test_dataset.sliding_inference else cfg.training.batch_size
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=cfg.training.num_workers,
        pin_memory=True,
        worker_init_fn=lambda worker_id: fix_random_seed(cfg.seed + worker_id),
    )

    results_dir = os.path.join(os.getcwd(), 'results_{}_{}'.format(cfg.training_model, cfg.training_dataset))
    os.makedirs(results_dir, exist_ok=True)
    logger.info('Experiment output directory: %s', os.getcwd())

    two_stage_cfg = getattr(cfg.training, 'two_stage', None)
    two_stage_enabled = bool(getattr(two_stage_cfg, 'enabled', False))
    opt_stage1_best = None
    sar_stage1_best = None

    if two_stage_enabled:
        stage1_epochs = int(getattr(two_stage_cfg, 'stage1_epochs', cfg.training.epochs))
        stage1_lr = getattr(two_stage_cfg, 'stage1_learning_rate', None)
        stage1_lr = float(stage1_lr) * len(cfg.cuda_visible_devices) if stage1_lr is not None else cfg.training.learning_rate
        stage1_weight_decay = float(getattr(two_stage_cfg, 'stage1_weight_decay', 0.01))

        logger.info('Start stage-1 online unimodal pretraining...')
        logger.info('stage-1 epochs: %d', stage1_epochs)
        logger.info('stage-1 learning rate: %f', stage1_lr)

        fix_random_seed(cfg.seed)
        opt_stage1_model = UniModalSegModel(cfg=cfg.model, num_classes=n_classes, in_chan=in_chans[0])
        sar_stage1_model = UniModalSegModel(cfg=cfg.model, num_classes=n_classes, in_chan=in_chans[1])
        opt_stage1_model = nn.DataParallel(opt_stage1_model.cuda())
        sar_stage1_model = nn.DataParallel(sar_stage1_model.cuda())

        opt_stage1_optimizer = torch.optim.AdamW(
            opt_stage1_model.parameters(),
            lr=stage1_lr,
            betas=(0.9, 0.999),
            weight_decay=stage1_weight_decay,
        )
        sar_stage1_optimizer = torch.optim.AdamW(
            sar_stage1_model.parameters(),
            lr=stage1_lr,
            betas=(0.9, 0.999),
            weight_decay=stage1_weight_decay,
        )
        stage1_total_iteration = stage1_epochs * len(train_loader)
        opt_stage1_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=opt_stage1_optimizer,
            T_max=stage1_total_iteration,
        )
        sar_stage1_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=sar_stage1_optimizer,
            T_max=stage1_total_iteration,
        )

        stage1_best_paths, stage1_final_paths = train_unimodal_stage1_pair(
            dataset_cfg,
            cfg.training,
            opt_stage1_model,
            sar_stage1_model,
            opt_stage1_optimizer,
            sar_stage1_optimizer,
            opt_stage1_scheduler,
            sar_stage1_scheduler,
            train_loader,
            weights,
            results_dir,
            test_loader=test_loader,
        )

        opt_stage1_best = stage1_best_paths['opt']
        sar_stage1_best = stage1_best_paths['sar']
        logger.info('Stage-1 OPT best checkpoint: %s', opt_stage1_best)
        logger.info('Stage-1 SAR best checkpoint: %s', sar_stage1_best)
        del opt_stage1_model, sar_stage1_model
        del opt_stage1_optimizer, sar_stage1_optimizer
        del opt_stage1_scheduler, sar_stage1_scheduler, stage1_final_paths
        torch.cuda.empty_cache()

    model = Baseline(cfg=cfg.model, num_classes=n_classes, in_chans=in_chans)
    if two_stage_enabled:
        load_info = model.load_unimodal_pretrained(opt_stage1_best, sar_stage1_best)
        logger.info(
            'Loaded stage-1 unimodal weights into stage-2 model: %d keys loaded, %d keys skipped',
            load_info['loaded_keys'],
            load_info['skipped_keys'],
        )

    model = model.cuda()
    model = nn.DataParallel(model)

    total_params = sum(param.nelement() for param in model.parameters())
    logger.info('All Params: %d', total_params)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=0.01,
    )
    total_iteration = cfg.training.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=total_iteration)

    start_train = time.time()
    logger.info('Start stage-2 multimodal training...')
    train(dataset_cfg, cfg.training, model, optimizer, scheduler, train_loader, weights, results_dir,
          test_loader=test_loader, scenarios=scenarios)
    end_train = time.time()
    logger.info('Training time: {:.2f} hours'.format((end_train - start_train) / 3600))
    logger.info('')

    start_test = time.time()
    logger.info('Start testing...')
    logger.info('Starting Multi-Scenario Evaluation...')

    logger.info('Final Modal Eval:')
    final_model_path = os.path.join(results_dir, f'final_model_{dataset_cfg.name}')
    model.load_state_dict(torch.load(final_model_path, weights_only=True), strict=True)
    model.eval()

    for scen in scenarios:
        logger.info("==> Evaluating Scenario: %s", scen['name'])
        scen_dir = os.path.join(results_dir, 'final_model', scen['name'])
        os.makedirs(scen_dir, exist_ok=True)

        scen_results = test(
            dataset_cfg,
            model,
            test_loader=test_loader,
            scenario=scen,
            results_dir=scen_dir,
            save_predictions=True,
        )

        logger.info(
            'Result - OA: %.4f, mIoU: %.4f',
            scen_results['global']['OA'],
            scen_results['global']['mIoU'],
        )
        log_results(logger, scen_results, title=f"Final model result - {scen['name']}:")

    logger.info('Best Modal Eval:')
    best_model_path = os.path.join(results_dir, f'best_model_{dataset_cfg.name}')
    model.load_state_dict(torch.load(best_model_path, weights_only=True), strict=True)
    model.eval()

    for scen in scenarios:
        logger.info("==> Evaluating Scenario: %s", scen['name'])
        scen_dir = os.path.join(results_dir, 'best_model', scen['name'])
        os.makedirs(scen_dir, exist_ok=True)

        scen_results = test(
            dataset_cfg,
            model,
            test_loader=test_loader,
            scenario=scen,
            results_dir=scen_dir,
            save_predictions=True,
        )

        logger.info(
            'Result - OA: %.4f, mIoU: %.4f',
            scen_results['global']['OA'],
            scen_results['global']['mIoU'],
        )
        log_results(logger, scen_results, title=f"Best model result - {scen['name']}:")

    end_test = time.time()
    logger.info('Testing time: {:.2f} hours'.format((end_test - start_test) / 3600))


if __name__ == '__main__':
    main()
