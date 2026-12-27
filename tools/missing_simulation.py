import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch

MODALITY_TO_MASK = {
    'none': [0, 0],
    'rgb_missing': [1, 0],
    'sar_missing': [0, 1]
}


def _normalize_mask(mask):
    if len(mask) != 2:
        raise ValueError(f"mask must have length 2, got {mask}")
    return [int(mask[0]), int(mask[1])]


def _normalize_probs(missing_probs: Optional[dict], missing_modality: Optional[str]):
    if missing_probs is not None:
        rgb = float(missing_probs.get('rgb', 0.0))
        sar = float(missing_probs.get('sar', 0.0))
    elif missing_modality in ('rgb', 'sar'):
        rgb = 1.0 if missing_modality == 'rgb' else 0.0
        sar = 1.0 if missing_modality == 'sar' else 0.0
    else:
        rgb = 0.5
        sar = 0.5

    total = rgb + sar
    if total <= 0:
        raise ValueError('missing_probs / missing_modality must define at least one missing modality.')
    return {'rgb': rgb / total, 'sar': sar / total}


def generate_random_missing_map(
        sample_ids: Iterable[str],
        drop_prob: float = 0.5,
        seed: int = 42,
        missing_probs: Optional[dict] = None,
        missing_modality: Optional[str] = None,
) -> Dict[str, List[int]]:
    if not (0.0 <= float(drop_prob) <= 1.0):
        raise ValueError(f'drop_prob must be in [0, 1], got {drop_prob}')

    sample_ids = list(sample_ids)
    n = len(sample_ids)
    rng = np.random.default_rng(seed)

    out = {sample_id: [0, 0] for sample_id in sample_ids}
    if n == 0:
        return out

    n_drop = int(round(n * float(drop_prob)))
    n_drop = max(0, min(n_drop, n))
    if n_drop == 0:
        return out

    drop_indices = rng.choice(n, size=n_drop, replace=False)

    if missing_probs is None and missing_modality is None:
        probs = {'rgb': 0.5, 'sar': 0.5}
    else:
        probs = _normalize_probs(missing_probs, missing_modality)

    missing_types = rng.choice(
        ['rgb_missing', 'sar_missing'],
        size=n_drop,
        p=[probs['rgb'], probs['sar']]
    )

    for idx, missing_type in zip(drop_indices, missing_types):
        sample_id = sample_ids[idx]
        out[sample_id] = MODALITY_TO_MASK[missing_type][:]

    return out


def load_missing_map(config_path: str) -> Dict[str, List[int]]:
    path = Path(config_path)
    with path.open('r', encoding='utf-8') as f:
        cfg = json.load(f)

    if 'samples' not in cfg:
        raise ValueError(f"Missing 'samples' field in {config_path}")

    missing_map = {}

    if isinstance(cfg['samples'], dict):
        for sample_id, sample_cfg in cfg['samples'].items():
            if isinstance(sample_cfg, dict):
                if 'mask' in sample_cfg:
                    missing_map[sample_id] = _normalize_mask(sample_cfg['mask'])
                elif 'policy' in sample_cfg:
                    missing_map[sample_id] = MODALITY_TO_MASK[sample_cfg['policy']][:]
                else:
                    raise ValueError(f'Invalid sample config for {sample_id}: {sample_cfg}')
            else:
                missing_map[sample_id] = _normalize_mask(sample_cfg)
        return missing_map

    if not isinstance(cfg['samples'], list):
        raise ValueError("'samples' must be a list or dict")

    for row in cfg['samples']:
        sample_id = row['id']
        if 'mask' in row:
            missing_map[sample_id] = _normalize_mask(row['mask'])
        elif 'policy' in row:
            missing_map[sample_id] = MODALITY_TO_MASK[row['policy']][:]
        else:
            raise ValueError(f"Each sample must provide 'mask' or 'policy', got {row}")

    return missing_map


def build_missing_map(sample_ids: Iterable[str], scenario: Optional[dict]) -> Dict[str, List[int]]:
    sample_ids = list(sample_ids)
    if scenario is None:
        scenario = {'policy': 'none'}

    policy = str(scenario.get('policy', 'none'))

    if policy == 'none':
        return {sample_id: [0, 0] for sample_id in sample_ids}

    if policy == 'rgb_missing':
        return {sample_id: [1, 0] for sample_id in sample_ids}

    if policy == 'sar_missing':
        return {sample_id: [0, 1] for sample_id in sample_ids}

    if policy == 'random_missing':
        return generate_random_missing_map(
            sample_ids=sample_ids,
            drop_prob=float(scenario.get('drop_prob', 0.5)),
            seed=int(scenario.get('seed', 42)),
            missing_probs=scenario.get('missing_probs', None),
            missing_modality=scenario.get('missing_modality', None),
        )

    if policy == 'from_config':
        config_path = scenario.get('config_path', None)
        if not config_path:
            raise ValueError("policy='from_config' requires 'config_path'")

        loaded = load_missing_map(config_path)
        missing_map = {sample_id: [0, 0] for sample_id in sample_ids}
        for sample_id in sample_ids:
            if sample_id in loaded:
                missing_map[sample_id] = _normalize_mask(loaded[sample_id])
        return missing_map

    raise ValueError(f'Unsupported missing policy: {policy}')


def apply_missing_mask(img: torch.Tensor, sar: torch.Tensor, mask: torch.Tensor):
    """
    mask: [B, 2]
      mask[:, 0] -> rgb_missing
      mask[:, 1] -> sar_missing
    """
    if mask.ndim != 2 or mask.shape[1] != 2:
        raise ValueError(f'mask must be [B, 2], got {tuple(mask.shape)}')

    mask = mask.to(dtype=img.dtype, device=img.device)

    rgb_scale = 1.0 - mask[:, 0].view(-1, 1, 1, 1)
    img = img * rgb_scale

    if sar.ndim == 3:
        sar_scale = 1.0 - mask[:, 1].view(-1, 1, 1)
    elif sar.ndim == 4:
        sar_scale = 1.0 - mask[:, 1].view(-1, 1, 1, 1)
    else:
        raise ValueError(f'Unsupported SAR tensor ndim: {sar.ndim}')

    sar = sar * sar_scale
    return img, sar
