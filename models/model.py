import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import build_backbone, build_single_backbone
from .decoder import build_decoder
from .modules.disentangle import (
    ModalDisentangler,
    SharedPrivateFusion,
    class_aware_cosine_alignment_loss,
    cross_covariance_penalty,
)
from .modules.init_weights import init_weight
from .modules.joint_gmm import UnifiedSharedPrivateJointGMM


def optional_int(x):
    if x is None:
        return None
    if isinstance(x, str) and x.lower() in ["none", "null"]:
        return None
    x = int(x)
    return x if x > 0 else None


def _strip_module_prefix(state_dict):
    return {
        key[len('module.'):] if key.startswith('module.') else key: value
        for key, value in state_dict.items()
    }


def _load_state_dict(path, map_location='cpu'):
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=map_location)

    if isinstance(checkpoint, dict):
        for key in ('model_state_dict', 'state_dict'):
            if key in checkpoint:
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f'Checkpoint at {path} does not contain a state dict.')
    return _strip_module_prefix(checkpoint)


def _remap_unimodal_checkpoint(state_dict, backbone_prefix, decoder_prefix):
    mapped = {}
    for key, value in state_dict.items():
        if key.startswith('backbone.branch.'):
            mapped[f'{backbone_prefix}.{key[len("backbone.branch."):]}'] = value
        elif key.startswith('backbone.'):
            suffix = key[len('backbone.'):]
            if backbone_prefix == 'backbone.extra':
                suffix = (
                    suffix.replace('patch_embed', 'extra_patch_embed', 1)
                    .replace('block', 'extra_block', 1)
                    .replace('norm', 'extra_norm', 1)
                )
                mapped[f'backbone.{suffix}'] = value
            else:
                mapped[f'{backbone_prefix}.{suffix}' if backbone_prefix != 'backbone' else key] = value
        elif key.startswith('decoder.'):
            mapped[f'{decoder_prefix}.{key[len("decoder."):]}'] = value
    return mapped


class UniModalSegModel(nn.Module):
    def __init__(self, cfg=None, num_classes=None, norm_layer=nn.BatchNorm2d, in_chan=None):
        super(UniModalSegModel, self).__init__()
        self.norm_layer = norm_layer
        self.in_chan = in_chan

        self.backbone, self.backbone_info = build_single_backbone(cfg, in_chan=self.in_chan, norm_layer=norm_layer)
        self.channels = self.backbone_info.channels

        self.decoder_type = cfg.decoder_type
        self.decoder_embed_dim = int(cfg.decoder_embed_dim)
        self.decoder_dropout_ratio = float(cfg.decoder_dropout_ratio)
        self.decoder_align_corners = bool(cfg.decoder_align_corners)

        self.decoder = build_decoder(
            decoder_type=self.decoder_type,
            in_channels=self.channels,
            num_classes=num_classes,
            norm_layer=norm_layer,
            embed_dim=self.decoder_embed_dim,
            dropout_ratio=self.decoder_dropout_ratio,
            align_corners=self.decoder_align_corners,
        )

        self.init_weights(cfg, pretrained=self.backbone_info.pretrained_path)

    def init_weights(self, cfg, pretrained=None):
        if self.backbone_info.local_pretrained and pretrained:
            import os
            if not os.path.isfile(str(pretrained)):
                raise FileNotFoundError(
                    f"Local SegFormer pretrained backbone not found: {pretrained}. "
                    "Set model.pretrained_backbone to the mit checkpoint path."
                )
            self.backbone.init_weights(pretrained=pretrained)

        init_weight(self.decoder, nn.init.kaiming_normal_,
                    self.norm_layer, cfg.bn_eps, cfg.bn_momentum,
                    mode='fan_in', nonlinearity='relu')

    def forward(self, x):
        if x.ndim == 3:
            x = torch.unsqueeze(x, dim=1)

        out_size = x.shape[2:]
        semantic = self.backbone(x)
        out_semantic, _ = self.decoder(semantic)
        return F.interpolate(out_semantic, size=out_size, mode='bilinear', align_corners=False)


class Baseline(nn.Module):
    def __init__(self, cfg=None, num_classes=None, norm_layer=nn.BatchNorm2d, in_chans=None):
        super(Baseline, self).__init__()
        self.norm_layer = norm_layer
        self.in_chans = in_chans
        self.num_classes = num_classes

        self.backbone, self.backbone_info = build_backbone(cfg, in_chans=self.in_chans, norm_layer=norm_layer)
        self.channels = self.backbone_info.channels

        self.decoder_type = cfg.decoder_type
        self.decoder_embed_dim = int(cfg.decoder_embed_dim)
        self.decoder_dropout_ratio = float(cfg.decoder_dropout_ratio)
        self.decoder_align_corners = bool(cfg.decoder_align_corners)

        self.decoder_rgb = build_decoder(
            decoder_type=self.decoder_type,
            in_channels=self.channels,
            num_classes=num_classes,
            norm_layer=norm_layer,
            embed_dim=self.decoder_embed_dim,
            dropout_ratio=self.decoder_dropout_ratio,
            align_corners=self.decoder_align_corners,
        )
        self.decoder_e = build_decoder(
            decoder_type=self.decoder_type,
            in_channels=self.channels,
            num_classes=num_classes,
            norm_layer=norm_layer,
            embed_dim=self.decoder_embed_dim,
            dropout_ratio=self.decoder_dropout_ratio,
            align_corners=self.decoder_align_corners,
        )

        # Decouple
        self.latent_dim = int(cfg.gmm.latent_dim)
        self.max_points_per_class = optional_int(cfg.gmm.max_points_per_class)
        self.decouple_max_points_per_class = optional_int(cfg.gmm.decouple_max_points_per_class)
        if self.decouple_max_points_per_class is None:
            self.decouple_max_points = None
        else:
            self.decouple_max_points = self.decouple_max_points_per_class * num_classes

        self.decouple = ModalDisentangler(
            in_dim=cfg.decoder_embed_dim,
            shared_dim=self.latent_dim,
            private_dim=self.latent_dim,
            norm_layer=norm_layer,
        )
        self.fusion = SharedPrivateFusion(
            shared_dim=self.latent_dim,
            private_dim=self.latent_dim,
            out_dim=cfg.decoder_embed_dim,
            norm_layer=norm_layer,
        )
        self.linear_pred = nn.Conv2d(cfg.decoder_embed_dim, num_classes, kernel_size=1)

        self.joint_gmm = UnifiedSharedPrivateJointGMM(
            shared_dim=self.latent_dim,
            private_dim=self.latent_dim,
            num_classes=num_classes,
            num_components=int(cfg.gmm.num_components),
            rank=int(cfg.gmm.rank),
            momentum=float(cfg.gmm.momentum),
            eps=float(cfg.gmm.eps),
            max_corr=float(cfg.gmm.max_corr),
            min_cond_var_ratio=float(cfg.gmm.min_cond_var_ratio),
            min_points=int(cfg.gmm.min_points),
            min_component_points=float(cfg.gmm.min_component_points),
            max_points_per_class=cfg.gmm.max_points_per_class,
            temperature=float(cfg.gmm.temperature),
            sample_scale=float(cfg.gmm.sample_scale),
        )

        self.init_weights(cfg, pretrained=self.backbone_info.pretrained_path)

    def init_weights(self, cfg, pretrained=None):
        if self.backbone_info.local_pretrained and pretrained:
            import os
            if not os.path.isfile(str(pretrained)):
                raise FileNotFoundError(
                    f"Local SegFormer pretrained backbone not found: {pretrained}. "
                    "Set model.pretrained_backbone to the mit checkpoint path."
                )
            self.backbone.init_weights(pretrained=pretrained)

        init_weight(self.decoder_rgb, nn.init.kaiming_normal_,
                    self.norm_layer, cfg.bn_eps, cfg.bn_momentum,
                    mode='fan_in', nonlinearity='relu')
        init_weight(self.decoder_e, nn.init.kaiming_normal_,
                    self.norm_layer, cfg.bn_eps, cfg.bn_momentum,
                    mode='fan_in', nonlinearity='relu')
        init_weight(self.decouple, nn.init.kaiming_normal_,
                    self.norm_layer, cfg.bn_eps, cfg.bn_momentum,
                    mode='fan_in', nonlinearity='relu')
        init_weight(self.fusion, nn.init.kaiming_normal_,
                    self.norm_layer, cfg.bn_eps, cfg.bn_momentum,
                    mode='fan_in', nonlinearity='relu')
        init_weight(self.linear_pred, nn.init.kaiming_normal_,
                    self.norm_layer, cfg.bn_eps, cfg.bn_momentum,
                    mode='fan_in', nonlinearity='relu')

    def load_unimodal_pretrained(self, opt_ckpt, sar_ckpt):
        import os
        for name, path in (('opt', opt_ckpt), ('sar', sar_ckpt)):
            if not os.path.isfile(str(path)):
                raise FileNotFoundError(f'Stage-1 {name} checkpoint not found: {path}')

        target_state = self.state_dict()
        opt_state = _remap_unimodal_checkpoint(
            _load_state_dict(str(opt_ckpt)),
            backbone_prefix='backbone.rgb_branch' if self.backbone_info.source == 'timm' else 'backbone',
            decoder_prefix='decoder_rgb',
        )
        sar_state = _remap_unimodal_checkpoint(
            _load_state_dict(str(sar_ckpt)),
            backbone_prefix='backbone.e_branch' if self.backbone_info.source == 'timm' else 'backbone.extra',
            decoder_prefix='decoder_e',
        )

        load_state = {}
        skipped = []
        for name, state in (('opt', opt_state), ('sar', sar_state)):
            for key, value in state.items():
                if key not in target_state or target_state[key].shape != value.shape:
                    skipped.append((name, key))
                    continue
                load_state[key] = value

        missing_groups = {
            'opt backbone': any(key.startswith('backbone.rgb_branch.') or key.startswith('backbone.patch_embed')
                                for key in load_state),
            'sar backbone': any(key.startswith('backbone.e_branch.') or key.startswith('backbone.extra_patch_embed')
                                for key in load_state),
            'opt decoder': any(key.startswith('decoder_rgb.') for key in load_state),
            'sar decoder': any(key.startswith('decoder_e.') for key in load_state),
        }
        missing = [name for name, found in missing_groups.items() if not found]
        if missing:
            raise RuntimeError(
                f'Failed to map required stage-1 weights into Ours_2S: {missing}. '
                f'Skipped incompatible keys: {skipped[:10]}'
            )

        target_state.update(load_state)
        self.load_state_dict(target_state, strict=True)
        return {
            'loaded_keys': len(load_state),
            'skipped_keys': len(skipped),
        }

    def _segment_from_sp_feats(self, s_rgb, p_rgb, s_e, p_e, out_size):
        fuse_feat = self.fusion(s_rgb, p_rgb, s_e, p_e)
        out_semantic = self.linear_pred(fuse_feat)
        out_semantic = F.interpolate(
            out_semantic,
            size=out_size,
            mode='bilinear',
            align_corners=False,
        )
        return out_semantic

    def _compute_disentangle_losses(self, s_rgb, p_rgb, s_e, p_e, target):
        loss_dict = {}
        if target is None:
            return loss_dict

        loss_shared_cos = class_aware_cosine_alignment_loss(
            s_rgb=s_rgb,
            s_e=s_e,
            target=target,
            num_classes=self.num_classes,
            max_points_per_class=self.decouple_max_points_per_class,
        )

        loss_decor_rgb = cross_covariance_penalty(
            shared_feat=s_rgb,
            private_feat=p_rgb,
            target=target,
            num_classes=self.num_classes,
            max_points=self.decouple_max_points,
        )
        loss_decor_e = cross_covariance_penalty(
            shared_feat=s_e,
            private_feat=p_e,
            target=target,
            num_classes=self.num_classes,
            max_points=self.decouple_max_points,
        )
        loss_decor = loss_decor_rgb + loss_decor_e

        loss_dict['loss_disentangle_shared_cos'] = loss_shared_cos
        loss_dict['loss_disentangle_decor_rgb'] = loss_decor_rgb
        loss_dict['loss_disentangle_decor_e'] = loss_decor_e
        loss_dict['loss_disentangle_decor'] = loss_decor
        return loss_dict

    def forward(
            self,
            rgb,
            modal_x,
            target=None,
            missing_mask=None,
            update_gmm=False,
            return_loss_dict=False,
            use_missing=False,
    ):
        if modal_x.ndim == 3:
            modal_x = torch.unsqueeze(modal_x, dim=1)
        if rgb.ndim == 3:
            rgb = torch.unsqueeze(rgb, dim=1)

        out_size = rgb.shape[2:]
        rgb_semantic, e_semantic = self.backbone(rgb, modal_x)

        rgb_pred, rgb_feat = self.decoder_rgb(rgb_semantic)
        e_pred, e_feat = self.decoder_e(e_semantic)

        # Decouple
        s_rgb, p_rgb, s_e, p_e = self.decouple(rgb_feat, e_feat)
        s_rgb_full, p_rgb_full, s_e_full, p_e_full = s_rgb, p_rgb, s_e, p_e

        loss_dict = {}
        if self.training and target is not None:
            loss_dict.update(
                self._compute_disentangle_losses(
                    s_rgb=s_rgb_full,
                    p_rgb=p_rgb_full,
                    s_e=s_e_full,
                    p_e=p_e_full,
                    target=target,
                )
            )

        gmm_out = self.joint_gmm(
            s_rgb=s_rgb,
            p_rgb=p_rgb,
            s_e=s_e,
            p_e=p_e,
            target=target,
            rgb_logits=rgb_pred,
            e_logits=e_pred,
            missing_mask=missing_mask,
            update_stats=(self.training and update_gmm),
            use_missing=(self.training and use_missing),
        )
        s_rgb = gmm_out['s_rgb']
        p_rgb = gmm_out['p_rgb']
        s_e = gmm_out['s_e']
        p_e = gmm_out['p_e']
        p_e_from_rgb = gmm_out.get('p_e_from_rgb', None)
        p_rgb_from_e = gmm_out.get('p_rgb_from_e', None)
        loss_dict.update(gmm_out.get('losses', {}))

        out_semantic = self._segment_from_sp_feats(s_rgb, p_rgb, s_e, p_e, out_size)

        if self.training and use_missing:
            if p_e_from_rgb is not None:
                loss_dict['out_e_missing'] = self._segment_from_sp_feats(
                    s_rgb=s_rgb_full,
                    p_rgb=p_rgb_full,
                    s_e=s_rgb_full,
                    p_e=p_e_from_rgb,
                    out_size=out_size,
                )
            if p_rgb_from_e is not None:
                loss_dict['out_rgb_missing'] = self._segment_from_sp_feats(
                    s_rgb=s_e_full,
                    p_rgb=p_rgb_from_e,
                    s_e=s_e_full,
                    p_e=p_e_full,
                    out_size=out_size,
                )
            loss_dict['rgb_pred'] = F.interpolate(
                rgb_pred,
                size=out_size,
                mode='bilinear',
                align_corners=False,
            )
            loss_dict['e_pred'] = F.interpolate(
                e_pred,
                size=out_size,
                mode='bilinear',
                align_corners=False,
            )

        if return_loss_dict:
            return out_semantic, loss_dict
        return out_semantic
