import torch
import torch.nn as nn
import torch.nn.functional as F


def _resize_target_to_feature(target, size):
    if target.ndim == 4:
        target = target.squeeze(1)

    if target.shape[-2:] != size:
        target = F.interpolate(
            target.unsqueeze(1).float(),
            size=size,
            mode="nearest",
        ).squeeze(1).long()
    else:
        target = target.long()

    return target


class ModalDisentangler(nn.Module):
    def __init__(
            self,
            in_dim=64,
            shared_dim=64,
            private_dim=64,
            norm_layer=nn.BatchNorm2d,
            share_shared_projector=True,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.shared_dim = int(shared_dim)
        self.private_dim = int(private_dim)
        self.share_shared_projector = bool(share_shared_projector)

        def make_proj(out_dim):
            return nn.Sequential(
                nn.Conv2d(self.in_dim, out_dim, kernel_size=1, bias=False),
                norm_layer(out_dim),
                nn.ReLU(inplace=True),
            )

        if self.share_shared_projector:
            self.shared_proj = make_proj(self.shared_dim)
        else:
            self.shared_rgb = make_proj(self.shared_dim)
            self.shared_e = make_proj(self.shared_dim)

        self.private_rgb = make_proj(self.private_dim)
        self.private_e = make_proj(self.private_dim)

    def forward(self, rgb_feat, e_feat):
        if self.share_shared_projector:
            mixed = torch.cat([rgb_feat, e_feat], dim=0)
            mixed_shared = self.shared_proj(mixed)
            s_rgb, s_e = torch.chunk(mixed_shared, chunks=2, dim=0)
        else:
            s_rgb = self.shared_rgb(rgb_feat)
            s_e = self.shared_e(e_feat)

        p_rgb = self.private_rgb(rgb_feat)
        p_e = self.private_e(e_feat)
        return s_rgb, p_rgb, s_e, p_e


class SharedPrivateFusion(nn.Module):
    def __init__(
            self,
            shared_dim=64,
            private_dim=64,
            out_dim=64,
            norm_layer=nn.BatchNorm2d,
    ):
        super().__init__()
        self.fuse_shared = nn.Sequential(
            nn.Conv2d(shared_dim * 2, out_dim, kernel_size=1, bias=False),
            norm_layer(out_dim),
            nn.ReLU(inplace=True),
        )
        self.fuse_private = nn.Sequential(
            nn.Conv2d(private_dim * 2, out_dim, kernel_size=1, bias=False),
            norm_layer(out_dim),
            nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(out_dim * 2, out_dim, kernel_size=1, bias=False),
            norm_layer(out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, s_rgb, p_rgb, s_e, p_e):
        fuse_shared = self.fuse_shared(torch.cat([s_rgb, s_e], dim=1))
        fuse_private = self.fuse_private(torch.cat([p_rgb, p_e], dim=1))
        x = self.fuse(torch.cat([fuse_shared, fuse_private], dim=1))
        return x


def class_aware_cosine_alignment_loss(
        s_rgb,
        s_e,
        target,
        num_classes,
        ignore_index=255,
        max_points_per_class=1024,
):
    B, C, H, W = s_rgb.shape
    labels = _resize_target_to_feature(target, (H, W))
    labels_flat = labels.reshape(-1)

    s_rgb = F.normalize(s_rgb, dim=1)
    s_e = F.normalize(s_e, dim=1)

    rgb_flat = s_rgb.permute(0, 2, 3, 1).reshape(-1, C)
    e_flat = s_e.permute(0, 2, 3, 1).reshape(-1, C)

    valid = (labels_flat >= 0) & (labels_flat < num_classes)
    if ignore_index is not None:
        valid = valid & (labels_flat != ignore_index)

    labels_flat = labels_flat[valid]
    rgb_flat = rgb_flat[valid]
    e_flat = e_flat[valid]

    if labels_flat.numel() == 0:
        return s_rgb.new_tensor(0.0)

    losses = []
    for cls in torch.unique(labels_flat):
        idx = torch.nonzero(labels_flat == cls, as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            continue
        if max_points_per_class is not None and idx.numel() > max_points_per_class:
            perm = torch.randperm(idx.numel(), device=idx.device)[:max_points_per_class]
            idx = idx[perm]

        cos = (rgb_flat[idx] * e_flat[idx]).sum(dim=1)
        losses.append(1.0 - cos.mean())

    if not losses:
        return s_rgb.new_tensor(0.0)
    return torch.stack(losses).mean()


def cross_covariance_penalty(
        shared_feat,
        private_feat,
        target=None,
        num_classes=None,
        ignore_index=255,
        max_points=8192,
        eps=1e-5,
):
    B, Cs, H, W = shared_feat.shape
    Cp = private_feat.shape[1]

    s = shared_feat.permute(0, 2, 3, 1).reshape(-1, Cs)
    p = private_feat.permute(0, 2, 3, 1).reshape(-1, Cp)

    if target is not None:
        labels = _resize_target_to_feature(target, (H, W))
        labels_flat = labels.reshape(-1)
        valid = labels_flat >= 0
        if num_classes is not None:
            valid = valid & (labels_flat < num_classes)
        if ignore_index is not None:
            valid = valid & (labels_flat != ignore_index)
        s = s[valid]
        p = p[valid]

    if s.shape[0] <= 1:
        return shared_feat.new_tensor(0.0)

    if max_points is not None and s.shape[0] > max_points:
        idx = torch.randperm(s.shape[0], device=s.device)[:max_points]
        s = s[idx]
        p = p[idx]

    s = s - s.mean(dim=0, keepdim=True)
    p = p - p.mean(dim=0, keepdim=True)
    s = s / s.std(dim=0, keepdim=True, unbiased=False).clamp_min(eps)
    p = p / p.std(dim=0, keepdim=True, unbiased=False).clamp_min(eps)

    cov = s.transpose(0, 1).matmul(p) / max(s.shape[0] - 1, 1)
    return cov.pow(2).mean()
