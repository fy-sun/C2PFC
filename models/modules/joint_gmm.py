import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class UnifiedSharedPrivateJointGMM(nn.Module):

    def __init__(
            self,
            shared_dim: int,
            private_dim: int,
            num_classes: int,
            num_components: int = 4,
            rank: int = 8,
            momentum: float = 0.95,
            eps: float = 1e-5,
            max_corr: float = 0.95,
            min_cond_var_ratio: float = 0.05,
            min_points: int = 64,
            min_component_points: float = 8.0,
            max_points_per_class: int = 4096,
            temperature: float = 1.0,
            sample_scale: float = 1.0,
    ):
        super().__init__()
        self.shared_dim = int(shared_dim)
        self.private_dim = int(private_dim)
        self.num_classes = int(num_classes)
        self.num_components = int(num_components)
        self.rank = int(min(rank, self.shared_dim, self.private_dim))
        self.momentum = float(momentum)
        self.eps = float(eps)
        self.max_corr = float(max_corr)
        self.min_cond_var_ratio = float(min_cond_var_ratio)
        self.min_points = int(min_points)
        self.min_component_points = float(min_component_points)
        self.max_points_per_class = max_points_per_class
        self.temperature = float(temperature)
        self.sample_scale = float(sample_scale)

        C, K, Ds, Dp = self.num_classes, self.num_components, self.shared_dim, self.private_dim

        self.register_buffer("pi", torch.full((C, K), 1.0 / K))

        self.register_buffer("mu_s", torch.zeros(C, K, Ds))
        self.register_buffer("mu_rgb", torch.zeros(C, K, Dp))
        self.register_buffer("mu_e", torch.zeros(C, K, Dp))

        self.register_buffer("var_s", torch.ones(C, K, Ds))
        self.register_buffer("var_rgb", torch.ones(C, K, Dp))
        self.register_buffer("var_e", torch.ones(C, K, Dp))

        self.register_buffer("corr_s_rgb", torch.zeros(C, K, Ds, Dp))
        self.register_buffer("corr_s_e", torch.zeros(C, K, Ds, Dp))
        self.register_buffer("corr_rgb_e", torch.zeros(C, K, Dp, Dp))

        self.register_buffer("initialized", torch.zeros(C, dtype=torch.bool))

    @staticmethod
    def _flatten_feat(feat: torch.Tensor) -> torch.Tensor:
        return feat.permute(0, 2, 3, 1).reshape(-1, feat.shape[1])

    @staticmethod
    def _unflatten_feat(x: torch.Tensor, shape: Tuple[int, int, int, int]) -> torch.Tensor:
        B, C, H, W = shape
        return x.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()

    @staticmethod
    def _unified_shared(s_rgb: torch.Tensor, s_e: torch.Tensor) -> torch.Tensor:
        return 0.5 * (s_rgb + s_e)

    def _resize_target(self, target: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        if target.ndim == 4:
            target = target.squeeze(1)
        target = target.float().unsqueeze(1)
        target = F.interpolate(target, size=size, mode="nearest")
        return target.squeeze(1).long()

    def _labels_to_prob(self, labels_ds: torch.Tensor) -> torch.Tensor:
        valid = (labels_ds >= 0) & (labels_ds < self.num_classes)

        labels = labels_ds.clamp(0, self.num_classes - 1)
        prob = F.one_hot(
            labels,
            num_classes=self.num_classes,
        ).permute(0, 3, 1, 2).float()

        valid = valid.unsqueeze(1)
        uniform = torch.full_like(prob, 1.0 / float(self.num_classes))

        return torch.where(valid, prob, uniform)

    def _class_prob_from_logits(
            self,
            logits: Optional[torch.Tensor],
            labels_ds: Optional[torch.Tensor],
            size: Tuple[int, int],
            use_labels: bool = False,
    ) -> Optional[torch.Tensor]:
        if use_labels and labels_ds is not None:
            return self._labels_to_prob(labels_ds)
        if logits is not None:
            prob = F.softmax(logits.detach(), dim=1)
            if prob.shape[-2:] != size:
                prob = F.interpolate(prob, size=size, mode="bilinear", align_corners=False)
            return prob
        if labels_ds is not None:
            return self._labels_to_prob(labels_ds)
        return None

    def _log_diag_gaussian(self, x: torch.Tensor, mu: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
        var = var.clamp_min(self.eps)
        diff = x[:, None, :] - mu[None, :, :]
        log_det = torch.log(var).sum(dim=-1)[None, :]
        maha = (diff * diff / var[None, :, :]).sum(dim=-1)
        return -0.5 * (maha + log_det + x.shape[-1] * math.log(2.0 * math.pi))

    def _low_rank_corr(self, a_w: torch.Tensor, b_w: torch.Tensor, wk: torch.Tensor, nk: torch.Tensor) -> torch.Tensor:
        cross = (a_w * wk).transpose(0, 1).matmul(b_w) / nk.clamp_min(self.eps)
        try:
            U, S, Vh = torch.linalg.svd(cross.float(), full_matrices=False)
            r = min(self.rank, S.numel())
            Sr = S[:r].clamp(max=self.max_corr)
            corr = (U[:, :r] * Sr[None, :]).matmul(Vh[:r, :]).to(cross.dtype)
        except RuntimeError:
            corr = torch.zeros_like(cross)
        return corr

    @torch.no_grad()
    def _init_class(self, c: int, s: torch.Tensor, p_rgb: torch.Tensor, p_e: torch.Tensor) -> None:
        n = s.shape[0]
        K = self.num_components
        if n <= 0:
            return

        if n >= K:
            idx = torch.randperm(n, device=s.device)[:K]
        else:
            idx = torch.randint(0, n, (K,), device=s.device)

        self.mu_s[c].copy_(s[idx])
        self.mu_rgb[c].copy_(p_rgb[idx])
        self.mu_e[c].copy_(p_e[idx])

        vs = s.var(dim=0, unbiased=False).clamp_min(self.eps)
        vr = p_rgb.var(dim=0, unbiased=False).clamp_min(self.eps)
        ve = p_e.var(dim=0, unbiased=False).clamp_min(self.eps)

        self.var_s[c].copy_(vs[None, :].expand(K, -1))
        self.var_rgb[c].copy_(vr[None, :].expand(K, -1))
        self.var_e[c].copy_(ve[None, :].expand(K, -1))

        self.pi[c].fill_(1.0 / K)
        self.corr_s_rgb[c].zero_()
        self.corr_s_e[c].zero_()
        self.corr_rgb_e[c].zero_()
        self.initialized[c] = True

    @torch.no_grad()
    def update(
            self,
            s_rgb: torch.Tensor,
            p_rgb: torch.Tensor,
            s_e: torch.Tensor,
            p_e: torch.Tensor,
            target: torch.Tensor,
    ) -> None:
        B, Ds, H, W = s_rgb.shape
        if Ds != self.shared_dim or p_rgb.shape[1] != self.private_dim or p_e.shape[1] != self.private_dim:
            raise ValueError(
                f"UnifiedSharedPrivateJointGMM shape mismatch. Expected shared_dim={self.shared_dim}, "
                f"private_dim={self.private_dim}; got s_rgb={tuple(s_rgb.shape)}, "
                f"p_rgb={tuple(p_rgb.shape)}, p_e={tuple(p_e.shape)}."
            )

        s = self._unified_shared(s_rgb, s_e)
        labels_ds = self._resize_target(target, (H, W))

        s_all = self._flatten_feat(s.detach())
        r_all = self._flatten_feat(p_rgb.detach())
        e_all = self._flatten_feat(p_e.detach())
        lab_all = labels_ds.reshape(-1)

        valid = (lab_all >= 0) & (lab_all < self.num_classes)
        s_all = s_all[valid]
        r_all = r_all[valid]
        e_all = e_all[valid]
        lab_all = lab_all[valid]

        for c in range(self.num_classes):
            mask = lab_all == c
            n = int(mask.sum().item())
            if n < self.min_points:
                continue

            s_c = s_all[mask]
            r_c = r_all[mask]
            e_c = e_all[mask]

            if self.max_points_per_class is not None and n > self.max_points_per_class:
                perm = torch.randperm(n, device=s_c.device)[:self.max_points_per_class]
                s_c = s_c[perm]
                r_c = r_c[perm]
                e_c = e_c[perm]
                n = self.max_points_per_class

            if not bool(self.initialized[c].item()):
                self._init_class(c, s_c, r_c, e_c)

            log_ps = self._log_diag_gaussian(s_c, self.mu_s[c], self.var_s[c])
            log_pr = self._log_diag_gaussian(r_c, self.mu_rgb[c], self.var_rgb[c])
            log_pe = self._log_diag_gaussian(e_c, self.mu_e[c], self.var_e[c])
            log_pi = torch.log(self.pi[c].clamp_min(self.eps))[None, :]

            gamma = torch.softmax((log_pi + log_ps + log_pr + log_pe) / self.temperature, dim=1)
            Nk = gamma.sum(dim=0).clamp_min(self.eps)
            pi_new = Nk / Nk.sum().clamp_min(self.eps)

            mu_s_new = self.mu_s[c].clone()
            mu_rgb_new = self.mu_rgb[c].clone()
            mu_e_new = self.mu_e[c].clone()
            var_s_new = self.var_s[c].clone()
            var_rgb_new = self.var_rgb[c].clone()
            var_e_new = self.var_e[c].clone()
            corr_s_rgb_new = self.corr_s_rgb[c].clone()
            corr_s_e_new = self.corr_s_e[c].clone()
            corr_rgb_e_new = self.corr_rgb_e[c].clone()

            for k in range(self.num_components):
                if float(Nk[k].item()) < self.min_component_points:
                    continue

                wk = gamma[:, k:k + 1]
                ms = (wk * s_c).sum(dim=0) / Nk[k]
                mr = (wk * r_c).sum(dim=0) / Nk[k]
                me = (wk * e_c).sum(dim=0) / Nk[k]

                vs = (wk * (s_c - ms).pow(2)).sum(dim=0) / Nk[k]
                vr = (wk * (r_c - mr).pow(2)).sum(dim=0) / Nk[k]
                ve = (wk * (e_c - me).pow(2)).sum(dim=0) / Nk[k]
                vs = vs.clamp_min(self.eps)
                vr = vr.clamp_min(self.eps)
                ve = ve.clamp_min(self.eps)

                sw = (s_c - ms) / torch.sqrt(vs + self.eps)
                rw = (r_c - mr) / torch.sqrt(vr + self.eps)
                ew = (e_c - me) / torch.sqrt(ve + self.eps)

                corr_s_rgb = self._low_rank_corr(sw, rw, wk, Nk[k])
                corr_s_e = self._low_rank_corr(sw, ew, wk, Nk[k])
                corr_rgb_e = self._low_rank_corr(rw, ew, wk, Nk[k])

                mu_s_new[k] = ms
                mu_rgb_new[k] = mr
                mu_e_new[k] = me
                var_s_new[k] = vs
                var_rgb_new[k] = vr
                var_e_new[k] = ve
                corr_s_rgb_new[k] = corr_s_rgb
                corr_s_e_new[k] = corr_s_e
                corr_rgb_e_new[k] = corr_rgb_e

            m = self.momentum
            self.pi[c].mul_(m).add_((1.0 - m) * pi_new)
            self.pi[c].div_(self.pi[c].sum().clamp_min(self.eps))

            self.mu_s[c].mul_(m).add_((1.0 - m) * mu_s_new)
            self.mu_rgb[c].mul_(m).add_((1.0 - m) * mu_rgb_new)
            self.mu_e[c].mul_(m).add_((1.0 - m) * mu_e_new)

            self.var_s[c].mul_(m).add_((1.0 - m) * var_s_new).clamp_(min=self.eps)
            self.var_rgb[c].mul_(m).add_((1.0 - m) * var_rgb_new).clamp_(min=self.eps)
            self.var_e[c].mul_(m).add_((1.0 - m) * var_e_new).clamp_(min=self.eps)

            self.corr_s_rgb[c].mul_(m).add_((1.0 - m) * corr_s_rgb_new)
            self.corr_s_e[c].mul_(m).add_((1.0 - m) * corr_s_e_new)
            self.corr_rgb_e[c].mul_(m).add_((1.0 - m) * corr_rgb_e_new)

    def _prepare_class_prob(
            self,
            class_prob: Optional[torch.Tensor],
            B: int,
            H: int,
            W: int,
            device: torch.device,
            dtype: torch.dtype,
    ) -> torch.Tensor:
        if class_prob is None:
            class_prob = torch.ones(B, self.num_classes, H, W, device=device, dtype=dtype)
            class_prob = class_prob / float(self.num_classes)
        elif class_prob.shape[-2:] != (H, W):
            class_prob = F.interpolate(class_prob, size=(H, W), mode="bilinear", align_corners=False)
        return class_prob.to(device=device, dtype=dtype)

    def _conditional_e_private(
            self,
            s_visible: torch.Tensor,
            p_rgb: torch.Tensor,
            class_prob: Optional[torch.Tensor] = None,
            sample: bool = False,
    ) -> torch.Tensor:
        B, Ds, H, W = s_visible.shape
        s = self._flatten_feat(s_visible)
        r = self._flatten_feat(p_rgb)
        N = s.shape[0]

        cp = self._prepare_class_prob(class_prob, B, H, W, s_visible.device, s_visible.dtype)
        cp = cp.permute(0, 2, 3, 1).reshape(N, self.num_classes)

        out = torch.zeros(N, self.private_dim, device=s.device, dtype=s.dtype)
        norm = torch.zeros(N, 1, device=s.device, dtype=s.dtype)

        for c in range(self.num_classes):
            if not bool(self.initialized[c].item()):
                continue

            cw = cp[:, c:c + 1]
            if float(cw.max().detach().item()) <= 1e-8:
                continue

            log_ps = self._log_diag_gaussian(s, self.mu_s[c], self.var_s[c])
            log_pr = self._log_diag_gaussian(r, self.mu_rgb[c], self.var_rgb[c])
            log_pi = torch.log(self.pi[c].clamp_min(self.eps))[None, :]
            gamma = torch.softmax((log_pi + log_ps + log_pr) / self.temperature, dim=1)

            class_out = torch.zeros(N, self.private_dim, device=s.device, dtype=s.dtype)
            for k in range(self.num_components):
                std_s = torch.sqrt(self.var_s[c, k].clamp_min(self.eps))
                std_r = torch.sqrt(self.var_rgb[c, k].clamp_min(self.eps))
                std_e = torch.sqrt(self.var_e[c, k].clamp_min(self.eps))

                delta_s = (s - self.mu_s[c, k]) / std_s
                delta_r = (r - self.mu_rgb[c, k]) / std_r

                R_s_e = self.corr_s_e[c, k].to(dtype=s.dtype)
                R_r_e = self.corr_rgb_e[c, k].to(dtype=s.dtype)

                mean = self.mu_e[c, k] + delta_s.matmul(R_s_e) * std_e + delta_r.matmul(R_r_e) * std_e

                if sample:
                    r2_s = torch.diag(R_s_e.transpose(0, 1).matmul(R_s_e))
                    r2_r = torch.diag(R_r_e.transpose(0, 1).matmul(R_r_e))
                    shrink = (1.0 - r2_s - r2_r).clamp(min=self.min_cond_var_ratio, max=1.0)
                    cond_var = self.var_e[c, k] * shrink
                    mean = mean + self.sample_scale * torch.randn_like(mean) * torch.sqrt(cond_var + self.eps)

                class_out = class_out + gamma[:, k:k + 1] * mean

            out = out + cw * class_out
            norm = norm + cw

        out = out / norm.clamp_min(1e-6)
        return self._unflatten_feat(out, (B, self.private_dim, H, W))

    def _conditional_rgb_private(
            self,
            s_visible: torch.Tensor,
            p_e: torch.Tensor,
            class_prob: Optional[torch.Tensor] = None,
            sample: bool = False,
    ) -> torch.Tensor:
        B, Ds, H, W = s_visible.shape
        s = self._flatten_feat(s_visible)
        e = self._flatten_feat(p_e)
        N = s.shape[0]

        cp = self._prepare_class_prob(class_prob, B, H, W, s_visible.device, s_visible.dtype)
        cp = cp.permute(0, 2, 3, 1).reshape(N, self.num_classes)

        out = torch.zeros(N, self.private_dim, device=s.device, dtype=s.dtype)
        norm = torch.zeros(N, 1, device=s.device, dtype=s.dtype)

        for c in range(self.num_classes):
            if not bool(self.initialized[c].item()):
                continue

            cw = cp[:, c:c + 1]
            if float(cw.max().detach().item()) <= 1e-8:
                continue

            log_ps = self._log_diag_gaussian(s, self.mu_s[c], self.var_s[c])
            log_pe = self._log_diag_gaussian(e, self.mu_e[c], self.var_e[c])
            log_pi = torch.log(self.pi[c].clamp_min(self.eps))[None, :]
            gamma = torch.softmax((log_pi + log_ps + log_pe) / self.temperature, dim=1)

            class_out = torch.zeros(N, self.private_dim, device=s.device, dtype=s.dtype)
            for k in range(self.num_components):
                std_s = torch.sqrt(self.var_s[c, k].clamp_min(self.eps))
                std_e = torch.sqrt(self.var_e[c, k].clamp_min(self.eps))
                std_r = torch.sqrt(self.var_rgb[c, k].clamp_min(self.eps))

                delta_s = (s - self.mu_s[c, k]) / std_s
                delta_e = (e - self.mu_e[c, k]) / std_e

                R_s_r = self.corr_s_rgb[c, k].to(dtype=s.dtype)
                R_r_e = self.corr_rgb_e[c, k].to(dtype=s.dtype)

                mean = self.mu_rgb[c, k] + delta_s.matmul(R_s_r) * std_r + delta_e.matmul(R_r_e.transpose(0, 1)) * std_r

                if sample:
                    r2_s = torch.diag(R_s_r.transpose(0, 1).matmul(R_s_r))
                    r2_e = torch.diag(R_r_e.matmul(R_r_e.transpose(0, 1)))
                    shrink = (1.0 - r2_s - r2_e).clamp(min=self.min_cond_var_ratio, max=1.0)
                    cond_var = self.var_rgb[c, k] * shrink
                    mean = mean + self.sample_scale * torch.randn_like(mean) * torch.sqrt(cond_var + self.eps)

                class_out = class_out + gamma[:, k:k + 1] * mean

            out = out + cw * class_out
            norm = norm + cw

        out = out / norm.clamp_min(1e-6)
        return self._unflatten_feat(out, (B, self.private_dim, H, W))

    def _masked_smooth_l1(
            self,
            pred: torch.Tensor,
            target_feat: torch.Tensor,
            labels_ds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        loss = F.smooth_l1_loss(
            pred,
            target_feat.detach(),
            reduction='none',
        ).mean(dim=1)  # [B, H, W]

        if labels_ds is None:
            return loss.mean()

        valid = (labels_ds >= 0) & (labels_ds < self.num_classes)

        if not torch.any(valid):
            return loss.sum() * 0.0

        return loss[valid].mean()

    def forward(
            self,
            s_rgb: torch.Tensor,
            p_rgb: torch.Tensor,
            s_e: torch.Tensor,
            p_e: torch.Tensor,
            target: Optional[torch.Tensor] = None,
            rgb_logits: Optional[torch.Tensor] = None,
            e_logits: Optional[torch.Tensor] = None,
            missing_mask: Optional[torch.Tensor] = None,
            update_stats: bool = False,
            sample_missing: bool = False,
            use_missing: bool = False,
            use_gt_class_prob_for_missing: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B, Ds, H, W = s_rgb.shape
        if Ds != self.shared_dim or p_rgb.shape[1] != self.private_dim or p_e.shape[1] != self.private_dim:
            raise ValueError(
                f"UnifiedSharedPrivateJointGMM expects shared_dim={self.shared_dim}, private_dim={self.private_dim}; "
                f"got s_rgb={tuple(s_rgb.shape)}, p_rgb={tuple(p_rgb.shape)}, p_e={tuple(p_e.shape)}."
            )

        labels_ds = None
        if target is not None:
            labels_ds = self._resize_target(target, (H, W))

        if update_stats and target is not None:
            self.update(s_rgb.detach(), p_rgb.detach(), s_e.detach(), p_e.detach(), target)

        out_s_rgb = s_rgb
        out_p_rgb = p_rgb
        out_s_e = s_e
        out_p_e = p_e

        need_e_from_rgb = False
        need_rgb_from_e = False
        rgb_missing = None
        e_missing = None

        if use_missing:
            need_e_from_rgb = True
            need_rgb_from_e = True

        if missing_mask is not None:
            missing_mask = missing_mask.to(device=s_rgb.device, dtype=s_rgb.dtype)
            rgb_missing = missing_mask[:, 0].view(B, 1, 1, 1)
            e_missing = missing_mask[:, 1].view(B, 1, 1, 1)
            need_rgb_from_e = need_rgb_from_e or bool((rgb_missing > 0).any().item())
            need_e_from_rgb = need_e_from_rgb or bool((e_missing > 0).any().item())

        p_e_from_rgb = None
        p_rgb_from_e = None

        any_initialized = bool(self.initialized.any().item())

        if need_e_from_rgb and any_initialized:
            rgb_cp = self._class_prob_from_logits(
                rgb_logits,
                labels_ds,
                (H, W),
                use_labels=use_gt_class_prob_for_missing,
            )
            # For E/SAR-missing generation, unified shared s is the visible RGB shared feature.
            p_e_from_rgb = self._conditional_e_private(
                s_visible=s_rgb,
                p_rgb=p_rgb,
                class_prob=rgb_cp,
                sample=sample_missing,
            )

        if need_rgb_from_e and any_initialized:
            e_cp = self._class_prob_from_logits(
                e_logits,
                labels_ds,
                (H, W),
                use_labels=use_gt_class_prob_for_missing,
            )
            # For RGB-missing generation, unified shared s is the visible E/SAR shared feature.
            p_rgb_from_e = self._conditional_rgb_private(
                s_visible=s_e,
                p_e=p_e,
                class_prob=e_cp,
                sample=sample_missing,
            )

        if missing_mask is not None:
            if p_rgb_from_e is not None:
                out_s_rgb = out_s_rgb * (1.0 - rgb_missing) + s_e * rgb_missing
                out_p_rgb = out_p_rgb * (1.0 - rgb_missing) + p_rgb_from_e * rgb_missing
            if p_e_from_rgb is not None:
                out_s_e = out_s_e * (1.0 - e_missing) + s_rgb * e_missing
                out_p_e = out_p_e * (1.0 - e_missing) + p_e_from_rgb * e_missing

        out: Dict[str, torch.Tensor] = {
            "s_rgb": out_s_rgb,
            "p_rgb": out_p_rgb,
            "s_e": out_s_e,
            "p_e": out_p_e,
            "losses": {},
        }

        if p_e_from_rgb is not None:
            out["p_e_from_rgb"] = p_e_from_rgb
        if p_rgb_from_e is not None:
            out["p_rgb_from_e"] = p_rgb_from_e

        cond_losses = []
        if p_e_from_rgb is not None:
            loss_e = self._masked_smooth_l1(
                p_e_from_rgb,
                p_e,
                labels_ds=labels_ds,
            )
            out["losses"]["joint_gmm_cond_e_loss"] = loss_e
            cond_losses.append(loss_e)

        if p_rgb_from_e is not None:
            loss_rgb = self._masked_smooth_l1(
                p_rgb_from_e,
                p_rgb,
                labels_ds=labels_ds,
            )
            out["losses"]["joint_gmm_cond_rgb_loss"] = loss_rgb
            cond_losses.append(loss_rgb)

        if cond_losses:
            out["losses"]["joint_gmm_cond_loss"] = sum(cond_losses)

        return out
