from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


@dataclass
class BackboneBuildInfo:
    name: str
    source: str
    channels: List[int]
    reductions: Optional[List[int]] = None
    local_pretrained: bool = False
    pretrained_path: Optional[str] = None


SEGFORMER_BACKBONES: Dict[str, str] = {
    "mit_b0": "mit_b0",
    "mit_b1": "mit_b1",
    "mit_b2": "mit_b2",
    "mit_b3": "mit_b3",
    "mit_b4": "mit_b4",
    "mit_b5": "mit_b5",
}

RESNET_BACKBONES: Dict[str, str] = {
    "resnet_18": "resnet18",
    "resnet_34": "resnet34",
    "resnet_50": "resnet50",
    "resnet_101": "resnet101",
    "resnet_152": "resnet152",
}

CONVNEXT_BACKBONES: Dict[str, str] = {
    "convnext_t": "convnext_tiny",
    "convnext_s": "convnext_small",
    "convnext_b": "convnext_base",
    "convnext_l": "convnext_large",
}

SWIN_BACKBONES: Dict[str, str] = {
    "swin_t": "swin_tiny_patch4_window7_224",
    "swin_s": "swin_small_patch4_window7_224",
    "swin_b": "swin_base_patch4_window7_224",
}

PVTV2_BACKBONES: Dict[str, str] = {
    "pvtv2_b0": "pvt_v2_b0",
    "pvtv2_b1": "pvt_v2_b1",
    "pvtv2_b2": "pvt_v2_b2",
    "pvtv2_b3": "pvt_v2_b3",
    "pvtv2_b4": "pvt_v2_b4",
    "pvtv2_b5": "pvt_v2_b5",
}

TIMM_BACKBONES = {
    **RESNET_BACKBONES,
    **CONVNEXT_BACKBONES,
    **SWIN_BACKBONES,
    **PVTV2_BACKBONES,
}

ALL_BACKBONES = {
    **SEGFORMER_BACKBONES,
    **TIMM_BACKBONES,
}


def _as_hw(value: Any, default: Tuple[int, int] = (256, 256)) -> Tuple[int, int]:
    if value is None:
        return default
    if isinstance(value, int):
        return (int(value), int(value))
    if isinstance(value, str):
        parts = [p.strip() for p in value.replace("x", ",").split(",") if p.strip()]
        if len(parts) == 1:
            side = int(parts[0])
            return (side, side)
        if len(parts) == 2:
            return (int(parts[0]), int(parts[1]))

    if not isinstance(value, (str, bytes)) and hasattr(value, "__len__") and hasattr(value, "__getitem__"):
        if len(value) == 2:
            return (int(value[0]), int(value[1]))

    raise ValueError(f"Invalid model.timm_img_size={value!r}; expected [H, W].")


def _optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
        return None
    return float(value)


def _valid_backbone_message() -> str:
    return (
        "Valid model.backbone values are: mit_b0..mit_b5, "
        "resnet_18/resnet_34/resnet_50/resnet_101/resnet_152, "
        "convnext_t/convnext_s/convnext_b/convnext_l, swin_t/swin_s/swin_b, "
        "pvtv2_b0..pvtv2_b5."
    )


def _backbone_key(cfg: Any) -> str:
    value = cfg.backbone
    if not isinstance(value, str) or not value:
        raise ValueError("model.backbone must be a non-empty string. " + _valid_backbone_message())
    if value not in ALL_BACKBONES:
        raise ValueError(f"Unsupported model.backbone={value!r}. " + _valid_backbone_message())
    return value


def _segformer_channels(variant: str) -> List[int]:
    return [32, 64, 160, 256] if variant == "mit_b0" else [64, 128, 320, 512]


def _family_and_variant(backbone: str) -> Tuple[str, str]:
    if backbone in SEGFORMER_BACKBONES:
        return "Mit", backbone
    if backbone in RESNET_BACKBONES:
        return "ResNet", backbone.replace("_", "-")
    if backbone in CONVNEXT_BACKBONES:
        return "ConvNeXt", {
            "convnext_t": "convnext-tiny",
            "convnext_s": "convnext-small",
            "convnext_b": "convnext-base",
            "convnext_l": "convnext-large",
        }[backbone]
    if backbone in SWIN_BACKBONES:
        return "Swin", {
            "swin_t": "swin-tiny",
            "swin_s": "swin-small",
            "swin_b": "swin-base",
        }[backbone]
    if backbone in PVTV2_BACKBONES:
        return "PVTv2", backbone.replace("_", "-")
    raise ValueError(f"Unsupported model.backbone={backbone!r}. " + _valid_backbone_message())


def _timm_arch_from_backbone(backbone: str) -> str:
    if backbone in TIMM_BACKBONES:
        return TIMM_BACKBONES[backbone]
    raise ValueError(
        f"model.backbone={backbone!r} is not a timm backbone. "
        "SegFormer uses the project local implementation only."
    )


def _is_weight_file_name(name: str) -> bool:
    return name.endswith((".safetensors", ".pth", ".pt", ".bin", ".ckpt", ".tar"))


def _expand_path(path: Any) -> str:
    return os.path.abspath(os.path.expanduser(str(path)))


def _resolve_weight_path(cfg: Any, backbone: str, default_filename: str = "model.safetensors") -> Optional[str]:
    raw = cfg.pretrained_backbone
    if raw is None:
        return None
    name = str(raw).strip()

    root = cfg.pretrained_weight_root
    if root is None:
        raise ValueError("model.pretrained_weight_root must be set, e.g. ${folder}/CheckPoints.")

    family, variant = _family_and_variant(backbone)
    base = os.path.join(_expand_path(root), family, variant, name)
    if _is_weight_file_name(name):
        return base
    return os.path.join(base, default_filename)


def _assert_timm_recipe_matches_backbone(backbone: str, pretrained_backbone: str) -> str:
    if _is_weight_file_name(pretrained_backbone):
        raise ValueError(
            "For timm backbones, model.pretrained_backbone must be a timm model name/recipe "
            "such as resnet50.a1_in1k, not a raw checkpoint file name."
        )
    expected_arch = _timm_arch_from_backbone(backbone)
    recipe_arch = pretrained_backbone.split(".", 1)[0]
    if recipe_arch != expected_arch:
        raise ValueError(
            f"model.pretrained_backbone={pretrained_backbone!r} does not match model.backbone={backbone!r}. "
            f"Expected it to start with {expected_arch!r}, e.g. {expected_arch}.<tag>."
        )
    return pretrained_backbone


def _try_import_timm():
    try:
        import timm  # type: ignore
        return timm
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "timm is required for ResNet/ConvNeXt/Swin/PVTv2 backbones. "
            "Install it with `pip install timm`, or use model.backbone=segformer_b4."
        ) from exc


def _get_timm_pretrained_cfg(timm: Any, model_name: str) -> Dict[str, Any]:
    try:
        from timm.models import get_pretrained_cfg  # type: ignore
        cfg = get_pretrained_cfg(model_name)
    except Exception:
        try:
            cfg = timm.models.get_pretrained_cfg(model_name)
        except Exception:
            return {}
    if cfg is None:
        return {}
    if isinstance(cfg, dict):
        return dict(cfg)
    if hasattr(cfg, "to_dict"):
        try:
            return dict(cfg.to_dict())
        except Exception:
            pass
    out: Dict[str, Any] = {}
    for key in ("url", "hf_hub_id", "hf_hub_filename", "file"):
        if hasattr(cfg, key):
            value = getattr(cfg, key)
            if value is not None:
                out[key] = value
    return out


def _download_hf_file(repo_id: str, target_path: str, preferred_name: Optional[str]) -> None:
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
    except Exception as exc:
        raise ImportError("huggingface_hub is required for automatic timm weight download.") from exc

    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    candidates = [preferred_name, os.path.basename(target_path), "model.safetensors", "pytorch_model.bin", "model.bin"]
    errors = []
    for filename in [c for c in candidates if c]:
        try:
            try:
                downloaded = hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    local_dir=os.path.dirname(target_path),
                    local_dir_use_symlinks=False,
                )
            except TypeError:
                downloaded = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=os.path.dirname(target_path))
            downloaded = os.path.abspath(downloaded)
            if downloaded != os.path.abspath(target_path):
                shutil.copy2(downloaded, target_path)
            return
        except Exception as exc:
            errors.append(f"{filename}: {exc}")
    raise RuntimeError(f"Failed to download from HuggingFace repo {repo_id!r}. Errors: {errors[-3:]}")


def _download_url_file(url: str, target_path: str) -> None:
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    try:
        from torch.hub import download_url_to_file
        download_url_to_file(url, target_path, progress=True)
    except Exception:
        import urllib.request
        urllib.request.urlretrieve(url, target_path)


def _ensure_timm_pretrained_file(cfg: Any, timm: Any, model_name: str, backbone: str) -> Optional[str]:
    if not cfg.timm_pretrained:
        return None

    target_path = _resolve_weight_path(cfg, backbone, default_filename="model.safetensors")
    if target_path is None:
        raise ValueError("model.timm_pretrained=True requires model.pretrained_backbone to be set.")

    if os.path.isfile(target_path):
        print(f"[backbone_factory] Using local pretrained backbone: {target_path}")
        return target_path

    if not cfg.timm_auto_download:
        raise FileNotFoundError(f"Pretrained checkpoint not found: {target_path}")

    cfg_data = _get_timm_pretrained_cfg(timm, model_name)
    print(f"[backbone_factory] Pretrained file not found: {target_path}")
    print(f"[backbone_factory] Downloading {model_name!r} pretrained weights to this path...")

    repo_id = cfg_data.get("hf_hub_id")
    url = cfg_data.get("url")
    if isinstance(repo_id, str) and repo_id:
        _download_hf_file(repo_id, target_path, cfg_data.get("hf_hub_filename"))
    elif isinstance(url, str) and url:
        _download_url_file(url, target_path)
    else:
        _download_hf_file(f"timm/{model_name}", target_path, cfg_data.get("hf_hub_filename"))

    if not os.path.isfile(target_path):
        raise RuntimeError(f"Download finished but checkpoint still does not exist: {target_path}")
    print(f"[backbone_factory] Downloaded pretrained backbone: {target_path}")
    return target_path


def _timm_model_name(cfg: Any, backbone: str) -> str:
    raw = cfg.pretrained_backbone
    if raw is None:
        raise ValueError("For timm backbones, set model.pretrained_backbone to a timm recipe, e.g. resnet50.a1_in1k.")
    model_name = _assert_timm_recipe_matches_backbone(backbone, str(raw).strip())
    timm = _try_import_timm()
    try:
        is_model = bool(timm.is_model(model_name))
    except Exception:
        is_model = model_name in set(timm.list_models())
    if not is_model:
        raise ValueError(
            f"timm model {model_name!r} is not available in the current timm installation. "
            "Run scripts/list_timm_backbones.py to list valid names."
        )
    return model_name


def _default_out_indices(model_name: str) -> Tuple[int, int, int, int]:
    return (1, 2, 3, 4) if model_name.startswith("resnet") else (0, 1, 2, 3)


def _needs_img_size_kwarg(model_name: str) -> bool:
    return model_name.startswith(("swin", "mit_", "pvt_v2"))


def _feature_channels_and_reductions(branch: nn.Module) -> Tuple[List[int], List[int]]:
    feature_info = getattr(branch, "feature_info", None)
    if feature_info is None:
        raise RuntimeError("timm model did not expose feature_info; it may not support features_only=True.")
    channels = list(feature_info.channels())
    reductions = list(feature_info.reduction())
    if len(channels) != 4:
        raise RuntimeError(f"Expected four feature maps, got channels={channels}, reductions={reductions}.")
    return [int(c) for c in channels], [int(r) for r in reductions]


def _create_timm_feature_model(
        timm: Any,
        model_name: str,
        in_chans: int,
        out_indices: Tuple[int, int, int, int],
        pretrained_file: Optional[str],
        cfg: Any,
) -> nn.Module:
    kwargs: Dict[str, Any] = {
        "features_only": True,
        "out_indices": out_indices,
        "pretrained": cfg.timm_pretrained,
        "in_chans": int(in_chans),
    }
    if pretrained_file is not None:
        kwargs["pretrained_cfg_overlay"] = {"file": pretrained_file}
    if _needs_img_size_kwarg(model_name):
        kwargs["img_size"] = _as_hw(cfg.timm_img_size)
    drop_path_rate = _optional_float(cfg.timm_drop_path_rate)
    if drop_path_rate is not None:
        kwargs["drop_path_rate"] = drop_path_rate

    try:
        return timm.create_model(model_name, **kwargs)
    except TypeError as exc:
        if "img_size" not in kwargs:
            raise exc
        kwargs.pop("img_size", None)
        return timm.create_model(model_name, **kwargs)


class DualTimmFeatureBackbone(nn.Module):

    def __init__(self, cfg: Any, model_name: str, in_chans: Sequence[int], backbone: str):
        super().__init__()
        timm = _try_import_timm()
        self.model_name = model_name
        self.pretrained_file = _ensure_timm_pretrained_file(cfg, timm, model_name, backbone)
        self.out_indices = _default_out_indices(model_name)
        self.rgb_branch = _create_timm_feature_model(timm, model_name, int(in_chans[0]), self.out_indices,
                                                     self.pretrained_file, cfg)
        self.e_branch = _create_timm_feature_model(timm, model_name, int(in_chans[1]), self.out_indices,
                                                   self.pretrained_file, cfg)
        self.channels, self.reductions = _feature_channels_and_reductions(self.rgb_branch)

    @staticmethod
    def _ensure_nchw(features: Sequence[torch.Tensor], channels: Sequence[int]) -> List[torch.Tensor]:
        out: List[torch.Tensor] = []
        for idx, x in enumerate(features):
            if x.ndim != 4:
                raise RuntimeError(f"Expected 4D feature map at index {idx}, got shape={tuple(x.shape)}.")
            expected_c = int(channels[idx])
            if x.shape[1] == expected_c:
                out.append(x.contiguous())
            elif x.shape[-1] == expected_c:
                out.append(x.permute(0, 3, 1, 2).contiguous())
            else:
                raise RuntimeError(
                    f"Cannot infer NCHW/NHWC layout at index {idx}; shape={tuple(x.shape)}, expected_c={expected_c}.")
        return out

    def forward(self, x_rgb: torch.Tensor, x_e: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        return self._ensure_nchw(self.rgb_branch(x_rgb), self.channels), self._ensure_nchw(self.e_branch(x_e),
                                                                                           self.channels)


class TimmFeatureBackbone(nn.Module):

    def __init__(self, cfg: Any, model_name: str, in_chan: int, backbone: str):
        super().__init__()
        timm = _try_import_timm()
        self.model_name = model_name
        self.pretrained_file = _ensure_timm_pretrained_file(cfg, timm, model_name, backbone)
        self.out_indices = _default_out_indices(model_name)
        self.branch = _create_timm_feature_model(
            timm,
            model_name,
            int(in_chan),
            self.out_indices,
            self.pretrained_file,
            cfg,
        )
        self.channels, self.reductions = _feature_channels_and_reductions(self.branch)

    @staticmethod
    def _ensure_nchw(features: Sequence[torch.Tensor], channels: Sequence[int]) -> List[torch.Tensor]:
        return DualTimmFeatureBackbone._ensure_nchw(features, channels)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return self._ensure_nchw(self.branch(x), self.channels)


def _build_local_segformer(cfg: Any, in_chans: Sequence[int], norm_layer: nn.Module, backbone: str) -> Tuple[
    nn.Module, BackboneBuildInfo]:
    variant = SEGFORMER_BACKBONES[backbone]
    from .modules import segformer as local_backbones

    if not hasattr(local_backbones, variant):
        raise ValueError(f"Local SegFormer implementation does not define {variant!r}.")

    img_size = _as_hw(cfg.timm_img_size)

    model = getattr(local_backbones, variant)(norm_fuse=norm_layer, in_chans=in_chans, img_size=img_size)
    pretrained_path = _resolve_weight_path(cfg, backbone, default_filename=f"{variant}.pth")
    return model, BackboneBuildInfo(
        name=f"mit-local:{variant}",
        source="local",
        channels=_segformer_channels(variant),
        reductions=[4, 8, 16, 32],
        local_pretrained=True,
        pretrained_path=pretrained_path,
    )


def build_backbone(cfg: Any, in_chans: Sequence[int], norm_layer: nn.Module = nn.BatchNorm2d) -> Tuple[
    nn.Module, BackboneBuildInfo]:
    backbone = _backbone_key(cfg)

    if backbone in SEGFORMER_BACKBONES:
        model, info = _build_local_segformer(cfg, in_chans, norm_layer, backbone)
        print(f"[backbone_factory] Built {info.name} | channels={info.channels} | pretrained={info.pretrained_path}")
        return model, info

    model_name = _timm_model_name(cfg, backbone)
    model = DualTimmFeatureBackbone(cfg=cfg, model_name=model_name, in_chans=in_chans, backbone=backbone)
    info = BackboneBuildInfo(
        name=model_name,
        source="timm",
        channels=list(model.channels),
        reductions=list(model.reductions),
        local_pretrained=False,
        pretrained_path=model.pretrained_file,
    )
    print(
        f"[backbone_factory] Built timm backbone: {model_name} | "
        f"channels={info.channels} | reductions={info.reductions} | pretrained={info.pretrained_path}"
    )
    return model, info


def _build_single_local_segformer(cfg: Any, in_chan: int, norm_layer: nn.Module, backbone: str) -> Tuple[
    nn.Module, BackboneBuildInfo]:
    variant = SEGFORMER_BACKBONES[backbone]
    from .modules import segformer_unimodal as local_backbones

    if not hasattr(local_backbones, variant):
        raise ValueError(f"Local SegFormer implementation does not define {variant!r}.")

    img_size = _as_hw(cfg.timm_img_size)
    model = getattr(local_backbones, variant)(norm_fuse=norm_layer, in_chan=int(in_chan), img_size=img_size)
    pretrained_path = _resolve_weight_path(cfg, backbone, default_filename=f"{variant}.pth")
    return model, BackboneBuildInfo(
        name=f"mit-local:{variant}",
        source="local",
        channels=_segformer_channels(variant),
        reductions=[4, 8, 16, 32],
        local_pretrained=True,
        pretrained_path=pretrained_path,
    )


def build_single_backbone(cfg: Any, in_chan: int, norm_layer: nn.Module = nn.BatchNorm2d) -> Tuple[
    nn.Module, BackboneBuildInfo]:
    backbone = _backbone_key(cfg)

    if backbone in SEGFORMER_BACKBONES:
        model, info = _build_single_local_segformer(cfg, in_chan, norm_layer, backbone)
        print(f"[backbone_factory] Built {info.name} | channels={info.channels} | pretrained={info.pretrained_path}")
        return model, info

    model_name = _timm_model_name(cfg, backbone)
    model = TimmFeatureBackbone(cfg=cfg, model_name=model_name, in_chan=in_chan, backbone=backbone)
    info = BackboneBuildInfo(
        name=model_name,
        source="timm",
        channels=list(model.channels),
        reductions=list(model.reductions),
        local_pretrained=False,
        pretrained_path=model.pretrained_file,
    )
    print(
        f"[backbone_factory] Built timm backbone: {model_name} | "
        f"channels={info.channels} | reductions={info.reductions} | pretrained={info.pretrained_path}"
    )
    return model, info
