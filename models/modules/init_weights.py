import math
import time

import torch
import torch.nn as nn


def __init_weight(feature, conv_init, norm_layer, bn_eps, bn_momentum, **kwargs):
    for name, m in feature.named_modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            conv_init(m.weight, **kwargs)
        elif isinstance(m, norm_layer):
            m.eps = bn_eps
            m.momentum = bn_momentum
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)


def init_weight(module_list, conv_init, norm_layer, bn_eps, bn_momentum, **kwargs):
    if isinstance(module_list, list):
        for feature in module_list:
            __init_weight(feature, conv_init, norm_layer, bn_eps, bn_momentum,
                          **kwargs)
    else:
        __init_weight(module_list, conv_init, norm_layer, bn_eps, bn_momentum,
                      **kwargs)


def load_dualpath_model(model, model_file, in_chans):
    # load raw state_dict
    t0 = time.time()
    if isinstance(model_file, str):
        raw_state_dict = torch.load(model_file, map_location=torch.device('cpu'))
        if 'model' in raw_state_dict.keys():
            raw_state_dict = raw_state_dict['model']
    else:
        raw_state_dict = model_file

    state_dict = {}
    for k, v in raw_state_dict.items():
        if k.find('patch_embed') >= 0:
            if k.find('patch_embed1.proj.weight') >= 0:
                v = _adapt_first_conv(v, in_chans[0])
                extra_v = _adapt_first_conv(v, in_chans[1])
                state_dict[k] = v
                state_dict[k.replace('patch_embed1', 'extra_patch_embed1')] = extra_v
            else:
                state_dict[k] = v
                state_dict[k.replace('patch_embed', 'extra_patch_embed')] = v
        elif k.find('block') >= 0:
            state_dict[k] = v
            state_dict[k.replace('block', 'extra_block')] = v
        elif k.find('norm') >= 0:
            state_dict[k] = v
            state_dict[k.replace('norm', 'extra_norm')] = v

    t_io = time.time()

    msg = model.load_state_dict(state_dict, strict=False)
    del state_dict

    t_end = time.time()
    # logger.info(
    #     "Load model, Time usage:\n\tIO: {}, initialize parameters: {}".format(
    #         t_ioend - t_start, t_end - t_ioend))
    miss, unexp = len(msg.missing_keys), len(msg.unexpected_keys)
    print(f"[load_dualpath_model] IO {t_io - t0:.2f}s | load {t_end - t_io:.2f}s")
    print(f"  missing={miss}  unexpected={unexp}")
    if miss:
        print("  first 10 missing:", msg.missing_keys[:10])
    if unexp:
        print("  first 10 unexpected:", msg.unexpected_keys[:10])


def load_model(model, model_file, in_chan):
    t0 = time.time()
    if isinstance(model_file, str):
        raw_state_dict = torch.load(model_file, map_location=torch.device('cpu'))
        if 'model' in raw_state_dict.keys():
            raw_state_dict = raw_state_dict['model']
    else:
        raw_state_dict = model_file

    state_dict = {}
    for k, v in raw_state_dict.items():
        if k.find('patch_embed') >= 0:
            if k.find('patch_embed1.proj.weight') >= 0:
                v = _adapt_first_conv(v, in_chan)
            state_dict[k] = v
        elif k.find('block') >= 0:
            state_dict[k] = v
        elif k.find('norm') >= 0:
            state_dict[k] = v

    t_io = time.time()

    msg = model.load_state_dict(state_dict, strict=False)
    del state_dict

    t_end = time.time()
    miss, unexp = len(msg.missing_keys), len(msg.unexpected_keys)
    print(f"[load_model] IO {t_io - t0:.2f}s | load {t_end - t_io:.2f}s")
    print(f"  missing={miss}  unexpected={unexp}")
    if miss:
        print("  first 10 missing:", msg.missing_keys[:10])
    if unexp:
        print("  first 10 unexpected:", msg.unexpected_keys[:10])


def _adapt_first_conv(weight, in_chans: int):
    if weight.shape[1] == in_chans:
        return weight

    if in_chans < 3:
        new_weight = weight.mean(dim=1, keepdim=True).repeat(1, in_chans, 1, 1)
    else:
        repeat = math.ceil(in_chans / 3)
        new_weight = weight.repeat(1, repeat, 1, 1)[:, :in_chans, :, :].clone()
    return new_weight
