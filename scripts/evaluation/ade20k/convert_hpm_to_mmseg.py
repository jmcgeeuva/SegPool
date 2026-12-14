"""Convert an original-HPM pretrain checkpoint into an mmseg (v0.30) MAE-backbone checkpoint.

HPM's main_pretrain saves {'epoch','state_dict','optimizer','model'(=arch name string),
'loss_scaler'}; the weights are under 'state_dict' with a DDP 'module.' prefix and hold the
whole MAE (encoder + decoder + HPM loss predictor). We keep only the encoder keys, i.e. the
same set as the official mae_pretrain_vit_base.pth (patch_embed, cls_token, pos_embed,
blocks.*, norm.*), then rename them exactly as mmseg's tools/model_converters/beit2mmseg.py
does (the converter mmseg's configs/mae README prescribes for MAE checkpoints).

With --check, the converted dict is pushed through the same path mmseg's MAE.init_weights
uses (resize_rel_pos_embed -> resize_abs_pos_embed -> load_state_dict(strict=False)) on the
backbone defined by the training config, and missing / unexpected keys are printed.

usage: python convert_hpm_to_mmseg.py SRC.pth DST.pth [--check CONFIG]
"""
import argparse
import os
from collections import OrderedDict

import torch

ENCODER_PREFIXES = ('patch_embed.', 'cls_token', 'pos_embed', 'blocks.', 'norm.')


def beit2mmseg(sd):  # verbatim logic of mmseg tools/model_converters/beit2mmseg.py
    out = OrderedDict()
    for k, v in sd.items():
        if k.startswith('blocks'):
            nk = k.replace('blocks', 'layers')
            if 'norm' in nk:
                nk = nk.replace('norm', 'ln')
            elif 'mlp.fc1' in nk:
                nk = nk.replace('mlp.fc1', 'ffn.layers.0.0')
            elif 'mlp.fc2' in nk:
                nk = nk.replace('mlp.fc2', 'ffn.layers.1')
            out[nk] = v
        elif k.startswith('patch_embed'):
            out[k.replace('patch_embed.proj', 'patch_embed.projection')] = v
        else:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--check', metavar='CONFIG', default=None)
    a = ap.parse_args()

    ck = torch.load(a.src, map_location='cpu')
    sd = ck['state_dict'] if 'state_dict' in ck else ck['model']
    sd = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in sd.items()}
    enc = OrderedDict((k, v) for k, v in sd.items() if k.startswith(ENCODER_PREFIXES))
    dropped = sorted({k.split('.')[0] for k in sd if k not in enc})
    print(f'src {a.src}  epoch {ck.get("epoch")}  total keys {len(sd)}  encoder keys {len(enc)}')
    print(f'dropped (non-encoder) groups: {dropped}')
    conv = beit2mmseg(enc)
    os.makedirs(os.path.dirname(os.path.abspath(a.dst)), exist_ok=True)
    torch.save(conv, a.dst)
    print(f'wrote {a.dst}  ({len(conv)} keys)')

    if a.check:
        from mmcv import Config
        from mmseg.models import build_backbone
        cfg = Config.fromfile(a.check)
        bb = build_backbone(cfg.model.backbone)
        sd2 = bb.resize_rel_pos_embed(dict(conv))
        sd2 = bb.resize_abs_pos_embed(sd2)
        res = bb.load_state_dict(sd2, strict=False)
        rel = [k for k in res.missing_keys if 'relative_position' in k]
        gam = [k for k in res.missing_keys if k.endswith(('gamma_1', 'gamma_2'))]
        other = [k for k in res.missing_keys if k not in rel and k not in gam]
        print(f'CHECK missing: {len(res.missing_keys)} = {len(rel)} rel-pos-bias (zero-init, '
              f'as MAE/BEiT) + {len(gam)} layer-scale gamma (init_values=1.0 -> identity) '
              f'+ {len(other)} other: {other}')
        print(f'CHECK unexpected: {res.unexpected_keys}')
        print(f'CHECK pos_embed {tuple(sd2["pos_embed"].shape)} -> model {tuple(bb.pos_embed.shape)}')


if __name__ == '__main__':
    main()
