#!/usr/bin/env python3
"""Noise removed in speech pauses per training noise type, unfolded NMF vs learned alpha (validation).

Same measure as noise_type_analysis.py: output energy / noisy energy in the 20% quietest-speech frames.
  .venv/bin/python code/nmf_noise_types.py --nmf models/unfolded_nmf.pt
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dsp
import learned_alpha
import nmf_unfolded as nu
from noise_type_analysis import residuals


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--nmf', required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    _, val, noise = nu.read_index()
    gains = nu.nmf_gains(nu.load_model(a.nmf), val, torch.device(a.device))
    model = learned_alpha.load(learned_alpha.default_checkpoint())
    acc = defaultdict(lambda: defaultdict(list))
    for name in val:
        clean, noisy = nu.load_pair(name)
        Y, layout = dsp.analysis(noisy)
        outs = {'nmf': dsp.synthesis(gains[name]*Y, layout), 'learned': learned_alpha.denoise(model, noisy)}
        k = slice(256, len(noisy)-256)
        for key, out in outs.items():
            acc[noise[name]][key].append(residuals(clean[k], noisy[k], out[k])[0])
    table = [dict(noise=n, files=len(v['nmf']), **{f'{key}_pause_db': float(np.mean(v[key])) for key in v}) for n, v in acc.items()]
    table.sort(key=lambda r: r['nmf_pause_db'])
    out = nu.ROOT/'reports'/'nmf'/'noise_types_validation.json'
    out.write_text(json.dumps(table, indent=2))
    for r in table:
        print(f"{r['noise']:11s} learned {r['learned_pause_db']:6.1f} dB   nmf {r['nmf_pause_db']:6.1f} dB")


if __name__ == '__main__':
    main()
