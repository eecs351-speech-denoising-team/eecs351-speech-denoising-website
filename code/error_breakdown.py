#!/usr/bin/env python3
"""Where does the remaining noise come from? Validation speakers only.

A real gain G multiplies speech and noise in a cell alike: G*Y = G*S + G*V. Per system, split
  noise left in speech-dominated cells  (|S| > |V|): a real gain cannot remove it without also
                                         removing speech -- the "same cell" limit
  noise left in noise-dominated cells   (|S| <= |V|): removable; left only because G was too high
  speech removed                         sum (1-G)^2 |S|^2
all relative to the noisy input (dB), summed over all 770 validation files. The oracle uses the
ideal Wiener gain |S|^2/(|S|^2+|V|^2), so its leak in speech-dominated cells is the price of
the real-gain model itself.
  .venv/bin/python code/error_breakdown.py --nmf outputs/nmf/unfolded_c2/best.pt
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dsp
import learned_alpha
import nmf_unfolded as nu


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--nmf', required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    _, val, _ = nu.read_index()
    nmf = nu.nmf_gains(nu.load_model(a.nmf), val, torch.device(a.device))
    model = learned_alpha.load(learned_alpha.default_checkpoint())
    keys = ['noise_in', 'noise_in_speech_cells', 'speech_in', 'cells_speech', 'cells_all']
    systems = ['oracle', 'dd:0.9', 'learned alpha', 'unfolded NMF']
    acc = {s: dict(leak_speech_cells=0.0, leak_noise_cells=0.0, speech_lost=0.0) for s in systems}
    tot = dict.fromkeys(keys, 0.0)
    for i, name in enumerate(val):
        clean, noisy = nu.load_pair(name)
        S, _ = dsp.analysis(clean)
        V, _ = dsp.analysis(noisy-clean)
        s2, v2 = np.abs(S)**2, np.abs(V)**2
        speech_cell = s2 > v2
        gains = {'oracle': s2/(s2+v2+1e-10),
                 'dd:0.9': dsp.wiener_dd(noisy, alpha=0.9, return_gains=True)[1],
                 'learned alpha': dsp.wiener_dd(noisy, alpha=learned_alpha.alpha_map(model, noisy), return_gains=True)[1],
                 'unfolded NMF': nmf[name]}
        tot['noise_in'] += v2.sum()
        tot['speech_in'] += s2.sum()
        tot['noise_in_speech_cells'] += v2[speech_cell].sum()
        tot['cells_speech'] += speech_cell.sum()
        tot['cells_all'] += speech_cell.size
        for sname, G in gains.items():
            g2 = G**2
            acc[sname]['leak_speech_cells'] += (g2*v2)[speech_cell].sum()
            acc[sname]['leak_noise_cells'] += (g2*v2)[~speech_cell].sum()
            acc[sname]['speech_lost'] += ((1-G)**2*s2).sum()
        if (i+1) % 200 == 0:
            print(f'{i+1}/{len(val)}', flush=True)
    db = lambda x, ref: float(10*np.log10(x/ref+1e-30))
    table = {}
    print(f'\nspeech-dominated cells: {100*tot["cells_speech"]/tot["cells_all"]:.1f}% of all cells; '
          f'they hold {100*tot["noise_in_speech_cells"]/tot["noise_in"]:.1f}% of the noise energy')
    print(f'{"system":15s} {"noise left (dB)":>16s} {"in speech cells":>16s} {"in noise cells":>15s} {"share in noise cells":>21s} {"speech removed (dB)":>20s}')
    for sname, r in acc.items():
        left = r['leak_speech_cells']+r['leak_noise_cells']
        table[sname] = dict(noise_left_db=db(left, tot['noise_in']),
                            leak_speech_cells_db=db(r['leak_speech_cells'], tot['noise_in']),
                            leak_noise_cells_db=db(r['leak_noise_cells'], tot['noise_in']),
                            share_noise_cells=float(r['leak_noise_cells']/left),
                            speech_removed_db=db(r['speech_lost'], tot['speech_in']))
        t = table[sname]
        print(f'{sname:15s} {t["noise_left_db"]:16.1f} {t["leak_speech_cells_db"]:16.1f} {t["leak_noise_cells_db"]:15.1f} '
              f'{100*t["share_noise_cells"]:20.0f}% {t["speech_removed_db"]:20.1f}')
    out = nu.ROOT/'reports'/'nmf'/'error_breakdown_validation.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(totals={k: float(v) for k, v in tot.items()}, table=table), indent=2))


if __name__ == '__main__':
    main()
