#!/usr/bin/env python3
"""Slide assets for method 3 (unfolded NMF): demo clips, learned templates, speech/noise split, charts.

Writes
  assets/audio/results/{clip}_{key}.wav, assets/figures/results-v2/{clip}_{key}.png
      every version of a demo clip, one shared playback gain per clip (keys: noisy fir dd098 learned nmf clean)
  assets/figures/slides/nmf_templates_{speech,noise}.png   most-used final-layer templates (9 frames x 0-8 kHz)
  assets/figures/slides/nmf_split_{noisy,speech,noise}.png café clip: noisy input and its two NMF parts
  assets/figures/slides/results_{pesq,stoi}.svg             test-set means (reports/nmf/eval_test_final_per_file.csv)
  assets/figures/slides/noise_types.svg                     pause residual by noise type (reports/nmf/noise_types_validation.json)
  assets/{audio/results,figures/results-v2}/{clip}_{noise_in,noise_left,speech_in}.{wav,png}
      leftover-noise demo: the input noise V, the noise our gain lets through G*V, the clean speech S.
      Output = G*S + G*V exactly, so G*V is the noise still in our output.
  assets/figures/slides/wiener_problem_{noisy,wiener,ideal}.png  café clip: Wiener gain against the ideal gain
  .venv/bin/python code/make_nmf_slides.py
"""
import csv
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dsp
import learned_alpha
import nmf_unfolded as nu
import quality_metrics as qm
from make_listening_preview import MAGMA, lut, write_png, spectrogram
import make_slide_figures as msf

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT/'models'/'unfolded_nmf.pt'
AUDIO = ROOT/'assets'/'audio'/'results'
SPECS = ROOT/'assets'/'figures'/'results-v2'
SLIDES = msf.OUT
F = dsp.NFFT//2+1


@torch.no_grad()
def nmf_parts(model, y):
    """Noisy STFT Y [T,F], gain G, speech part S and noise part N (magnitudes, [T,F])."""
    Y, layout = dsp.analysis(y)
    mag = torch.from_numpy(np.abs(Y).T.astype(np.float32))[None]
    scale = mag.mean()+nu.EPS
    V = nu.stack(mag/scale, model.context)
    D, K = V.shape[1], model.W.shape[2]
    H = torch.full((1, K, V.shape[2]), D/K)
    lam = model.log_sparsity.exp()
    for l in range(model.layers):
        W = model.templates(l)
        H = H*(W.T@(V/(W@H+nu.EPS)))/(W.sum(0)[None, :, None]+lam+nu.EPS)
    W = model.templates(model.layers-1)
    S = nu.center(W[:, :model.ks]@H[:, :model.ks], model.context)[0]*scale
    N = nu.center(W[:, model.ks:]@H[:, model.ks:], model.context)[0]*scale
    G = model(mag)[0]
    return Y, layout, G.numpy().T, S.numpy().T, N.numpy().T, H[0].numpy(), W.numpy()


def demo_clips(model):
    alpha_model = learned_alpha.load(learned_alpha.default_checkpoint())
    magma = lut(MAGMA)
    scores = {}
    for clip in msf.CLIPS:
        s, y = msf.load(clip)
        Y, layout, G, *_ = nmf_parts(model, y)
        signals = dict(noisy=y, fir=dsp.fir_bandpass(y), dd098=dsp.wiener_dd(y, 0.98),
                       learned=learned_alpha.denoise(alpha_model, y), nmf=dsp.synthesis(G*Y, layout), clean=s)
        gain = 0.89/max(np.abs(x).max() for x in signals.values())
        k = slice(256, len(y)-256)
        scores[clip] = {}
        for key, x in signals.items():
            sf.write(AUDIO/f'{clip}_{key}.wav', (gain*x).astype(np.float32), 16000, subtype='PCM_16')
            write_png(SPECS/f'{clip}_{key}.png', spectrogram(x), magma)
            if key != 'clean':
                m = qm.all_metrics(s[k], x[k])
                scores[clip][key] = {n: round(float(v), 3) for n, v in m.items()}
    (ROOT/'reports'/'nmf'/'demo_clip_scores.json').write_text(json.dumps(scores, indent=2))
    for clip, rows in scores.items():
        print(clip, ' '.join(f'{k}:{v["pesq"]:.2f}/{v["stoi"]:.3f}' for k, v in rows.items()))


def templates_and_split(model):
    magma = lut(MAGMA)
    s, y = msf.load('cafe')
    Y, layout, G, S, N, H, W = nmf_parts(model, y)
    to_img = lambda M: ((10*np.log10(M**2/(dsp.WINDOW/2)**2+1e-14)+100)/75).T[::-1]
    write_png(SLIDES/'nmf_split_noisy.png', to_img(np.abs(Y)), magma)
    write_png(SLIDES/'nmf_split_speech.png', to_img(S), magma)
    write_png(SLIDES/'nmf_split_noise.png', to_img(N), magma)
    # most-used templates over the three demo clips
    use = np.zeros(W.shape[1])
    for clip in msf.CLIPS:
        use += nmf_parts(model, msf.load(clip)[1])[5].sum(1)
    c = model.context
    frames = 2*c+1
    for part, cols in [('speech', range(model.ks)), ('noise', range(model.ks, W.shape[1]))]:
        top = sorted(cols, key=lambda j: -use[j])[:8]
        tiles = []
        for j in top:
            patch = W[:, j].reshape(frames, F).T  # [F, frames], frame order old -> new
            db = 10*np.log10(patch/patch.max()+1e-12)
            tiles.append(np.clip((db+35)/35, 0, 1)[::-1])
            tiles.append(np.full((F, 1), np.nan))
        img = np.concatenate(tiles[:-1], 1)
        rgb_vals = np.nan_to_num(img, nan=1.0)
        colors = magma.copy()
        write_png(SLIDES/f'nmf_templates_{part}.png', np.repeat(rgb_vals, 1, 0), colors, scale_x=6)
        # white gaps between tiles
        raw = SLIDES/f'nmf_templates_{part}.png'
        _white_gaps(raw, img, colors)


def _white_gaps(path, img, colors, scale_x=6):
    """Rewrite the template strip with white separators where img is NaN."""
    import struct
    import zlib
    vals = np.nan_to_num(img, nan=0.0)
    rgb = colors[(np.clip(vals, 0, 1)*255).astype(int)]
    rgb[np.isnan(img)] = 255
    rgb = np.repeat(rgb, scale_x, axis=1)
    h, w, _ = rgb.shape
    raw = b''.join(b'\x00'+rgb[r].tobytes() for r in range(h))
    chunk = lambda tag, data: struct.pack('>I', len(data))+tag+data+struct.pack('>I', zlib.crc32(tag+data) & 0xffffffff)
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
                     + chunk(b'IDAT', zlib.compress(raw, 9))+chunk(b'IEND', b''))


def result_bars():
    rows = list(csv.DictReader(open(ROOT/'reports'/'nmf'/'eval_test_final_per_file.csv')))
    key = lambda s: {'noisy': 'noisy', 'fir': 'fir', 'dd:0.98': 'dd098', 'dd:0.9': 'ddtuned', 'learned': 'learned'}.get(s, 'nmf')
    vals = defaultdict(list)
    for r in rows:
        vals[key(r['system'])].append((float(r['pesq']), float(r['stoi'])))
    order = ['noisy', 'fir', 'dd098', 'nmf']  # Wiener at its standard setting (alpha 0.98)
    names = {'noisy': 'Noisy input', 'fir': 'FIR', 'dd098': 'Wiener', 'nmf': 'Ours'}
    colors = dict(msf.COLORS, nmf=msf.NAVY)
    mean = {k: np.mean(vals[k], axis=0) for k in order}

    def bars(idx, lo, hi, fmt, fname, title, dashed):
        w, h, l, r, t, bm = 460, 260, 110, 56, 34, 20
        x = lambda v: l+(v-lo)/(hi-lo)*(w-l-r)
        bh = (h-t-bm)/len(order)
        body = f'<text x="{l}" y="20" font-size="17" font-weight="700" fill="{msf.INK}">{title}</text>'
        for i, k in enumerate(order):
            v = mean[k][idx]
            yy = t+i*bh
            bold = ' font-weight="700"' if k == 'nmf' else ''
            body += (f'<rect x="{l}" y="{yy+5:.1f}" width="{x(v)-l:.1f}" height="{bh-10:.1f}" fill="{colors[k]}"/>'
                     f'<text x="{l-8}" y="{yy+bh/2+5:.1f}" text-anchor="end" font-size="14" fill="{msf.INK}"{bold}>{names[k]}</text>'
                     f'<text x="{x(v)+6:.1f}" y="{yy+bh/2+5:.1f}" font-size="14" fill="{msf.INK}"{bold}>{fmt.format(v)}</text>')
        if dashed:
            nx = x(mean['noisy'][idx])
            body += f'<line x1="{nx:.1f}" x2="{nx:.1f}" y1="{t}" y2="{h-bm}" stroke="{msf.INK}" stroke-dasharray="4 4"/>'
        msf.save(fname, msf.svg(w, h, body, title))

    bars(0, 1.8, 2.8, '{:.2f}', 'results_pesq.svg', 'PESQ (quality) ↑', False)
    bars(1, 0.89, 0.94, '{:.3f}', 'results_stoi.svg', 'STOI (intelligibility) ↑', True)
    print({k: [round(float(v), 3) for v in mean[k]] for k in order})


def noise_types():
    rows = json.loads((ROOT/'reports'/'nmf'/'noise_types_validation.json').read_text())
    kind = {'station': 'steady', 'ssn': 'steady', 'traffic': 'steady', 'car': 'changing', 'kitchen': 'changing',
            'metro': 'changing', 'cafeteria': 'speech', 'restaurant': 'speech', 'babble': 'speech', 'meeting': 'speech'}
    color = {'steady': msf.NAVY, 'changing': '#d08a2e', 'speech': '#c0392b'}
    label = {'steady': 'Steady noise', 'changing': 'Changing noise', 'speech': 'Background talkers'}
    rows.sort(key=lambda r: r['nmf_pause_db'])
    w, h, l, r, t, bm = 600, 380, 100, 60, 40, 40
    x = lambda v: l+v/30*(w-l-r)
    bh = (h-t-bm)/len(rows)
    body = ''
    for v in [0, 10, 20, 30]:
        body += (f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{t}" y2="{h-bm}" stroke="{msf.GRID}"/>'
                 f'<text x="{x(v):.1f}" y="{h-bm+18}" text-anchor="middle" font-size="14" fill="{msf.SOFT}">{v}</text>')
    for i, row in enumerate(rows):
        v = -row['nmf_pause_db']
        yy = t+i*bh
        c = color[kind[row['noise']]]
        body += (f'<rect x="{l}" y="{yy+4:.1f}" width="{x(v)-l:.1f}" height="{bh-8:.1f}" fill="{c}"/>'
                 f'<text x="{l-8}" y="{yy+bh/2+5:.1f}" text-anchor="end" font-size="14" fill="{msf.INK}">{row["noise"]}</text>'
                 f'<text x="{x(v)+6:.1f}" y="{yy+bh/2+5:.1f}" font-size="13" fill="{msf.SOFT}">{v:.0f} dB</text>')
    lx = l
    for k in ['steady', 'changing', 'speech']:
        body += (f'<rect x="{lx}" y="12" width="16" height="12" fill="{color[k]}"/>'
                 f'<text x="{lx+22}" y="23" font-size="14" fill="{msf.INK}">{label[k]}</text>')
        lx += 46+7.6*len(label[k])
    body += f'<text x="{(l+w-r)/2:.0f}" y="{h-6}" text-anchor="middle" font-size="15" fill="{msf.INK}">Noise removed in speech pauses (dB)</text>'
    msf.save('noise_types.svg', msf.svg(w, h, body, 'Noise removed in speech pauses by noise type'))


def wiener_vs_ideal(clip='cafe'):
    """Wiener slide: noisy spectrogram, Wiener gain (standard alpha 0.98), ideal gain |S|^2/(|S|^2+|V|^2) from the clean speech."""
    s, y = msf.load(clip)
    S, _ = dsp.analysis(s)
    V, _ = dsp.analysis(y-s)
    s2, v2 = np.abs(S)**2, np.abs(V)**2
    _, g = dsp.wiener_dd(y, alpha=0.98, return_gains=True)
    ideal = s2/(s2+v2+1e-12)
    msf.spec_png('wiener_problem_noisy.png', y)
    msf.mask_png('wiener_problem_wiener.png', g)
    msf.mask_png('wiener_problem_ideal.png', ideal)
    noise_cell = v2 >= s2
    rem = lambda G, m: float(10*np.log10((G**2*v2)[m].sum()/v2[m].sum()))
    print(clip, 'noise removed in noise-dominated bins: wiener %.1f dB, ideal %.1f dB' % (rem(g, noise_cell), rem(ideal, noise_cell)),
          '| noise-dominated bins with G>0.5: wiener %.0f%%, ideal %.0f%%' % (100*(g[noise_cell] > .5).mean(), 100*(ideal[noise_cell] > .5).mean()))


def leftover_noise(model, clip='office'):
    """Our output is G*Y = G*S + G*V: G*V is the noise still in it. One colour scale and playback gain for all three,
    except that the leftover noise is shown and played 4x (+12 dB) louder so it can be seen and heard (said on the slide)."""
    magma = lut(MAGMA)
    s, y = msf.load(clip)
    Y, layout, G, *_ = nmf_parts(model, y)
    S, _ = dsp.analysis(s)
    V, _ = dsp.analysis(y-s)
    parts = dict(noise_in=V, noise_left=G*V, speech_in=S)
    sig = {k: dsp.synthesis(X, layout) for k, X in parts.items()}
    boost = dict(noise_in=1.0, noise_left=4.0, speech_in=1.0)
    gain = 0.89/max(np.abs(boost[k]*x).max() for k, x in sig.items())
    for k, x in sig.items():
        sf.write(AUDIO/f'{clip}_{k}.wav', (gain*boost[k]*x).astype(np.float32), 16000, subtype='PCM_16')
        write_png(SPECS/f'{clip}_{k}.png', spectrogram(boost[k]*x), magma)
    cell = np.abs(S) > np.abs(V)
    db = lambda m: float(10*np.log10((np.abs(G*V)**2)[m].sum()/(np.abs(V)**2)[m].sum()))
    out = dict(clip=clip, speech_cells_share=float(cell.mean()), removed_speech_cells_db=db(cell),
               removed_other_cells_db=db(~cell), removed_all_db=db(np.ones_like(cell)), noise_left_playback_boost_db=12.0)
    (ROOT/'reports'/'nmf'/'leftover_noise_demo.json').write_text(json.dumps(out, indent=2))
    print(out)


if __name__ == '__main__':
    torch.set_num_threads(8)
    model = nu.load_model(MODEL)
    demo_clips(model)
    templates_and_split(model)
    result_bars()
    noise_types()
    leftover_noise(model)
    wiener_vs_ideal()
    print('done')
