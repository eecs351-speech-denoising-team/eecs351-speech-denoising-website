"""Score frozen spectral and waveform refiners on the pinned 824-file test split."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

import dsp
from eval_phase_refiner import demo_pairs, test_pairs
from scipy.io import wavfile
from nmf_unfolded import load_model
from phase_refiner import BASE, ROOT, SEED, PhaseRefiner, file_hash, inputs
from quality_metrics import all_metrics
from waveform_refiner import WaveformRefiner, wave_output

TEST_SHA = '08b43dbea4a15a5f3067233f5cb2de3e5c9a600a3ae5b969661740778f642c87'
LABELS = {'nmf': 'Frozen NMF', 'phase': 'NMF + complex mask', 'waveform': 'NMF + waveform network'}


def summarize(rows):
    result = {}
    for metric in ('pesq', 'stoi', 'si_sdr', 'ssnr'):
        base = np.array([r['nmf'][metric] for r in rows])
        methods = {}
        for model in LABELS:
            values = np.array([r[model][metric] for r in rows])
            delta = values - base
            draws = np.random.default_rng(SEED).choice(delta, (4000, len(rows))).mean(1)
            methods[model] = dict(mean=float(values.mean()), delta=float(delta.mean()),
                                  ci95=np.quantile(draws, [0.025, 0.975]).tolist(),
                                  improved=int((delta > 0).sum()))
        result[metric] = methods
    return result


@torch.no_grad()
def evaluate(shard, listening=False):
    if not listening and file_hash(shard) != TEST_SHA:
        raise ValueError('Unexpected test shard SHA-256')
    torch.set_num_threads(2)
    models = {k: ROOT/'models'/f'{k}_refiner.pt' for k in ('phase', 'waveform')}
    checkpoint = torch.load(models['phase'], map_location='cpu', weights_only=True)
    phase = PhaseRefiner(checkpoint['width'])
    phase.load_state_dict(checkpoint['state_dict'])
    wave = WaveformRefiner()
    wave.load_state_dict(torch.load(models['waveform'], map_location='cpu', weights_only=True))
    phase.eval()
    wave.eval()
    baseline = load_model(BASE).eval()
    rows = []
    for name, clean, noisy in (demo_pairs() if listening else test_pairs(shard)):
        if listening and name != "p257_017":
            continue
        if len(clean) != len(noisy):
            raise ValueError(f'Length mismatch in {name}')
        features, y, layout = inputs(noisy, baseline, 'cpu')
        nmf = dsp.synthesis((features[1] * y).numpy().T, layout)
        refined = dsp.synthesis((phase(features[None])[0] * y).numpy().T, layout)
        estimates = dict(nmf=nmf, phase=refined, waveform=wave_output(wave, noisy, nmf))
        if listening:
            tracks = dict(clean=clean, noisy=noisy, nmf=nmf, refined=refined, waveform=estimates['waveform'])
            gain = 0.95 / max(abs(x).max() for x in tracks.values())
            for label, x in tracks.items():
                wavfile.write(ROOT/f'assets/audio/results/phase_office_{label}.wav', dsp.FS,
                              np.rint(x * gain * 32767).astype('int16'))
            return
        rows.append(dict(name=name, **{k: all_metrics(clean[256:-256], x[256:-256]) for k, x in estimates.items()}))
        if len(rows) % 100 == 0:
            print(f'Scored {len(rows)} of 824', flush=True)
    return dict(files=len(rows), speakers=dict(Counter(r['name'].split('_')[0] for r in rows)),
                test_sha256=TEST_SHA, model_sha256={k: file_hash(p) for k, p in dict(nmf=BASE, **models).items()},
                summary=summarize(rows), per_file=rows)


def update_page(report):
    rows = []
    scores = report['summary']
    for model, title in LABELS.items():
        cells = ''.join(f'<td>{scores[m][model]["mean"]:.3f}</td>' for m in ('pesq', 'stoi', 'si_sdr', 'ssnr'))
        rows.append(f'<tr><th scope="row">{title}</th>{cells}</tr>')
    lines = ['<h2 id="final-test">Do the refiners generalize to unseen speakers?</h2>',
             '<p>We froze both networks before evaluating all 824 recordings from speakers p232 and p257. Each system received the same 16 kHz mixture. We removed the same 256 samples at each boundary before scoring.</p>',
             '<div class="table-wrap"><table><caption>Final paired test · 824 recordings · higher is better</caption>',
             '<thead><tr><th scope="col">System</th><th scope="col">PESQ</th><th scope="col">STOI</th><th scope="col">SI-SDR (dB)</th><th scope="col">SSNR (dB)</th></tr></thead><tbody>', *rows, '</tbody></table></div>']
    for model in ('phase', 'waveform'):
        s = scores['si_sdr'][model]
        lo, hi = s['ci95']
        lines.append(f'<p>{LABELS[model]} changed mean SI-SDR by <strong>{s["delta"]:+.3f} dB</strong> relative to frozen NMF (95% paired file-bootstrap interval {lo:+.3f} to {hi:+.3f}). It improved {s["improved"]} of 824 recordings.</p>')
    lines.append('<p>Intervals describe utterance-to-utterance variation for these two speakers. The classroom table used a separate 48-to-16 kHz preprocessing path. Compare systems within each table. <a href="reports/phase_refiner/test.json">Download all paired scores, metric intervals and checkpoint hashes</a>.</p>')
    path = ROOT/'results.html'
    start, end = '<!-- final-benchmark:start -->', '<!-- final-benchmark:end -->'
    before, rest = path.read_text().split(start)
    _, after = rest.split(end)
    path.write_text(before + start + '\n' + '\n'.join(lines) + '\n' + end + after)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--shard', type=Path)
    mode.add_argument('--listening', action='store_true', help='regenerate the five matched office tracks')
    args = parser.parse_args()
    if args.listening:
        evaluate(None, listening=True)
        parser.exit()
    report = evaluate(args.shard)
    (ROOT/'reports/phase_refiner/test.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    update_page(report)
    print(json.dumps(report['summary'], indent=2))
