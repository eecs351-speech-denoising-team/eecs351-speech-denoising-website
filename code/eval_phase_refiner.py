"""Evaluate the validation-selected refiner and frozen NMF on matched test audio."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from scipy.io import wavfile
import torch

import dsp
from phase_refiner import BASE, ROOT, SEED, PhaseRefiner, decode, file_hash, inputs
from nmf_unfolded import load_model
from quality_metrics import si_sdr, ssnr


def test_pairs(shard):
    import pyarrow.parquet as pq
    source = pq.ParquetFile(shard)
    names = source.read(columns=['id'])['id'].to_pylist()
    if len(set(names)) != 824 or len(names) != 824 or {n.split('_')[0] for n in names} != {'p232', 'p257'}:
        raise ValueError('Expected the complete two-speaker test partition')
    for batch in source.iter_batches(batch_size=16):
        for row in batch.to_pylist():
            yield row['id'], decode(row['clean']), decode(row['noisy'])


def demo_pairs():
    import csv
    with (ROOT/'data/exploratory_manifest.csv').open() as f:
        for row in csv.DictReader(f):
            name = row['File']
            pair = []
            for kind in ('clean', 'noisy'):
                fs, x = wavfile.read(ROOT/f'assets/audio/{kind}/{name}.wav')
                if fs != 48000 or x.dtype != np.int16 or x.ndim != 1:
                    raise ValueError('Expected 48 kHz mono PCM for the classroom demo')
                pair.append(resample_poly(x.astype(float) / 32768, 1, 3))
            yield name, *pair


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--shard', type=Path)
    source.add_argument('--demo', action='store_true', help='score the three archived exploratory clips')
    parser.add_argument('--model', type=Path, default=ROOT/'models/phase_refiner.pt')
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint = torch.load(args.model, map_location='cpu', weights_only=True)
    net = PhaseRefiner(checkpoint['width'])
    net.load_state_dict(checkpoint['state_dict'])
    net.to(args.device).eval()
    if args.out is None:
        args.out = ROOT/'outputs/phase_refiner'/('demo' if args.demo else 'test')
    baseline = load_model(BASE).to(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, clean, noisy in (demo_pairs() if args.demo else test_pairs(args.shard)):
        if len(clean) != len(noisy):
            raise ValueError(f"Length mismatch for {name}")
        feat, y, layout = inputs(noisy, baseline, args.device)
        masks = {'nmf': feat[1], 'refined': net(feat[None])[0]}
        outputs = {k: dsp.synthesis((mask*y).cpu().numpy().T, layout) for k, mask in masks.items()}
        score = {'name': name}
        for k, out in outputs.items():
            a, b = clean[256:-256], out[256:-256]
            score[k] = dict(si_sdr=si_sdr(a, b), ssnr=ssnr(a, b))
        rows.append(score)
        if name == 'p257_017':  # office demo preselected in the original presentation
            tracks = {'clean': clean, 'noisy': noisy, **outputs}
            scale = 0.95 / max(abs(x).max() for x in tracks.values())
            for k, track in tracks.items():
                wavfile.write(args.out/f'office_{k}.wav', dsp.FS, np.rint(track*scale*32767).astype('int16'))
    summary = {}
    for metric in ('si_sdr', 'ssnr'):
        base, refined = (np.array([r[k][metric] for r in rows]) for k in ('nmf', 'refined'))
        delta = refined - base
        rng = np.random.default_rng(SEED)
        draws = rng.choice(delta, (4000, len(delta)), replace=True).mean(1)
        summary[metric] = dict(nmf=float(base.mean()), refined=float(refined.mean()),
                               delta=float(delta.mean()), improved=int((delta > 0).sum()),
                               paired_file_ci95=None if args.demo else np.quantile(draws, [0.025, 0.975]).tolist())
    report = dict(files=len(rows), scope='three exploratory clips' if args.demo else 'official test split',
                  shard_sha256=None if args.demo else file_hash(args.shard), refiner_sha256=file_hash(args.model),
                  baseline_sha256=file_hash(BASE), summary=summary, per_file=rows)
    (args.out/('demo.json' if args.demo else 'test.json')).write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
