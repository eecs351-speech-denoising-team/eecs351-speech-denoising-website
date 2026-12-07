"""Fit a complex residual mask on top of the frozen classroom NMF.

Use the first shard of JacobLinCool/VoiceBank-DEMAND-16k (revision 4497db3).
Run with --shard PATH; use --device cuda on a GPU. Only the training partition
is read. The integer seed fixes file selection, crop selection and initialization.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
import torch
from torch import nn

import dsp
from quality_metrics import si_sdr
from nmf_unfolded import ROOT, VAL_SPEAKERS, load_model

SEED = 351
BASE = ROOT / 'models/unfolded_nmf.pt'


class PhaseRefiner(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(width, 2, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        delta = 0.5 * self.net(features).tanh()
        return torch.complex(features[:, 1] + delta[:, 0], delta[:, 1])


@torch.no_grad()
def inputs(noisy, baseline, device):
    y, layout = dsp.analysis(noisy)
    y = torch.tensor(y.T.copy(), dtype=torch.complex64, device=device)
    mag = y.abs()
    gain = baseline(mag[None])[0]
    unit = y / mag.clamp_min(1e-7)
    phase_step = torch.zeros_like(y)
    phase_step[:, 1:] = unit[:, 1:] * unit[:, :-1].conj()
    features = torch.stack((torch.log1p(mag / mag.mean().clamp_min(1e-7)),
                            gain, phase_step.real, phase_step.imag))
    return features, y, layout


def decode(audio):
    rate, samples = wavfile.read(io.BytesIO(audio['bytes']))
    if rate != dsp.FS or samples.dtype != np.int16 or samples.ndim != 1:
        raise ValueError('Expected 16 kHz mono signed 16-bit PCM')
    return samples.astype(np.float32) / 32768


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def records(shard, baseline, device):
    import pyarrow.parquet as pq
    source = pq.ParquetFile(shard)
    names = source.read(columns=['id'])['id'].to_pylist()
    speaker = lambda n: n.split('_')[0]
    if len(names) != len(set(names)) or any(speaker(n) in ('p232', 'p257') for n in names):
        raise ValueError('Use the first training shard with unique recording IDs')
    rng = np.random.default_rng(SEED)
    train = rng.permutation(sorted(n for n in names if speaker(n) not in VAL_SPEAKERS))[:256].tolist()
    val = rng.permutation(sorted(n for n in names if speaker(n) in VAL_SPEAKERS))[:64].tolist()
    if len(train) != 256 or len(val) != 64:
        raise ValueError('Need 256 training and 64 speaker-held-out recordings')
    wanted = set(train + val)
    data = {}
    for batch in source.iter_batches(batch_size=16):
        for row in batch.to_pylist():
            name = row['id']
            if name not in wanted:
                continue
            clean, noisy = decode(row['clean']), decode(row['noisy'])
            if len(clean) != len(noisy):
                raise ValueError(f'Length mismatch for {name}')
            feat, y, _ = inputs(noisy, baseline, device)
            s = torch.tensor(dsp.analysis(clean)[0].T.copy(), dtype=torch.complex64)
            data[name] = (feat.cpu(), y.cpu(), s, clean if name in val else None)
        if len(data) == len(wanted):
            break
    return data, train, val


def fit(width, names, data, device, updates):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = PhaseRefiner(width).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.002)
    # Cycle through shuffled recordings so each selected file contributes.
    order = []
    for _ in range(updates):
        while len(order) < 8:
            order.extend(rng.permutation(names).tolist())
        patches = []
        for _ in range(8):
            feat, y, s, _ = data[order.pop(0)]
            length = min(48, y.shape[1])
            start = int(rng.integers(y.shape[1] - length + 1))
            patches.append(tuple(nn.functional.pad(t[..., start:start+length], (0, 48-length))
                                 for t in (feat, y, s)))
        feat, y, s = (torch.stack(xs).to(device) for xs in zip(*patches))
        error = model(feat) * y - s
        loss = (error.abs() / (0.1 + s.abs().sqrt())).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def evaluate(model, names, data, device):
    scores = []
    for name in names:
        feat, y, _, clean = data[name]
        mask = model(feat[None].to(device))[0].cpu() if model is not None else feat[1]
        spec = (mask*y).numpy().T
        layout = dsp.analysis(clean)[1]
        out = dsp.synthesis(spec, layout)
        scores.append(si_sdr(clean[256:-256].astype(float), out[256:-256]))
    return np.array(scores)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--shard', type=Path, required=True)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--updates', type=int, default=160)
    ap.add_argument('--out', type=Path, default=ROOT/'outputs/phase_refiner')
    args = ap.parse_args()
    if args.updates < 32:
        ap.error('Use at least 32 updates so all 256 training files are seen')
    torch.set_num_threads(2)
    baseline = load_model(BASE).to(args.device)
    data, train, val = records(args.shard, baseline, args.device)
    print('Cached frozen masks for training and validation', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    base_scores = evaluate(None, val, data, args.device)
    report = dict(seed=SEED, updates=args.updates, batch_size=8,
                  shard_sha256=file_hash(args.shard),
                  baseline_sha256=hashlib.sha256(BASE.read_bytes()).hexdigest(),
                  train_order=train, validation=val,
                  train_speakers=dict(Counter(n.split('_')[0] for n in train)),
                  validation_speakers=dict(Counter(n.split('_')[0] for n in val)),
                  baseline_mean_si_sdr=float(base_scores.mean()), runs=[])
    best_score = float('-inf')
    for size, width in [(64, 8), (256, 8), (256, 24)]:
        model = fit(width, train[:size], data, args.device, args.updates)
        scores = evaluate(model, val, data, args.device)
        delta = scores - base_scores
        run = dict(train_pairs=size, width=width, extra_parameters=sum(p.numel() for p in model.parameters()),
                   mean_si_sdr=float(scores.mean()), paired_delta_db=float(delta.mean()),
                   files_improved=int((delta > 0).sum()), paired_deltas=delta.tolist())
        report['runs'].append(run)
        print(size, width, run['mean_si_sdr'], run['paired_delta_db'], flush=True)
        if scores.mean() > best_score:
            best_score = scores.mean()
            report['selected'] = dict(train_pairs=size, width=width)
            torch.save(dict(width=width, state_dict=model.cpu().state_dict()), args.out/'phase_refiner.pt')
    (args.out/'scaling.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
