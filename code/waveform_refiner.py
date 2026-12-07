"""Train a waveform residual on the same 256 pairs as the complex-mask study."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn

import dsp
from nmf_unfolded import load_model
from phase_refiner import ROOT, BASE, SEED, decode, file_hash, inputs
from quality_metrics import si_sdr


class WaveformRefiner(nn.Module):
    """Predict a sample-domain residual from the mixture and frozen NMF output."""
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(2, 16, 9, padding=4), nn.SiLU(),
            nn.Conv1d(16, 16, 9, dilation=4, padding=16), nn.SiLU(),
            nn.Conv1d(16, 16, 9, dilation=16, padding=64), nn.SiLU(),
            nn.Conv1d(16, 1, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, signals):
        return signals[:, 1] + self.network(signals).squeeze(1)


@torch.no_grad()
def wave_output(model, noisy, nmf):
    signal = torch.tensor(np.stack((noisy, nmf)), dtype=torch.float32)
    return model(signal.unsqueeze(0))[0].numpy()


def fit(shard, out):
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rng = np.random.default_rng(SEED)
    design = json.loads((ROOT/'reports/phase_refiner/scaling.json').read_text())
    if file_hash(shard) != design['shard_sha256']:
        raise ValueError('Training requires the pinned shard used in the scaling study')
    train, val = design['train_order'], design['validation']
    wanted = set(train + val)
    pairs = {}
    base = load_model(BASE)
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=16):
        for row in batch.to_pylist():
            if row['id'] in wanted:
                noisy, clean = decode(row['noisy']), decode(row['clean'])
                features, y, layout = inputs(noisy, base, 'cpu')
                nmf = dsp.synthesis((features[1] * y).numpy().T, layout)
                pairs[row['id']] = torch.tensor(np.stack((noisy, nmf, clean)), dtype=torch.float32)
        if len(pairs) == len(wanted):
            break
    if set(pairs) != wanted:
        raise ValueError('Missing training or validation recordings')
    model = WaveformRefiner()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    order = []
    for _ in range(160):
        while len(order) < 8:
            order.extend(rng.permutation(train).tolist())
        crops = []
        for _ in range(8):
            sample = pairs[order.pop(0)]
            start = int(rng.integers(max(1, sample.shape[1] - 4096 + 1)))
            crop = sample[:, start:start+4096]
            crops.append(nn.functional.pad(crop, (0, 4096-crop.shape[1])))
        batch = torch.stack(crops)
        pred = model(batch[:, :2])
        loss = ((pred - batch[:, 2]).abs().mean(1) / batch[:, 2].abs().mean(1).clamp_min(0.01)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    scores = []
    with torch.no_grad():
        for name in val:
            sample = pairs[name]
            clean = sample[2, 256:-256].numpy()
            scores.append(dict(name=name, nmf=si_sdr(clean, sample[1, 256:-256].numpy()),
                               waveform=si_sdr(clean, model(sample[None, :2])[0, 256:-256].numpy())))
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out/'waveform_refiner.pt')
    changes = [r['waveform'] - r['nmf'] for r in scores]
    report = dict(training_pairs=len(train), validation_pairs=len(val), updates=160, seed=SEED,
                  parameters=sum(p.numel() for p in model.parameters()), mean_delta=float(np.mean(changes)),
                  files_improved=int((np.array(changes) > 0).sum()), per_file=scores)
    (out/'waveform_validation.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(report['parameters'], report['mean_delta'], report['files_improved'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shard', type=Path, required=True)
    p.add_argument('--out', type=Path, default=ROOT/'outputs/phase_refiner')
    args = p.parse_args()
    fit(args.shard, args.out)
