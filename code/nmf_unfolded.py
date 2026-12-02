#!/usr/bin/env python3
"""Speech/noise separation with NMF templates: classical supervised NMF and deep-unfolded NMF.

The noisy magnitude spectrogram is explained as speech templates x activations plus noise
templates x activations. With context c, every template is a time-frequency patch of
2c+1 frames x 257 bins (frame stacking), so templates carry both time and frequency shape.
The separated speech and noise magnitudes give a Wiener-type gain
    G = S^2 / (S^2 + N^2)
applied to the noisy STFT (same STFT and phase as dsp.wiener_dd).

  dict    learn speech and noise dictionaries with KL multiplicative updates (classical NMF)
  train   unfold L multiplicative-update iterations into L layers with their own trainable
          templates (Le Roux, Hershey & Weninger 2015), initialised from the dictionaries, and
          train end to end against the ideal Wiener gain; select the epoch by validation PESQ
  eval    score systems on the held-out training speakers (validation); --split test scores
          the 824 test pairs, once, after every choice is fixed

The final model and the exact commands are in code/run_nmf.sh.
"""
import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dsp
import quality_metrics as qm

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/'data'/'cache16k'
OUT = ROOT/'outputs'/'nmf'
VAL_SPEAKERS = ('p226', 'p287')
EPS = 1e-8


# ---------------------------------------------------------------- data
def read_index():
    with (CACHE/'train_index.csv').open() as f:
        rows = list(csv.DictReader(f))
    train = [r['name'] for r in rows if r['speaker'] not in VAL_SPEAKERS]
    val = sorted(r['name'] for r in rows if r['speaker'] in VAL_SPEAKERS)
    noise = {r['name']: r['noise'] for r in rows}
    return train, val, noise


def val_pesq_subset(val, n=200):
    return random.Random(351).sample(val, min(n, len(val)))  # same subset as learned_alpha.py


def load_pair(name):
    path = CACHE/'train'/f'{name}.npz'
    if not path.exists():  # test speakers (p232, p257) never appear in the training split
        path = CACHE/'test'/f'{name}.npz'
    with np.load(path) as d:
        return d['clean'].astype(np.float64), d['noisy'].astype(np.float64)


def spectra(name):
    """|Y|, |S|, |V| as float32 [F, T]."""
    clean, noisy = load_pair(name)
    Y, _ = dsp.analysis(noisy)
    S, _ = dsp.analysis(clean)
    V, _ = dsp.analysis(noisy-clean)
    return [np.abs(X).T.astype(np.float32) for X in (Y, S, V)]


def load_spectra(names, workers=24):
    with Pool(workers) as pool:
        return pool.map(spectra, names, chunksize=16)


def stack(X, c):
    """[B, F, T] -> [B, (2c+1)F, T]; frame t holds frames t-c .. t+c (zero outside)."""
    if c == 0:
        return X
    B, F, T = X.shape
    P = nn.functional.pad(X, (c, c))
    return P.unfold(2, 2*c+1, 1).permute(0, 3, 1, 2).reshape(B, (2*c+1)*F, T)


def center(X, c, F=dsp.NFFT//2+1):
    return X[:, c*F:(c+1)*F] if c else X


# ---------------------------------------------------------------- classical NMF
def kl_nmf(V, K, iters, seed=0, sparsity=0.0):
    """V [D, N] >= 0 -> W [D, K] (columns sum to 1), H [K, N]."""
    g = torch.Generator(device=V.device).manual_seed(seed)
    D, N = V.shape
    W = torch.rand(D, K, generator=g, device=V.device)+0.1
    W /= W.sum(0, keepdim=True)
    H = torch.rand(K, N, generator=g, device=V.device)*V.mean()*D/K+EPS
    ones = torch.ones_like(V)
    for i in range(iters):
        R = V/(W@H+EPS)
        H *= (W.T@R)/(W.T@ones+sparsity+EPS)
        R = V/(W@H+EPS)
        W *= (R@H.T)/(ones@H.T+EPS)
        scale = W.sum(0, keepdim=True)
        W /= scale
        H *= scale.T
    return W, H


def frames_for_dict(mags, c, max_frames, rng, drop_quiet_db=None):
    cols = []
    for M in mags:
        X = stack(torch.from_numpy(M)[None], c)[0]
        if drop_quiet_db is not None:  # keep frames within drop_quiet_db of the loudest frame
            e = 10*torch.log10((torch.from_numpy(M)**2).sum(0)+1e-12)
            X = X[:, e > e.max()-drop_quiet_db]
        X = X/(X.mean()+EPS)
        cols.append(X)
    V = torch.cat(cols, 1)
    idx = torch.from_numpy(rng.choice(V.shape[1], min(max_frames, V.shape[1]), replace=False))
    return V[:, idx]


def cmd_dict(args):
    train, _, _ = read_index()
    rng = np.random.default_rng(args.seed)
    names = list(rng.choice(train, args.files, replace=False))
    t0 = time.time()
    data = load_spectra(names)
    dev = torch.device(args.device)
    Vs = frames_for_dict([d[1] for d in data], args.context, args.frames, rng, drop_quiet_db=40).to(dev)
    Vn = frames_for_dict([d[2] for d in data], args.context, args.frames, rng).to(dev)
    print(f'loaded {len(names)} files, speech frames {Vs.shape}, noise frames {Vn.shape} ({time.time()-t0:.0f} s)', flush=True)
    Ws, _ = kl_nmf(Vs, args.speech_k, args.iters, args.seed, args.sparsity)
    Wn, _ = kl_nmf(Vn, args.noise_k, args.iters, args.seed+1, args.sparsity)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/f'dict_c{args.context}.pt'
    torch.save(dict(Ws=Ws.cpu(), Wn=Wn.cpu(), context=args.context, args=vars(args)), path)
    print(f'saved {path} ({time.time()-t0:.0f} s)')


# ---------------------------------------------------------------- unfolded NMF
class UnfoldedNMF(nn.Module):
    """L multiplicative-update layers; layer l has its own nonnegative templates W_l.
    With untie=False all layers share one W (= classical NMF inference with fixed templates)."""

    def __init__(self, Ws, Wn, context, layers, untie=True, sparsity=0.0, power=2.0, learn_power=False):
        super().__init__()
        self.context, self.layers, self.ks = context, layers, Ws.shape[1]
        W = torch.cat([Ws, Wn], 1)
        n = layers if untie else 1
        self.W = nn.Parameter(torch.log(W+1e-7)[None].repeat(n, 1, 1).clone())  # log templates
        self.log_sparsity = nn.Parameter(torch.tensor(float(np.log(sparsity+1e-6))))
        self.log_power = nn.Parameter(torch.tensor(float(np.log(power))), requires_grad=learn_power)

    def templates(self, l):
        W = self.W[min(l, self.W.shape[0]-1)].exp()
        return W/W.sum(0, keepdim=True)

    def forward(self, Y):
        """Y: noisy magnitude [B, F, T] -> gain [B, F, T]."""
        Y = Y/(Y.mean((1, 2), keepdim=True)+EPS)
        V = stack(Y, self.context)
        D, K = V.shape[1], self.W.shape[2]
        H = torch.full((V.shape[0], K, V.shape[2]), D/K, device=V.device)
        lam = self.log_sparsity.exp()
        for l in range(self.layers):
            W = self.templates(l)
            R = V/(W@H+EPS)
            H = H*(W.T@R)/(W.sum(0)[None, :, None]+lam+EPS)
        W = self.templates(self.layers-1)
        S = center(W[:, :self.ks]@H[:, :self.ks], self.context)
        N = center(W[:, self.ks:]@H[:, self.ks:], self.context)
        p = self.log_power.exp()
        Sp, Np = (S+EPS)**p, (N+EPS)**p
        return Sp/(Sp+Np+EPS)


def build_from_dict(path, layers, untie, sparsity=0.0, learn_power=False):
    d = torch.load(path, map_location='cpu', weights_only=False)
    return UnfoldedNMF(d['Ws'], d['Wn'], d['context'], layers, untie, sparsity, learn_power=learn_power)


def save_model(model, path, extra):
    cfg = dict(context=model.context, layers=model.layers, ks=model.ks, untie=model.W.shape[0] > 1)
    torch.save(dict(config=cfg, state=model.state_dict(), **extra), path)


def load_model(path):
    d = torch.load(path, map_location='cpu', weights_only=False)
    if 'Ws' in d:  # a classical dictionary: fixed templates, plain multiplicative updates
        return UnfoldedNMF(d['Ws'], d['Wn'], d['context'], layers=d.get('infer_iters', 50), untie=False).eval()
    c = d['config']
    W = d['state']['W'][0].exp()
    m = UnfoldedNMF(W[:, :c['ks']], W[:, c['ks']:], c['context'], c['layers'], c['untie'])
    state = dict(d['state'])
    state.setdefault('log_power', torch.tensor(float(np.log(2.0))))  # checkpoints from before the exponent was a parameter
    m.load_state_dict(state)
    return m.eval()


@torch.no_grad()
def nmf_gains(model, names, device, batch=32):
    model = model.to(device)
    out = {}
    for i in range(0, len(names), batch):
        chunk = names[i:i+batch]
        mags = [np.abs(dsp.analysis(load_pair(n)[1])[0]).T.astype(np.float32) for n in chunk]
        T = max(m.shape[1] for m in mags)
        Y = torch.stack([nn.functional.pad(torch.from_numpy(m), (0, T-m.shape[1])) for m in mags]).to(device)
        G = model(Y).cpu().numpy()
        for n, m, g in zip(chunk, mags, G):
            out[n] = g[:, :m.shape[1]].T  # [T, F]
    return out


# ---------------------------------------------------------------- scoring
_LEARNED = None


def score_job(job):
    """job = (name, system, gains or None) -> metric row."""
    global _LEARNED
    name, system, gains = job
    clean, noisy = load_pair(name)
    if system == 'noisy':
        out = noisy
    elif system == 'fir':
        out = dsp.fir_bandpass(noisy)
    elif system.startswith('dd:'):
        out = dsp.wiener_dd(noisy, alpha=float(system[3:]))
    elif system == 'learned':
        import learned_alpha
        torch.set_num_threads(1)
        if _LEARNED is None:
            _LEARNED = learned_alpha.load(learned_alpha.default_checkpoint())
        out = learned_alpha.denoise(_LEARNED, noisy)
    elif system == 'oracle':  # ideal Wiener gain from the true clean speech and noise (upper bound)
        Y, layout = dsp.analysis(noisy)
        s2, v2 = np.abs(dsp.analysis(clean)[0])**2, np.abs(dsp.analysis(noisy-clean)[0])**2
        out = dsp.synthesis(s2/(s2+v2+1e-10)*Y, layout)
    else:
        Y, layout = dsp.analysis(noisy)
        out = dsp.synthesis(gains*Y, layout)
    k = slice(256, len(noisy)-256)
    return dict(name=name, system=system, pesq=qm.pesq_wb(clean[k], out[k]), stoi=qm.stoi(clean[k], out[k]),
                ssnr=qm.ssnr(clean[k], out[k]), si_sdr=qm.si_sdr(clean[k], out[k]))


def score(jobs, workers=None):
    workers = workers or int(__import__('os').environ.get('SCORE_WORKERS', 30))
    with Pool(workers) as pool:
        return pool.map(score_job, jobs, chunksize=4)


def summarize(rows, noise):
    table = {}
    for system in dict.fromkeys(r['system'] for r in rows):
        rs = [r for r in rows if r['system'] == system]
        entry = {k: float(np.mean([r[k] for r in rs])) for k in ('pesq', 'stoi', 'ssnr', 'si_sdr')}
        entry['by_noise_pesq'] = {nz: float(np.mean([r['pesq'] for r in rs if noise[r['name']] == nz]))
                                  for nz in sorted({noise[r['name']] for r in rs})}
        table[system] = entry
    return table


def cmd_eval(args):
    _, val, noise = read_index()
    names = val if args.full else val_pesq_subset(val)
    if args.split == 'test':  # the held-out test set: score once, after every choice is fixed
        with (CACHE/'test_index.csv').open() as f:
            rows = list(csv.DictReader(f))
        names, noise = [r['name'] for r in rows], {r['name']: r['noise'] for r in rows}
    dev = torch.device(args.device)
    jobs = []
    for system in args.systems:
        if system.startswith('nmf:'):
            gains = nmf_gains(load_model(system[4:]), names, dev)
            jobs += [(n, system, gains[n]) for n in names]
        else:
            jobs += [(n, system, None) for n in names]
    t0 = time.time()
    rows = score(jobs)
    table = summarize(rows, noise)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = args.tag or ('val_full' if args.full else 'val200')
    (OUT/f'eval_{tag}.json').write_text(json.dumps(dict(files=len(names), table=table), indent=2))
    with (OUT/f'eval_{tag}_per_file.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    noises = list(next(iter(table.values()))['by_noise_pesq'])
    print(f'{len(names)} validation files, {time.time()-t0:.0f} s')
    print(f'{"system":42s} {"PESQ":>6s} {"STOI":>6s} {"SI-SDR":>7s} | ' + ' '.join(f'{n[:7]:>7s}' for n in noises))
    for s, e in table.items():
        print(f'{s[-42:]:42s} {e["pesq"]:6.3f} {e["stoi"]:6.3f} {e["si_sdr"]:7.2f} | '
              + ' '.join(f'{e["by_noise_pesq"][n]:7.2f}' for n in noises))


# ---------------------------------------------------------------- training
def spectra_complex(name):
    """Complex STFT of the clean speech and of the noise, [F, T] complex64."""
    clean, noisy = load_pair(name)
    return dsp.analysis(clean)[0].T.astype(np.complex64), dsp.analysis(noisy-clean)[0].T.astype(np.complex64)


class GpuData:
    """All training spectra resident on the GPU (float16 real/imag, concatenated over time).

    batch() rebuilds the noisy spectrum as S + g*V. With remixing, the noise V comes from a
    random other training file (random crop, tiled if short) and g sets a random SNR from the
    training SNRs (0, 5, 10, 15 dB), so each epoch sees new speech/noise mixtures. The STFT is
    linear, so S + g*V is exactly the STFT of the remixed waveform (up to the crop position)."""

    SNRS_DB = (0.0, 5.0, 10.0, 15.0)

    def __init__(self, names, device, workers=24):
        with Pool(workers) as pool:
            pairs = pool.map(spectra_complex, names, chunksize=16)
        self.lengths = [S.shape[1] for S, _ in pairs]
        self.offsets = np.concatenate([[0], np.cumsum(self.lengths)])
        F, total = pairs[0][0].shape[0], int(self.offsets[-1])
        buf = torch.empty(4, F, total, dtype=torch.float16, device=device)
        for (S, V), o, n in zip(pairs, self.offsets, self.lengths):
            x = torch.from_numpy(np.stack([S.real, S.imag, V.real, V.imag])).to(device, torch.float16)
            buf[:, :, o:o+n] = x
        self.buf, self.device = buf, device
        self.speech_energy = torch.tensor([float((np.abs(S)**2).sum()) for S, _ in pairs], device=device)

    def __len__(self):
        return len(self.lengths)

    def _frames(self, i, start, T):
        n = self.lengths[i]
        idx = (torch.arange(T, device=self.device)+start) % n + int(self.offsets[i])
        return self.buf[:, :, idx].float()

    def batch(self, ids, remix=0.0, rng=None):
        T = max(self.lengths[i] for i in ids)
        Ys, S2s, V2s, masks = [], [], [], []
        for i in ids:
            n = self.lengths[i]
            x = self._frames(i, 0, n)
            S = torch.complex(x[0], x[1])
            V = torch.complex(x[2], x[3])
            if remix and rng.random() < remix:
                j = rng.randrange(len(self))
                start = rng.randrange(max(self.lengths[j]-n, 0)+1)
                y = self._frames(j, start, n)
                V = torch.complex(y[2], y[3])
                snr = rng.choice(self.SNRS_DB)
                V = V*torch.sqrt(self.speech_energy[i]/((V.abs()**2).sum()*10**(snr/10)+1e-12))
            pad = lambda z: nn.functional.pad(z, (0, T-n))
            Ys.append(pad((S+V).abs()))
            S2s.append(pad(S.abs()**2))
            V2s.append(pad(V.abs()**2))
            masks.append((torch.arange(T, device=self.device) < n).float())
        S2, V2 = torch.stack(S2s), torch.stack(V2s)
        return torch.stack(Ys), S2/(S2+V2+1e-10), torch.stack(masks)


def batches_by_length(lengths, batch, rng):
    order = sorted(range(len(lengths)), key=lambda i: lengths[i]+rng.uniform(0, 40))
    bs = [order[i:i+batch] for i in range(0, len(order), batch)]
    rng.shuffle(bs)
    return bs


def collate(items, device):
    T = max(it[0].shape[1] for it in items)
    pad = lambda x: nn.functional.pad(torch.from_numpy(x), (0, T-x.shape[1]))
    Y = torch.stack([pad(it[0]) for it in items]).to(device)
    S2 = torch.stack([pad(it[1]) for it in items]).to(device)**2
    V2 = torch.stack([pad(it[2]) for it in items]).to(device)**2
    mask = torch.stack([(torch.arange(T) < it[0].shape[1]).float() for it in items]).to(device)
    return Y, S2/(S2+V2+1e-10), mask


def lr_range_test(model, data, args, rng, lo=1e-4, hi=1.0, steps=200):
    """Smith (2017) range test on a throwaway copy: raise the learning rate geometrically each
    batch, smooth the loss, and return a tenth of the rate at the minimum smoothed loss."""
    import copy
    m = copy.deepcopy(model).train()
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lo)
    order = [b for b in batches_by_length(data.lengths, args.batch, rng)][:steps]
    lrs, losses, smooth = [], [], None
    for k, b in enumerate(order):
        lr = lo*(hi/lo)**(k/(len(order)-1))
        for g in opt.param_groups:
            g['lr'] = lr
        Y, target, mask = data.batch(b, args.remix, rng)
        loss = (((m(Y)-target)**2).mean(1)*mask).sum()/mask.sum()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        smooth = loss.item() if smooth is None else 0.9*smooth+0.1*loss.item()
        lrs.append(lr)
        losses.append(smooth/(1-0.9**(k+1)) if k < 20 else smooth)
        if k > 10 and (not np.isfinite(loss.item()) or losses[-1] > 4*min(losses)):
            break
    best = lrs[int(np.argmin(losses))]
    return best/10, dict(lrs=lrs, losses=losses, lr_at_min=best)


def cmd_train(args):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    train, val, noise = read_index()
    if args.max_files:
        train = rng.sample(train, args.max_files)
    val200 = val_pesq_subset(val)
    dev = torch.device(args.device)
    t0 = time.time()
    data = GpuData(train, dev)
    print(f'loaded {len(data)} training files onto {dev} ({time.time()-t0:.0f} s, '
          f'{data.buf.numel()*2/1e9:.1f} GB)', flush=True)
    model = build_from_dict(args.dict, args.layers, not args.tied, args.sparsity, args.learn_power).to(dev)
    run = OUT/args.name
    run.mkdir(parents=True, exist_ok=True)
    if args.lr == 'auto':
        lr, rt = lr_range_test(model, data, args, random.Random(args.seed+1))
        (run/'lr_range_test.json').write_text(json.dumps(rt))
        print(f'LR range test: loss minimum at {rt["lr_at_min"]:.2e} -> peak learning rate {lr:.2e}', flush=True)
    else:
        lr = float(args.lr)
    args.peak_lr = lr
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    warm, final = args.warmup_epochs, args.final_lr_ratio

    def lr_factor(e):  # linear warmup from 10% to the peak, then cosine decay to final * peak
        if e < warm:
            return 0.1+0.9*e/warm
        t = (e-warm)/max(args.epochs-warm, 1)
        return final+(1-final)*0.5*(1+np.cos(np.pi*t))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    history, best = [], None

    def validate(epoch, loss):
        nonlocal best
        model.eval()
        path = run/f'epoch{epoch:02d}.pt'
        save_model(model, path, dict(epoch=epoch))
        gains = nmf_gains(model, val200, dev)
        rows = score([(n, 'nmf', gains[n]) for n in val200])
        rec = dict(epoch=epoch, train_loss=loss, val_pesq=float(np.mean([r['pesq'] for r in rows])),
                   val_stoi=float(np.mean([r['stoi'] for r in rows])), seconds=time.time()-t0,
                   lr=opt.param_groups[0]['lr'], power=float(model.log_power.exp()))
        history.append(rec)
        if best is None or rec['val_pesq'] > best['val_pesq']:
            best = rec
            save_model(model, run/'best.pt', dict(epoch=epoch, record=rec))
        (run/'history.json').write_text(json.dumps(dict(history=history, best=best, args=vars(args)), indent=2))
        print(f'epoch {epoch:2d} loss {loss:.5f} val PESQ {rec["val_pesq"]:.3f} STOI {rec["val_stoi"]:.4f}'
              f'{"  *best" if best is rec else ""}  ({rec["seconds"]:.0f} s)', flush=True)
        model.train()

    validate(0, float('nan'))
    since_best = 0
    for epoch in range(1, args.epochs+1):
        total, count = 0.0, 0
        for b in batches_by_length(data.lengths, args.batch, rng):
            Y, target, mask = data.batch(b, args.remix, rng)
            G = model(Y)
            loss = (((G-target)**2).mean(1)*mask).sum()/mask.sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
            count += 1
        sched.step()
        if epoch % args.val_every == 0 or epoch == args.epochs:
            prev = best
            validate(epoch, total/count)
            since_best = 0 if best is not prev else since_best+1
            if args.patience and since_best >= args.patience:
                print(f'early stop: no validation gain in {since_best} checks', flush=True)
                break
        else:
            print(f'epoch {epoch:2d} loss {total/count:.5f}', flush=True)
    print('best', json.dumps(best))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    d = sub.add_parser('dict')
    d.add_argument('--context', type=int, default=2)
    d.add_argument('--speech-k', type=int, default=64)
    d.add_argument('--noise-k', type=int, default=32)
    d.add_argument('--files', type=int, default=1500)
    d.add_argument('--frames', type=int, default=200000)
    d.add_argument('--iters', type=int, default=200)
    d.add_argument('--sparsity', type=float, default=0.0)
    e = sub.add_parser('eval')
    e.add_argument('--systems', nargs='+', required=True)
    e.add_argument('--full', action='store_true', help='all 770 validation files instead of the 200-file subset')
    e.add_argument('--tag', default='')
    e.add_argument('--split', choices=['val', 'test'], default='val')
    t = sub.add_parser('train')
    t.add_argument('--dict', required=True)
    t.add_argument('--name', default='unfolded')
    t.add_argument('--layers', type=int, default=10)
    t.add_argument('--tied', action='store_true')
    t.add_argument('--sparsity', type=float, default=0.0)
    t.add_argument('--epochs', type=int, default=15)
    t.add_argument('--batch', type=int, default=16)
    t.add_argument('--lr', default='auto', help="peak learning rate, or 'auto' for an LR range test")
    t.add_argument('--warmup-epochs', type=int, default=3)
    t.add_argument('--patience', type=int, default=0, help='stop after this many validation checks without a gain (0 = off)')
    t.add_argument('--max-files', type=int, default=0)
    t.add_argument('--final-lr-ratio', type=float, default=0.05, help='cosine schedule ends at lr * this')
    t.add_argument('--val-every', type=int, default=1)
    t.add_argument('--remix', type=float, default=0.0, help='probability of replacing a pair\'s noise by a random other noise at a random SNR')
    t.add_argument('--learn-power', action='store_true', help='train the exponent p of G = S^p / (S^p + N^p)')
    for s in (d, e, t):
        s.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
        s.add_argument('--seed', type=int, default=351)
    a = p.parse_args()
    {'dict': cmd_dict, 'eval': cmd_eval, 'train': cmd_train}[a.command](a)
