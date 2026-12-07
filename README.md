# EECS 351 — Speech Denoising

Speech Denoising Using Time–Frequency Filtering  
University of Michigan · Fall 2026

Members: Dayong Fang, Leyu Jiang, Jingyu Liu, Siqi Gong.

## Start here · final submission

**Website report:** https://eecs351-speech-denoising-team.github.io/eecs351-speech-denoising-website/

**One small file to run:** [demo.py](demo.py) in the same directory as this README. Unzip the entire project first and open a terminal in this directory. With Python 3.11 and NumPy/SciPy installed, the demo runs offline on a CPU. To install its two dependencies and run it:

```sh
python -m pip install numpy==2.2.6 scipy==1.15.3
python demo.py
```

The script reads one noisy office recording and computes two estimates using our FIR and decision-directed Wiener implementations in [code/dsp.py](code/dsp.py). It uses the clean recording to score the outputs. Expect the following SI-SDR values (dB, rounded): noisy **1.62**, FIR **16.12**, Wiener **4.48**. Listen to `noisy.wav`, `fir.wav`, `wiener.wav` and `clean.wav` in `outputs/quick_demo/`. All four exports share one playback gain. The numbers describe this one utterance. For the learned systems, the [final report](results.html#final-test) gives all 824 paired comparisons, and its [office audio panel](results.html#listening) plays the same utterance processed by the saved neural models.

**Data source and subset.** We used C. Valentini-Botinhao’s [VoiceBank–DEMAND paired speech corpus, University of Edinburgh](https://doi.org/10.7488/ds/2117). The full corpus is too large for this submission. The ZIP includes three original clean/noisy 48 kHz pairs in `assets/audio/{clean,noisy}/`: p257_004 (bus), p257_009 (café) and p257_017 (office), all at nominal 2.5 dB. It also includes generated audio examples, the selection manifests, evaluation tables and trained checkpoints. The final refiners use this [pinned 16 kHz distribution](https://huggingface.co/datasets/JacobLinCool/VoiceBank-DEMAND-16k/tree/4497db342d7312978c45690591fda86117831940/data). [Data setup](data/README.md) documents the original archives and the classical experiment subsets.

| What to inspect | Where to find it |
| --- | --- |
| Problem, team and main finding | [Website landing page](index.html) |
| Four course DSP techniques and the learned extension | [Methods and implementation](methods.html#tools) |
| Results, interpretation, limitations and listening examples | [Final report](results.html) |
| Source code and reproducibility | [Python and MATLAB](code/), [tests](tests/), [configurations](config/), [saved models](models/) |
| Individual test scores and model hashes | [824-recording report](reports/phase_refiner/test.json) |

## Final project

[Results and listening examples](results.html) · [Methods](methods.html) · [Classroom slide archive](presentation.html)

The final experiments compare frozen NMF with a complex-mask refiner and a direct waveform residual network. The 4,961-parameter waveform network trained on the same 256 pairs and improved mean validation SI-SDR by 0.160 dB (37 of 64 recordings). The final test uses the same 824 mixtures for all three systems. On the test split, the waveform network raised mean SI-SDR by 0.464 dB (95% paired interval 0.427–0.500), with gains on 690 of 824 recordings. Mean PESQ fell by 0.006. The complex mask gained 0.354 dB SI-SDR and lost 0.013 PESQ. The [complete paired measurements](reports/phase_refiner/test.json) drive the results table through `code/final_benchmark.py`.

To reproduce the extensions, use Python 3.11, the packages in `requirements.txt`, PyTorch 2.7.1, PyArrow 20 and pesq 0.0.4. The [benchmark workflow](.github/workflows/final-benchmark.yml) installs the scoring environment and identifies the exact public test shard.

```sh
python code/waveform_refiner.py --shard /path/to/train-00000-of-00005.parquet
python code/final_benchmark.py --shard /path/to/test-00000-of-00001.parquet
python code/final_benchmark.py --listening
```

## Classroom benchmark and archived presentation

The classroom study compared three methods on the full VoiceBank–DEMAND test set:

1. **FIR band-pass** filter, 50–7,000 Hz (ITU-T G.722 wideband band), order 512.
2. **Wiener filter** with the decision-directed SNR estimate at its standard setting. It decides
   what is speech from the loudness of one bin against a fixed noise level `N(k)`.
3. **Ours: NMF + Wiener gain.** Non-negative matrix factorization writes the noisy spectrogram
   as a sum of templates, 128 for speech and 64 for noise; each template is a 9-frame patch
   over all frequencies. Twenty NMF updates are unfolded into 20 layers and the templates are
   trained on the 10,802 training pairs (Le Roux, Hershey and Weninger, 2015). The speech part
   and the noise part then go into the same Wiener gain, `G = S² / (S² + N²)`.

Results on all 824 test pairs (2 unseen speakers, 5 unseen noise types), scored once:

| System | PESQ | STOI | SSNR (dB) | SI-SDR (dB) |
|---|---:|---:|---:|---:|
| Noisy input | 1.974 | 0.925 | 1.79 | 8.51 |
| FIR band-pass | 2.045 | 0.925 | 6.37 | 15.46 |
| Wiener | 2.159 | 0.904 | 6.13 | 12.27 |
| **Ours (NMF + Wiener gain)** | **2.655** | **0.933** | **7.83** | **16.48** |

Against the Wiener filter, PESQ is +0.50 (95% paired-bootstrap interval +0.47 to +0.52) and
ours is better on 94% of the files. With its smoothing tuned on training data the Wiener
filter reaches 2.251; ours is still +0.40 above it.

**Limitation.** Like the Wiener filter, the method multiplies each time–frequency bin by a real
gain and keeps the noisy phase. In bins where speech dominates this removes only about 2 dB of
noise, and the ideal gain computed from the clean speech does no better; the noise is turned
down where there is no speech, not removed. The final experiments above evaluate both proposed extensions. Tables are in `reports/nmf/`.

An earlier version of method 3 kept the Wiener filter and learned its smoothing α per bin
(PESQ 2.280). It is no longer in the presentation; its code and report remain in
`code/learned_alpha.py` and [`reports/learned_alpha/README.md`](reports/learned_alpha/README.md).

### Presentation

`presentation.html` is the 7-minute deck (10 slides: Project, Data, Progress, Next Steps).
Serve the folder and open it, because the audio is loaded from files:

```sh
python3 -m http.server 8351
# open http://localhost:8351/presentation.html
```

Keys: arrows to move, `N` speaker notes, `T` 7-minute timer, `F` fullscreen. Click a
spectrogram on the problem and audio slides to play it. Figures are in
`assets/figures/slides/`, audio in `assets/audio/results/`; regenerate both with
`code/make_slide_figures.py` and `code/make_nmf_slides.py`.

The classroom HTML and its stylesheet match the presentation in revision
`9822c7a`. The corresponding 10-slide PowerPoint with embedded audio and
speaker notes is [available here](reports/EECS351_Group11_Presentation.pptx).

### Post-presentation phase-refinement experiment

[Methods](methods.html) and [results](results.html) describe the experiment.
The frozen NMF gain feeds a convolutional complex-mask refiner. We varied
training data and network width while holding the update budget fixed. The
selected checkpoint adds 898 trainable parameters. Its validation gain on 64
p226 recordings was +0.020 dB SI-SDR; the wider variant fell below baseline.

Reproduce with Python, PyTorch, NumPy, SciPy and PyArrow. Download the
[first training shard](https://huggingface.co/datasets/JacobLinCool/VoiceBank-DEMAND-16k/tree/4497db342d7312978c45690591fda86117831940/data)
to a local directory. The input SHA-256, file IDs, selection and per-file changes
are recorded in [scaling.json](reports/phase_refiner/scaling.json).

```sh
python code/phase_refiner.py --shard /path/to/train-00000-of-00005.parquet
python code/eval_phase_refiner.py --demo --model outputs/phase_refiner/phase_refiner.pt
```

The committed checkpoint is `models/phase_refiner.pt`. The exploration command
also runs against it by default. It scores the three project examples and
exports a matched-gain office listening panel. For a full independent run use
`--shard /path/to/test-00000-of-00001.parquet` in place of `--demo`. The
classroom study used its original 48-to-16 kHz preprocessing. For any new
comparison score both methods on exactly the same waveforms.

### Run method 3

```sh
./code/run_nmf.sh
```

It learns the starting templates, trains the unfolded network (about 20 minutes on an
RTX 5090), scores validation and then the test set once, and rebuilds the slide figures and
audio. The trained model is committed as `models/unfolded_nmf.pt` (8.9 M parameters), so the
figures and scores can be reproduced without retraining.

| File | Purpose |
|---|---|
| `code/nmf_unfolded.py` | NMF dictionaries, the unfolded network, training, scoring |
| `code/run_nmf.sh` | Method 3 in one command |
| `code/error_breakdown.py` | Noise left in speech bins and in noise bins (validation speakers) |
| `code/nmf_noise_types.py` | Noise removed in pauses by noise type (validation speakers) |
| `code/make_nmf_slides.py` | Method 3 figures, demo audio and the result charts |
| `reports/nmf/` | Validation and test tables, training history, bootstrap intervals |

### Run the earlier learned-α study


Requires Python 3.13 (the pinned NumPy/SciPy do not support 3.14) and about 12 GB of disk.

```sh
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt pesq soundfile torch
```

Put the official archives in `data/archives/` (5.6 GB in total, from the
[University of Edinburgh record](https://datashare.ed.ac.uk/items/6ed35425-bf14-4d2b-93a1-0a4984952757)):
`clean_trainset_28spk_wav.zip`, `noisy_trainset_28spk_wav.zip`, `clean_testset_wav.zip`,
`noisy_testset_wav.zip` and `logfiles.zip`. Then run everything in order:

```sh
./code/run_learned_alpha.sh
```

It decodes and caches the audio at 16 kHz, tunes the single α on the 400 tuning pairs, trains
the network for 20 epochs (about 45 minutes on a laptop CPU), and scores all systems on the
824 test pairs once. Every selection rule is fixed in the script before the test set is used.

The trained model is committed as `models/learned_alpha.pt`, so figures, audio and analyses
can be reproduced without retraining. Scripts use a freshly trained
`outputs/learned_alpha/best.pt` when it exists and the committed model otherwise.

| File | Purpose |
|---|---|
| `code/dsp.py` | NumPy FIR and DD Wiener; matches the MATLAB versions to about 1e-15 |
| `code/denoise_wiener_dd.m`, `tests/test_wiener_dd.m` | MATLAB DD Wiener and its tests |
| `code/learned_alpha.py` | GRU model, differentiable DD recursion, training, inference |
| `code/quality_metrics.py` | PESQ (wideband), STOI, segmental SNR, SI-SDR |
| `code/prepare_corpus.py` | Decode the archives into the 16 kHz cache |
| `code/run_study.py` | α tuning (`tune-alpha`) and test scoring (`evaluate`) |
| `code/run_learned_alpha.sh` | The whole study in one command |
| `code/sweep_suppression.py` | Inference-time suppression settings (validation speakers) |
| `code/noise_type_analysis.py` | Residual noise by noise type (validation speakers) |
| `code/make_slide_figures.py` | All presentation figures |
| `code/make_listening_preview.py`, `code/make_cleaner_preview.py` | Listening pages in `outputs/` |
| `reports/learned_alpha/` | Result tables and the study report |

The sections below document the earlier pipeline (MATLAB denoisers, 240-pair held-out set,
STOI-based tuning) and are unchanged.

## Local experiment setup (step 1)

Requirements: MATLAB R2024a or later with Signal Processing Toolbox, Python
3.10–3.13, and `curl`. Audio Toolbox is not required: every machine uses the
same pinned classic-STOI implementation, [`pystoi==0.4.1`](https://github.com/mpariente/pystoi), via MAT-file interchange.
The MATLAB/Python bridge uses a separate process and preserves double samples.

From the repository root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
python3 code/prepare_data.py
```

On Windows, use `.venv\Scripts\python.exe` for the environment's Python.
The downloader reads the committed manifests, validates their condition/speaker
balance and official log labels, and retrieves only the selected original 48 kHz
WAVs using HTTP ranges. It checks every WAV against the source ZIP's size and CRC,
including existing files on rerun, and records SHA-256 hashes. Interrupted runs
can be resumed with the same command. Data and environment files stay local.

Then in MATLAB, from the repository root:

```matlab
addpath('code');
report = check_project_setup;
```

The command must finish with **PASS: 643/643 pairs validated**. It checks all
400 tuning, 240 evaluation, and 3 exploratory pairs for matched mono 48 kHz
audio, length, finite samples, and matched 16 kHz resampling. It also validates
the logs and manifests and tests STOI on an exploratory clip. Missing/corrupt
files, invalid logs, and unavailable dependencies cause a nonzero batch exit.
No final-evaluation intelligibility scores are calculated during setup.

Local evidence is written to:

- `outputs/setup/download_inventory.json`: source URLs, ZIP CRCs, SHA-256 hashes,
  manifest hashes, and download status for 1,286 original WAVs.
- `outputs/setup/validation_report.json`: MATLAB version, dependency/metric
  checks, validated pair count, and all setup errors.
- `outputs/setup/validated_pairs.csv`: per-pair sample rates and sample counts.

Use the shared loader in subsequent algorithms:

```matlab
cfg = project_config;
file = cfg.manifests.tuning.File(1);
[s, y, fs, meta] = load_speech_pair(file, 'tuning', cfg);
% y is the only denoiser input; s is for scoring/diagnostics.
% After producing and aligning output:
% score = project_stoi(output, s, fs, cfg);
```

The loader resamples clean and noisy columns together with MATLAB `resample`;
it does not normalize, fit gains, or crop the pair. The fixed experiment settings
are 16 kHz, 400-sample Hann windows, 160-sample hop, and a 512-point FFT.
`project_stoi` uses `(processed, reference, fs)` argument order, classic STOI,
and rejects unusable signals rather than accepting insufficient-speech sentinels.
It starts one Python process per call; later batch evaluation can use the Python
backend directly to reduce startup overhead.

For an existing data directory, offline ZIP archives, and attribution, see
[`data/README.md`](data/README.md). The local MATLAB executable on the setup
machine is `/Applications/MATLAB_R2024b.app/bin/matlab`; if `matlab` is on PATH,
the same validation can run unattended:

```sh
matlab -batch "addpath('code'); check_project_setup;"
```

Setup regression checks:

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v
matlab -batch "addpath('code'); r=runtests('tests/test_data_setup.m'); assertSuccess(r);"
```

## Denoising implementations (step 2)

The three baselines share one interface and accept only the noisy signal:

```matlab
addpath('code');
cfg = project_config;
[s,y,fs] = load_speech_pair('p257_004','exploratory',cfg);
[filtered,info] = denoise_speech(y,fs,'fir',struct('cutoffHz',200));
subtracted = denoise_speech(y,fs,'spectral_subtraction',struct('alpha',2,'beta',0.01));
wiener = denoise_speech(y,fs,'wiener',struct('gainFloor',0.05));
run_denoising_demo;
```

| Method | Candidate defaults / behavior |
| --- | --- |
| `identity` | Original noisy samples, unchanged |
| `fir` | Order 128 Hamming-window high-pass at 200 Hz; optional `upperCutoffHz` for band-pass filtering |
| `spectral_subtraction` | Power subtraction with `alpha=1`, noise-power floor `beta=0.01`, and original noisy phase |
| `wiener` | Gain from clipped speech-power estimate, with amplitude `gainFloor=0.05` |

Spectral methods use 25 ms periodic Hann windows, 10 ms hops, and a 512-point
FFT at 16 kHz. A fixed noise spectrum is estimated from the lowest-energy 20%
of full noisy frames (`noiseFraction=0.2`). Padded boundary frames are excluded
from that estimate. This is an **offline, untuned** initializer; pause-based
updates are available as described below. Low-energy speech can
contaminate the estimate, so these defaults do not establish performance.

All methods return the same length without normalization. FIR delay is already
compensated; `info.validSamples` excludes its boundary samples that depend on
zero extension (default `[65, N-64]`). Use the intersection of valid intervals
for every signal in later scoring; do not shift the FIR output again. Spectral
reconstruction pads both ends, restores conjugate symmetry, and normalizes
overlap-add by the actual squared-window weights, preserving boundary samples
when gains are unity. Spectral inputs need at least one full analysis window.

`run_denoising_demo` writes three exploratory clip folders under
`outputs/denoising_demo/`. Each has `clean.wav`, `identity.wav` (noisy),
`fir.wav`, `spectral_subtraction.wav`, `wiener.wav`,
`spectral_subtraction_updated.wav`, `wiener_updated.wav`, and `signals.mat`.
The MAT file retains unscaled double outputs; the seven 24-bit WAVs share one
export gain per utterance to prevent clipping without independent normalization.
`demo_manifest.json` records parameters, gain, and alignment metadata. Running
the demo again replaces its generated files. It does not run the held-out set.

Verify reconstruction, FIR alignment/frequency response, silence, and synthetic
stationary-noise suppression with:

```sh
matlab -batch "addpath('code'); r=runtests('tests/test_denoisers.m'); assertSuccess(r);"
```

## Fixed versus pause-updated noise estimates (step 3)

Both spectral methods accept `noiseMode='fixed'` (the unchanged default) or
`noiseMode='pause_updated'`. They share the same starting noise spectrum and
filter parameters, so their difference isolates the noise-update policy.

```matlab
[fixed, fixedInfo] = denoise_speech(y,fs,'wiener');
[updated, updatedInfo] = denoise_speech(y,fs,'wiener', ...
    struct('noiseMode','pause_updated','noiseLambda',0.9));
run_denoising_demo;
```

For each recording, let E20 be the largest energy among the lowest-energy 20%
of original full frames (controlled by `noiseFraction`). A candidate pause
frame has energy at most `E20 * 10^(pauseThresholdDb/10)`; the default margin
is 3 dB. Only full, unpadded frames can qualify. Updates start on the third
consecutive qualifying frame (`minPauseFrames=3`); the first two frames are
not updated retroactively. A nonqualifying frame resets that counter.

During confirmed candidate pauses, the noise spectrum is updated before applying
that frame's gain: `Pnoise = lambda*Pnoise + (1-lambda)*Pobserved`, with default
`noiseLambda=0.9`. Otherwise the state is held, including at padded boundaries.
The update is applied to the observed noisy spectrum, never a clean signal or
reference-derived residual. The detector and initializer inspect the whole
noisy recording, so this remains an offline experiment, not a streaming VAD.

As a conservative fallback, updates are disabled when the 90th-percentile
frame energy is less than 3 dB above E20 (`minEnergyContrastDb=3`). If no
candidate run is long enough, the initial fixed estimate is also retained.
`info.noiseTracking` records frame starts, energies, candidate and update masks,
threshold, energy contrast, final spectrum, and fallback reason. Set
`storeNoiseHistory=true` to retain the per-frame noise spectrum for diagnostics;
this is off by default to keep metadata small. `info.noisePower` continues to
mean the initial spectrum for compatibility.

The demo compares fixed and updated variants on the three exploratory clips
using matched export gain. `outputs/denoising_demo/noise_update_summary.csv`
records candidate/update counts and fallback reasons for all 12 spectral runs.
The existing `spectral_subtraction.wav` and `wiener.wav` names denote fixed
estimates; files ending in `_updated.wav` use pause updates.

These are candidate settings to tune on the 400-pair tuning manifest, not
measured optimal settings. Low-energy speech may be mistaken for noise; a
fixed energy threshold may miss pauses after the background grows louder.
Neither this gate nor its fallback proves that a frame contains no speech.
Final performance comparisons remain on the held-out set after tuning.

```sh
matlab -batch "addpath('code'); r=runtests('tests/test_noise_updates.m'); assertSuccess(r);"
```

## Verified scoring and frozen tuning (steps 4–5)

Scoring uses the intersection of every candidate's valid interval. For this
search, all FIRs have order 128, so **every signal and baseline is scored on
samples 65 through N−64**. FIR outputs have already been delay-compensated;
there is no second shift, correlation-based alignment, gain fit, or loudness
normalization. SNR includes residual noise and speech distortion. Classic
STOI uses `pystoi==0.4.1`; results are arithmetic means of per-utterance metrics.
`speech_metrics.py` rejects invalid intervals, mismatched shapes, silent
references, and unusable STOI inputs. Failed cases cannot be silently dropped
before selecting a configuration.

The predeclared [`config/tuning_candidates.json`](config/tuning_candidates.json)
contains 41 candidates: identity, six FIRs (100/200/300 Hz lower cutoff, with
or without a 7 kHz upper cutoff), 20 power-subtraction and 14 Wiener variants.
The spectral search covers the proposal's strengths/floors plus one-factor
variations around the default noise fraction, update speed, and pause threshold.
It is a bounded search, not an exhaustive Cartesian parameter grid.

Run the complete search from the repository root:

```sh
.venv/bin/python code/run_tuning.py --workers 4
# Resume an existing run only when inputs and scoring code are unchanged:
.venv/bin/python code/run_tuning.py --workers 4 --resume
```

The runner verifies the training audio hashes, runs metric calibration, calls
MATLAB once to generate unscaled outputs, and batch-scores with persistent
Python workers. All 400 tuning pairs are used for every candidate; no held-out
audio is loaded. Select by descending mean STOI, then mean ΔSNR, then ID for
deterministic ties. Intermediate MAT bundles are deleted after successful
scoring; `--keep-cache` retains them. Protocol/signature checks protect resume
from changes to source, packages, candidates, manifests, or input audio.

The completed run has **16,400 measurements**, no omitted pairs, and these
primary training selections:

| Method | Frozen candidate settings | Mean STOI | Mean ΔSNR (dB) |
| --- | --- | ---: | ---: |
| Noisy baseline | Identity | 0.838221 | 0.000 |
| FIR | Order 128, 100–7000 Hz band-pass | 0.838170 | +2.308 |
| Power subtraction | Fixed, lowest 10% frames, α=1, β=0.01 | 0.838401 | +1.105 |
| Wiener | Fixed, lowest 10% frames, gain floor 0.05 | 0.838369 | +1.679 |

STOI differences are very small; they do not establish significant improvements
or held-out performance. Pause-updated family winners scored below the fixed
family winners on this tuning set. Their separately selected configurations
are retained for comparison, alongside matched mode comparisons that change
only the noise-update policy. The six family winners and provenance are saved
in [`config/frozen_denoisers.json`](config/frozen_denoisers.json); all 41 aggregate
rows are in [`reports/tuning_summary.csv`](reports/tuning_summary.csv).

Apply the frozen primary selections explicitly; prototype defaults are unchanged:

```matlab
addpath('code');
[output,info] = denoise_frozen(y,16000,'wiener');
% info.comparisonSamples is the common scoring interval.
run_frozen_demo;
```

`denoise_frozen` checks the denoiser's SHA-256 against the recorded source and
rejects changed implementations or a different sample rate. The freeze records
the complete scoring source hashes, package versions, candidate/manifest/audio
digests, selection rule, and metric-table hashes. Reproduce a new tuning run
in a new `--output` directory and review it before replacing a published freeze.

Local detailed evidence lives in `outputs/tuning/`: protocol, 400 score
checkpoints, `per_file_metrics.csv`, candidate summary, and run status. The
`listening/` directory contains three predetermined training cells (babble/0,
traffic/5, kitchen/15 dB), matched-level audio, unscaled MAT outputs, and a
common-scale spectrogram comparison. Frozen outputs were independently rescored
against their original tuning rows. These exports support later listening
review; subjective listening results are not claimed here.

Calibration and freeze regression checks:

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v
matlab -batch "addpath('code'); r=runtests('tests'); assertSuccess(r);"
```

## Held-out evaluation and listening materials (steps 6–7)

The frozen configuration was applied unchanged to **all 240 evaluation pairs**:
three noises, four nominal SNRs, 20 files per cell, and 120 files per speaker.
The predeclared plan contains eight variants: four primary systems, two
independently tuned update-mode alternatives, and two matched update-mode
counterparts. All **1,920 paired score rows** are retained; no files were dropped.
This is the fixed 240-pair subset, not an evaluation of all 824 test recordings.

| Primary system | Mean STOI | Mean ΔSTOI | Mean ΔSNR (dB) |
| --- | ---: | ---: | ---: |
| Noisy baseline | 0.927326 | 0.000000 | 0.000 |
| FIR | 0.926872 | −0.000454 | +4.445 |
| Power subtraction | 0.925477 | −0.001849 | +0.805 |
| Wiener | 0.924454 | −0.002872 | +1.291 |

All three primary methods improved mean SNR while slightly reducing mean STOI.
SNR improvement therefore does not establish an intelligibility improvement.
The condition tables show why averaging alone is insufficient: FIR gives about
+9.10 dB on bus/2.5 dB and +9.54 dB on office/2.5 dB, but −0.49 dB on café/17.5 dB.
Its mean ΔSTOI is −0.001417 for p232 and +0.000509 for p257. These two speakers
do not establish broad speaker generalization.

Matched pause updates add +0.412 dB (subtraction) and +0.579 dB (Wiener) relative
to fixed estimates, with further mean STOI changes of −0.000751 and −0.001343.
The matched comparisons change only noiseMode; independently tuned mode-family
winners are separately identified in the eight-variant table. No configuration
was changed or selected again after viewing held-out scores.

[`reports/evaluation/`](reports/evaluation/) contains the complete per-file table,
overall, 12-cell and two-speaker summaries, matched-mode comparisons, case
selection, listening status, captions and provenance. The overall intervals are
2,000 paired file-bootstrap resamples within each noise/SNR/speaker stratum,
seed 351. They describe uncertainty for this fixed speaker/condition mix;
they do not quantify uncertainty over new speakers. Files, plans, frozen
settings, source versions and published metric tables have recorded SHA-256s.

Result figures are under [`assets/figures/results/`](assets/figures/results/):

- `heldout-overall.png`: primary changes with descriptive bootstrap intervals.
- `heldout-conditions.png`: all 12 noise/SNR cells with 20 files each.
- `heldout-speakers.png`: results for each speaker, 120 files each.
- `tuning-strength-tradeoff.png`: stronger subtraction on the **existing tuning
  data**, not a new test-set parameter search.
- `example-*.png` and `posthoc-stoi-loss.png`: common-scale before/after spectra.

The largest selected primary STOI-loss diagnostic is p257_110 (café, 2.5 dB):
Wiener has ΔSTOI −0.044205 despite ΔSNR +0.731 dB. This case was explicitly
selected posthoc to illustrate a failure, and is not a representative sample.
Another diagnostic can overlap a predeclared listening file; case-selection
records preserve both purposes without duplicating the audio folder.

Reproduce the evaluation and materials:

```sh
.venv/bin/python code/run_evaluation.py --workers 4
# For the same completed/interrupted run, add --resume.
matlab -batch "addpath('code'); plot_evaluation; export_evaluation_examples;"
.venv/bin/python code/build_listening_pack.py
.venv/bin/python code/publish_evaluation.py
```

The local `outputs/evaluation/listening_pack.zip` contains an offline page,
30 WAVs, instructions and a blank CSV template. Extract it and open
`index.html`. Six **predeclared nominal-2.5 dB** trials cover every noise/speaker
combination. Each trial has a clean reference and four anonymously labeled
primary systems; all tracks share the same excerpt and export gain. Method
labels are independently shuffled per trial with seed 351. The organizer key
is kept outside the ZIP at `outputs/evaluation/organizer/listening_key.csv`.

Listeners enter an anonymous code and rate noise cleanliness, speech naturalness,
intelligibility and overall quality from 1 to 5. The page saves progress locally
when supported and exports CSV. `reports/evaluation/listening_ratings_template.csv`
also supports manual entry. The pilot uses a shared trial order and a small
low-SNR sample; it includes the four primary systems, not update-mode variants.
It should not be presented as a population-wide listening study.

**Human ratings are pending by design.** There are currently zero submitted
listeners and no subjective quality results. Blank rows are never treated as
zero scores. After real listeners complete all 24 samples, decode and summarize:

```sh
.venv/bin/python code/summarize_listening.py --ratings ratings_P01.csv ratings_P02.csv
```

The importer rejects partial sample scores, duplicate ratings, unknown labels
and incomplete listener trial sets. It reports actual listener counts and
means of per-listener means; it does not create placeholder responses. Keep
the organizer key out of view until rating is complete. Generated audio,
the ZIP and organizer files stay local and can be regenerated; published
objective tables and figures are versioned in the repository.

The generated page's controls, local progress and CSV export can be checked
without writing real study ratings:

```sh
node tests/check_listening_page.js outputs/evaluation/listening_pack/index.html
```

## Website

- `index.html` — project overview and report links
- `proposal.html` — report text, equations, tables, and figures corresponding to the report PDF
- `progress.html` — November progress report with data, three diagnostic plots, current challenges, a three-week plan, and a technical takeaway
- `presentation.html` — project presentation slides with an in-browser denoising demo (arrow keys to navigate, `F` fullscreen, `N` speaker notes, `T` 7-minute timer)
- `assets/presentation/` — slide styles and scripts; `dsp.js` is a JavaScript port of `code/denoise_speech.m`, `clips.js` holds the three exploratory pairs at 16 kHz, and `tuning.js` holds the tuning summary and frozen selections (regenerate both with `python3 code/build_presentation_data.py`; needs NumPy and SciPy)
- `methods.html` — the classroom NMF model, complex phase refiner and scaling protocol
- `results.html` — classroom benchmark, validation scaling study, and paired audio examples
- `references.html` — project references
- `assets/style.css` — shared styling
- `assets/progress.css` — layout and figure styles for the progress report
- `assets/figures/` — three initial analysis figures and three progress figures in `progress/`
- `assets/audio/` — unchanged clean and noisy WAVs for the three exploratory examples
- `data/` — fixed tuning and evaluation manifests, official download links, and data setup instructions
- `reports/project_topic_finalized_revised.pdf` — project report, including MATLAB appendix
- `code/analyze_project_revised.m` — initial analysis adapted from the PDF appendix;
  uses the shared loader and frozen manifests and writes to `outputs/initial_analysis/`
- `code/generate_progress_figures.m` — reproducible MATLAB analysis for the three progress plots
- `code/prepare_data.py` — resumable official-data download and ZIP integrity checks
- `code/project_config.m`, `code/load_speech_pair.m` — shared paths and paired resampling
- `code/check_project_setup.m` — full data/environment validation
- `code/project_stoi.m`, `code/score_stoi.py` — pinned classic-STOI interface
- `code/denoise_speech.m` — identity, FIR, power subtraction, and Wiener baselines
- `code/run_denoising_demo.m` — matched-gain exploratory audio comparisons
- `code/speech_metrics.py` — common-interval, amplitude-sensitive SNR/STOI scoring
- `code/run_tuning.py`, `code/prepare_tuning.m` — complete training-only parameter search
- `code/denoise_frozen.m`, `code/run_frozen_demo.m` — apply and inspect frozen primary selections
- `code/run_evaluation.py`, `code/prepare_evaluation.m`, `code/evaluation_analysis.py` — frozen held-out evaluation and paired summaries
- `code/plot_evaluation.m`, `code/export_evaluation_examples.m` — result figures and aligned before/after samples
- `code/build_listening_pack.py`, `code/summarize_listening.py` — blinded material generation and later real-rating import

The archived proposal/PDF documents the original selection procedure. The live
analysis script now **reads** the committed 400/240 manifests and never replaces
them or writes newly selected manifests under `code/`.

## Preview and editing

Open `index.html` in a browser. Edit the HTML files directly and refresh to see changes. No installation or build step is needed.

## Hosting

This repository is public and owned by the eecs351-speech-denoising-team organization. GitHub Pages publishes the website publicly from `main / (root)`.

Website: https://eecs351-speech-denoising-team.github.io/eecs351-speech-denoising-website/

Progress report: https://eecs351-speech-denoising-team.github.io/eecs351-speech-denoising-website/progress.html

Proposal: https://eecs351-speech-denoising-team.github.io/eecs351-speech-denoising-website/proposal.html
