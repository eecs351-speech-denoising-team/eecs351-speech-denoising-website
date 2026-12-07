#!/bin/sh
# Method 3 (unfolded NMF + Wiener gain), end to end. Needs the 16 kHz cache from
# code/prepare_corpus.py and a CUDA GPU (about 20 minutes of training on an RTX 5090).
# Every choice is made on the validation speakers (p226, p287); the test set is scored once.
set -e
cd "$(dirname "$0")/.."
P=.venv/bin/python

# 1. Starting templates: classical NMF, 9-frame patches, 128 speech + 64 noise.
$P code/nmf_unfolded.py dict --context 4 --speech-k 128 --noise-k 64
mv outputs/nmf/dict_c4.pt outputs/nmf/dict_c4_k192.pt

# 2. Unfold 20 updates into 20 layers and train the templates. The peak learning rate comes
#    from an LR range test; warm-up, cosine decay, early stopping on validation PESQ.
$P code/nmf_unfolded.py train --name final_big --dict outputs/nmf/dict_c4_k192.pt \
    --layers 20 --remix 0.5 --lr auto --warmup-epochs 3 --epochs 100 --val-every 2 --patience 6
cp outputs/nmf/final_big/best.pt models/unfolded_nmf.pt

# 3. Validation (all 770 files), then the 824 test pairs once.
$P code/nmf_unfolded.py eval --full --tag final_val_full \
    --systems noisy dd:0.98 dd:0.9 nmf:models/unfolded_nmf.pt
$P code/nmf_unfolded.py eval --split test --tag test_final \
    --systems noisy fir dd:0.98 dd:0.9 learned nmf:models/unfolded_nmf.pt

# 4. Where the remaining noise is, and the slide figures and audio.
$P code/error_breakdown.py --nmf models/unfolded_nmf.pt
$P code/make_nmf_slides.py
