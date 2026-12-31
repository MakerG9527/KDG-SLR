# KDG-SLR

**Kinematic Description-Guided Vision-Language Alignment for Chinese Sign Language Recognition**

## Run

Use Python 3.10 or 3.11. Install a compatible PyTorch/torchvision pair for your
GPU first. Run from the repository root so the local clip package is used.
The offline model tests need PyTorch, torchvision and tokenizer dependencies.
Check that no tests are skipped before running experiments.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python train.py configs/NationalCSL-DP/paper.json
python test.py configs/NationalCSL-DP/paper.json --checkpoint runs/NationalCSL-DP/adapt.pt
python train.py configs/SLR-500/paper.json --checkpoint runs/NationalCSL-DP/adapt.pt
python test.py configs/SLR-500/paper.json --checkpoint runs/SLR-500/transfer.pt
```

The first run needs the [CLIP ViT-B/16 weights](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt)
and [Mamba weights and tokenizer](https://huggingface.co/state-spaces/mamba-130m-hf).
For offline use set clip to the local .pt path and mamba to a local HF directory.
Use only trusted model files. Pin the downloaded snapshots for comparisons.
The default Transformers implementation can be slow without compatible CUDA
kernels. One process uses all visible GPUs with DataParallel. The batch is global.
If shared memory is limited set workers to 0. Reduce frame_chunk for lower
peak visual activation memory. Changing batch size changes the contrastive loss.

## Required data

Provide RGB frames, class descriptions and split files for each dataset D.

* lists/D/labels.csv, UTF-8 CSV with a header and one row per class.
  Required columns are id and the selected field. IDs run from zero through C-1.
  Quote fields containing commas. Missing descriptions fail immediately.
* lists/D/train.txt, val.txt and test.txt. Each line has a frame directory,
  frame count and zero-based class ID separated by spaces. The directory is
  relative to data/D or absolute. Example: signer01/word05 83 5
* RGB frames named img_00001.jpg through img_00083.jpg in that example.
  Change pattern and index_bias if needed.

Example CSV schema (illustrative only):

```csv
id,gloss,definition,description
0,example,an illustration,raise the right hand
```

Training uses train for optimization and val for checkpoint selection.
Evaluation uses test. The loader checks for duplicate frame directories across
splits. Use recording and signer IDs to check for overlap across camera views
and datasets. Exclude target test recordings from source training.

Each run requires a fresh output directory. run.json stores config and input
hashes. history.jsonl records validation counts, loss, repeated-label batches
and cumulative updates. The first highest validation Top-1 checkpoint per stage
is retained and reloaded before the next stage. Checkpoints contain model
weights and metadata, without optimizer state. The loader requires an exact match of model state keys.

## Model and training

| Item | Implementation |
| --- | --- |
| Eq. 2 | 24-layer width-768 Mamba, masked mean over valid token states, 512-D projection |
| Video | 64 uniform segment midpoints with repetition for short clips, RGB 224 x 224, CLIP normalization, ViT-B/16 |
| Temporal | Learnable positions, four 8-head pre-norm Transformer blocks, mean over frames |
| Eqs. 4-6 | L2-normalized video/text, symmetric paired cross-entropy across the global batch, initial temperature 0.07 |
| Stage align | Train text, temporal module and log inverse temperature. Freeze the entire visual branch |
| Stage adapt | Freeze text and temperature. Train visual adapters. Optional train_temporal_stage2 |
| Eq. 8 | Shared input factor for fused QKV, out_proj, c_fc and c_proj in 12 blocks. Rank 16 gives 2,359,296 parameters. Initial update is zero |
| NationalCSL-DP | AdamW betas 0.9/0.98, decay 0.2, global batch 32, LR 0.00008, cosine over 200 epochs |
| Evaluation | Cache normalized gallery once per evaluation. Count individual hits including incomplete batches. Report percentages and sample counts |

The default NationalCSL-DP configuration uses seed 1024 and a pretrained
Mamba encoder with a 512-token limit. Alignment and visual adaptation each
run for 100 epochs. AdamW restarts at the stage boundary, while the cosine
schedule spans both stages. The temporal module and temperature stay frozen
during visual adaptation by default.

Training uses shuffled
examples with no class balancing. Paired loss treats repeated labels as separate
pairs. Set objective to multi for a uniform target over all same-class examples.

## Controlled runs

Copy the config and change output for every run. Use the same split files.

* Joint training: set stages to [["joint", 200]]. All 200 epochs update text,
  temporal, log scale and adapters. With the same loader this matches the
  number of optimizer steps, not the FLOPs.
* To run stage two separately set stages to [["adapt", 100]] and pass
  --checkpoint runs/NationalCSL-DP/align.pt. This starts a new cosine schedule.
  Use the default combined plan for a continuous schedule.
* Use encoder clip77 or clip256 for the CLIP Transformer controls. Both use
  the original BPE and truncate while retaining EOT. The 256 version resets
  positional embeddings and extends every causal mask. Token coverage is printed.
  Equal token limits across different tokenizers do not imply equal coverage.
* Set field to gloss, definition or description. For a controlled training
  comparison repeat training for each field. Changing only the test gallery is
  a separate prompt intervention.
* SLR-500 and NMFs-CSL transfer the full source checkpoint and freeze visual
  weights including adapters. WLASL581 resets the text branch for supervised
  ASL training. Adjust classes and lists for other WLASL subsets.
* For unseen-only queries run test.py with the SLR-500 config and the source
  adapt.pt directly. Point test to a verified 72-class query list using the
  500-way IDs. Keep all 500 gallery rows. No fine-tuning occurs. The code
  does not infer semantic overlap between languages or class inventories.

The active path is train.py, test.py, kdg.py, protocol.py, modules/{Text_Prompt,
Visual_Prompt,mamba}.py and clip/. Older dataset and utility helpers remain
for reference and are not imported by the training loop.

## Results reported in the paper

### NationalCSL-DP (6,707 classes)

| Method | Top-1 | Top-5 | Modality |
|--------|-------|-------|----------|
| ST-GCN | 16.02 | 37.84 | Pose |
| NLA-SLR | 55.02 | 86.33 | RGB+Pose+Text |
| **KDG-SLR (Ours)** | **67.84** | **92.68** | RGB+Text |

### SLR-500

| Method | Top-1 | Modality |
|--------|-------|----------|
| NLA-SLR | 97.8 | RGB+Pose+Text |
| **KDG-SLR (Ours)** | **98.30** | RGB+Text |

### NMFs-CSL

| Method | Top-1 | Top-5 |
|--------|-------|-------|
| NLA-SLR | 83.4 | 98.3 |
| **KDG-SLR (Ours)** | **86.5** | **98.7** |

### Cross-Dataset Zero-Shot (NationalCSL-DP → SLR-500, 72 unseen classes)

Models trained on NationalCSL-DP (6,707 words) are applied to SLR-500 **without fine-tuning**. Evaluation is restricted to the 72 SLR-500 words entirely absent from the NationalCSL-DP training vocabulary, while retaining all 500 kinematic descriptions as the retrieval gallery.

| Method | Top-1 | Top-5 | Modality |
|--------|-------|-------|----------|
| ST-GCN | 0.28 | 1.68 | Pose |
| NLA-SLR | 0.76 | 3.44 | RGB+Pose+Text |
| **KDG-SLR (Ours)** | **16.52** | **34.08** | RGB+Text |

### Cross-Lingual Generalization on WLASL (ASL)

Supervised cross-lingual transfer: the model is trained and tested on the same WLASL vocabulary. Per-instance (P-I) Top-1 / Top-5 accuracy is shown below; full per-instance and per-class results are reported in the paper. WLASL1000 is restricted to the 581 signs with curated descriptions, with all methods evaluated on this same subset under identical splits.

| Method | WLASL100 (P-I T1/T5) | WLASL300 (P-I T1/T5) | WLASL1000 (P-I T1/T5) |
|--------|----------------------|----------------------|------------------------|
| I3D | 65.89 / 84.11 | 56.14 / 79.94 | 47.33 / 76.44 |
| BEST | 81.01 / 94.19 | 75.60 / 92.81 | – |
| SignBERT | 82.56 / 94.96 | 74.40 / 91.32 | – |
| NLA-SLR | 91.47 / 96.90 | 86.23 / 97.60 | 80.34 / 94.62 |
| NLA-SLR (3-crop) | 92.64 / 96.90 | 86.98 / 97.60 | 80.92 / 94.85 |
| **KDG-SLR (Ours)** | **93.45 / 98.06** | **87.96 / 98.15** | **82.46 / 95.13** |

---
