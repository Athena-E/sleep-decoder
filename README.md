# Causal sleep decoder

The first experiment asks how much recent history helps five-way staging when the input representation stays fixed. Logistic regression sees the current window alone. A GRU and a decoder-only transformer see the same features plus history. The first pilot uses handcrafted features. It cannot estimate the benefit of pretraining.

## Reproduce the pilot

Use Python 3.13 from this directory. If the local environment is already installed, start with activation. Downloading the six recordings requires about 300 MB.

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install 'torch==2.11.0+cpu' --index https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
python -m unittest -v
python fetch.py
python prepare.py
python experiment.py --rotate
python summarize.py runs/pilot > PILOT.md
python replay.py runs/pilot/SC405/small.pt data/sleep-cassette/SC4051E0-PSG.edf --seconds 120
```

The downloader checks the pilot subset of [PhysioNet's SHA256 manifest](https://physionet.org/files/sleep-edfx/1.0.0/SHA256SUMS.txt). See [Sleep-EDF Expanded v1.0.0](https://physionet.org/content/sleep-edfx/1.0.0/) for attribution, licensing and data collection details. Cite Kemp et al. (2000), [IEEE TBME 47, 1185–1194](https://doi.org/10.1109/10.867928), and Goldberger et al. (2000), [PhysioNet](https://doi.org/10.1161/01.CIR.101.23.e215), when using these data.

## Protocol

- One first-night Sleep Cassette recording per subject. The first fold trains on SC400–403, uses SC404 to select checkpoints and temperature, and tests on SC405. With `--rotate`, the six IDs rotate through those roles so each person is held out once. Omitting the flag runs only the first fold. Both nights of a participant always belong to the same split. Reserve new subjects for confirmation after pilot development.
- Use all scored epochs including daytime wake. The resulting class imbalance makes accuracy misleading. Merge stages 3 and 4 into N3. Movement, unknown and missing labels receive no loss. Their signal stays in history so that online prediction never requires access to the annotations.
- Each token uses exactly the preceding 30 seconds of 100 Hz Fpz-Cz, Pz-Oz and horizontal EOG in microvolts. Compute log band energies from 15 demeaned, Hann-windowed two-second segments per channel. Band edges in Hz are 0.5, 4, 8, 12, 16, 30 and 45. Standardize each feature using training data only. Chin EMG is excluded from this first feature set.
- A token ending at second 30 uses samples [0, 3000). At one-second stride, only tokens ending at 30, 60, 90, … receive stage labels. The target describes the preceding epoch. Sub-epoch outputs require separate validation.
- Small model uses two pre-norm blocks, width 64, four heads, rotary positions and causal attention. Full configuration uses six blocks, width 512 and eight heads. The GRU has width 64. The context budget counts tokens including the current one. At 1 Hz, 600 overlapping windows span 629 seconds of raw data.
- Training uses shuffled blocks with up to half a block of warm-up. Warm-up, right padding and unlabeled tokens are masked in the loss. Evaluation uses a sliding context independently for each night. Replay recomputes the bounded context for each prediction.
- Select by validation macro-F1, breaking ties in favor of earlier epochs. Fit a scalar temperature on the same validation subject by minimizing negative log likelihood over 0.5 to 3.0 in steps of 0.1. This is a preliminary calibration check. Use separate calibration subjects in larger studies.
- Each run writes weights, feature statistics, temperature and settings under its output directory. The JSON contains raw and calibrated metrics. Confusion rows are true classes and columns are predictions. Macro-F1 averages five classes with zero for undefined F1. Brier sums squared errors across classes. ECE uses ten equal-width confidence bins. Lower NLL, Brier and ECE are better.

## Frozen SleepGPT experiment

[Paired results](SLEEPGPT.md) compare three feature sets using identical subjects, 30-second windows, training schedules and validation selection. The spectral table reuses the original pilot. Each of the two new runs fits four downstream models across all six folds. The primary comparison is the small causal transformer's mean subject-level macro-F1 with pretrained versus random frozen weights.

Run after preparing the spectral pilot above. Allow about 3.3 GB of temporary disk space for checkpoint assembly. CPU extraction can take tens of minutes per representation. Each night is encoded once per representation.

```bash
python fetch_sleepgpt.py
python -m unittest -v
python prepare.py --encoder random
python prepare.py --encoder sleepgpt
python experiment.py --cache data/random-30 --rotate --out runs/random
python experiment.py --cache data/sleepgpt-30 --rotate --out runs/sleepgpt
python compare.py > SLEEPGPT.md
python replay.py runs/sleepgpt/SC405/small.pt data/sleep-cassette/SC4051E0-PSG.edf --seconds 120
```

- **Source.** [SleepGPT code at fcbb2c7](https://github.com/LordXX505/SleepGPT/tree/fcbb2c7a6489b5742ab77d66483661e45a4aadf2), [paper](https://doi.org/10.1038/s41467-025-67970-4), [Figshare checkpoint](https://doi.org/10.6084/m9.figshare.30626870), file 59576246, epoch 79. The published MD5 is checked before loading. The downloaded file's SHA-256 is `a30c53422eaea0bdcd6a1064505bc4ab27a4e4c5bbb6f47ba602e2e10021ed83`.
- **Implementation.** The local PyTorch inference path retains all 12 transformer blocks and strictly loads their weights, patch projections, positions, channel and modality embeddings, class tokens and final normalization. Mask tokens, reconstruction heads and optimizer state are unused. The checkpoint configuration disables cross-token averaging in the MLP (`use_cb=False`).
- **Input.** Apply the upstream fixed normalization to microvolt inputs in EOG, Fpz-Cz, Pz-Oz order, using slots 3, 5, 7. Compute STFT features inside the observed window only. Each branch has 45 two-second patches plus one class token. The two branches share attention, with separate MLPs for the first ten blocks and joint MLPs for the last two.
- **Readout.** Average final normalized patch tokens separately for time and frequency, excluding the class tokens, then concatenate to 1,536 dimensions. This is a design choice for the probe. Standardize each output dimension using training subjects only. Both frozen models have the same pooling, input dimensions and downstream parameter counts.
- **Random control.** Seed 8678, fresh model with normal linear weights (standard deviation 0.02), Xavier patch weights, original layer scales and PyTorch embedding defaults. No supervision updates either backbone. This addresses fixed representation transfer. A separate supervised end-to-end experiment would be needed to compare fine-tuning against training from scratch.
- **Checks.** The tests compare compact inference against explicit masked eight-channel attention and check window independence. A separate local check compared the upstream transformer's forward pass on five SC400 windows, one per stage. The maximum absolute difference with pretrained weights was below 0.000002. Run the tests after downloading the weights to include the pretrained check.
- **Scope.** The checkpoint metadata names SD, physio_test, SHHS1, SHHS2 and Young as training sources. This does not establish recording-level independence. Reserve new subjects or an external cohort for confirmation. The cache and replay interface also support one-second strides, with much higher compute cost.

## Next experiments

The default run includes an independent control with identical initialization and batch order to the small transformer. It processes each token alone. To vary history further, change the context budget. Use distinct output directories to preserve each run.

```bash
python experiment.py --seconds 300 --models small --rotate --out runs/five-minutes
python prepare.py --stride 1
python experiment.py --cache data/spectral-1 --models small --out runs/dense --batch 8
```

For the proposed 600-token architecture, use the dense cache with `--models full --seconds 600`. Start with a small batch on a GPU-enabled PyTorch installation and `--device cuda`. The full model and exact sliding evaluation are expensive.

1. **Representation sensitivity.** Compare intermediate layers and different ways of pooling patch tokens. Audit pretraining overlap before claiming generalization.
2. **Matched comparisons.** Store each night as `SC4xxN.npz` with float32 `x[tokens, features]`, int64 `y[tokens]` (-1 for unsupervised), and scalar `stride` in seconds. Pass that directory to `--cache` for linear, GRU and transformer probes. Compare against supervised CNN-GRU and matched randomly initialized versus pretrained encoders across several subject folds and seeds.
3. **Forecasting.** Add heads to the shared representation for stage changes over 30, 60 and 120 seconds. Mask censored horizons and gaps. Compare with time-only and predicted-stage history controls. Never supply future labels or true stage history as inputs.
4. **Uncertainty and timing.** Evaluate risk versus coverage separately around changes and stable periods. Use independent fine-grained annotations or behavioral markers before making claims about second-level timing.

## Pilot findings

See [the six-fold results](PILOT.md). The small transformer beat its independent control in five of six folds. The biggest average stage gains were for N1 and REM. The GRU had the highest mean macro-F1. Keep both temporal models for the frozen-encoder experiment.

Investigate SC403 before scaling. The transformer recognized only 2 of 209 REM epochs, assigning 134 to wake and 73 to N1. Check signal quality, relative channel amplitudes and training-seed sensitivity across all folds. Adaptation based on these observations needs fresh subjects for confirmation.

A separate one-epoch check used a 600-token small transformer at 1 Hz. It scored 0.793 macro-F1 at the 2,722 labeled endpoints of SC405. This single-fold check uses a different training budget from the table. The first 660 seconds produced 631 probability vectors, starting at second 30. Reproduce with

```bash
python experiment.py --cache data/spectral-1 --models small --out runs/dense-smoke --batch 8 --epochs 1
python replay.py runs/dense-smoke/small.pt data/sleep-cassette/SC4051E0-PSG.edf --seconds 660 > runs/dense-smoke/replay.csv
```

## Cloud pilot

See the [AWS setup and submission guide](infra/README.md) and [local versus AWS verification](AWS_PILOT.md).

## Expanded Sleep-EDF study

The [study protocol, launch record and monitoring instructions](EDF78.md) cover 78 participants, 153 nights, ten folds, five training seeds and 600 fits. The original pilot is separate.
