# Frozen SleepGPT on Sleep-EDF

Each row in the first table averages six held-out subjects equally. The same 30-second windows and splits are used throughout. The random control freezes a newly initialized copy of the encoder.

## Mean macro-F1 by temporal model

| Head | Spectral | Random | SleepGPT | Δ vs random | Δ vs spectral |
|---|---:|---:|---:|---:|---:|
| linear | 0.6379 | 0.5816 | 0.7091 | +0.1275 | +0.0712 |
| gru | 0.7455 | 0.7124 | 0.7520 | +0.0396 | +0.0066 |
| independent | 0.7083 | 0.6560 | 0.7576 | +0.1016 | +0.0493 |
| small | 0.7301 | 0.6853 | 0.7414 | +0.0560 | +0.0113 |

## Causal transformer by participant

| Subject | Spectral | Random | SleepGPT | Δ vs random | Δ vs spectral |
|---|---:|---:|---:|---:|---:|
| SC400 | 0.8067 | 0.7329 | 0.8100 | +0.0771 | +0.0033 |
| SC401 | 0.8351 | 0.7138 | 0.7829 | +0.0692 | -0.0521 |
| SC402 | 0.7913 | 0.7530 | 0.7475 | -0.0054 | -0.0437 |
| SC403 | 0.3818 | 0.5022 | 0.6793 | +0.1771 | +0.2975 |
| SC404 | 0.7663 | 0.6678 | 0.7258 | +0.0580 | -0.0405 |
| SC405 | 0.7994 | 0.7424 | 0.7027 | -0.0397 | -0.0968 |

SleepGPT beat random weights on 4 of six subjects and spectral features on 2 of six. The largest gain over spectral features occurred on SC403. Excluding that subject as a post-hoc sensitivity check changes the mean difference to -0.0460. The primary estimate includes all six.

## Causal transformer by stage

| Representation | W | N1 | N2 | N3 | REM |
|---|---:|---:|---:|---:|---:|
| spectral | 0.9723 | 0.4187 | 0.8476 | 0.7272 | 0.6847 |
| random | 0.9699 | 0.4020 | 0.8584 | 0.6165 | 0.5799 |
| sleepgpt | 0.9813 | 0.3699 | 0.8719 | 0.8165 | 0.6672 |

## Causal transformer probability scores

| Representation | Accuracy | NLL | Scaled NLL | Brier | Scaled Brier | ECE | Scaled ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| spectral | 0.9182 | 0.2422 | 0.2352 | 0.1219 | 0.1200 | 0.0338 | 0.0321 |
| random | 0.9018 | 0.3234 | 0.3030 | 0.1454 | 0.1424 | 0.0350 | 0.0323 |
| sleepgpt | 0.9186 | 0.2343 | 0.2281 | 0.1183 | 0.1163 | 0.0297 | 0.0260 |

Lower NLL, Brier and ECE are better. Scaled scores use a temperature fitted on each fold's single validation subject. The independent head processes each window alone. The small head is the causal transformer.

The paired random comparison measures the benefit of these frozen weights under this pooling and training protocol. Changing from spectral to neural features also changes input width and head size. One encoder initialization, one training seed and six participants with overlapping training folds make this exploratory. Pretraining overlap has not been ruled out at recording level. No sub-epoch timing or forecasting is tested.
