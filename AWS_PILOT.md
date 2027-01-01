# AWS Batch pilot verification

All 72 subject/model macro-F1 values matched the local pilot when using the first three jobs below. The spectral run used native CPU settings. The random and SleepGPT reruns constrained PyTorch, MKL and oneDNN to AVX2. The initial neural-feature runs are retained below for comparison. The two transformer heads matched under both settings. The linear and GRU results showed sensitivity to the CPU math settings. This verifies downstream training from cached features. The frozen backbone ran locally.

Image digest: `sha256:724689707a197c40a48d661d3af09ab9757e32a33fc48f793515c4562d7cb1f8`.

All jobs used the same verified local input caches and the same CPU image. Each row compares six held-out subjects. The last column reports the largest absolute difference for a single subject. Scores are macro-F1.

## spectral · 9e055eb5-375e-4940-8e23-1237497a834e

| Model | Local | AWS | Exact matches | Max difference |
|---|---:|---:|---:|---:|
| small | 0.7301 | 0.7301 | 6/6 | 0.000000 |
| independent | 0.7083 | 0.7083 | 6/6 | 0.000000 |
| linear | 0.6379 | 0.6379 | 6/6 | 0.000000 |
| gru | 0.7455 | 0.7455 | 6/6 | 0.000000 |

## random · ddfd4f40-5e41-4e21-9e7f-733ceed8fc2d

| Model | Local | AWS | Exact matches | Max difference |
|---|---:|---:|---:|---:|
| small | 0.6853 | 0.6853 | 6/6 | 0.000000 |
| independent | 0.6560 | 0.6560 | 6/6 | 0.000000 |
| linear | 0.5816 | 0.5816 | 6/6 | 0.000000 |
| gru | 0.7124 | 0.7124 | 6/6 | 0.000000 |

## sleepgpt · 4398ffa6-e28f-43ba-a0d7-d97fab063315

| Model | Local | AWS | Exact matches | Max difference |
|---|---:|---:|---:|---:|
| small | 0.7414 | 0.7414 | 6/6 | 0.000000 |
| independent | 0.7576 | 0.7576 | 6/6 | 0.000000 |
| linear | 0.7091 | 0.7091 | 6/6 | 0.000000 |
| gru | 0.7520 | 0.7520 | 6/6 | 0.000000 |

---

# Initial neural-feature runs with native settings

## random · f2ec485e-b2bc-474a-8282-f999044edea2

| Model | Local | AWS | Exact matches | Max difference |
|---|---:|---:|---:|---:|
| small | 0.6853 | 0.6853 | 6/6 | 0.000000 |
| independent | 0.6560 | 0.6560 | 6/6 | 0.000000 |
| linear | 0.5816 | 0.5475 | 1/6 | 0.107515 |
| gru | 0.7124 | 0.7469 | 0/6 | 0.062536 |

## sleepgpt · d8e694b7-fad0-4e9b-bed7-9cfd2e2e0d28

| Model | Local | AWS | Exact matches | Max difference |
|---|---:|---:|---:|---:|
| small | 0.7414 | 0.7414 | 6/6 | 0.000000 |
| independent | 0.7576 | 0.7576 | 6/6 | 0.000000 |
| linear | 0.7091 | 0.6902 | 1/6 | 0.102334 |
| gru | 0.7520 | 0.7626 | 1/6 | 0.032741 |

