# Sleep-EDF pilot

Each of six participants contributes one test night and has equal weight. Each fold uses four other people for training and one for validation. All models use 30-second spectral features.

| Model | Macro-F1 | Accuracy | NLL | Scaled NLL | Brier | Scaled Brier | ECE | Scaled ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 0.638 | 0.873 | 0.375 | 0.391 | 0.179 | 0.180 | 0.032 | 0.031 |
| gru | 0.745 | 0.920 | 0.231 | 0.238 | 0.117 | 0.118 | 0.022 | 0.029 |
| independent | 0.708 | 0.922 | 0.213 | 0.214 | 0.111 | 0.111 | 0.024 | 0.020 |
| small | 0.730 | 0.918 | 0.242 | 0.235 | 0.122 | 0.120 | 0.034 | 0.032 |

## Macro-F1 by held-out subject

| Subject | Scored epochs | Wake fraction | linear | gru | independent | small |
|---|---:|---:|---:|---:|---:|---:|
| SC400 | 2650 | 75.4% | 0.673 | 0.784 | 0.734 | 0.807 |
| SC401 | 2802 | 66.2% | 0.760 | 0.839 | 0.795 | 0.835 |
| SC402 | 2804 | 68.0% | 0.703 | 0.685 | 0.781 | 0.791 |
| SC403 | 2820 | 71.2% | 0.538 | 0.615 | 0.529 | 0.382 |
| SC404 | 2569 | 59.7% | 0.733 | 0.705 | 0.749 | 0.766 |
| SC405 | 2722 | 83.0% | 0.421 | 0.844 | 0.661 | 0.799 |

## Mean F1 by stage

| Model | W | N1 | N2 | N3 | REM |
|---|---:|---:|---:|---:|---:|
| linear | 0.953 | 0.287 | 0.848 | 0.557 | 0.544 |
| gru | 0.984 | 0.413 | 0.879 | 0.810 | 0.642 |
| independent | 0.977 | 0.283 | 0.886 | 0.789 | 0.605 |
| small | 0.972 | 0.419 | 0.848 | 0.727 | 0.685 |

The independent control uses the small transformer's architecture with each token processed alone. Scaled metrics use a validation-fitted temperature. This pilot uses one seed and overlapping training sets. It does not establish population performance, pretraining benefits or second-level timing accuracy.
