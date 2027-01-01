# Expanded Sleep-EDF study

The primary question is how much frozen SleepGPT weights change held-out subject macro-F1 relative to a frozen randomly initialized copy of the same encoder. The second comparison uses spectral features. These are downstream training experiments. The backbone is never updated.

## Protocol

- Use all 153 Sleep Cassette nights from 78 participants in [Sleep-EDF Expanded 1.0.0](https://physionet.org/content/sleep-edfx/1.0.0/). The 306 EDF files are pinned in cassette.sha256. Raw recordings stay in ephemeral worker storage. See README.md for attribution and preprocessing.
- Shuffle sorted participant IDs with NumPy's default generator seeded with 20270101 and divide into ten groups. Fold i uses group i for testing and the next group cyclically for validation. All remaining subjects train the model. Both nights of any participant stay together. No context crosses a recording boundary.
- Run seeds 42, 123, 456, 789 and 1024 for each fold, representation and head. The random backbone is drawn once with seed 8678. The five seeds vary downstream initialization and minibatch order. The 600 downstream fits use the pilot's 15 epochs, 32 blocks per batch and 600 seconds of context including the current 30-second window. Predict at 30-second intervals. Fit normalization using only training subjects. Validation chooses the checkpoint and temperature. No held-out labels tune the training schedule.
- Use the small causal transformer for the primary contrast. The other heads are a linear probe, a GRU and an independent transformer control. Neural features are frozen 1,536-dimensional pooled embeddings. The spectral input has 18 features, so that comparison also changes the projection parameter count.
- Compute each person's five-class macro-F1 after combining their test nights. As in the pilot, undefined class F1 counts as zero. Average each person's scores over the five seeds before computing paired differences. Average subjects equally. Resample people with replacement 10,000 times and report the 2.5th and 97.5th percentiles of the paired mean. Intervals describe subject variability conditional on the fitted models. Overlapping training folds and uncertainty in training samples are not modeled.
- Report both the full cohort and a sensitivity analysis excluding SC400–405 from the summary. These six pilot participants can still appear in training and validation. The remaining 72 do not form an independent external dataset. Pretraining overlap is unresolved. The study says nothing about second-level timing or transition forecasts.

## Operations

Use the sleep-decoder AWS profile in us-east-1. From the project root run

```bash
AWS_PROFILE=sleep-decoder python infra/study_status.py
AWS_PROFILE=sleep-decoder python infra/study_status.py --download
```

The first command lists job states and completed cache and model counts, then saves the final summary when present. The second also downloads per-fit JSON including stage scores, confusion matrices, probability metrics, input hashes and the validation history. The local ledger is runs/edf78/jobs.jsonl. The bucket prefix is runs/edf78-v1/. The report job requires complete results. Incomplete runs never produce a partial confidence interval.

The study uses the pilot Fargate Spot queue with four vCPUs total, two per job, 8 GiB RAM, and an hour per attempt. The new images reuse the pilot CPU image layers. Each cache is written before its checksum record. A job writes its training checkpoint before its JSON result. Downstream jobs read verified cache files through the project job role. Use a new prefix and update the corresponding IAM scope before changing the protocol. Running the same index again writes to the same result keys.

The study worker maps a training index to model, seed and fold using study_train.spec. The first 50 indices use the causal transformer. Index 0 uses seed 42 and fold 0. Neural extraction indices follow the sorted recording manifest. An array with offset 1 continues after the corresponding benchmark at index 0. AWS Batch dependencies gate training and final aggregation. If an array fails, inspect the child exit reason and missing keys before resubmitting. A failed parent also fails its dependent jobs.

## Launch record · 1 January 2027

All 306 source files passed verification. The audit covered 416,424 complete 30-second epochs. Of these, 414,961 were scored and 1,463 were masked. Scored counts were 285,433 Wake, 21,522 N1, 69,132 N2, 13,039 N3 and 25,835 REM. The [fold manifest](infra/edf78-folds.json) matches the cloud audit.

The benchmark tasks are included in the totals. Spectral index 0 trained on fold 0 with seed 42 in 275 seconds. The one-night extraction check used SC4001. Random and pretrained inference took 513 and 507 seconds, respectively. Labels matched the original pilot. The maximum absolute difference from the local embeddings was below 0.000003. These checks do not measure the expanded study's pretraining effect.

| Stage | Jobs | AWS Batch ID |
|---|---:|---|
| Recording audit and spectral extraction | 1 | f47e1e6f-200f-4ca1-bb50-11c85168b69c |
| Checkpoint staging | 1 | a3918324-3e32-4f1a-9949-7b666cd8b7d0 |
| Neural extraction benchmark | 1 | 19112a08-d9c2-4be1-96b4-10a10a7ccbce |
| Spectral training benchmark | 1 | d5f2e5ea-5dbe-4f24-b1a6-e591a702b92c |
| Remaining spectral fits | 199 | 4368afbf-f64e-4a51-bdc9-f3d0b275fbf3 |
| Remaining neural extraction | 152 | 2b0c4190-d895-4bb2-ac5c-76154db670c8 |
| Random control fits | 200 | 0193f4ab-e1d7-4a92-996a-565d797ce0ee |
| Pretrained fits | 200 | 5679dba6-e588-42cd-85eb-1fb53fd1080c |
| Paired report | 1 | adc90979-88c4-40b4-afd0-820bef57005d |

The AWS Batch job definition is sleep-decoder-edf78. Revision 1 handled the recording audit, checkpoint and extraction benchmark. Revision 2 handles the remaining stages. Both use the private sleep-decoder ECR repository. The immutable image tags are edf78-extract-v1 and edf78-study-v1. Results stay under the study prefix even after Batch job metadata expires.
