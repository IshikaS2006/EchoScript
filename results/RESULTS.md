# Results log

Rule: every number below names the file and notebook that produced it. Nothing is added without a saved output.
Fill in the `date` and `versions` fields when you commit.

## 1. Pretrained Whisper-small, FLEURS Hindi test (418 utterances)

| Setting | WER | Note |
|---|---|---|
| A: no normalization, `raw_transcription` vs raw model output | 0.8603 | punctuation counts as errors |
| **B: `eval_norm` on both, `transcription` reference** | **0.8096** | **our main setting** |
| C: `eval_norm` on both, `raw_transcription` reference | 0.8100 | same as B within 0.0004 |
| Josh's table value | 0.83 | from the assignment sheet, method unknown |

- File: `results/predictions/fleurs_baseline_predictions.csv`
- Notebook: `notebooks/03_baseline_full.ipynb`
- Decode time on a T4: 2.8 min
- date: ____

## 2. Pretrained Whisper-small, our validation clips (618)

| Measure | Value |
|---|---|
| WER (`eval_norm`, token cap) | 1.8873 |
| Clips with runaway output (more than 3x reference words + 5) | 93 of 618 |
| Decode time on a T4 | 4.4 min |

- WER above 1 is possible: inserted words count as errors.
- File: `results/predictions/val_baseline_predictions.csv`
- Notebook: `notebooks/03_baseline_full.ipynb`
- date: 15/11/2026

## 3. Pretrained Whisper-small, our training clips (5,041): 

| Measure | Value |
|---|---|
| WER | 1.7574 |
| Runaway clips | 613 of 5,041 |
| Decode time | 25.8 min |

- File: `results/predictions/train_baseline_predictions.csv`
- Used for Q2 (raw ASR output paired with the human reference)

## 4. Fine-tuned Whisper-small (full fine-tune, notebook 06)

| Measure | Value |
|---|---|
| FLEURS A / B (main) / C | 0.4544 / 0.372 / 0.375 |
| Val WER (capped) | 0.3823 |
| Runaway val clips | 3 of 618 |
| Validation loss by epoch | 0.3690, 0.3337 (best), 0.3366, 0.3478 |
| Train time, peak memory | 53.6 min, 7.4 GB (T4) |

Files: `results/predictions/finetuned_fleurs_predictions.csv`, `finetuned_val_predictions.csv`, `results/training_log.csv`, `results/run_config.json`.
Versions: python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2, datasets 3.6.0, jiwer 4.0.0.

## 5. Baseline audit (notebook 07)

Pretrained Whisper-small run under two generation setups in one session (python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2, datasets 3.6.0, jiwer 4.0.0).

| Setup | FLEURS A | FLEURS B | FLEURS C | Val WER | Val runaway |
|---|---|---|---|---|---|
| Default generation config (as notebook 03) | 0.8603 | 0.8096 | 0.81 | 1.8873 | 93 |
| Config edits from the fine-tune notebook | 0.8603 | 0.8096 | 0.81 | 1.8873 | 93 |

Both match the earlier notebook 03/04 numbers exactly. The baseline does not depend on library versions or on those generation settings.

## 6. Number fix (notebook 10)

| Version | 65 utterances with numbers | 353 others | All 418 |
|---|---|---|---|
| Before | 0.4508 | 0.3564 | 0.3720 |
| **A: convert every number (Josh's spec, our main version)** | **0.4302** | **0.3593** | **0.3710** |
| B: convert only numbers of 10 or more | 0.4319 | 0.3568 | 0.3691 |

## Josh's table (Q1c) draft

| Model | Hindi |
|---|---|
| Whisper Small (Pretrained) | 0.81 (ours, setting B); Josh's sheet says 0.83 |
| FT Whisper Small (yours) | 0.37 (ours, setting B). |

## Exact settings behind the numbers

- Model: `openai/whisper-small`, fp16, batch size 16, greedy decoding, `language="hi"`, `task="transcribe"`
- Normalizer `eval_norm` (applied to both reference and model output): Unicode NFC, `_` to space, strip `, . । ॥ ! ? : ; - " ' “ ” ‘ ’ ( )`, collapse whitespace, lowercase
- WER: `jiwer`, corpus level; rows with an empty reference are excluded
- Token cap (our clips only, not FLEURS): `max(10, 1.5 x 20.4 x duration + 5)` tokens, never above 440. 20.4 is the 99th percentile of reference tokens per second over clips of at least 1 s. The 1.5 and the percentile are my choices, not a standard.
- Versions (fill from the Kaggle session): python ____, torch ____, transformers ____, jiwer ____, datasets ____ (installed as `datasets<4` in notebook 03)

## Decision log

| Decision | Choice | Reason | Revisit if |
|---|---|---|---|
| Which recordings | all 102 available (12.1 h transcribed) | 2 of 104 unavailable (bucket 403); Josh's "~10 h" is approximate | Josh specifies a subset |
| `REDACTED` segments | dropped (198, 0.43 h) | label is a placeholder, audio is real speech | never |
| Train/val split | by group (folder + speaker), seed 42, 5 of 50 groups | no speaker or conversation in both splits | val too noisy to monitor training |
| Long-silence clips (114, 2.0%) | kept | labels correct (checked by listening) | fine-tuned model invents words on silence |
| Clips under 0.3 s (21) | kept for now, not inspected | tiny share | error analysis points at them |
| Baseline number to report | setting B | most defensible normalization | we learn how Josh computed 0.83 |
| Decoding | greedy for every model | fair comparison, fast | beam search tested for both models |
| Fine-tune method | full fine-tune of `openai/whisper-small` | my default pick; fits one T4 (7.4 GB peak); LoRA not tested | error analysis suggests overfitting to conversational speech, or time allows a LoRA comparison |
| Training settings | lr 1e-5, batch 16, 4 epochs, 100 warmup steps, fp16, gradient checkpointing, seed 42 | common starting values for Whisper-small, not tuned | results look unstable or overfit |
| Checkpoint choice | lowest validation loss: epoch 2 (loss by epoch 0.3690, 0.3337, 0.3366, 0.3478) | FLEURS was not used for any choice | validation has only 5 groups and the gaps are tiny |
| GPU setup | Kaggle, one T4 (`CUDA_VISIBLE_DEVICES=0`) | batch size is exactly as set | none |
| Baseline to report | pretrained 0.8096 (setting B); reproduced exactly in a second session with both generation setups | audit in notebook 07 | Josh's 0.83 turns out to use a different protocol worth matching |

## Observations (sample-based, not yet counted)

- On FLEURS the pretrained model often hears the right word but spells it phonetically wrong (from 5 printed examples of the first 20 utterances).
- On very short filler clips ('हम्म', 'ब्लैंक', 'हेलो', 1 to 1.4 s) it repeats a word like 'अगर' until the token cap. Seen in 93 of 618 val clips, even with the cap.

## Open items

- Full fine-tune vs LoRA; Kaggle vs Colab for the training run
- How Josh obtained 0.83
- Q2, Q3, Q4

## Limitations

See the README. Keep the two lists identical.