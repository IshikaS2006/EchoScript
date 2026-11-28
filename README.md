# EchoScript

Hindi conversational speech-to-text: fine-tuning Whisper-small on real Hindi conversations, measuring it against the pretrained model, and cleaning up the output.

Work in progress. It started as a take-home assignment from Josh Talks (AI Researcher Intern, Speech & Audio), and this repo holds my own code and write-ups for it. It is not affiliated with or endorsed by Josh Talks.

## Status

| Part | Status |
|---|---|
| Q1a: data checks and preprocessing | Done |
| Q1b/c: baseline and fine-tuned Whisper-small, WER on FLEURS Hindi | Fine-tune and evaluation done: 0.81 (pretrained) to 0.37 (fine-tuned) WER on FLEURS Hindi. Baseline audit in progress |
| Q2: number normalization, `[EN]` tagging | Raw pretrained outputs generated for our clips; cleanup not started |
| Q3: spelling validation of the unique-word list | Not started |
| Q4: lattice-based WER | Not started |
| FastAPI + Streamlit demo (own extra, not in the assignment) | Not started |

## Results so far

Whisper-small on the FLEURS Hindi test set (418 utterances). Same text normalization on reference and output, greedy decoding, fp16.

| Model | WER (main setting) | WER (no normalization) |
|---|---|---|
| Pretrained | 0.8096 | 0.8603 |
| Fine-tuned (full fine-tune on 5,041 clips) | 0.372 | 0.4544 |

On our own validation clips (618), the pretrained model scores 1.8873 (93 clips with runaway repetition) and the fine-tuned model 0.3823 (3 clips).

The assignment sheet lists 0.83 for the pretrained model; how that was computed is unknown to me. A check that the pretrained number does not depend on library versions or generation settings is in progress (`notebooks/07_audit_baseline.ipynb`). Settings, files and decisions are in `results/RESULTS.md`.

## Data 

Audio and speaker metadata are not in this repo (size, and the metadata describes individual speakers). Transcripts, the manifest and the CSVs used in the write-ups are included. The audio comes from the dataset provided with the assignment.

## Preprocessing (`scripts/preprocess.py`)

Raw recordings become 16 kHz mono clips plus a manifest.

| Step | Why |
|---|---|
| Group recordings that share a folder or a speaker (50 groups) | Prevents the same voice or conversation appearing in both train and validation |
| Resample 44.1 kHz to 16 kHz, cut into segments using transcript timestamps | Whisper expects 16 kHz audio and the labels are per segment |
| Drop 198 segments whose label is the placeholder `REDACTED` (0.43 h) | The audio is real speech, so the label would teach the wrong text |
| Unicode NFC, `_` and `-` to space, strip `, . । ! :` | Whisper never outputs `_`; inconsistent punctuation would count as word errors |
| Leave spellings, digits and word boundaries unchanged | Changing them would mean inventing labels |
| Split by group, seed 42, 5 of 50 groups to validation | No speaker overlap between splits |

Result: 5,659 clips, 11.68 h. Train 5,041 clips (10.27 h, 92 speakers, 45 groups), validation 618 clips (1.42 h, 10 speakers, 5 groups).

## Key decisions

| Decision | Choice |
|---|---|
| Method | Full fine-tune of Whisper-small (LoRA not tested) |
| Epoch kept | 2 of 4, lowest validation loss; FLEURS never used to choose |
| Reported baseline | Pretrained 0.8096 on FLEURS Hindi, reproduced exactly in a second session |
| Data | 102 recordings, 5,659 clips (11.68 h), group-based split |

Full log with reasons and revisit conditions: `results/RESULTS.md`.

## Fine-tuning

Full fine-tune of `openai/whisper-small` on the 5,041 training clips (cleaned text), learning rate 1e-5, batch 16, fp16, 4 epochs, seed 42, on a Kaggle T4 (about 54 minutes). The epoch with the lowest validation loss (epoch 2) was kept. FLEURS was not used for any choice.

## Reproduce

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
# place your licensed copy of the dataset under data/ (audios/, transcripts/, NewData.csv)
python scripts/preprocess.py            # skips if data_clean/manifest.csv exists
python scripts/preprocess.py --force    # rebuild
```

## Layout

```
notebooks/   01 data checks, 05 local analysis; 02-04 and 07 baseline runs and audit (Kaggle); 06 fine-tuning and evaluation (Kaggle). Outputs stripped; numbers are kept in results/RESULTS.md
scripts/     download, URL rewrite, preprocessing
docs/        write-ups
results/     RESULTS.md and prediction CSVs
```

## Known limitations

- 2 of 104 recordings are missing (bucket locked). The download scripts name files by `user_id`, which collides when a speaker has two recordings; this is what lost those 2 files originally and is not fixed.
- About 2% of clips (114 clips, 0.26 h) have long silent padding around a short utterance. Listening to samples confirmed the labels are correct, so they were kept.
- Some digits remain in 8 labels, and label spellings are inconsistent (e.g. हाँ / हां). Both are left as they are.
- CSV `duration` values differ from the real audio length by up to about 134 s and are not used.
- Notebooks 02-04 did not record library versions, so the pretrained baseline is being re-checked (notebook 07).
- Validation has only 5 groups, so the validation loss used to pick the epoch is a noisy guide.