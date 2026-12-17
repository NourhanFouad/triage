# triage | فرز — bilingual intent classification for support and voice-assistant text

Classifies a short message into one of 60 intents, and into one of 18 domains,
across English and Arabic. Built on **MASSIVE 1.1** (Amazon, CC BY 4.0), using the
dataset's own train/dev/test partitions.

| head | classes | test accuracy | test macro-F1 | majority baseline |
|---|---|---|---|---|
| intent | 60 | **0.773** | **0.702** | 0.070 accuracy, 0.002 F1 |
| scenario | 18 | **0.850** | **0.837** | 0.135 accuracy, 0.013 F1 |

By language, intent head: English macro-F1 0.735, Arabic 0.664.
Trained on 23,028 messages, chosen on 4,066 dev messages, scored once on 5,948
test messages.

## How it works

- **Features:** TF-IDF over word unigrams and bigrams plus character 3-5 grams,
  fitted on the training partition only, with digit runs masked (`<num>`) so a
  time or a date cannot become a shortcut.
- **Model:** softmax regression trained with mini-batch SGD in plain numpy and
  scipy sparse matrices. No framework, so the whole training loop is readable in
  `triage/linear.py`.
- **Baseline:** the majority class, which is what a model has to beat before any
  claim about learning anything.
- **Settings:** 12 epochs at learning rate 8 with 15% decay was the best point on
  dev; beyond that dev stopped improving. The test partition was scored once,
  after that choice.

## Honest read

- **0.70 macro-F1 on 60 classes** is a real result for a linear model on TF-IDF,
  and it is well below what a fine-tuned multilingual transformer gets on this
  dataset (published baselines are around 0.9 accuracy). The gap is the price of
  a model that trains in about a minute on a CPU with no framework.
- **Arabic is weaker than English**: 0.664 against 0.735 macro-F1, with the same
  features and the same number of training messages per language. Character
  n-grams help, but Arabic morphology still costs about seven points.
- **The tail is the weak spot.** Intents with a handful of test examples score
  near zero (`music_dislikeness` 8 examples, `music_settings` 12, `iot_hue_lighton`
  6). Classes with no test support at all are excluded from the macro average
  rather than counted as zero.
- **No urgency head.** The earlier version of this project had one, on synthetic
  messages; MASSIVE carries no urgency labels, so a real urgency classifier needs
  data this project does not have. It was dropped rather than faked.
- **Test partition looked at once.** Dev chose the model and the epochs; the test
  numbers above are a single pass.

## Data

MASSIVE 1.1: `data/en-US.jsonl` and `data/ar-SA.jsonl`, published by Amazon under
CC BY 4.0 (`data/MASSIVE-LICENSE`, `data/MASSIVE-NOTICE.md`). Download:
`https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz`.
The two locale files are committed so the repo runs offline.

## Run it

```
pip install numpy scipy pytest
python3 -c "from triage.evaluate import block; block('intent', 12); block('scenario', 6)"   # ~2 minutes, caches predictions
python3 -m triage.evaluate                                                                  # prints the table, writes results.json
python3 -m pytest -q                                                                        # 9 tests
```

## Layout

- `triage/massive.py` — loading the JSONL partitions, digit masking, label sets.
- `triage/features.py` — sparse TF-IDF over word and character n-grams, fit on train only.
- `triage/linear.py` — softmax regression (SGD, L2) and the majority-class baseline.
- `triage/evaluate.py` — dev selection, one test pass, macro-F1 per label, per-language split.
- `tests/test_triage.py` — masking, vocabulary isolation, row normalisation, a separable-problem learning check, metric maths, partition alignment.
