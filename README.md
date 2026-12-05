# Predicting Stock Direction on Earnings Days with Multi-modal Deep Learning

[![arXiv](https://img.shields.io/badge/arXiv-2605.25894-b31b1b.svg)](https://arxiv.org/abs/2605.25894)

Predicts whether a stock moves **UP**, **DOWN** or stays **NEUTRAL** on its earnings-announcement day. The input is 30 days of firm fundamentals, price dynamics and FinBERT news sentiment. An LSTM and a Transformer encoder are compared with a logistic-regression baseline, each with and without the sentiment features.

```mermaid
flowchart LR
    N[Financial news] --> S[FinBERT<br/>daily sentiment]
    F[Firm fundamentals] --> R[15 metrics and ratios]
    P[Daily prices] --> M[Adj. close,<br/>3- and 6-day MA]
    S --> W[30-day window<br/>30 × 21 features]
    R --> W
    M --> W
    W --> L[LSTM]
    W --> T[Transformer encoder]
    W --> B[Logistic regression]
    L --> Y[UP / DOWN / NEUTRAL<br/>on announcement day]
    T --> Y
    B --> Y
```

## Context

Course project for **Deep Learning** at **ETH Zurich**, autumn semester 2025 (HS2025). This is team work with [Nathan Soldati](https://github.com/nsoldati) and [Manuel Noseda](https://github.com/ManuelNoseda99). The report is available as an arXiv preprint, [arXiv:2605.25894](https://arxiv.org/abs/2605.25894), with a copy in [`docs/report.pdf`](docs/report.pdf). The project was first developed on [ETH GitLab](https://gitlab.ethz.ch/nsoldati/dl-project).

**My focus:** I ran the experiments behind the report's results. I trained and evaluated the LSTM, Transformer and logistic-regression models with and without sentiment, ran the sentiment ablation, and produced the results table and confusion matrices. I also wrote the exploratory model scripts in `experiments/`.

The team wrote all the code from scratch; there was no starter code. It uses PyTorch and scikit-learn, plus the pretrained [FinBERT](https://huggingface.co/ProsusAI/finbert) model for sentiment. Raw data collection relied on the data providers' own access tooling.

A later follow-up by Manuel Noseda extends the evaluation with more baselines, multi-seed runs and significance tests. It lives on the [`revision-round1`](../../tree/revision-round1) branch.

## What it does

1. **Builds a multi-modal dataset** for the top 500 U.S. companies by market capitalisation over a ten-month window. It combines quarterly and annual fundamentals, daily prices and financial news articles.
2. **Scores news with FinBERT.** Every article gets a positive/negative/neutral probability distribution, and articles from the same firm and day are averaged into one daily sentiment vector.
3. **Labels each earnings announcement** by the price return around it: UP if the return is at least +3%, DOWN if it is at most −3%, NEUTRAL otherwise.
4. **Trains three classifiers** on the 30 days before each announcement and evaluates them on later announcements.

## Technical highlights

- **Multi-modal sequence input.** Each day is a 21-dimensional vector:
  - 15 fundamentals (net margin, ROE, debt-to-equity, operating cash flow, …)
  - 3 market features (adjusted close and its 3- and 6-day moving averages)
  - 3 FinBERT sentiment probabilities

  Gaps are forward-filled over weekends and holidays, and features are z-scored.
- **Two temporal architectures.**
  - **LSTM:** 2 layers, hidden size 64, dropout 0.5.
  - **Transformer encoder:** 2 layers, 4 attention heads, feed-forward size 256, sinusoidal positional encoding.

  Both are kept compact to suit the limited data. The baseline is a logistic regression on the flattened 30 × 21 window.
- **Class imbalance.** About two thirds of the announcements are NEUTRAL. The neural models use a weighted cross-entropy loss, and the baseline uses balanced class weights.
- **Decision-oriented evaluation.** Besides accuracy and macro-F1, a custom cost metric charges 3 for an UP↔DOWN swap and 1 for any other error. Mistaking a rise for a fall is far more costly than missing a move.
- **Chronological split.** Training uses earlier announcements and testing later ones. The scaler is fit on the training events only.
- **Sentiment ablation.** Every model is trained twice, with and without the 3 sentiment features, to measure what the news adds.

## Getting started

Tested with Python 3.12.

```bash
git clone https://github.com/Marc0-Pol0/earnings-day-direction-prediction.git
cd earnings-day-direction-prediction
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Data:** the dataset comes from licensed providers and is not included. [`data/README.md`](data/README.md) lists the two files the code expects in `data/trainable/`.

With the data in place:

```bash
python src/models/train.py --model attention               # Transformer, all features
python src/models/train.py --model lstm --no-sentiment     # LSTM without sentiment
python src/models/train.py --model logreg --retrain        # retrain instead of loading the checkpoint
```

Without `--retrain`, the script evaluates the trained checkpoints in `networks/`, which reproduces the results table below exactly. Each run appends a line to `results/results.csv` and saves a confusion matrix to `results/`. The script runs on CUDA, Apple MPS or CPU. On the ETH student cluster, submit a run with `sbatch scripts/train_slurm.sh --model lstm`.

## Results

These results are on the held-out test set of 152 later announcements, from Table 1 of the report ([arXiv:2605.25894](https://arxiv.org/abs/2605.25894)).

| Model | Sentiment | Accuracy | Macro-F1 | Precision (UP) | Precision (DOWN) | Custom cost ↓ |
|---|:---:|---:|---:|---:|---:|---:|
| Logistic regression | ✓ | 38.8% | 0.367 | 0.354 | 0.242 | 1.020 |
| LSTM | ✓ | **44.1%** | 0.325 | **0.556** | **0.353** | **0.651** |
| Transformer | ✓ | 43.4% | **0.390** | 0.432 | 0.296 | 0.803 |
| Logistic regression | ✗ | 37.5% | 0.370 | 0.339 | 0.240 | 1.138 |
| LSTM | ✗ | 38.8% | 0.292 | 0.000 | 0.274 | 0.914 |
| Transformer | ✗ | 39.5% | 0.359 | 0.385 | 0.261 | 0.921 |

<table>
  <tr>
    <td><img src="results/cm_logreg.png" alt="Logistic regression confusion matrix" width="270"></td>
    <td><img src="results/cm_lstm.png" alt="LSTM confusion matrix" width="270"></td>
    <td><img src="results/cm_attention.png" alt="Transformer confusion matrix" width="270"></td>
  </tr>
  <tr>
    <td align="center">Logistic regression</td>
    <td align="center">LSTM</td>
    <td align="center">Transformer</td>
  </tr>
</table>

- **The Transformer is the most sensitive model.** It has the best macro-F1 (0.390) and catches more UP and DOWN moves than the LSTM.
- **The LSTM controls risk best.** It mostly predicts NEUTRAL, which gives it the lowest custom cost (0.651) and the highest precision on both UP and DOWN calls.
- **The baseline makes many costly errors.** Logistic regression often confuses UP and DOWN, so it has the highest cost of the three.
- **News sentiment helps.** Removing the sentiment features raises the custom cost for all three models. It also lowers macro-F1 for the LSTM (0.325 → 0.292) and the Transformer (0.390 → 0.359).

The confusion matrices without sentiment are in [`results/`](results/).

## Repository structure

```
├── dataset_generation/   # raw data collection (fundamentals, prices, news); needs provider access
├── data/                 # not distributed, see data/README.md
├── src/
│   ├── data/             # preprocessing, FinBERT sentiment scoring, merging into daily features
│   └── models/
│       ├── dataloaders.py   # 30-day windows, labels, chronological split, scaling
│       ├── model.py         # LSTM and Transformer encoder
│       └── train.py         # training, evaluation, metrics, confusion matrices
├── networks/             # trained checkpoints used for the results above
├── results/              # results.csv and confusion matrices
├── experiments/          # exploratory scripts (event table, MLP, LSTM/Transformer variants)
├── scripts/              # Slurm job script for the ETH student cluster
└── docs/report.pdf       # course report
```
