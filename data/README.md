# Data

The dataset is not distributed in this repository: it is derived from licensed
sources (FactSet fundamentals, EOD Historical Data prices and a commercial news
feed) that do not allow redistribution.

The training code (`src/models/`) expects two pickled files in `data/trainable/`:

| File | Content |
|------|---------|
| `final_data_500.pkl` | `dict[ticker -> DataFrame]`: daily features per firm (15 fundamentals, adjusted close with 3- and 6-day moving averages, 3 FinBERT sentiment probabilities) |
| `earning_dates_500.pkl` | `dict[ticker -> DataFrame]`: earnings-announcement dates per firm |

They are produced from the raw dataset by `dataset_generation/` (raw data
collection, requires access to the data providers) and `src/data/`
(preprocessing, FinBERT sentiment and merging).
