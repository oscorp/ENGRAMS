# ENGRAMS: sequence memory

[Русская версия](README.ru.md)

> ## 🤝 Why we are opening this work
>
> **The goal of publishing it is to build a community: a group of people who are interested in this work and would like to join the project.** The code, the results and the open questions are published so that they can be checked, developed and explored together. If you are interested, write in the discussion group [t.me/sequence_memory](https://t.me/sequence_memory) or open an issue in this repository. The series is published in the channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion happens in the group @sequence_memory linked to it. This keeps the parts of the series in order in the channel instead of mixed with questions and comments.

ENGRAMS is a language model built from corpus statistics instead of backpropagation. It counts how often words occur at each distance from each other, normalizes those counts at the candidate (which turns them into pointwise mutual information), and predicts the next word with a geometric mean of the context rows, plus recall from a memory of text windows. Every row and column of every matrix is a word, so every step of a prediction can be read and traced back to the corpus.

Champion on lemmas of Russian Wikipedia (about 1.1 billion objects, vocabulary of 100,005), top-1 accuracy on 300 tasks:

| method | leak | gen |
|---|---:|---:|
| recall by n-gram voting | 94.00 | 33.67 |
| composition over window memory, β = 32 | 92.00 | 26.00 |
| switching by match depth | 98.67* | — |

\* measured on 150 report tasks of a non-strict dump: +10/−0 against the best fixed blend (92.00), p = 0.002. New run of the champion on 2,820 tasks (part 16): 98.33 against 94.43 for the n-gram alone on leak, 27.91 against 31.56 on gen; the two-sign rule is in part 16. *leak*: the task's window is in memory; *gen*: a ±30 neighbourhood of the task is excluded. The memory covers ~~about 0.7%~~ about 0.34% of the corpus, which is why gen is low; see part 19.

## The series

The project is published in 19 parts. Each part adds working code to this repository under a tag `part-NN` and comes with two articles, Russian and English, in [`docs/articles/`](docs/articles/).

| # | part | status |
|---|---|---|
| 1 | [Overview: statistics instead of its approximation](docs/articles/en/01_overview.md) | published |
| 2 | [How we measure: tasks, leak and gen, noise and the zero rule](docs/articles/en/02_measurement.md) | published |
| 3 | [The corpus: where the text comes from and why the recipe is frozen](docs/articles/en/03_corpus.md) | published |
| 4 | [Lemmas as objects: tokenizer v3](docs/articles/en/04_lemmas.md) | published |
| 5 | [Why lemmas, and not BPE or syllables](docs/articles/en/05_units.md) | published |
| 6 | [Segments and pairs: where a link ends](docs/articles/en/06_segments.md) | published |
| 7 | [Rank matrices and B = Fᵀ: one matrix per distance](docs/articles/en/07_ranks.md) | published |
| 8 | [Zipf weights: how much quieter far words should be](docs/articles/en/08_zipf.md) | published |
| 9 | [Normalisation and PMI: dividing at the candidate](docs/articles/en/09_pmi.md) | published |
| 10 | [PMI without counts: one constant for the whole matrix](docs/articles/en/10_pmi_restore.md) | published |
| 11 | [The G vector: the geometric mean is an «AND», a vector of co-activations over the context](docs/articles/en/11_g_vector.md) | published |
| 12 | [Clouds: the meaning of what follows and the meaning of the past](docs/articles/en/12_clouds.md) | published |
| 13 | [Window memory: what every place of the corpus remembers and how to find the right one](docs/articles/en/13_window_memory.md) | published |
| 14 | [Recall through clouds: how the power β turns search into recognition](docs/articles/en/14_cloud_recall.md) | published |
| 15 | [Recall by n-grams: match depth as a measure of familiarity](docs/articles/en/15_ngram_recall.md) | published |
| 16 | [Switching: when to recall verbatim and when by meaning](docs/articles/en/16_switching.md) | published |
| 17 | The champion end to end | planned |
| 18–19 | Vocabulary: general words vs names; results and open directions | planned |

## How to run

A clone works right away: every script runs from the repository root and writes only into its folders.

```bash
git clone https://github.com/oscorp/ENGRAMS.git && cd ENGRAMS
pip install -r requirements.txt
python -m spacy download ru_core_news_lg     # spaCy model for parts 3–4
python scripts/smoke_test.py                 # checks the part 3–4 pipeline on a small sample
```

In Jupyter: `%pip install -r requirements.txt`, then `!python …` for each command.

| part | command |
|---|---|
| 1–16, figures | `python docs/figures/make_part01_figures.py` … `make_part16_figures.py` |
| 2, the working 300 tasks | `python scripts/part02/select_tasks.py` |
| 3, corpus | `python scripts/fetch_data.py --what corpus`, check `python scripts/part03/check_manifest.py` |
| 3, line preparation | `python scripts/part03/preprocess_v3.py --demo` |
| 4, streams | `python scripts/fetch_data.py --what streams` or build `python scripts/part04/build_streams_v3.py` |
| 5, BPE and syllables | `python scripts/part05/bpe_continuation_share.py`, `python scripts/part05/probe_syllab_check_v1.py`, `python scripts/part05/bpe_g_baseline.py`, syllable scripts in `scripts/part05/syllab/` |
| 6, segments and pairs | `python scripts/part06/segments.py`, `python scripts/part06/count_pairs.py`, `python scripts/part06/boundary_rules_quality.py --n-tasks 3000 --query rule` |
| 7, rank matrices and B = Fᵀ | `python scripts/part07/fit_rank_matrices.py --chunks 2` (whole corpus: without `--chunks`, after `fetch_data.py --what streams`), `python scripts/part07/check_transpose.py`, `python scripts/part07/rank_depth_quality.py` |
| 8, Zipf weights | `python scripts/part08/zipf_ways.py` (full scale: `--train-chunks 10-19 --peak-s 3 --peak-window 5`, after `fetch_data.py --what streams --chunks 10-19`) |
| 9, normalisation and PMI | `python scripts/part09/norm_pmi.py` and `--leak` (full scale: `--train-chunks 10-19` with and without `--leak`, after `fetch_data.py --what streams --chunks 10-19`) |
| 10, PMI without counts | `python scripts/part10/pmi_restore.py --selftest`, then `python scripts/part10/pmi_restore.py` (full scale: `--train-chunks 10-19`; any count matrix: `--raw <matrix>.npz`) |
| 11, the G vector | `python scripts/part11/g_vector.py` and `--leak` (full scale: `--train-chunks 10-19` with and without `--leak`, after `fetch_data.py --what streams --chunks 10-19`) |
| 12, clouds | `python scripts/part12/clouds.py`, `--leak` and `--grid` (full scale: `--train-chunks 10-19` with and without `--leak`, after `fetch_data.py --what streams --chunks 10-19`) |
| 13, window memory | `python scripts/part13/build_memory.py`, `python scripts/part13/window_memory.py` and `--leak`, `python scripts/part13/word_order.py` (full scale: `--train-chunks 10-19` with and without `--leak`, after `fetch_data.py --what streams --chunks 10-19`) |
| 14, closure and β | `python scripts/part14/closure.py` and `--leak` (full scale: `--train-chunks 10-19` with and without `--leak`, after `fetch_data.py --what streams --chunks 10-19`) |
| 15, n-grams and depth | `python scripts/part15/ngram.py` and `--leak --cloud` (memory from 1 to 584 chunks: `--memory-chunks 0-583`, after `fetch_data.py --what streams`); why clouds: `python scripts/part15/cloud_compare.py` |
| 16, switching | `python scripts/part16/switching.py`, `python scripts/part16/writing.py`: tables from the champion's ready answers and texts |

Where the data lives, what is downloaded from Hugging Face and which links are still placeholders: [docs/DATA_PATHS.md](docs/DATA_PATHS.md).

## Repository layout

```
docs/articles/{ru,en}/   articles, one per part and language
docs/figures/            figure scripts and rendered figures
scripts/                 scripts by part (scripts/partNN/), smoke_test.py check, fetch_data.py download
data/                    tasks, vocabulary, corpus manifest, fragment 2; large files on Hugging Face
requirements.txt         dependencies of all parts
```

Project rules under which all numbers were obtained: [docs/RULES.en.md](docs/RULES.en.md).

## License

Source-available, not OSI open source.

- Code: [PolyForm Noncommercial 1.0.0](LICENSE). Free for research, education and other non-commercial purposes.
- Articles and the author's own data: CC BY-NC 4.0; data derived from Wikipedia: CC BY-SA 4.0. See [LICENSE-DATA.md](LICENSE-DATA.md).
- The methods are covered by Eurasian patent EA 044182 B1 and a pending patent application. **Any commercial use requires a license from the author**: see [COMMERCIAL.md](COMMERCIAL.md) and [NOTICE.md](NOTICE.md).

## Author

Oleg A. Serebrennikov. Telegram: publications in the channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S), discussion in the group [t.me/sequence_memory](https://t.me/sequence_memory).
