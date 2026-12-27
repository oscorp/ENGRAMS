# Данные и пути / Data and paths

**RU.** Все скрипты запускаются из корня клона и по умолчанию читают и пишут только папки репозитория. Ни одного пути вне клона в коде нет.

## Порядок запуска

```bash
pip install -r requirements.txt
python -m spacy download ru_core_news_lg     # модель spaCy для частей 3–4 (~500 МБ)
python scripts/smoke_test.py                 # проверка конвейера частей 3–4 на маленьком примере, без интернета
```

Дальше по частям: рисунки — `python docs/figures/make_partNN_figures.py`; набор задач — `python scripts/part02/select_tasks.py`; корпус — `python scripts/fetch_data.py --what corpus` (или собрать из дампа, см. заглушку 2), проверка — `python scripts/part03/check_manifest.py`; потоки — `python scripts/fetch_data.py --what streams` (или собрать: `python scripts/part04/build_streams_v3.py`).

## Где что лежит

| путь | что | откуда берётся | в git |
|---|---|---|---|
| `data/tasks/` | набор из 3000 задач и фильтр цели (часть 2) | в репозитории | да |
| `data/corpus/corpus_manifest_v3.json` | размеры и md5 584 фрагментов (часть 3) | в репозитории | да |
| `data/corpus/chunks_584/` | 584 фрагмента Википедии, 11,4 ГиБ | `scripts/fetch_data.py` (Hugging Face) или `scripts/part03/download_wiki_ru.py` | только `chunk_000002.txt` |
| `data/raw/wiki_dump/` | XML-дамп Википедии | `scripts/part03/download_wiki_ru.py` | нет |
| `data/tokenizer_v3/` | словарь `lemma2id.json` и `lemma_stats.json` (часть 4) | в репозитории | да |
| `data/streams_v3/` | три потока на фрагмент: леммы, морфология, предложения | `scripts/fetch_data.py` или `scripts/part04/build_streams_v3.py` | только фрагмент 2 |
| `data/tokenizer_bpe/tokenizer.json` | токенизатор BPE на 32 041 номер (часть 5) | в репозитории | да |
| `data/tokenizer_bpe/train_subset_119.txt` | имена 119 фрагментов, на которых обучен токенизатор BPE (часть 5) | `scripts/part05/bpe/DeepPavlov.py --subset-file` | да |
| `data/part05/` | доля токенов-продолжений на фрагменте 2 (часть 5, для рисунка 2); близость векторов слов из геометрического среднего токенов BPE, декабрь 2025 (часть 5, раздел 4, файл word_vectors_geom_mean_2025-12-14.json) | `scripts/part05/bpe_continuation_share.py --out …` | да |
| `data/part05/synthetic/` | мой синтетический датасет (спряжения, вопросы-ответы, сравнение чисел): весь в `synthetic_dataset.zip`, три небольших файла рядом без архива (часть 5, раздел 5) | собран вручную, см. `data/part05/synthetic/README.md` | да |
| `data/part06/` | отрезки и пары на фрагменте 2 и итоги сравнения правил границ (часть 6, для рисунков 2 и 3) | `scripts/part06/count_pairs.py --out …`, `scripts/part06/boundary_rules_quality.py --out …` | да |
| `data/part07/` | отчёт моей сборки ранговых матриц по всему корпусу (60 рангов), сборка и проверка B = Fᵀ на фрагменте 2, итоги замера глубины и B, в том числе с обучением на фрагментах 10–19 (часть 7, для рисунков 2–4; дополнение — часть 8) | `scripts/part07/fit_rank_matrices.py`, `scripts/part07/check_transpose.py`, `scripts/part07/rank_depth_quality.py` (пишут в `data/work/part07/`) | да |
| `data/part08/` | итоги замера трёх способов веса, суммы и произведения на фрагменте 2 и с обучением на фрагментах 10–19 (часть 8, для рисунков 2 и 3) | `scripts/part08/zipf_ways.py` (пишет в `data/work/part08/`) | да |
| `data/part09/` | итоги замера видов нормировки (сырые, строки, столбцы, двойная, e^PMI, PPMI, степень α) в произведении и сумме, gen и leak на фрагменте 2 и с обучением на фрагментах 10–19, и проверка тождеств PMI (часть 9, для рисунков 2–4) | `scripts/part09/norm_pmi.py` (пишет в `data/work/part09/`) | да |
| `data/part10/` | итоги части 10: восстановление PMI по двум нормированным формам и постоянная λ из самих форм на 15 ранговых матрицах фрагмента 2 и на четырёх матрицах полного корпуса, хранение с вектором поправок, опора 1/V, сумма значений PMI со сдвигом нуля (фрагмент 2 и обучение на фрагментах 10–19) | `scripts/part10/pmi_restore.py` | да |
| `data/part11/` | итоги части 11: вектор G на ранговых матрицах — масштаб показателя, строгий и мягкий режим, нормировка, порядок обхода, носитель и проверка по памяти по числу слов в «И» (фрагмент 2 и обучение на фрагментах 10–19) | `scripts/part11/g_vector.py` | да |
| `data/part12/` | итоги части 12: поиск куска по облаку и по мешку слов, нормировки, затухание, вес слова по редкости, с общими словами и без них (фрагмент 2 и таблицы по фрагментам 10–19) | `scripts/part12/clouds.py` | да |
| `data/part13/` | итоги части 13: поиск по памяти окон — облако, ключ G, замыкание, веса мешков, переключение (память — фрагмент 2, матрицы по фрагменту 2 и по фрагментам 10–19), порядок слов из весов мешка | `scripts/part13/window_memory.py`, `scripts/part13/word_order.py` | да |
| `data/part14/` | итоги части 14: степень β, число голосующих окон, испорченный запрос (память — фрагмент 2) | `scripts/part14/closure.py` | да |
| `data/part15/` | итоги части 15: n-грамма — точность по глубине, предел глубины, правила для `[UNK]`, ничьи, испорченный запрос, доля фрагмента (память — фрагмент 2) и память от 1 до 584 фрагментов; n-грамма и облако на незнакомом тексте — оценки раздела 8а (`cloud_compare_summary.json`) | `scripts/part15/ngram.py`, `scripts/part15/cloud_compare.py` | да |
| `data/part16/` | готовые ответы чемпиона для части 16: первые десять слов каждой ветки и знаки для выбора, 2 820 задач, знакомый и незнакомый текст, четыре вида запроса (`champion_answers.json.gz`); тексты, которые чемпион написал сам, 308 начал и четыре способа (`champion_texts.json.gz`); лист для слепой оценки и ключ (`score_*_ru.md`) | прогон чемпиона (часть 17) | да |
| `data/sample/ruwiki_sample.xml` | маленький пример дампа для `smoke_test.py` | в репозитории | да |
| `data/work/` | всё, что пересобирается заново: словарь, отчёты, проверочные прогоны | скрипты | нет |

## Заглушки: что пока не на месте

Осталась одна.

| № | где | что стоит | на что заменить и как получить |
|---|---|---|---|
| 1 | `scripts/part03/download_wiki_ru.py`, строка 147: `--dump-date` по умолчанию `latest` | скачивается свежий дамп, а не тот, из которого собран корпус (декабрь 2025, правки по 21.12.2025). Корпус из свежего дампа будет другим, md5 не совпадут | точный корпус — `python scripts/fetch_data.py --what corpus` (Hugging Face, https://huggingface.co/datasets/Os2003/engrams-ruwiki-v3). Если нужен именно дамп: передать `--dump-date ГГГГММДД` с датой выпуска, если он ещё лежит на https://dumps.wikimedia.org/ruwiki/ или в зеркалах |

---

**EN.** Every script runs from the root of the clone and by default reads and writes only repository folders. There are no paths outside the clone in the code.

Run order: `pip install -r requirements.txt`, `python -m spacy download ru_core_news_lg`, `python scripts/smoke_test.py` (checks the part 3–4 pipeline on a small sample, no internet needed). Then per part: figures `python docs/figures/make_partNN_figures.py`; task set `python scripts/part02/select_tasks.py`; corpus `python scripts/fetch_data.py --what corpus` and `python scripts/part03/check_manifest.py`; streams `python scripts/fetch_data.py --what streams` or `python scripts/part04/build_streams_v3.py`.

Layout: `data/tasks/` (part 2, in git); `data/corpus/` (manifest in git; `chunks_584/` from Hugging Face or the part 3 script, only fragment 2 in git); `data/raw/wiki_dump/` (dump, not in git); `data/tokenizer_v3/` (vocabulary, in git); `data/streams_v3/` (streams from Hugging Face or the part 4 script, only fragment 2 in git); `data/tokenizer_bpe/` (BPE tokenizer of part 5, in git); `data/part05/` (continuation-token share on fragment 2; December 2025 word-vector similarity check, in git); `data/part06/` (segments, pairs and boundary-rule comparison on fragment 2, part 6, in git); `data/part07/` (my whole-corpus rank-matrix build report, B = Fᵀ check and depth measurement on fragment 2, part 7, in git); `data/part08/` (three ways of the Zipf weight, sum and product, on fragment 2 and with training on fragments 10–19, part 8, in git); `data/part09/` (normalisation kinds, e^PMI and PPMI in product and sum, gen and leak on fragment 2 and with training on fragments 10–19, PMI identity checks, part 9, in git); `data/part10/` (PMI restored from two normalised forms on fragment 2 and four whole-corpus matrices, storage with a correction vector, the 1/V anchor, sum of PMI with a shifted zero, part 10, in git); `data/part11/` (the G vector on rank matrices: exponent scale, strict and soft mode, normalisation, traversal order, support and the memory check by number of words in «AND», fragment 2 and training on fragments 10–19, part 11, in git); `data/part12/` (finding a piece by cloud and by bag of words: normalisations, decay, rarity weight, with and without shared words, fragment 2 and tables from fragments 10–19, part 12, in git); `data/part13/` (search in window memory: cloud, key G, closure, bag weights, switching, word order from bag weights, part 13, in git); `data/part14/` (power β, number of voting windows, damaged query, memory is fragment 2, part 14, in git); `data/part15/` (n-gram: accuracy by depth, depth cap, `[UNK]` rules, ties, damaged query, fraction of fragment 2, memory from 1 to 584 fragments; n-gram and cloud on unfamiliar text, section 8a measures, part 15, in git); `data/part16/` (the champion's ready answers and signs for part 16, 2,820 tasks, familiar and unfamiliar text, four kinds of query; texts written by the champion; blind rating sheet with key, in git); `data/sample/` (sample dump for the smoke test); `data/work/` (rebuilt outputs, not in git).

Placeholders: (1) `scripts/part03/download_wiki_ru.py` line 147, `--dump-date latest` downloads a newer dump than the one the corpus was built from (December 2025), so md5 sums will differ; the exact corpus is on Hugging Face (`python scripts/fetch_data.py --what corpus`, https://huggingface.co/datasets/Os2003/engrams-ruwiki-v3).
