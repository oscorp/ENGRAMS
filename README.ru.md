# ENGRAMS: память последовательностей

[English version](README.md)

> ## 🤝 Зачем мы открываем эту работу
>
> **Цель публикации — собрать сообщество: группу людей, которым интересна эта работа и которые хотели бы присоединиться к проекту.** Код, результаты и открытые вопросы выложены для того, чтобы их можно было проверять, развивать и исследовать вместе. Если вам интересно, напишите в группе обсуждения [t.me/sequence_memory](https://t.me/sequence_memory) или откройте issue в этом репозитории. Публикации серии выходят в канале [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S), обсуждение идёт в группе @sequence_memory, привязанной к каналу. Так части серии идут в канале подряд и не теряются среди вопросов и комментариев.

ENGRAMS — модель языка, построенная на статистике корпуса вместо обратного распространения ошибки. Она считает, как часто слова встречаются на каждом расстоянии друг от друга, нормирует эти счётчики у кандидата (что превращает их в поточечную взаимную информацию) и предсказывает следующее слово геометрическим средним строк контекста, а также воспоминанием из памяти окон текста. Каждая строка и каждый столбец каждой матрицы — это слово, поэтому любой шаг предсказания можно прочитать и проследить до корпуса.

Чемпион на леммах русской Википедии (около 1,1 млрд объектов, словарь 100 005), точность первого места на 300 задачах:

| способ | leak | gen |
|---|---:|---:|
| воспоминание голосованием n-грамм | 94,00 | 33,67 |
| композиция по памяти окон, β = 32 | 92,00 | 26,00 |
| переключение по глубине совпадения | 98,67* | — |

\* замер на 150 отчётных задачах дампа нестрогого режима: +10/−0 против лучшего постоянного слияния (92,00), p = 0,002. Новый прогон чемпиона на 2 820 задачах (часть 16): на leak 98,33 против 94,43 у одной n-граммы, на gen 27,91 против 31,56; правило с двумя знаками — в части 16. *leak* — окно задачи есть в памяти; *gen* — окрестность задачи ±30 исключена. Память покрывает ~~около 0,7 %~~ около 0,34 % корпуса, поэтому gen низкий; см. часть 19.

## Серия

Проект публикуется в 19 частях. Каждая часть добавляет в этот репозиторий работающий код под тегом `part-NN` и сопровождается двумя статьями, русской и английской, в [`docs/articles/`](docs/articles/).

| № | часть | статус |
|---|---|---|
| 1 | [Обзор: статистика вместо её аппроксимации](docs/articles/ru/01_overview.md) | опубликована |
| 2 | [Как мы меряем: задачи, режимы leak и gen, шум и правило нуля](docs/articles/ru/02_measurement.md) | опубликована |
| 3 | [Корпус: откуда текст и почему рецепт подготовки нельзя менять](docs/articles/ru/03_corpus.md) | опубликована |
| 4 | [Леммы как объекты: токенизатор v3](docs/articles/ru/04_lemmas.md) | опубликована |
| 5 | [Почему леммы, а не BPE и не слоги](docs/articles/ru/05_units.md) | опубликована |
| 6 | [Отрезки и пары: где кончается связь](docs/articles/ru/06_segments.md) | опубликована |
| 7 | [Ранговые матрицы и B = Fᵀ: по матрице на каждое расстояние](docs/articles/ru/07_ranks.md) | опубликована |
| 8 | [Веса Ципфа: насколько тише дальние слова](docs/articles/ru/08_zipf.md) | опубликована |
| 9 | [Нормировка и PMI: делить у кандидата](docs/articles/ru/09_pmi.md) | опубликована |
| 10 | [PMI без счётчиков: одна постоянная на всю матрицу](docs/articles/ru/10_pmi_restore.md) | опубликована |
| 11 | [Вектор G: геометрическое среднее — это «И»: вектор совместных активаций по контексту](docs/articles/ru/11_g_vector.md) | опубликована |
| 12 | [Облака: смысл продолжения и смысл прошлого](docs/articles/ru/12_clouds.md) | опубликована |
| 13 | [Память окон: что помнит каждое место корпуса и как найти нужное](docs/articles/ru/13_window_memory.md) | опубликована |
| 14 | [Воспоминание облаками: как степень β превращает поиск в узнавание](docs/articles/ru/14_cloud_recall.md) | опубликована |
| 15 | [Воспоминание n-граммами: глубина совпадения как мера знакомства](docs/articles/ru/15_ngram_recall.md) | опубликована |
| 16 | [Переключение: когда вспоминать дословно, а когда по смыслу](docs/articles/ru/16_switching.md) | опубликована |
| 17 | Чемпион целиком | впереди |
| 18–19 | Словарь: общая лексика и имена; итоги и открытые направления | впереди |

## Как запустить

Клон работает сразу: все скрипты запускаются из корня репозитория и пишут только в его папки.

```bash
git clone https://github.com/oscorp/ENGRAMS.git && cd ENGRAMS
pip install -r requirements.txt
python -m spacy download ru_core_news_lg     # модель spaCy для частей 3–4
python scripts/smoke_test.py                 # проверка конвейера частей 3–4 на маленьком примере
```

То же в Jupyter: `%pip install -r requirements.txt`, затем `!python …` для каждой команды.

| часть | команда |
|---|---|
| 1–16, рисунки | `python docs/figures/make_part01_figures.py` … `make_part16_figures.py` |
| 2, рабочие 300 задач | `python scripts/part02/select_tasks.py` |
| 3, корпус | `python scripts/fetch_data.py --what corpus`, проверка `python scripts/part03/check_manifest.py` |
| 3, подготовка строки | `python scripts/part03/preprocess_v3.py --demo` |
| 4, потоки | `python scripts/fetch_data.py --what streams` или сборка `python scripts/part04/build_streams_v3.py` |
| 5, BPE и слоги | `python scripts/part05/bpe_continuation_share.py`, `python scripts/part05/probe_syllab_check_v1.py`, `python scripts/part05/bpe_g_baseline.py`, слоговые скрипты — `scripts/part05/syllab/` |
| 6, отрезки и пары | `python scripts/part06/segments.py`, `python scripts/part06/count_pairs.py`, `python scripts/part06/boundary_rules_quality.py --n-tasks 3000 --query rule` |
| 7, ранговые матрицы и B = Fᵀ | `python scripts/part07/fit_rank_matrices.py --chunks 2` (весь корпус — без `--chunks`, после `fetch_data.py --what streams`), `python scripts/part07/check_transpose.py`, `python scripts/part07/rank_depth_quality.py` |
| 8, веса Ципфа | `python scripts/part08/zipf_ways.py` (полный масштаб — `--train-chunks 10-19 --peak-s 3 --peak-window 5`, после `fetch_data.py --what streams --chunks 10-19`) |
| 9, нормировка и PMI | `python scripts/part09/norm_pmi.py` и `--leak` (полный масштаб — `--train-chunks 10-19` с `--leak` и без, после `fetch_data.py --what streams --chunks 10-19`) |
| 10, PMI без счётчиков | `python scripts/part10/pmi_restore.py --selftest`, потом `python scripts/part10/pmi_restore.py` (полный масштаб — `--train-chunks 10-19`; любая матрица счётчиков — `--raw <матрица>.npz`) |
| 11, вектор G | `python scripts/part11/g_vector.py` и `--leak` (полный масштаб — `--train-chunks 10-19` с `--leak` и без, после `fetch_data.py --what streams --chunks 10-19`) |
| 12, облака | `python scripts/part12/clouds.py`, `--leak` и `--grid` (полный масштаб — `--train-chunks 10-19` с `--leak` и без, после `fetch_data.py --what streams --chunks 10-19`) |
| 13, память окон | `python scripts/part13/build_memory.py`, `python scripts/part13/window_memory.py` и `--leak`, `python scripts/part13/word_order.py` (полный масштаб — `--train-chunks 10-19` с `--leak` и без, после `fetch_data.py --what streams --chunks 10-19`) |
| 14, замыкание и β | `python scripts/part14/closure.py` и `--leak` (полный масштаб — `--train-chunks 10-19` с `--leak` и без, после `fetch_data.py --what streams --chunks 10-19`) |
| 15, n-граммы и глубина | `python scripts/part15/ngram.py` и `--leak --cloud` (память от 1 до 584 фрагментов — `--memory-chunks 0-583`, после `fetch_data.py --what streams`); зачем облака — `python scripts/part15/cloud_compare.py` |
| 16, переключение | `python scripts/part16/switching.py`, `python scripts/part16/writing.py` — таблицы из готовых ответов и текстов чемпиона |

Где лежат данные, что скачивается с Hugging Face и какие ссылки пока заглушки: [docs/DATA_PATHS.md](docs/DATA_PATHS.md).

## Устройство репозитория

```
docs/articles/{ru,en}/   статьи, по одной на часть и язык
docs/figures/            скрипты рисунков и сами рисунки
scripts/                 скрипты по частям (scripts/partNN/), проверка smoke_test.py, загрузка fetch_data.py
data/                    задачи, словарь, манифест корпуса, фрагмент 2; большие файлы на Hugging Face
requirements.txt         зависимости всех частей
```

Правила проекта, по которым получены все числа: [docs/RULES.ru.md](docs/RULES.ru.md).

## Лицензия

Исходный код открыт для чтения, но это не open source в смысле OSI.

- Код: [PolyForm Noncommercial 1.0.0](LICENSE). Свободно для исследований, обучения и других некоммерческих целей.
- Статьи и данные автора: CC BY-NC 4.0; данные, производные от Википедии: CC BY-SA 4.0. См. [LICENSE-DATA.md](LICENSE-DATA.md).
- Способы защищены евразийским патентом EA 044182 B1 и поданной заявкой на изобретение. **Любое коммерческое использование — только по лицензии автора**: см. [COMMERCIAL.md](COMMERCIAL.md) и [NOTICE.md](NOTICE.md).

## Автор

Олег Серебренников (Серебренников О.А.). Телеграм: публикации в канале [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S), обсуждение в группе [t.me/sequence_memory](https://t.me/sequence_memory).
