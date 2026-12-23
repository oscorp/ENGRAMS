# ENGRAMS, part 12. Clouds: the meaning of what follows and the meaning of the past

*Series «ENGRAMS: sequence memory». Part 12 of 19. The measurement script, results, figures and every number are in the repository, tag `part-12`.*

> ## 🤝 Why we are opening this work
>
> **The goal of this publication is to build a community: people who find this work interesting and would like to join the project.** Code, results and open questions are published so that they can be checked, extended and explored together. If you are interested, write in the discussion group [t.me/sequence_memory](https://t.me/sequence_memory) or open an issue in this repository. Parts of the series are published in the channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion happens in the group @sequence_memory linked to the channel. This way the parts follow each other in the channel and do not get lost among questions and comments.

Part 11 gave the G vector: an exact «AND» over the context words. G answers the question of which word comes next. This part is about another question: what the text is about. The **cloud** answers it. In part 7 I promised that clouds are computed without decay and that there are two of them, from F and from B = Fᵀ. In part 11 I wrote that the champion inherits the meaning and tone of the context through clouds. Here I explain what a cloud is, how to compute it and how to compare clouds. Window memory comes in part 13; the power β and recall by clouds come in part 14.

## In plain words

This section is for readers who do not know the project's terms. No formulas. The rest of the article says the same in detail and with numbers; references like (P2) point here.

What the system does. It reads text and learns to guess the next word. It learns without a neural network: it only counts which words stand near each other and at what distance (parts 1 and 7). To guess, it helps to recall a similar place in what has been read. This part is about how to tell that two places are similar in meaning.

### P1. The cloud of a word

Take the word «river» and write down every word that followed it within a sentence: bank, water, length, tributary. That is its cloud. It does not matter whether a word stood next to it or ten places away. (The words in this and the following examples are invented for illustration.)

### P2. Two clouds

What comes after a word is the cloud of the future. What comes before it is the cloud of the past. The second one needs no new counting: the same table is read by columns instead of rows.

### P3. The cloud of a phrase

Add up the clouds of all words of a phrase. The result is not an answer but a topic: what people usually talk about here. Word order is lost in the sum.

### P4. Similarity without shared words

One text says «river, bank», another says «lake, tributary». They share no words, yet their clouds are similar. Plain word comparison does not see this similarity.

### P5. All clouds look somewhat alike

Almost every cloud contains «in», «and» and a comma. So any two texts look similar. What matters is not the similarity itself but which piece is closer than the others. Turning down frequent words can help too, but it needs care: it helps in one way of counting and hurts in another.

### P6. Clouds are not for guessing

A topic does not say which word comes next. The cloud is used to find a similar place in memory; the word itself is taken from there.

---

The detailed exposition follows.

## 1. What a cloud is

*In plain words: P1, P2, P3.*

The cloud of the future is the sum of the rank matrices of part 7; the cloud of the past is the same matrix read by columns:

C_F = Σ_{d=1…15} ΔF_d,  C_B = C_Fᵀ.

All distances have the same weight: no Zipf weights (part 8) and no G exponents (part 11). Pairs are counted within a sentence by the rule of part 6.

![A word's cloud: every word of the sentence with equal weight](../../figures/en/p12_fig01_cloud.png)

*Fig. 1. A diagram, lemmas written by hand. One sentence adds one unit to the word's cloud for every surrounding word, however many places lie between them.*

The cloud of a phrase is the sum of the clouds of its words: Q = Σ_t C[t]. Two pieces of text are compared by the cosine of their clouds. Transpose before normalising: in part 7 the reverse order lowered accuracy 25 times.

The sum has a direct consequence: a cloud does not know word order. «Mum loves dad» and «dad loves mum» give the same cloud when words are reduced to lemmas. Order is the job of G and of n-grams.

## 2. A cloud is not a predictor

*In plain words: P6.*

Guessing the next word directly from the cloud rows, without memory, works badly. I measured it in the summer of 2026: a positional matrix with weights 17.34 %, a single weighted matrix 15.03 %, a flat cloud 8.96 % @1 (vocabulary v2, gen, chunk 2, 346 tasks). Parts 7 and 8 already gave these numbers. The cloud is needed for something else: for searching.

## 3. A new measurement: find a piece on the same subject

*In plain words: P4.*

**Setup.** A query is 30 consecutive lemmas from chunk 2. Its «own» piece is the 30 lemmas that stand 100 lemmas after the query: as a rule, the same article. «Foreign» pieces are the same kind of pieces of other queries, at least 5,000 lemmas away. Punctuation and [UNK] are removed. There are 2,000 queries, with about 1,000 foreign pieces each.

**The measure** is the share of foreign pieces that end up farther from the query than the own one. 50 % is chance, 100 % means the own piece is always the closest. The standard error of this share is at most 1.1 points. I also give @1: how often the own piece is closer than every foreign one.

**Modes.** gen: tables are counted on chunks 10–19, which do not include chunk 2. leak: chunk 2 is added to them.

**No shared words.** This is the strictest check: every word that occurs in the query is removed from every candidate. A **bag of words** (the set of words of a piece with their counts) is blind here: its similarity is zero for everyone. Everything above 50 % comes from the cloud.

**Rarity weight** is a factor of 1/√(word frequency) on every word of the piece.

| how we compare | gen | gen, no shared words | leak | leak, no shared words |
|---|---:|---:|---:|---:|
| bag of words | 70.3 | 50 (by construction) | 70.3 | 50 (by construction) |
| bag of words, rarity weight | 75.9 | 50 (by construction) | 75.9 | 50 (by construction) |
| cloud, L2 rows | 73.2 | **68.8** | 74.1 | 70.1 |
| cloud, double normalisation | 68.8 | 55.2 | 69.6 | 56.8 |
| cloud, double normalisation, rarity weight | 76.2 | 67.4 | 77.9 | 71.5 |
| cloud of the past C_B, same | **77.0** | 68.7 | **78.5** | **72.2** |

![Finding a piece on the same subject: the cloud works without shared words too](../../figures/en/p12_fig02_search.png)

*Fig. 2. Left: the usual comparison. Right: without a single shared word.*

What follows from this.

1. **The cloud sees similarity without shared words.** The best variants put the own piece closer than 67–69 % of foreign ones on gen and 70–72 % on leak.
2. **When words are shared, a plain bag with a rarity weight is no worse.** By share they are equal within the error; by @1 the bag is slightly ahead: 12.2 against 11.2 % for the cloud of the future and 10.9 % for the cloud of the past (gen). The cloud complements word matching, it does not replace it.
3. **Past and future are almost equal.** The difference between C_F and C_B is about a point.

## 4. Normalisation and word weight: two working recipes

*In plain words: P5.*

| normalisation (gen) | share | no shared words | @1 |
|---|---:|---:|---:|
| L1 columns only | 56.6 | 49.4 | 0.9 |
| L2 rows only | 73.2 | 68.8 | 4.2 |
| L2 rows + rarity weight | 61.0 | 57.7 | 3.6 |
| L1 columns → L2 rows | 68.8 | 55.2 | 5.2 |
| L1 columns → L2 rows + rarity weight | 76.2 | 67.4 | 11.2 |

![All clouds look alike](../../figures/en/p12_fig03_cosines.png)

*Fig. 3. Similarity of the query to its own piece and to foreign pieces. The cosine value itself says nothing; the order matters.*

- **The first recipe, the simple one:** L2 rows and no word weights.
- **The second recipe:** double normalisation together with the rarity weight. Double normalisation without the weight is almost blind when no words are shared (55.2 %).
- The recipes must not be mixed: with L2 rows the rarity weight costs 12 points.
- Columns alone do not work at all. This confirms part 9: in a cosine, dividing the columns needs the row step after it.

With L2 rows all clouds are almost identical: the cosine with the own piece is 0.991, with a foreign one 0.988. The difference is in the third digit, but it sets the order correctly. Double normalisation pulls the clouds apart: 0.459 against 0.412.

**The amount of data changes the conclusion.** At first I ran the measurement on a single chunk: tables from one half, queries from the other. There L2 rows gave 61.6 % without shared words and double normalisation with the weight gave 66.4 %, and it seemed to me that the cloud could not do without a word weight. On ten chunks L2 rows rose to 68.8 % and caught up with the second recipe (67.4 %).

## 5. Distance and word importance

*In plain words: P1, P5.*

| gen | no decay | decay z = 5 |
|---|---:|---:|
| L2 rows, all words | 73.2 | 66.0 |
| L2 rows, no shared words | 68.8 | 56.9 |
| double normalisation, all words | 68.8 | 70.7 |
| double normalisation, no shared words | 55.2 | 56.1 |

![What helps the cloud depends on normalisation](../../figures/en/p12_fig04_decay_weight.png)

*Fig. 4. Decay with distance and the rarity weight of a word under two normalisations.*

**Distance.** With L2 rows the rule of part 7, «clouds without decay», is confirmed directly: decay costs 7 points, and 12 without shared words. With double normalisation distance changes almost nothing. On chunk 2 I tried depths 1, 5, 15 and 30 and decay z = 1, 2, 5: the results range from 68.8 to 70.0 %.

**Word importance.** In part 11 I left an open question: would it be better to account for the importance of context words instead of a monotone decay? The new measurement gives the first numbers on it, but not an answer. The rarity weight helps the cloud only with double normalisation: +7.4 points, and +12.2 without shared words. With L2 rows it hurts: −12.2 and −11.1.

This conclusion rests only on what was tested: one measure of importance (word rarity), one task (finding a nearby piece), ten chunks of the corpus. It may not be the final verdict. The rarity weight has not been tested in the champion, and word importance still needs work.

## 6. Where the champion uses clouds

Briefly; the details are in parts 13 and 14.

- **Selection.** First, the memory windows with the same last word as the query are taken. Among them the cloud picks the ones most similar in meaning. The query cloud and the window cloud are built from the same matrix C_F: ranks 1–15, double normalisation.
- **Closure.** The window found is checked against the query once more, by the cloud of the past C_B. On content words this gave +2.13 points: 73.40 → 75.53 % (leak, 94 targets).
- **Why C_F selects and not a matrix with Zipf weights.** The weighted matrix selects better (66.67 against 63.19 %), but the whole pipeline ends up worse with it: 63.89 against 68.75 % (300 tasks, full memory, content words). G is computed on ranks without Zipf weights, and selection has to live on the same ranks.

## 7. Mistakes that cost time

- **Query and window from different spaces.** The query was a G vector and the window a cloud: 2.62 % @1. When both sides became clouds: 26.16 % (leak, 344 tasks).
- **Zipf weights in a bag compared by cosine.** 4.94 against 26.16 %: the bag collapses into the single nearest word.
- **Column normalisation alone.** Because of it I nearly closed this direction (part 9).
- **Replacing zero with a small number.** The gap between own and foreign fell from 13.8 to 0.3 %: the added constant is the same for every pair and erases differences.
- **The word «cloud» in my old reports.** Sometimes I used it for a sum of rows of a matrix with Zipf weights rather than for a flat cloud. That is how the experiment on 960 phrases with 24 meanings was done: similarity within a meaning 0.946, between meanings 0.852, ratio 1.11. I did not compare it with a bag of words then, so it does not serve as proof.

## 8. What has been tested

### What worked

| what | result | conditions |
|---|---|---|
| Finding a piece by cloud without shared words (new) | 67–69 % gen, 70–72 % leak; chance is 50 % | chunks 10–19, 2,000 queries |
| Rarity weight with double normalisation (new) | 68.8 → 76.2 % | same, gen |
| Cloud without decay against z = 5, L2 rows (new) | 73.2 against 66.0 % | same, gen |
| Double normalisation of the cloud of the past in closure | 4.59 against 3.21 % (L2 rows), 2.52 % (L1 columns), 1.83 % (L2 columns) | gen, 1,000 tasks, content words |
| Cloud as a first selection | the right answer is in the top ten in 93.9 % of tasks | leak, 344 tasks |
| C_F instead of a Zipf-weighted matrix in selection | whole pipeline 68.75 against 63.89 % | 300 tasks, full memory, content words |
| Closure by the cloud of the past | 73.40 → 75.53 % | leak, 94 content targets |
| A semantic boundary for the far cloud used as a filter | sentence 18.7–19.7 %, paragraph 15.1–18.7 %, fixed-length window 9.2–9.9 % | separate measurement without the champion |
| More memory: 100 → 800 thousand windows | content words 0.65 → 3.25 %; answer in the top hundred 37.5 → 44.1 % | gen |

### What did not work

| what | result | conditions |
|---|---|---|
| Cloud as a word predictor | 8.96 against 17.34 % | vocabulary v2, gen, 346 tasks |
| Cloud instead of G for finding windows | 26.16 against 48.55 % @1 | leak, 344 tasks |
| Cloud against a bag with a rarity weight, @1 (new) | 11.2 against 12.2 % | chunks 10–19, gen |
| Rarity weight with L2 rows (new) | 73.2 → 61.0 % | same |
| Double normalisation without a word weight, no shared words (new) | 55.2 against 68.8 % for L2 rows | same |
| L1 columns alone (new) | 56.6 %, without shared words 49.4 % | same |
| Finding an article by its title | similarity to the own article over a foreign one: 1.3 times for clouds, 8.8 times for a bag of words | 407 articles |
| Finding an article by context in the whole corpus | median rank 14,032–18,069 for clouds with column weights against 3,430 for the best bag | 2.09 million articles, 300 tasks |
| Far cloud as the first factor in G | 75.53 → 60.6–61.7 % | leak, content words |
| Quiet far cloud at z = 5 | no effect: three variants coincided, 73.40 % | leak, content words |
| Replacing common zeros with a constant | own–foreign gap 13.8 → 0.3 % | comparing clouds |

### What has not been measured

- The rarity weight in the champion.
- Other measures of word importance besides rarity.
- This search with tables from the whole corpus (584 chunks).
- Clouds collected over a paragraph or an article, in this measurement.
- Clouds against a bag of words on my synthetic dataset.

**Limits of the measurement.** The «own» piece is defined by distance, not by article markup. Without shared words there are 100 foreign pieces per query instead of about 1,000, so @1 must not be compared between the two checks; shares can be. After shared words are removed, the own piece is usually shorter than foreign ones; I have not checked how this affects the result.

## 9. How to reproduce

Everything runs from the root of the clone; default paths are repository folders (the list of paths is in [`docs/DATA_PATHS.md`](../../DATA_PATHS.md)). You need numpy, scipy and matplotlib from `requirements.txt`. The data for chunk 2 are already in the repository.

| command | what it does | time |
|---|---|---|
| `python scripts/part12/clouds.py` | gen on halves of chunk 2 | ~1 min |
| `python scripts/part12/clouds.py --leak` | same, leak | ~1 min |
| `python scripts/part12/clouds.py --grid` | the depth and decay grid of section 5 | ~1 min |
| `python docs/figures/make_part12_figures.py` | the figures of this part | seconds |

Full scale, the numbers of sections 3–5:

| command | what it does |
|---|---|
| `python scripts/fetch_data.py --what streams --chunks 10-19` | lemma streams of chunks 10–19 from Hugging Face |
| `python scripts/part12/clouds.py --train-chunks 10-19` | tables from chunks 10–19, queries from chunk 2 (gen), ~2 min |
| `python scripts/part12/clouds.py --train-chunks 10-19 --leak` | same, chunk 2 added to the tables (leak), ~2 min |

The results behind the tables and figures are in `data/part12/`; the script writes its own results to `data/work/part12/`.

## 10. What comes next

**Open questions.** Which measure of word importance is better than rarity? Will a word weight help the champion's clouds? Over what length of text should a cloud be collected: a sentence, a paragraph, an article? These are good problems for anyone who wants to join.

Part 13 is about window memory: what is stored for every place of the corpus and how the cloud and G find the right window.

---

*Numbers come from my working reports (July — August 2026) and from new runs of the published code on chunk 2 and with tables from chunks 10–19. Fig. 1 is a diagram; figs. 2–4 are real data. Figures are rebuilt by `docs/figures/make_part12_figures.py`. Code — PolyForm Noncommercial 1.0.0: free for research, education and non-commercial use; commercial use under the author's licence (see `COMMERCIAL.md`). Chunk 2 data are derived from Wikipedia — CC BY-SA 4.0. Publications: channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion: group [t.me/sequence_memory](https://t.me/sequence_memory).*
