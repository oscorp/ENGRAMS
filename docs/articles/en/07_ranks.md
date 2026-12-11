# ENGRAMS, part 7. Rank matrices and B = Fᵀ: one matrix per distance

*Series "ENGRAMS: sequence memory". Part 7 of 19. The matrix builder, the new measurements, figures and all numbers are in the repository, tag `part-07`.*

> ## 🤝 Why we are opening this work
>
> **The goal of this publication is to build a community: a group of people who find this work interesting and would like to join the project.** The code, results and open questions are published so that they can be checked, developed and explored together. If you are interested, write in the discussion group [t.me/sequence_memory](https://t.me/sequence_memory) or open an issue in this repository. The parts of the series are published in the channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion takes place in the group @sequence_memory linked to the channel. This way the parts follow each other in the channel and do not get lost among questions and comments.

Parts 3–6 described the data: the corpus, the lemmas and the rule that decides when two words form a pair. This part opens the "training = counting" block. Here I describe what the pairs are added into: one matrix per distance. And I explain why one matrix is enough to look both forwards and backwards.

## In plain words

This section is for readers who do not know the project's terms. No formulas. The detailed text with numbers follows, and links like (P2) lead back here.

What the system does. It reads text and learns to guess the next word. It learns without a neural network and without tuning any settings: it only counts which words stand near each other.

### P1. How the model learns: it just counts

Take the phrase «Она шла по улице, а он стоял у окна» ("She walked down the street, and he stood by the window"). Words are taken in their dictionary form: «шла» ("walked") is written as «идти» ("to walk") (part 4). The program looks at every pair of words in a sentence and notes how far the second word stands after the first. "walk" and "down" are neighbours, distance 1. "walk" and "street" stand one word apart, distance 2.

There is a separate table for every distance. A row of the table is the first word of a pair, a column is the second. In the table for distance 1 the cell "walk → down" gets one added. In the table for distance 2, the cell "walk → street". The program goes like this through all 1.1 billion words of Wikipedia. That is all the training: one pass and counting.

I call the table for one distance a **rank matrix**, and the distance itself a **rank**. Pairs are counted only inside one sentence (part 6).

### P2. How the model guesses a word: intersection

Suppose we have the beginning "he stood by …". Every word of the beginning looks into its own table:

- "by" stands right before the gap and looks into the table for distance 1: which words came right after "by"? Window, wall, house, people and many others;
- "stand" stands two places before the gap and looks into the table for distance 2: which words came one word after "stand"?
- "he" looks into the table for distance 3.

Each word gives its own list of candidates. The answer is the word that is in every list and ranks high everywhere. This is the **intersection** of the lists. "Window" fits both right after "by" and one word after "stand". The example is made up for explanation; it is not a measurement.

The tables also answer the opposite question: what stood before a word? Nothing needs to be counted again. It is enough to read the table by column instead of by row. The column "window" in the table for distance 1 holds all the words that stood right before "window". So one and the same table keeps a memory of the future and a memory of the past. In professional notation this is B = Fᵀ.

### P3. Near words matter more than far ones

To guess the exact next word, near words matter more than far ones. The word right before the gap almost always tells more than a word ten places back. So when guessing, a word's vote gets weaker with distance: the farther, the quieter. This is called **decay**.

Without decay far words vote as loudly as near ones. Then the most frequent words and marks win: the comma, "and", "in". In this part I show that with decay three near words are enough, and far ones add almost nothing.

### P4. Clouds: the meaning of what follows and of what came before

From the same tables I build **clouds**. The cloud of a word is all the words that stood after it in one sentence, at distances from 1 to 15, added together. **There is no decay here**: a word ten places away weighs as much as a neighbour.

A cloud does not answer "which word comes next" but "what do people usually talk about next". It is the meaning of the continuation, the **cloud of the future**. Reading the same tables by columns gives the **cloud of the past**: what people usually talk about before this word. The cloud of a whole phrase is added up from the clouds of its words.

Clouds are used where meaning matters, not the exact word: to find in memory a piece of text with a similar meaning, and to check that the piece found talks about the same thing as the question. Clouds are covered in detail in part 12.

In short: **tables for guessing use decay**, because the exact next word is needed. **Clouds use no decay**, because the meaning of the whole continuation, or of everything before, is needed.

### P5. What this part found

- The model guesses backwards, the previous word, as well as forwards: about 20 right first answers out of 100 in both directions. But the order of steps matters. The table must first be flipped, and only then its rows brought to the same length. Done the other way round, fewer than one answer in 100 is right.
- With decay three near words are enough. My best version of the model (I call it the **champion**) has 15 ranks, but for another reason: that is what the memory that searches for similar pieces of text needs.
- Separate tables for every distance are better than one common table where distance is erased: 19.6 against 11.8 right answers out of 100.
- Twice before I wrote down that such tables do not work. On small data that was true; on the whole of Wikipedia it is not.

---

The detailed text follows.

> **L2 only.** In this part matrix rows are normalised by L2 only: each row is divided by its length. Orthonormalisation — double normalisation, first by columns, then by rows — has its own parts, 9 and 10. There I also show how much it adds compared with L2.

## 1. What a rank matrix is

A window moves along a segment of text (the segment rule is in part 6: a boundary at the end of a sentence, the mark acts as a hinge). Every pair of words at distance d adds one to a cell of the matrix ΔF_d: the row is the earlier word, the column is the later word. ΔF₁ knows immediate neighbours, ΔF₂ knows words one apart, and so on.

![Every pair goes into the matrix of its distance](../../figures/en/p7_fig01_counting.png)

*Fig. 1. Diagram. Pairs at distances 1–3 in one sentence and how they go into three matrices. Pairs computed by `pair_positions` from part 6; lemmas written by hand.*

This is all of the training (P1). No gradients: one pass over the corpus, adding ones.

How do rank matrices differ from one common matrix that adds pairs of all distances? In the common matrix the distance is erased by the addition: "stood one word later" and "stood five words later" land in the same cell. In rank matrices the distance stays an address. In part 1 I called this a residual link of depth d: a model with R rank matrices is like a neuron with R kinds of links, one per depth.

## 2. From the idea to working code: "does not work", twice

I described the idea of rank matrices in my patent "Hierarchical sequence memory" (EA 044182, filed in 2019, see part 1). But in code they did not become the basis of the champion at once. Twice I wrote down that in experiments they did not work.

1. **BPE, small corpus (autumn 2025).** Positional matrices F₀–F₉, one per position in the context, failed: −22% at Acc@10. The reason was fill. Only 0.6–1.1% of cells were non-zero against 25% for one common matrix, and the product of rows left candidates without enough common non-zeros. The corpus was 200–400 MB of text then.
2. **Lemmas, 20 chunks (July 2026, vocabulary v2).** Rank matrices 1–30 on chunks 0–19, test on chunk 25 (gen: the task text is not in training), 500 tasks. One flat matrix gave 14.60% @1. The sum of votes over ranks gave 10.60%, the product of rows 7.80%, a hard intersection 7.00%. Ranks only gave recall on familiar text: the right answer in the top hundred in 87.0% of cases against 74.6%. Then I wrote: "ranks did not pay off in direct prediction".
3. **Full corpus.** The positional matrix — a weighted sum of rank matrices — beat one weighted matrix and a flat cloud: 17.34% against 15.03% and 8.96% @1 (vocabulary v2, gen, chunk 2, 346 tasks, direct prediction without memory). Later, on vocabulary v3, separate ranks were no worse than their sum: 17.33% against 16.67% (150 tasks). The champion is built on this basis: ranks 1–15.

Three things changed between the second and the third step: corpus size (rows became denser), the way of combining (product of rows in G instead of a sum of votes) and rank weights. Weights are the topic of part 8. Here I show one thing only: on the same tasks rank matrices already beat a flat one (section 5).

## 3. Matrices on the whole corpus

The report of my build on all 584 chunks (boundary = end of sentence, hinge, ranks 1–60):

| rank R | distinct pairs (non-zero cells) | pairs | largest count |
|---|---:|---:|---:|
| 1 | 44.60 M | 1,080.1 M | 7,603,712 |
| 2 | 71.42 M | 1,025.5 M | 7,551,956 |
| 4 | **83.74 M** (maximum) | 920.6 M | 6,456,772 |
| 15 | 61.46 M | 480.7 M | 3,303,463 |
| 30 | 35.65 M | 217.0 M | 2,308,239 |
| 60 | 18.47 M | 92.1 M | 1,487,087 |
| total, ranks 1–60 | 2,520 M | 20,050 M | |
| champion ranks 1–15 | 1,086 M | 11,263 M | |

![Pairs and distinct pairs by rank](../../figures/en/p7_fig02_ranks_corpus.png)

*Fig. 2. Number of pairs and of distinct pairs at each rank. Real data: build report, 584 chunks.*

What it shows:

- **There are fewer pairs at every rank**: rank 15 keeps 44.5% of the pairs of rank 1, rank 30 keeps 20.1%, rank 60 keeps 8.5%. Short sentences do not reach far ranks.
- **Distinct pairs first become more numerous.** Their number grows up to rank 4 and only then falls. Neighbouring words are bound tightly: a word has few options for its immediate neighbour. Words three apart are bound more loosely and have more options. On chunk 2 the maximum is at rank 3.
- **Counting precision.** Counting is done in 64-bit integers, and matrices are written to disk as float32. But float32 stores integers exactly only up to 2²⁴ = 16,777,216. The largest count in the corpus is 7,603,712, a twofold margin. The check is built into the builder: if a count is larger, it warns and suggests float64.

Building 60 ranks over the whole corpus took 16 minutes (part 6). The builder is now in the repository: `scripts/part07/fit_rank_matrices.py`. It is the same script that built the champion's matrices; only the paths are relative to the repository root, and the segmentation rule comes from the part 6 module. An interrupted build can be resumed: finished chunks are skipped.

## 4. B = Fᵀ: one count, two memories

The matrix ΔF_d answers the question "what stands d words after word i". Its transpose answers the opposite one: "what stands d words before word j". A second count is not needed (P2, last paragraph).

**Check.** I reversed the stream of chunk 2 and counted pairs again with the same rule. At ranks 1, 2, 5, 15, 30 and 60 the result is exactly the transposed matrix: zero differences in every cell. The hinge is symmetric, so the equality is exact, not approximate.

**Row and column play different roles.** Fig. 3 (left) shows how many distinct neighbours service words have on the right (row of ΔF₁) and on the left (column). For the conjunction «а» ("and/but") the row has 44,233 distinct neighbours, the column 7,975: «а» almost always comes right after a comma, so there is little variety on its left. The asymmetry of row and column reflects the syntactic role of a word, and the transposed matrix keeps it for free.

![B = Fᵀ: row and column, order of normalisation](../../figures/en/p7_fig03_transpose.png)

*Fig. 3. Left: row and column of a word in ΔF₁, whole corpus. Right: predicting backwards with two orders of "transpose / normalise", chunk 2.*

**Order of normalisation.** This is easy to get wrong. Transpose the raw counts, and normalise afterwards. A row of B is a column of F, and a column has a different length from the rows. If you first normalise the rows of F and then transpose, the rows of B get foreign norms and prediction breaks. New measurement on chunk 2 (setup in section 5):

| what | acc@1, % | tasks |
|---|---:|---:|
| forwards, by F | 19.57 | 2,820 |
| backwards, by B: transpose counts, then L2 | **19.83** | 2,002 |
| backwards: first L2 on rows of F, then transpose | 0.80 | 2,002 |

Backwards the model guesses as well as forwards: the 0.26-point difference is within noise. The wrong order of normalisation drops accuracy 25 times. The champion's backward cloud is built the same way, by transposing the sum before normalisation.

**Where B works in the champion.** The champion has a closure step: a window found in memory is compared with the query through a cloud of the past built from B (what clouds are: P4). This step gave +2.13 points on content words: 73.40% → 75.53% @1 (leak, chunk 1, 284 tasks, 94 of them with a content target). Details are in the parts about clouds and window memory.

**Where it did not work.** I record two experiments with B as negative; the details are also in the parts about window memory:

- reranking "source × target": a candidate is checked against a row of B, not F. Result: 6.07% against 23.41% for voting of memory windows (vocabulary v2, 346 tasks). Frequent words win in both F and B;
- checking a hypothesis from both sides through window memory. On familiar text it helped: 48.55% → 59.88% (344 tasks). On new text it hurt: 8.67% against 13.29% without the check (346 tasks). The memory was small, 100 thousand windows, and an exact match was rarely found in it.

## 5. How many ranks are needed

**New measurement.** The setup is as in part 6. Chunk 2 is split in halves: tasks of one half are checked on matrices built from the other half (gen inside one chunk). The model is simple, without the champion: every context word at distance d votes with the row of its matrix with weight (1/d)^z, rows normalised by L2. Votes are added: a soft version of the intersection in P2; in the champion rows are multiplied (part 11). The weight (1/d)^z is the decay of P3; with z = 0 there is none. Boundary = end of sentence, hinge; the query is cut by the same rule. Forwards: all 2,820 working tasks of part 2 (target among the 1000 most frequent lemmas). Backwards the target is the first word of the task window, the context is on its right: 2,002 tasks with such a target among the same 1000 lemmas. The flat matrix is the sum of raw counts of ranks 1–15 in one matrix, L2 on rows, the same for any distance.

acc@1, % (in brackets: words only, without punctuation):

| number of ranks R | forwards, no weight | forwards, (1/d)² | backwards (B), (1/d)² | flat, (1/d)² |
|---:|---:|---:|---:|---:|
| 1 | 18.19 (13.86) | 18.19 (13.86) | 18.13 (10.87) | 11.67 (2.63) |
| 2 | **18.58** (12.62) | 19.54 (14.50) | 19.23 (10.87) | 12.06 (1.56) |
| 3 | 17.41 (9.13) | **19.65** (14.34) | 19.43 (10.79) | 12.45 (1.18) |
| 5 | 15.00 (5.04) | 19.61 (14.11) | 19.33 (10.56) | 12.23 (0.96) |
| 15 | 13.55 (3.17) | 19.57 (14.02) | **19.83** (10.64) | 11.81 (0.70) |
| 30 | 13.44 (3.11) | 19.57 (13.96) | 19.83 (10.64) | 11.74 (0.70) |
| 60 | 13.51 (3.11) | 19.57 (13.96) | 19.83 (10.64) | 11.74 (0.70) |

![How many ranks are needed](../../figures/en/p7_fig04_depth.png)

*Fig. 4. acc@1 against the number of ranks in the query. Left: all targets; right: words only. Chunk 2.*

What it shows:

- **With a weight accuracy reaches a plateau by rank 3** (19.65%) and does not change up to rank 60. The right answer in the top ten grows a little longer: 53.69% at rank 3, 54.36% at rank 15, 54.43% at rank 60.
- **Without a weight far ranks hurt**: the maximum is at rank 2 (18.58%), by rank 15 it is 13.55%. The right panel shows why: on words accuracy falls from 13.86% to 3.17%. Every far rank votes as loudly as a near one, and frequent marks and service words win.
- **Rank matrices beat the flat one**: 19.57% against 11.81% with a weight and 13.55% against 11.06% without. The flat matrix almost never guesses words: 0.70%. This contradicts the July measurement from section 2. The conditions there were different: the flat matrix counted pairs over the whole sentence without a distance limit, and training used 20 chunks. Repeating the comparison at full scale is an open task (section 8).
- **Backwards is as accurate as forwards.** Words are guessed worse backwards (10.64% against 14.02%), punctuation better (37.46% against 30.38%). My guess, which I have not checked: the first word of a task window often comes right after a mark, and a mark is easier to guess from the words on its right.

Control: forwards with weight (1/d)² on 15 ranks gives 19.57%, exactly as in part 6 with the same rule. The standard error is about 0.75 points with 2,820 tasks and about 0.9 with 2,002.

**Archive: span of ranks in the champion.** On the full model I ran three matrices: ranks 1–30, 1–45 and 1–60 (weight (1/(d+1))⁵). The result is literally identical, to hundredths: 74.47% @1 on content targets (leak, chunk 1), although the number of non-zero cells grew 477 → 521 → 548 M. With this weight the contribution of rank 30 is 10⁷ times smaller than that of rank 1, and it vanishes after L2 normalisation.

**Then why 15 ranks in the champion.** Not for the accuracy of near ranks, but for the query length and window memory:

- the query is cut at the end of the sentence: its median length is 15 words, the mean 18.5;
- the rank limit in memory and in the query must match. Memory with 60 ranks and a query with 15 gave 41.55% @1, 15 and 15 gave 53.52% (leak, chunk 1, 284 tasks);
- 15 ranks instead of 30 halve the build time of window memory.

The matrices themselves are built up to rank 60 to cover almost any sentence: the 99th percentile of sentence length is 56 tokens.

## 6. A side branch: agreement matrices and quantisation

Together with ΔF_R I built agreement matrices on the same pairs: for six features (gender, number, case, tense, person, aspect) and every rank — how many times the feature applied to the pair and how many times the values matched. The share of matches M is a fraction from 0 to 1. The question was: can it be stored as one bit, "agree or not"?

It cannot. I checked this by splitting the corpus in two: shares were computed on even chunks and checked against real outcomes on odd chunks. The measure is the Brier score, lower is better. On cells where the pair was seen at least 10 times, the fractional share beat the one-bit one in 28 cases out of 30; the one-bit share never won. Case as a bit is in places worse than no matrix at all: at rank 5 the error is 0.2472 against 0.2095 for a simple global frequency. Case has six values, and 42–60% of its cells lie between 0.2 and 0.8: "agree or not" does not reduce to one bit.

These matrices did not enter the champion. Here they illustrate a general rule: rounding a statistic loses what it was counted for.

## 7. Mistakes that cost me time

**Transposing after normalisation.** This is the main trap with B = Fᵀ. A normalised F transposed after normalisation is not a normalised B. The new measurement shows the price: 0.80% against 19.83% @1.

**Rank limit of memory and query.** Memory was built on 60 ranks and the query on 15. Memory windows carried contributions of ranks 16–60 that were not in the query at all. Matching them gave 41.55% → 53.52% @1. I gave the rule in part 6; here is its price.

**A hasty "ranks do not work".** I drew it on 20 chunks and on a sum of votes without weights. On the full corpus, with a product of rows and with weights, rank matrices became the basis of the champion. The lesson: a negative result on a small corpus says something about the small corpus, not about the method.

**float32.** Counts above 2²⁴ are rounded silently. There has been no such error yet, but the check is in the builder.

## 8. What has been tested

### What worked

| what | result | conditions |
|---|---|---|
| Rank matrices on the full corpus | basis of the champion, ranks 1–15 | 584 chunks |
| Positional matrix (weighted sum of ranks) against one matrix and a flat cloud | 17.34% against 15.03% and 8.96% @1 | vocabulary v2, gen, chunk 2, 346 tasks |
| Separate ranks against their sum | 17.33% against 16.67% @1 | vocabulary v3, direct prediction, 150 tasks |
| Ranks against a flat matrix (new measurement) | 19.57% against 11.81% with weight (1/d)²; 13.55% against 11.06% without | gen inside chunk 2, 2,820 tasks |
| B = Fᵀ (new measurement) | the reversed stream gives exactly the transposed matrix | chunk 2, ranks 1, 2, 5, 15, 30, 60 |
| Predicting backwards by B | 19.83% against 19.57% forwards | chunk 2, 2,002 / 2,820 tasks |
| Closure with the backward cloud | +2.13 on content words: 73.40% → 75.53% | leak, chunk 1, 284 tasks (94 content) |
| Matching the rank limit of memory and query | 41.55% → 53.52% @1 | leak, chunk 1, 284 tasks |
| int64 counting and a float32 check | largest count 7,603,712 < 2²⁴ | whole corpus |

### What did not work

| what | result | conditions |
|---|---|---|
| Positional matrices F₀–F₉ on a small corpus | −22% at Acc@10; fill 0.6–1.1% against 25% | BPE, 200–400 MB of text |
| Ranks in direct prediction on 20 chunks | sum of votes 10.60%, product 7.80%, intersection 7.00% against 14.60% for flat | vocabulary v2, gen, chunk 25, 500 tasks |
| Transposing after normalisation (new measurement) | 0.80% against 19.83% @1 | chunk 2, 2,002 tasks |
| Ranks beyond two without a weight (new measurement) | 18.58% at rank 2 → 13.55% at rank 15 | chunk 2, 2,820 tasks |
| Span of ranks beyond 30 | 1–30 / 1–45 / 1–60: identical, 74.47% on content | champion, leak, weight (1/(d+1))⁵ |
| Reranking "source × target" by B | 6.07% against 23.41% | vocabulary v2, 346 tasks |
| Two-sided check on new text | 8.67% against 13.29% (helps on familiar text: 48.55% → 59.88%) | memory of 100 K windows, 346 / 344 tasks |
| Quantising agreement matrices | the fraction wins in 28 cases out of 30; case as a bit is worse than no matrix | corpus halves, cells with 10+ observations |

### Not measured

- Ranks against a flat matrix in the July conditions (training on 20 chunks, test on another chunk) with weights. This contradiction of section 2 should be closed at full scale. The script for it is ready (section 9). **Measured in part 8** (training on chunks 10–19, test on chunk 2): ranks 21.42 % against 11.88 % for the flat matrix, backwards via B 21.28 %.
- A depth curve on the champion with a step of one rank. There are only three points now: 30, 45 and 60.
- The two-sided check on full window memory. My forecast is that on the full corpus it should help on new text too.

## 9. How to reproduce

Everything runs from the root of the clone; default paths are repository folders (list of paths: [`docs/DATA_PATHS.md`](../../DATA_PATHS.md)). You need numpy, scipy and matplotlib from `requirements.txt`. The data for chunk 2 is already in the repository.

| command | what it does | time |
|---|---|---|
| `python scripts/part07/fit_rank_matrices.py --chunks 2` | rank matrices 1–60 on chunk 2, report with rows and columns of service words | ~10 s |
| `python scripts/part07/check_transpose.py` | check of B = Fᵀ on the reversed stream of chunk 2 | seconds |
| `python scripts/part07/rank_depth_quality.py` | tables of sections 4 and 5: forwards, backwards, flat matrix, depth 1–60 | ~1.5 min |
| `python docs/figures/make_part07_figures.py` | figures of this part | ~10 s |

Full scale:

| command | what it does | time |
|---|---|---|
| `python scripts/fetch_data.py --what streams` | lemma streams of all 584 chunks from Hugging Face | depends on network |
| `python scripts/part07/fit_rank_matrices.py` | rank matrices 1–60 on the whole corpus | ~16 min on my Mac |
| `python scripts/part07/rank_depth_quality.py --train-chunks 10-19` | the section 5 measurement trained on chunks 10–19 and tested on chunk 2 | about an hour, much memory |

The results behind the figures are in `data/part07/`: the report of my build on the whole corpus (`rank_matrices_full_corpus.json`), the build and the B = Fᵀ check on chunk 2, the measurement results. Scripts write their results to `data/work/part07/`. I do not publish the whole-corpus matrices themselves: the builder reproduces them from the streams in 16 minutes.

## 10. What comes next

Part 8: Zipf weights — three ways to sharpen weights by distance, and why a weight useful in one place of the model hurts in another.

---

*Numbers come from my working reports (autumn 2025 – July 2026) and from new runs of the published code on chunk 2. Fig. 2 is the report of my build on the whole corpus; Figs. 3 and 4 are real chunk 2 data; Fig. 1 is a diagram, pairs computed by the program on an example. Figures are rebuilt by `docs/figures/make_part07_figures.py`. Code: PolyForm Noncommercial 1.0.0, free for research, education and non-commercial purposes; commercial use under licence from the author (see `COMMERCIAL.md`). Chunk 2 data is derived from Wikipedia, CC BY-SA 4.0. Publications: channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion: group [t.me/sequence_memory](https://t.me/sequence_memory).*
