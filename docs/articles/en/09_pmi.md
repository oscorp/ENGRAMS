# ENGRAMS, part 9. Normalisation and PMI: dividing at the candidate

*Series "ENGRAMS: sequence memory". Part 9 of 19. The measurement script, results, figures and all numbers are in the repository, tag `part-09`.*

> ## 🤝 Why we are opening this work
>
> **The goal of this publication is to build a community: a group of people who find this work interesting and would like to join the project.** The code, results and open questions are published so that they can be checked, developed and explored together. If you are interested, write in the discussion group [t.me/sequence_memory](https://t.me/sequence_memory) or open an issue in this repository. The parts of the series appear in the channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion happens in the group @sequence_memory linked to the channel. This way the parts follow one another in the channel and do not get lost among questions and comments.

In parts 7 and 8 the matrix rows were normalised only by L2: each row was divided by its length. I warned that this is not enough and left the topic of normalisation for this part. Here I cover the two ways of dividing, why their composition is exactly PMI, where this division helps, where it hurts, and why I do not cut pairs that occur less often than chance. Storing PMI without the original counts is the subject of part 10.

## In plain words

This section is for readers who do not know the project's terms. No formulas. After it comes the same material in detail and with numbers; references like (P2) point back here.

What the system does. It reads text and learns to guess the next word. It learns without a neural network: it only counts which words stand near each other and at what distance (parts 1 and 7). For each distance there is a table: a row is a context word, a column is a candidate word, a cell holds how many times the candidate followed this word at this distance.

### P1. Why raw counts mislead

The comma, "and", "in" stand next to almost any word. If we just count meetings, they win every vote: they have the largest counter values in every row. The model answers "comma" to almost any question and almost always misses the meaningful words.

### P2. You can divide from two sides

The counter value in a cell can be divided by two different totals.

- **By the row total:** how many meetings the context word has in all. Then every context word votes with the same strength. A talkative word does not shout down a quiet one. Each cell of the row becomes a share: what part of all meetings of this context word falls on this candidate. The row turns into a set of shares of one and the same norm, and the rows of different words can be compared on equal terms.
- **By the column total:** how popular the candidate itself is. Then a candidate that stands next to everything loses weight. I call this "dividing at the candidate". Each cell of the column becomes the share of the context word: what share of all meetings of the context word are its meetings with the candidate.

An example. In an election one candidate is known to everybody, another only in one town. If that town voted for the second candidate more often than the candidate's overall fame would suggest, this says more about the town than about the fame of the first one.

### P3. Both normalisations together: "more often than chance"

Divide by the row total, then by the column total, and multiply by the total number of meetings: you get one clear number. It shows how many times more often the pair occurs than if the words were placed at random. One means "as by chance". Above one — the pair is linked. Below one — the words avoid each other. This is the PMI measure, only without the logarithm.

### P4. Where a division cancels

In the champion the rows of the context words are multiplied: a candidate must suit all the words at once. In a product, the division of a row is the same for every candidate and does not affect the choice. Only the division at the candidate remains. But when rows are added and compared by similarity (cosine), both matter. That is why the champion uses two steps: first columns, then rows. I call this order orthonormalisation.

### P5. The price

Dividing at the candidate lifts rare words sharply. If the answer was already in memory, this helps to recognise it: a rare word that already stood here stands out. If the answer was not in memory, a rare word often turns out to be random noise. The new measurement shows exactly this: recognition grows by 17 points, guessing on new text falls by 3. But if you divide at the candidate not fully but halfway, on a large text both recognition and guessing gain (section 6).

### P6. Why I do not cut "rarer than chance"

Usually pairs that occur less often than chance are thrown away. But I look for a candidate that is linked to all context words at once. If each word loses part of its links, almost no shared candidates remain: in my measurement they become two and a half times fewer.

---

What follows is the detailed account.

## 1. The two divisions and what they mean

*In plain words: P2.*

Let M[t, c] ≥ 0 be the count of the pair "context word t → candidate c" in the rank matrix of one distance (part 7). Totals:

- R_t = Σ_c M[t, c] — row mass (how many meetings the context word has);
- C_c = Σ_t M[t, c] — column mass (how many meetings the candidate has);
- N = Σ M — total mass.

Two elementary normalisations:

- **by rows:** M[t, c] / R_t = p(c | t) — the share of the candidate among the neighbours of t. This is exactly TF in relative form;
- **by columns:** M[t, c] / C_c — a penalty on a frequent candidate. This is the IDF part, only in linear form: N/C_c instead of log(N/C_c).

Each axis has two variants: L1 (divide by the sum) and L2 (divide by the vector length). TF and IDF do not have to be computed separately: they are already contained in the two divisions.

What must not be done: divide one normalised form by the other. (M/R_t) / (M/C_c) = C_c / R_t: the count M cancels completely, leaving a rank-1 matrix without a single link. What matters is the composition of the divisions, not their ratio.

## 2. The composition of two divisions = e^PMI

*In plain words: P3.*

Apply both divisions in a row, on the original totals, and multiply by N:

M[t, c] / R_t / C_c · N = M[t, c] · N / (R_t · C_c) = e^PMI(t, c).

The composition of row normalisation and column normalisation is exactly the exponent of pointwise mutual information (PMI; Church, Hanks, 1990). In matrix form it is one-step scaling from both sides: e^PMI = D_r · M · D_c, with D_r = diag(1/R_t), D_c = diag(N/C_c). The well-known alternating balancing of rows and columns (Sinkhorn, IPF) repeats such steps until the totals become equal. PMI is exactly the first step of this balancing, not its limit: further steps do not lead to PMI.

![Two divisions in a row give e^PMI](../../figures/en/p9_fig01_scheme.png)

*Figure 1. Computed on a 3×3 matrix, not measured.*

The numerical example is the same as in part 1. Cell (0, 1): share 1/4 = 0.25; after dividing the column and multiplying by N: 0.25 · 14 / 4 = 0.875. PMI = ln 0.875 = −0.134: this pair occurs less often than under independence.

PMI has an **absolute zero**: zero means independence. TF, IDF and TF-IDF have no such anchor. I store not PMI but e^PMI: all weights are positive, a pair "rarer than chance" gets a weight below one but stays in the row (section 7). The division touches only the values: no zero becomes non-zero, no link disappears, sparsity is preserved exactly.

**Check on real data.** On the whole of chunk 2, on all 15 rank matrices (segmentation rule of part 6), e^PMI computed directly from the formula and "rows L1 → columns L1 × N" agreed with a largest log difference of 1.8·10⁻¹⁵ — the precision of double arithmetic.

## 3. Order matters

In practice the second division is often made not on the original totals but on the totals of the already normalised matrix. Then the equality with PMI breaks, but it breaks in an ordered way:

- **"columns → rows"** (first M / C_c, then each row divided by any positive number S_t: sum, length, anything): log(result) = PMI − ρ_t. The residual ρ_t **is the same across the row**;
- **"rows → columns"** (first M / R_t, then each column divided by σ_c): log(result) = PMI − κ_c. The residual **is the same down the column**.

The orders do not commute: l2r(l1c(M)) ≠ l1c(l2r(M)). These are not two different methods but one method applied to M and to Mᵀ: the columns of the transposed matrix are the rows of the original.

**Check on chunk 2.** For the champion's double normalisation (columns L1 → rows L2), the spread of the residual log(result) − PMI within each row is at most 3.6·10⁻¹⁵ on all 15 matrices. For the reverse order (rows L1 → columns L1) the same holds within each column.

If both orders are stored, ~~only one unknown constant remains for the whole matrix instead of one per row~~ one constant remains for the whole matrix instead of one per row, and it, too, is found from the two forms (refined 25.12.2026). That is part 10.

## 4. Which normalisation each consumer needs: product and cosine

*In plain words: P4.*

Section 3 gives a rule for choosing the order. If the consumer of the result does not care about a constant within a row, the order "columns → rows" already gives PMI, without a single extra operation.

**A product of rows is exactly such a consumer.** In the champion's G vector (part 11) the rows of the context words are multiplied, each raised to its own power e_t. Multiplying a row by a number adds, in logarithms, the same term to every candidate; it does not affect the argmax (the same argument as for the multiplier in part 8). Therefore:

- in a product, row division **cancels**: raw counts, rows L1 and rows L2 give the same ranking;
- column division **remains**: candidate j is divided by C_j to the total power Σe_t;
- a product of rows normalised by columns ranks candidates exactly by the **weighted sum of PMI** with the context words: Σ_t e_t · PMI(t, j).

The row step of the double normalisation has no effect on G. In the archive this is visible bit for bit: when the champion was moved to a new vocabulary, the product on ranks with and without row L2 matched to the bit. In the new measurement (section 5) raw counts and rows L2 in the product give 15.28 and 15.28% on gen, 50.04 and 50.04% on leak; columns L1, double normalisation and e^PMI give 12.20 / 12.16 / 12.13% on gen and 67.34 / 67.38 / 67.38% on leak. The hundredths differ only where the context rows share no candidate and the intersection is incomplete.

**Cosine is a different consumer.** A cloud is a sum of rows, and it is compared by cosine (parts 12–14). The scale of the cloud cancels in the cosine, but the norms of individual rows do not: they set how much each word contributes to the sum. After column division these norms drift apart, and the comparison mixes two effects: re-weighting of candidates and a skew in word contributions. A row L2 on top of the column step separates them. This is the usual pairing "IDF, then normalisation before cosine". The archive measurement on the past cloud C_B (honest gen, 1000 tasks, content targets, β = 0.5):

| cloud | @1, % |
|---|---:|
| rows L2 only | 3.21 |
| columns L2 only | 1.83 |
| columns L1 only | 2.52 |
| **columns L1 → rows L2** | **4.59** |

One column normalisation is worse than one row normalisation; the double one beats both. Hence my "orthonormalisation" in the champion: first columns by L1, then rows by L2, on all rank matrices and clouds. In the product its first step works, in the cosine both.

## 5. New measurement: recognition and generalisation

*In plain words: P5.*

**Setup.** As in parts 7–8. Chunk 2, segmentation rule of part 6 (sentence end, hinge), ranks d = 1–15, context-word weight (1/d)², 2,820 working tasks of part 2 (target among the 1000 most frequent lemmas). Each rank matrix is normalised separately. Two modes:

- **gen** — tasks of one half of the chunk, matrices from the other half: the task window is not in training;
- **leak** — matrices over the whole chunk, tasks inside: the task window is in training, recognition is tested.

Two consumers: the sum of votes Σ_d w_d · row_d and the strict product of rows (as in part 8: 10⁻¹⁰⁰ added to every cell, almost a hard intersection).

acc@1, %, z = 2 (in brackets — words only, without punctuation):

| normalisation | product, gen | product, leak | sum, gen | sum, leak |
|---|---:|---:|---:|---:|
| raw counts | 15.28 (8.43) | 50.04 (39.21) | 13.94 | 15.64 |
| rows L2 | 15.28 (8.43) | 50.04 (39.21) | **19.57** | 28.23 |
| rows L1 | 15.28 (8.43) | 50.00 (39.15) | 19.54 | **30.74** |
| columns L2 | 12.52 (6.71) | 66.99 (67.88) | 0.89 | 1.38 |
| columns L1 | 12.20 (6.93) | 67.34 (68.10) | 0.11 | 0.14 |
| columns L1 → rows L2 | 12.16 (6.93) | **67.38** (68.10) | 2.02 | 5.11 |
| columns L2 → rows L2 | 12.52 (6.71) | 67.06 (67.88) | 2.45 | 6.52 |
| rows L1 → columns L1 | 11.95 (8.00) | 65.96 (68.21) | 0.11 | 0.00 |
| e^PMI | 12.13 (6.87) | **67.38** (68.10) | 0.57 | 1.21 |
| PPMI | 10.25 (7.52) | 41.88 (46.24) | 2.45 | 7.06 |

The standard error of a proportion around 15% on 2,820 tasks is 0.7 points.

![Dividing at the candidate: recall rises, generalisation falls](../../figures/en/p9_fig02_gen_leak.png)

*Figure 2. Real data: bars — chunk 2, black diamonds — training on chunks 10–19; 2,820 tasks.*

What we see:

- **Recognition.** In the product, dividing at the candidate lifts leak from 50.04 to 67.38%, and on content words from 39.21 to 68.10%, almost twice. When the task window was in training, a rare word that stood there gets a large weight and wins.
- **Generalisation.** On gen the same division lowers accuracy from 15.28 to 12.13%. The difference is 3.15 points, more than four standard errors. Without the task window in training, a rare candidate with a large PMI is more often an accident of a small sample: a pair seen once with a word that occurs ten times gets a huge PMI.
- **Sharper but narrower.** Even on leak the correct answer enters the top ten less often: 89.01% for raw counts against 83.12% for e^PMI. Dividing at the candidate sharpens the first place and narrows the choice.
- **The sum of votes collapses without a row step.** Columns without rows give 0.1–1.4%: a sum has no intersection, and any rare candidate of one context word wins. The row step partly rescues it (2–6.5%), but it stays far below rows L2 (19.57%). In a sum, normalisation at the candidate does not work.
- **Order matters in numbers too.** The reverse order "rows L1 → columns L1" in the product is worse than the direct one: 11.95 against 12.16% on gen and 65.96 against 67.38% on leak. Its residual is constant down a column, not across a row, and it does not cancel in the product.

**Full scale.** The same script trained on chunks 10–19 (about 18 million words, 20 times more than half a chunk) and tested on the same 2,820 tasks of chunk 2. For leak, chunk 2 is added to training: it is one chunk out of eleven, so the task window is diluted by other counts more than on a single chunk.

| normalisation | product, gen | product, leak | sum, gen | sum, leak |
|---|---:|---:|---:|---:|
| raw counts | 16.74 (8.43) | 27.70 (17.94) | 14.57 | 14.72 |
| rows L2 | 16.74 (8.43) | 27.70 (17.94) | 21.42 | 22.94 |
| rows L1 | 16.74 (8.43) | 27.70 (17.94) | **22.27** | **24.22** |
| columns L1 | 12.09 (8.70) | 42.77 (47.64) | 0.07 | 0.14 |
| columns L1 → rows L2 | 12.09 (8.70) | 42.84 (47.69) | 0.78 | 1.13 |
| e^PMI | 11.88 (8.38) | **42.98** (47.85) | 0.21 | 0.25 |
| PPMI | 8.05 (6.66) | 22.45 (25.13) | 1.67 | 2.66 |

The picture is the same. Recognition: 27.70 → 42.98% (content 17.94 → 47.85%). Generalisation: 16.74 → 11.88%, an even larger loss than on chunk 2. An interesting detail: on gen, content words are guessed under PMI as well as on raw counts (8.38 against 8.43%). The whole loss falls on frequent targets — punctuation and function words, which dividing at the candidate damps. The best gen result in the whole measurement is the sum of votes with rows L1: 22.27%.

This is the same picture as in the archive on window memory (parts 11–13). Column L2 normalisation in the G vector: leak on content targets 73.40 → 86.17% (context length 15) and 70.21 → 80.85% (length 30); on gen with a memory of 100 thousand windows the changes were within noise. Double normalisation on the rank matrices of the memory: with full memory G 62.50 → 85.42%, the pairing with clouds 89.58 → 99.31%; on honest gen G 10.42 → 7.64%. The conclusion of that report, word for word: "column division sharpens the distinction between specific contexts: it helps to recognise and hinders averaging".

Why, then, does the champion use double normalisation? The champion works in two modes: recall (find where such a context already occurred) and composition (build the answer from statistics when it did not). Switching between them is part 16. In recall mode recognition decides, and there dividing at the candidate gives tens of points. For composition on new text full division gives nothing or hurts, in every measurement I have; partial division helps on a large text (section 6).

## 6. Between rows and PMI: the power α

Dividing at the candidate can be made partial: divide a column not by C_c but by C_c^α. With α = 0 there is no division at the candidate, with α = 1 it is PMI. Smoothing with α = 0.75 is known from work on word vectors (Levy, Goldberg, Dagan, 2015): it damps the inflated PMI of rare words. I checked whether an intermediate α keeps recognition without hurting generalisation. After the column division the rows are normalised by L2 (in a product this step changes nothing, in a sum it is needed).

acc@1, %, z = 2:

| α | 0 | 0.25 | 0.5 | 0.75 | 1 (PMI) |
|---|---:|---:|---:|---:|---:|
| product, leak | 50.04 | 57.38 | 63.58 | 65.78 | 67.38 |
| product, gen | 15.28 | **15.53** | 14.79 | 13.44 | 12.16 |
| sum, gen | **19.57** | 17.66 | 10.78 | 4.26 | 2.02 |
| product, leak, training 10–19 | 27.70 | 33.62 | 39.61 | **43.33** | 42.84 |
| product, gen, training 10–19 | 16.74 | 18.40 | **18.72** | 15.99 | 12.09 |
| sum, gen, training 10–19 | **21.42** | 21.28 | 14.26 | 5.11 | 0.78 |

![Between rows and PMI](../../figures/en/p9_fig03_alpha.png)

*Figure 3. Real data: solid lines — chunk 2, dotted — training on chunks 10–19; 2,820 tasks.*

On chunk 2, recognition grows smoothly with α and generalisation falls smoothly. On gen no α wins: 15.53% at α = 0.25 against 15.28% without division is 7 tasks out of 2,820, within noise.

**At full scale the picture is different.** Partial division at the candidate wins in the product on gen too: α = 0.5 gives 18.72% against 16.74% without division. That is +1.98 points, about three standard errors. On content words the gain is larger: 8.43 → 12.14%. Recognition grows as well: 27.70 → 39.61%. Full division (α = 1, PMI) again loses on gen: 12.09%. My explanation is this. On a small text the inflated PMI of rare pairs outweighs the benefit of damping frequent candidates for any α. On a text 20 times larger there are fewer random rare pairs, and moderate division starts to work. Full division still overshoots.

In the sum of votes, division at the candidate gives no gain in the total at full scale either: 21.28% at α = 0.25 against 21.42% without division. But content words gain there too: 14.77 → 17.08%. The best gen result in the whole measurement is still the sum with rows L1 (22.27%). Checking partial division in the product on a finer α grid and in the champion is the next step.

## 7. Why not PPMI

*In plain words: P6.*

The usual path in work on word vectors is PPMI: take PMI and set negative values to zero. It is known, for example, that a popular way of training word vectors (word2vec, SGNS) implicitly factorises a shifted PMI matrix (Levy, Goldberg, 2014). I do not do this.

**How much is cut.** On chunk 2, PMI > 0 for 92.35–93.35% of pairs depending on the rank (d = 1: 92.62%). On the whole corpus ~~(1.09 bn non-zeros in 15 rank matrices, my August 2026 report) it is 81.4% at distance 1 and 88–91% at distances 2–5~~ (rank matrices R01, R02, R08, R15, 256 M non-zeros) it is 77.30% at distance 1, 79.93% at distance 2, 83.57% at distance 8 and 85.05% at distance 15 (I found the error in the earlier numbers later, when repeating the measurement with the published code in part 10). The minimum for adjacent words makes sense: immediate adjacency is most constrained by grammar. On a small corpus the share is higher, because many pairs are seen once, with rare words, and their PMI is large. So the cut removes ~~between 7 and 19%~~ from 7% (chunk 2) to 23% (whole corpus, distance 1) of links from every row (I found the error later, in part 10).

**Why this hurts the product.** The product needs a candidate linked to all context words. If each row loses its own part, the intersection quickly empties. The share of tasks where all context rows share a candidate:

| | all pairs | only PMI > 0 |
|---|---:|---:|
| gen | 57.13% | 22.13% |
| leak | 100.00% | 32.30% |

The product's accuracy follows: 12.13 → 10.25% on gen and 67.38 → 41.88% on leak. Two hard filters — a cut in every row and an intersection of rows — are incompatible. The cut can be applied instead of the intersection or to a finished result, but not together with it.

![Why we do not cut pairs "rarer than chance"](../../figures/en/p9_fig04_ppmi.png)

*Figure 4. Left — the share of pairs with PMI > 0 by rank: chunk 2 (real data) and the whole corpus (my report). Right — the share of tasks with a non-empty intersection of rows, chunk 2.*

**Where PPMI is useful.** For word similarity, not for intersection. In summer 2026 I checked whether the model tells interchangeable words from random words of the same frequency. Interchangeable words are those that fill the same "hole" in the corpus between identical neighbours on the left and on the right: "between the rivers ___ and …" → Neva, Ingulets, Manych, Psel. On the raw cloud neither cosine nor rank told them apart: 1.06 and 1.09 times, and the cosine of two random words was 0.736 — everything drowned in commas and prepositions. After PPMI the cosine of random pairs fell to 0.077, and the separation grew to 1.42 times by cosine and **2.54 times by rank**.

## 8. Mistakes that cost me time

**Column division without a second step.** In July 2026 I tried column L2 normalisation wherever vectors are compared: in window selection and in clouds. It lost, and I almost closed the direction. A few days later it turned out that the row step was missing: with it, the cloud beat both single normalisations (section 4). Lesson: column division changes the row norms, and if the consumer adds rows, they must be equalised again.

**A "gen" that was recognition.** In the same July report I compared normalisations on a memory of the whole of chunk 2, treating it as generalisation: G with row normalisation 35.71%, with column normalisation 33.77%. A few days later it turned out that the memory was built with a step of one word, so the window of every task lay in it verbatim. With its own window excluded, content targets fell from 63.64 to 7.57%. These two numbers are not gen, and in part 1 I mistakenly labelled them as gen. Lesson: exclude the task window from memory and check it by coordinates, not by the mode's name.

**86.17% is not PMI.** In part 1 this measurement sits next to PMI, but in it rows were divided by columns with L2, not L1, so it is not the exact PMI formula. It shows that dividing at the candidate pays off for recognition (leak), not that exact PMI gives exactly 86.17%. I have clarified the table of part 1.

**Do not replace zeros with a constant.** Division is done only for non-zero totals, the logarithm is taken only of stored values. Replacing zero by a small number turns "no link" into "a weak link". I know the price from a measurement in part 1: when shared zeros in cloud comparison were replaced by a constant 0.01–0.1, the gap between "own" and "other" shrank from 13.8% to 0.3%.

**Two generations of matrices with the same names.** Rank matrices built with through separators and with the hinge rule lay in files with the same names. Some comparisons of normalisations turned out to be out of sync: window selection on one set of matrices, G on another. Lesson: check matrices by the number of non-zeros, not by the file name.

## 9. What has already been tested

### What worked

| what | result | conditions |
|---|---|---|
| e^PMI = "rows L1 → columns L1 × N" (new measurement) | agreement to 1.8·10⁻¹⁵ | all 15 rank matrices of chunk 2 |
| The residual of double normalisation is constant across a row, of the reverse order — down a column (new measurement) | spread ≤ 3.6·10⁻¹⁵ | same |
| Dividing at the candidate in a product of rows, leak (new measurement) | 50.04% → 67.38% @1; content 39.21 → 68.10%. Full scale: 27.70 → 42.98%; content 17.94 → 47.85% | chunk 2 and training 10–19, 2,820 tasks, ranks 1–15, z = 2 |
| Partial division at the candidate C^0.5 in a product, gen, full scale (new measurement) | 16.74% → 18.72% @1; content 8.43 → 12.14% | training on chunks 10–19, test 2,820 tasks of chunk 2 |
| Column L2 normalisation in the G vector of window memory, leak | 73.40 → 86.17% (context 15), 70.21 → 80.85% (context 30) | content targets; memory of 100 thousand windows of chunk 1 |
| Double normalisation of rank matrices, full memory (recognition) | G 62.50 → 85.42%; pairing with clouds 89.58 → 99.31% | 144 tasks on content words |
| Double normalisation of the past cloud (cosine) | 4.59% against 3.21% (rows), 2.52% (columns L1), 1.83% (columns L2) | honest gen, 1000 tasks |
| PPMI for word similarity | rank separates interchangeable words 2.54 times (raw cloud 1.09) | pairs from one "hole" against random pairs of the same frequency |

### What did not work

| what | result | conditions |
|---|---|---|
| Full division at the candidate (PMI) in a product, gen (new measurement) | 15.28% → 12.13% @1; full scale 16.74 → 11.88% | chunk 2 and training 10–19, 2,820 tasks |
| The same in the G vector of window memory, honest gen | 10.42 → 7.64% (G), 8.33% (pairing) | chunk-2 memory with the own window excluded |
| Column division in the sum of votes (new measurement) | 0.1–2.5% @1 against 19.57% for rows L2 | chunk 2, gen |
| Partial division C^α on gen on a small text (new measurement) | best 15.53% (α = 0.25) against 15.28% without division — noise; at full scale — a gain (see above) | chunk 2, 2,820 tasks |
| PPMI cut in a product (new measurement) | a shared candidate in 22% of tasks instead of 57%; 12.13 → 10.25% (gen), 67.38 → 41.88% (leak) | chunk 2 |
| Reverse order "rows → columns" in a product (new measurement) | 11.95% against 12.16% (gen), 65.96 against 67.38% (leak) | chunk 2 |
| Column division in the cosine of window selection | parity or worse: pool @100 89.44 → 86.62%; on a chunk-2 memory 65.00 → 51.56%; double normalisation in the positional selection matrix 8.30 → 6.10% | window memory, leak and honest gen |
| PVS normalisation (σ = 1 and σ = 1500) instead of L2 | same result as L2 | BPE, 1000 positions |

### What has not been measured

- Partial division C^α on a finer α grid and combined with a weight z > 2.
- L1 against L2 at the column step for rank matrices in window memory.
- IDF in logarithmic form, log(N/C_c), instead of linear — in the cosine of window selection.
- Partial division C^α in window memory and in the champion.
- The filter "output a prediction only above the independence level", which the absolute zero of PMI makes possible (part 1, section 4).

## 10. How to reproduce

Everything runs from the root of the clone; default paths are repository folders (list of paths — [`docs/DATA_PATHS.md`](../../DATA_PATHS.md)). You need numpy, scipy and matplotlib from `requirements.txt`. For chunk 2 the data are already in the repository.

| command | what it does | time |
|---|---|---|
| `python scripts/part09/norm_pmi.py` | identity checks and gen tables (sections 2, 3, 5–7) | ~1.5 min |
| `python scripts/part09/norm_pmi.py --leak` | leak tables | ~1.5 min |
| `python docs/figures/make_part09_figures.py` | figures of this part | seconds |

Full scale:

| command | what it does |
|---|---|
| `python scripts/fetch_data.py --what streams --chunks 10-19` | lemma streams of chunks 10–19 from Hugging Face |
| `python scripts/part09/norm_pmi.py --train-chunks 10-19` | training on chunks 10–19, test — 2,820 tasks of chunk 2 (gen); ~3 min on my Mac |
| `python scripts/part09/norm_pmi.py --train-chunks 10-19 --leak` | the same with chunk 2 added to training (leak); ~3 min on my Mac |

The results used for the figures are in `data/part09/` (`norm_pmi_chunk2.json`, `norm_pmi_chunk2_leak.json`, full scale — `norm_pmi_train10-19.json`, `norm_pmi_train10-19_leak.json`); the script writes its results to `data/work/part09/`. The archive numbers of figure 4 (whole corpus) are written into the figure script with their source.

## 11. What comes next

Part 10 — PMI without counts. If the normalised forms of both orders are stored, PMI is restored ~~up to one constant for the whole matrix~~ completely, including its zero (refined 25.12.2026, the zero is checked on chunk 2), and the global order of all pairs becomes known exactly. There, too, is the condition under which this holds (connectivity of the support) and the check on four matrices of the full corpus.

---

*Numbers come from my working reports (July — August 2026) and from new runs of the published code on chunk 2 and with training on chunks 10–19. Figure 1 is computed on an example; figures 2, 3 and the right part of figure 4 are real data (chunk 2, full scale as dots); the left part of figure 4 is chunk 2 plus numbers from my whole-corpus report. The figures are rebuilt by `docs/figures/make_part09_figures.py`. Code — PolyForm Noncommercial 1.0.0: free for research, education and non-commercial purposes; commercial use under the author's licence (see `COMMERCIAL.md`). Chunk-2 data are derived from Wikipedia — CC BY-SA 4.0. Publications: channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion: group [t.me/sequence_memory](https://t.me/sequence_memory).*
