# ENGRAMS, part 10. PMI without counts: one constant for the whole matrix

*Series "ENGRAMS: sequence memory". Part 10 of 19. The measurement script, results, figures and all numbers are in the repository, tag `part-10`.*

> ## 🤝 Why we are opening this work
>
> **The goal of this publication is to build a community: a group of people who find this work interesting and would like to join the project.** The code, results and open questions are published so that they can be checked, developed and explored together. If you are interested, write in the discussion group [t.me/sequence_memory](https://t.me/sequence_memory) or open an issue in this repository. The parts of the series appear in the channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion happens in the group @sequence_memory linked to the channel. This way the parts follow one another in the channel and do not get lost among questions and comments.

In part 9 I showed that two divisions in a row, by the row total and by the column total, give exactly e^PMI, and that the order of the divisions leaves an unknown constant: one per row or one per column. This part is about what to do when the original counts are gone and only a normalised matrix is left. How to restore PMI, when this is needed and when not, and what follows from it for the strict product of part 8.

## In plain words

This section is for readers who do not know the project's terms. No formulas. The same material follows in detail and with numbers, and references like (P2) point back here.

What the system does. It reads text and learns to guess the next word. It learns without a neural network: it only counts which words stand next to each other and at what distance (parts 1 and 7). For every distance there is a table: a row is a context word, a column is a candidate word, a cell holds how many times the candidate stood after that word at that distance. In part 9 the cell values were divided by row and column totals. This gave the number "how many times more often than chance the pair occurs" (PMI).

### P1. What is lost when the counts are thrown away

Count tables are large. After the division one would like to keep only the result. But together with the counts the row and column totals disappear. Without them one can no longer tell whether a pair occurs more often than chance. The boundary "as by chance" is shifted in every row by its own unknown number. Cells inside one row can be compared. Cells of different rows cannot.

### P2. A small cheat sheet

One can keep next to the table a single column of numbers: one number per context word. It works like an exchange rate for each row. With it any cell is converted back into "how many times more often than chance", exactly. The column takes less than a megabyte. The counts themselves are no longer needed.

### P3. Two tables instead of a cheat sheet

One can divide in two orders: first by columns, then by rows, or the other way round. If both tables are kept, comparing them gives all the corrections at once. ~~One number for the whole table remains unknown.~~ One number for the whole table is left to find, and the same two tables give it. An example. Two sellers record the same purchases, each in their own units. Comparing many identical purchases, one can find all the conversion rates except one common factor. ~~To find that one too, a single real total is enough.~~ That one can be found too, without asking for anything else. In the table "how many times more often than chance", the average of every column, with each context word counted as many times as it occurred, always equals one. Only one common factor fits. (I found the error later; the result was refined on 25.12.2026, details in section 3.)

### P4. When this does not work

Only things connected by a chain of shared cells can be compared. If a rare word met only another rare word and nothing else, this pair is a separate small island with its own unknown. In a large corpus such islands are almost absent. In a small one there are hundreds of them, but they hold less than 0.15% of the pairs.

### P5. Who needs it

If the answer is obtained by multiplying rows (part 8), a common factor of a row changes nothing: nothing needs to be restored. If the values are added, the boundary "as by chance" matters. A pair below it votes against the candidate, a pair above it votes for. Move the boundary and the answer changes. In my measurement the sum without the correction guesses almost nothing.

### P6. The strict product is the same sum

Multiplying rows as in part 8 can be written as a sum where a very large number is added to every pair. The larger the addition, the more it matters how many context words have the candidate at all, and the less it matters how strongly the candidate is linked to them. With an addition of 10 the sum already gives exactly what the product gives.

---

The detailed account follows.

## 1. What is left of PMI after normalisation

*In plain words: P1.*

Notation as in part 9: M[t, c] is the count of the pair "context word t → candidate c" in the rank matrix of one distance, R_t and C_c are the row and column sums, N is the total, e^PMI = M·N / (R_t·C_c).

A single normalised form knows PMI only up to a constant along one axis:

- order "columns → rows" (divide by C_c first, then by any row norm S_t): PMI = log B + ρ_t, where ρ_t = log S_t + log N − log R_t;
- order "rows → columns" (divide by R_t first, then by a column norm σ_c): PMI = log Y + κ_c.

That is V unknowns: with a vocabulary of 100,005, a hundred thousand. Within a row the order of candidates by B equals the order by PMI. Across rows it does not.

For the product of rows this is enough: the row constant is the same for all candidates and does not affect the choice (part 9, section 4). For other consumers it is not.

## 2. Storage with a correction vector

*In plain words: P2.*

The first way out is to keep a vector ρ of length V next to B. PMI is restored exactly: PMI = log B + ρ_t, only for the stored non-zero cells. Zeros stay zeros, sparsity does not change.

Check on 15 rank matrices of chunk 2 (form "columns L1 → rows L2", as in the champion): the restoration error is at most 4.7·10⁻¹⁵ in float64. If the matrix itself is stored in float32 and ρ in float64, the error is at most 6.0·10⁻⁸, with no order violation on 2 M random pairs of each matrix. The vector ρ for V = 100,005 takes 0.76 MB.

The normalised matrix itself weighs as much as the counts. The gain is not in size but in the fact that the counts are no longer needed next to it: one can distribute only normalised matrices and the vector.

## 3. Two forms — one constant

*In plain words: P3.*

The second way out is to keep both forms, both with an L1 second step:

- B = e^PMI / row sum of e^PMI ("columns → rows"),
- Y = e^PMI / column sum of e^PMI ("rows → columns").

Their ratio is B / Y = k_c / r_t, where r_t and k_c are the row and column sums of the matrix e^PMI. In part 9 I warned that dividing one form by the other as a weight degenerates: the count cancels. Here the ratio is used differently — as an equation for the corrections. Its logarithm is an additive model

  log(B / Y) = b_c − a_t,

defined on every non-zero cell. It is solved by iterative centring: in turn, subtract the mean residual per row from a and add the mean residual per column to b, until the residual is below 10⁻¹². Then

  e^PMI = B · e^(a_t) · λ,

where λ is **one** ~~unknown~~ constant for the whole matrix instead of a hundred thousand. It, too, is found from the two forms (refined 25.12.2026, see below).

![Two forms instead of counts: one constant is left, and the forms themselves give it](../../figures/en/p10_fig01_two_forms.png)

Figure 1 shows a 3×3 example (computed, not measured). Cell (0, 1): B = 0.250, e^(a₀) = 1.155, λ = 3.029, and 0.250 · 1.155 · 3.029 = 0.875 — the same e^PMI as in part 9.

Consequences:

1. **The order of all pairs by PMI is known exactly**, including pairs from different rows and columns. A single form does not give this.
2. The independence boundary reduces to one threshold θ = −log λ.
3. ~~θ is found from any single known value: the total number of pairs N, one row or column total, one known PMI value. An external estimate of the share of pairs above the boundary also works, but more coarsely (section 6).~~ θ is found from the two forms themselves, without a single external value. A known N or one known total only gives it faster. (I found the error later; the result was refined on 25.12.2026.)

**How to find λ without external values (refined 25.12.2026).** Let p(t) = R_t / N be the share of the context word in the text. In e^PMI the average of every column with weights p(t) is exactly 1:

  Σ_t p(t) · e^PMI(t, c) = Σ_t M[t, c] / C_c = 1.

After the centring the matrix X = B · e^(a_t) = e^PMI / λ is known. I solve the system Xᵀ·p̂ = 1. It is satisfied by p̂ = λ·p, and all p(t) sum to 1, so

  λ = Σ_t p̂(t).

Even if the system has several solutions, their sum is the same. The same rule holds for rows: X·q̂ = 1. Hence Σp̂ = p̂ᵀ·X·q̂ = Σq̂ for any solution p̂.

In the 3×3 example p̂ = (0.865, 0.865, 1.298), the sum is 3.029 — the same λ as in Figure 1. On 15 rank matrices of chunk 2, after 1,000 iteration steps, the error of ln λ within the largest component is at most 3.5·10⁻⁵. Relative to N of the whole chunk it is 2.5·10⁻⁴ … 7.7·10⁻⁴: the small islands (0.02–0.08% of occurrences) are not included in this count. I have not measured this step on the whole corpus.

The value of λ itself depends on how the centring solution is pinned: a and b are defined up to a common shift. In my calibration (the centring starts from zeros) λ·V on chunk 2 comes out as 2.1–3.1·10⁹. This is a property of the calibration, not of the data, so a single value of λ carries no meaning.

## 4. Connectivity of the support

*In plain words: P4.*

The solution is unique up to one constant only if **the bipartite graph of the support is connected**. The graph's vertices are rows and columns, its edges are non-zero cells. If the graph falls apart, every piece has its own constant, and pairs from different pieces cannot be compared. Connectivity is checked in one pass over the non-zero cells.

Refinement of 25.12.2026: the method of section 3 finds the constant of every piece, but relative to the total of that piece alone. To compare pairs from different pieces one must know what share of all occurrences each piece holds. The two forms do not tell this.

| | components | pairs outside the largest | centring iterations |
|---|---:|---:|---:|
| whole corpus, R01 | 4 | 3 | 71 |
| whole corpus, R02 | 2 | 1 | 71 |
| whole corpus, R08 | 1 | 0 | 42 |
| whole corpus, R15 | 1 | 0 | 19 |
| chunk 2, ranks 1–15 | 371–601 | 382–626 (0.05–0.14%) | 125–362 |

In the whole corpus the side components are one edge each: a feature met exactly once, with a word that met nothing else. In chunk 2 there are hundreds of islands, but together they are less than 0.15% of the pairs. The smaller the corpus, the more islands and the longer the centring takes to converge.

## 5. Verification: whole corpus and chunk 2

Whole corpus: four rank matrices counted over all 584 chunks (tokenizer v3, vocabulary 100,005). In August 2026 I checked the restoration on them with my own script; that script was not preserved, so I repeated the measurement with the published code. The number of non-zeros matched the August numbers exactly.

| matrix | non-zeros | deviation from a constant | order violations | time |
|---|---:|---:|---:|---:|
| R01 | 44,602,286 | 1.4·10⁻¹² | 0 of 2,000,000 | 50 s |
| R02 | 71,420,699 | 1.2·10⁻¹² | 0 of 2,000,000 | 77 s |
| R08 | 78,555,009 | 5.5·10⁻¹³ | 0 of 2,000,000 | 52 s |
| R15 | 61,464,042 | 2.1·10⁻¹³ | 0 of 2,000,000 | 21 s |

Deviation is the largest difference between restored and exact PMI after removing one common constant, in the largest component. An order violation is a pair of cells that restored PMI orders differently from exact PMI. In August I compared all pairs with different PMI (30.9–47.5 M per matrix), now 2 M random ones; in both cases there are 0 violations.

Chunk 2, 15 rank matrices, 8.6 M non-zeros: deviation at most 3.3·10⁻¹², order violations 0 of 29,995,178 comparisons.

![Restored PMI matches the exact one](../../figures/en/p10_fig02_restored.png)

Figure 2: 20,000 random pairs of rank 1. All points of the largest component lie on the diagonal. Orange points are pairs of small components: with the constant of the largest component they leave the diagonal. They need their own anchor, and the script takes it from N separately for each.

A side correction to part 9. The share of pairs with PMI > 0 on these four matrices is R01 77.30%, R02 79.93%, R08 83.57%, R15 85.05%. Part 9, following my August description, gave 81.4% for distance 1 and 88–91% for distances 2–5. The new numbers are computed on the same matrices with the published code; I have added a note to part 9. Its conclusion does not change: the PPMI cut removes a noticeable share of links from every row (15–23% on the whole corpus).

## 6. Where the constant changes the answer

*In plain words: P5.*

A consumer for which the constant matters is **the sum of PMI values**: for each candidate I add up PMI over all context rows with weight (1/d)^z. If a row has no such pair, it contributes 0, i.e. "as by chance". A candidate absent from all rows does not take part.

Setup as in part 9: chunk 2, the segmentation rule of part 6 (sentence end, hinge), ranks 1–15, 2,820 tasks whose target is among the 1,000 most frequent lemmas. Gen — tasks of one half of the chunk on matrices of the other half; leak — matrices over the whole chunk. Top-1 accuracy (@1), %:

| variant | gen, z = 0 | gen, z = 2 | leak, z = 0 | leak, z = 2 |
|---|---:|---:|---:|---:|
| exact PMI from counts | 1.70 | 2.41 | 24.72 | 7.06 |
| restored from two forms, anchor N | 1.70 | 2.41 | 24.72 | 7.06 |
| one form without correction | 0.04 | 0.04 | 0.00 | 0.00 |
| threshold from the share "90% of pairs above" | 1.52 | 2.30 | 22.16 | 6.70 |

With training on chunks 10–19 (gen, same tasks): exact 1.06 and 1.60, restored — the same 1.06 and 1.60, one form without correction — 0.00.

![Where the constant changes the answer: sum of PMI values](../../figures/en/p10_fig03_sum_shift.png)

Restored PMI matched exact PMI on every task. Without the correction the sum breaks down: all values of the normalised form are below one, their logarithms are negative, and the candidate present in fewer context rows wins. A threshold from a known share of pairs above the boundary is off by 0.21–0.30 (the real share on chunk 2 is 92–93%, not 90%), and accuracy drops slightly.

An important caveat: the sum of PMI values is a weak predictor in itself. The sum of row shares on the same chunk gives 19.54% (part 9), here it is 2.41%. The section shows not a new method but the place where the constant is indispensable.

## 7. Strict product = sum of shifted PMI

*In plain words: P6.*

The strict product of rows from part 8 is computed as Σ w_d · (log v − log 10⁻¹⁰⁰) over the rows where the candidate has a value. If v = e^PMI, this is

  Σ w_d · (PMI + 230.3).

So the strict product is the same sum of PMI with zero shifted up by 230. A shift s between 0 and 230 turns one into the other smoothly. Measurement, z = 0, @1, %:

| shift s | 0 | 1 | 2 | 3 | 5 | 10 | ≈ 230 (product) |
|---|---:|---:|---:|---:|---:|---:|---:|
| gen, chunk 2 | 1.70 | 2.91 | 6.60 | 8.69 | 10.21 | 10.46 | 10.25 |
| leak, chunk 2 | 24.72 | 37.87 | 51.38 | 58.58 | 64.86 | 68.23 | 69.40 |
| gen, training 10–19 | 1.06 | 2.38 | 4.47 | 6.42 | 7.77 | 8.09 | 8.09 |

With training on 10–19 a shift of 10 already gave exactly the product: 8.09 and 8.09. With the distance weight (z = 2) a larger shift is needed: gen 1.60 / 2.16 / 2.48 / 3.01 / 3.83 / 6.06 for s = 0…10 against 11.88 for the product.

What this means. Every context word that has the candidate at all is worth more than the difference in link strength. Zero PMI ("as by chance") is a natural boundary for meaning, but not the best point for a sum. The strict product works because it counts coverage first and strength second.

Comparison with a known technique — by mechanism. Word-vector work has a "shifted PMI": Levy and Goldberg (2014) showed that word2vec with negative sampling approximates PMI − log k. There the shift goes down: weak pairs fall below zero and are cut. Here the shift goes up: every pair that exists gets a bonus for its mere presence, and the candidate with more coverage wins.

## 8. The 1/V anchor without totals

The third way out needs neither totals nor a second form. After dividing by columns, the mean of every column over all V rows is exactly 1/V: (1/V)·Σ_t M[t,c]/C_c = 1/V. So V·A[t,c] is the ratio of a cell to the mean of its column, and one is the boundary "above average". The link to PMI: log(V·A) = PMI + log(R_t·V/N). This is PMI under the assumption that all context words are equally frequent.

![Why the 1/V anchor fails as a global boundary](../../figures/en/p10_fig04_anchor.png)

On language data this assumption does not hold. The correction log(R_t·V/N) on chunk 2 (rank 1) spreads from −1.1 to +7.3 (10th and 90th percentiles): by Zipf's law word masses differ by orders of magnitude. Therefore:

- the boundary V·A > 1 calls 98.3–100% of pairs "above average" and agrees with the sign of PMI in 91.4–93.4% of cases. This is no better than always answering "yes": PMI > 0 for 92.4–93.4% of pairs;
- if V is taken as the number of non-empty rows (32–49 thousand of 100,005 in chunk 2), the agreement is even lower: 89.0–91.6%;
- the global order of pairs by V·A is only weakly related to the order by PMI: Spearman coefficient 0.44–0.47.

Within a row the 1/V anchor is correct: there the correction is constant, and the order matches PMI. As a global boundary it is not.

In the sum of values it scored higher than exact PMI (gen 8.51% at z = 0, leak 47.66%) — for the same reason as the shift in section 7: almost all its values are positive, and the sum starts counting coverage. This is not the anchor's merit.

## 9. Mistakes that cost me time

- **16 matrix compositions, January 2026.** On BPE (vocabulary 32,041, one neighbour matrix, L2 normalisation) I multiplied the normalised F, B, Fᵀ and Bᵀ in all 16 ways. I hoped that Fᵀ·F would inherit the predictive power of F while also giving a word-similarity matrix for clustering. The best composition, Bᵀ·B, gave 5.0% @1 against 19.0% for F itself; Fᵀ·F gave 2.5%. All eight compositions with a column-normalised matrix on the right gave 0–0.5%. At the time I explained the failure by the lack of a probabilistic meaning in such a matrix. Now it is clearer: a column-normalised form knows a link only up to its own constant in every column (section 1). Without the correction its values in different columns are not comparable. The sample was small: 200 fragments, 5% is 10 hits.
- The value of λ is easy to take for a property of the data. In August I noticed that λ was close to 1/V. In fact λ depends on how the centring solution is pinned and means nothing on its own (section 3).
- I believed that λ necessarily requires at least one real total. This is wrong: e^PMI has an internal rule, the weighted average of every column is 1, and it pins λ (refined 25.12.2026, section 3).
- The 1/V anchor is easy to compute "over the whole vocabulary". In a small chunk half of the rows are empty, and the boundary drifts. But dividing by the number of non-empty rows does not make it a global boundary either (section 8).
- The ratio of the two forms cannot be used as a weight: it is a rank-1 matrix (part 9). It is useful only as an equation for the corrections.
- "Storage without counts" does not mean "less memory". The correction vector is tiny, but the normalised matrix weighs as much as the counts, and two forms twice as much as one.

## 10. What has already been tested

### What worked

| what | result | conditions |
|---|---|---|
| Restoration from two forms, whole corpus (new measurement, repeat of August) | deviation 2.1·10⁻¹³ … 1.4·10⁻¹²; order violations 0 of 2 M per matrix; 200 s for four matrices | R01, R02, R08, R15; 256 M non-zeros |
| The same in August 2026 | deviation 10⁻¹⁵ … 10⁻¹³; violations 0 of 30.9–47.5 M pairs | the same matrices, 212 s |
| The same, chunk 2 (new measurement) | deviation ≤ 3.3·10⁻¹²; violations 0 of 29,995,178 | 15 rank matrices, 8.6 M non-zeros |
| The constant λ from the two forms themselves, no external values (measured 25.12.2026) | error of ln λ ≤ 3.5·10⁻⁵ within the largest component; 2.5·10⁻⁴ … 7.7·10⁻⁴ relative to N of the whole chunk | chunk 2, 15 matrices, 1,000 steps |
| Storing one form and a correction vector (new measurement) | error ≤ 4.7·10⁻¹⁵ (float64), ≤ 6.0·10⁻⁸ (matrix in float32); order violations 0 | chunk 2, 15 matrices |
| Restored PMI in the sum of values (new measurement) | matched exact PMI on every task: 2.41% (gen), 7.06% (leak), 1.60% (training 10–19), z = 2 | 2,820 tasks |
| Shifting the zero of PMI in the sum (new measurement) | monotone growth up to the strict product: leak 24.72 → 68.23% at s = 10 (product 69.40); training 10–19: 1.06 → 8.09% = product 8.09 | z = 0, 2,820 tasks |

### What did not work

| what | result | conditions |
|---|---|---|
| One form without correction in the sum of values (new measurement) | 0.00–0.04% @1 | chunk 2 (gen, leak) and training 10–19 |
| The 1/V anchor as a global boundary (new measurement) | sign agreement with PMI 91.4–93.4% — at the level of always answering "yes"; Spearman with PMI 0.44–0.47 | chunk 2, 15 ranks |
| Threshold from a known share of pairs above the boundary, 90% (new measurement) | θ off by 0.21–0.30; 2.30% against 2.41% (gen) | chunk 2 |
| The sum of PMI values as a predictor (new measurement) | 2.41% against 19.54% for the sum of row shares (part 9) | chunk 2, gen, z = 2 |
| Compositions of the matrices F, B, Fᵀ, Bᵀ (all 16) | best Bᵀ·B — 5.0% against 19.0% for F; eight compositions with column normalisation on the right — 0–0.5%; Fᵀ·F — 2.5% | BPE, vocabulary 32,041, 200 fragments, January 2026 |

### What has not been measured

- The sum of shifted PMI on leak with training on 10–19, and a finer grid of shifts at z = 2.
- Pruning a matrix by a single PMI threshold to save memory: now that the order of all pairs is known, it can be done over the whole matrix instead of row by row.
- The constant λ from the two forms themselves on whole-corpus matrices (the refinement of 25.12.2026 is checked on chunk 2).
- Restoration from two forms whose second step is L2 (here only L1).

## 11. How to reproduce

Everything runs from the root of the clone; default paths are repository folders (list of paths — [`docs/DATA_PATHS.md`](../../DATA_PATHS.md)). numpy, scipy and matplotlib from `requirements.txt` are needed. Chunk-2 data are already in the repository.

| command | what it does | time |
|---|---|---|
| `python scripts/part10/pmi_restore.py --selftest` | 3×3 example and random matrices 60, 150, 500 | seconds |
| `python scripts/part10/pmi_restore.py` | restoration on 15 rank matrices of chunk 2, storage, 1/V anchor, sum of PMI on gen and leak (sections 2–8) | ~3.5 min |
| `python scripts/part10/pmi_restore.py --constant` | the constant λ from the two forms themselves (section 3, refinement of 25.12.2026) | ~1 min |
| `python docs/figures/make_part10_figures.py` | figures of this part | seconds |

Full scale:

| command | what it does |
|---|---|
| `python scripts/fetch_data.py --what streams --chunks 10-19` | lemma streams of chunks 10–19 from Hugging Face |
| `python scripts/part10/pmi_restore.py --train-chunks 10-19` | sum of PMI with training on chunks 10–19, test — 2,820 tasks of chunk 2 (gen) |
| `python scripts/part10/pmi_restore.py --raw <matrix>.npz` | restoration and check on any ready count matrix (scipy.sparse) |

The whole-corpus matrices R01–R15 are not in the repository: 45–79 M non-zeros each. The results behind the tables and figures are in `data/part10/` (`pmi_restore_chunk2.json`, `pmi_constant_chunk2.json`, `pmi_restore_train10-19.json`, `restore_full_corpus.json`); the script writes its results to `data/work/part10/`.

## 12. What comes next

Part 11 — the G vector: how the window memory assembles a prediction from the rank matrices.

---

*Numbers come from my working reports (January and August 2026) and from new runs of the published code on chunk 2, with training on chunks 10–19 and on four whole-corpus matrices. Figure 1 is computed on an example; figures 2–4 are real data. The figures are rebuilt by `docs/figures/make_part10_figures.py`. Code — PolyForm Noncommercial 1.0.0: free for research, education and non-commercial purposes; commercial use under the author's licence (see `COMMERCIAL.md`). Chunk-2 data are derived from Wikipedia — CC BY-SA 4.0. Publications: channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion: group [t.me/sequence_memory](https://t.me/sequence_memory).*
