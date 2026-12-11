# ENGRAMS, part 8. Zipf weights: how much quieter far words should be

*Series "ENGRAMS: sequence memory". Part 8 of 19. The measurement script, results, figures and all numbers are in the repository, tag `part-08`.*

> ## 🤝 Why we are opening this work
>
> **The goal of this publication is to build a community: a group of people who find this work interesting and would like to join the project.** The code, results and open questions are published so that they can be checked, developed and explored together. If you are interested, write in the discussion group [t.me/sequence_memory](https://t.me/sequence_memory) or open an issue in this repository. The parts of the series appear in the channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion happens in the group @sequence_memory linked to the channel. This way the parts follow one another in the channel and do not get lost among questions and comments.

Part 7 put word pairs into one matrix per distance. There I showed only two cases, no weight and the weight (1/d)², and left the choice of weight for this part. Here I look at how much quieter far words should be, at three ways to apply the weight, and at why a weight that helps in one place of the model hurts in another.

> **A note on word forms.** While I was preparing this part, new data appeared on a tokenizer built on word forms: a stream of word forms instead of a stream of lemmas, and proper names moved into class tags. They change some conclusions of parts 4–5. I will publish them separately once the full-scale check is finished. All numbers in this part are obtained on lemmas, vocabulary v3, as in parts 4–7.

## In plain words

This section is for readers who do not know the project's terms. No formulas. After it comes the same material in detail and with numbers; references like (P2) point back here.

What the system does. It reads text and learns to guess the next word. It learns without a neural network: it only counts which words stand near each other and at what distance (parts 1 and 7).

### P1. Why a weight

To guess the next word, the model asks every word before the gap: "what usually comes after you at this distance?" The neighbouring word knows more than a word ten places back. If all votes are equal, the winners are words that occur everywhere: the comma, "and", "in". So I make the vote of a far word quieter.

### P2. How fast it gets quieter

The law resembles Zipf's law. The second word weighs 2^z times less than the first, the third 3^z times less, and so on. I call the number z the **exponent**, or steepness. With z = 0 there is no weight and all votes are equal. The larger z is, the faster the votes fade. Experiments show that accuracy grows up to z = 2–3 and hardly changes after that.

### P3. Three ways to apply the weight

1. **One common table.** The counts of all distances are added into one table, and each distance enters with its own weight. After the addition the distance is erased.
2. **One table per distance** (part 7). The weight is applied at the moment of guessing: the vote of the table for distance 5 is simply multiplied by the weight of distance 5. To try another weight, the tables do not have to be recounted.
3. **A blurred distance.** The word at distance d votes with its own table, but the tables of neighbouring distances, d−1, d+1 and further, are mixed in more quietly.

A simple analogy. The first way is one common list of acquaintances marked "how close". The second is a separate list for every degree of closeness. The third is the list for degree d with a little of the neighbouring degrees mixed in.

A neural analogy. Let every word be a neuron. In the second way the neuron has, for each distance, its own set of links to all other neurons. With R distances and N neurons, the neuron has R·N links: the champion has 15 distances, that is 15 links to every other word. In the first way the links of all distances are merged into one set of N links, and the neuron no longer knows at what distance the neighbour stood. In the third way the links of distance d are slightly mixed with the links of neighbouring distances.

### P4. Where the weight hurts

The weight is good when one best word has to be chosen. It is harmful when two sets of words are compared for similarity: a steep weight leaves only one or two nearest words of each set, and there is nothing left to compare. And the weight must not be applied twice. If the decay is already there, a second weight leaves only the neighbouring word of the whole context.

### P5. What remains open

A steep weight works well near the gap and makes everything far away invisible. How to give a voice to the distant topic of the text without spoiling the near accuracy is an open problem. I am working on it, but there is no solution yet. It can be sought by analogy with how transformers and other well-known architectures solve this problem. It is an invitation for those who want to join.

---

The detailed exposition follows.

> **L2 only.** As in part 7, matrix rows here are normalised by L2 only. Parts 9 and 10 are devoted to double normalisation.

## 1. The distance weight and two numberings

In part 1 I wrote the distance weight in general form: ((1+c)/(1+d))^z. Two special cases occur in the series:

- **(1/d)^z, d = 1 for the adjacent word.** The new measurements of parts 6–8 use it.
- **(1/(d+1))^z.** The champion's matrices and almost all archive experiments used it. The adjacent word gets the weight 1/2^z.

The notation is the same throughout this part: d is the distance between words (the rank), R is how many distances (ranks) the query uses, z is the weight exponent.

Shifting the numbering is not the same as changing the exponent. (1/d)² and (1/(d+1))³ have almost the same shape: rank 2 weighs 0.25 and 0.30 of rank 1. (1/(d+1))⁵ is noticeably steeper: 0.13. On far ranks the difference is huge. With (1/(d+1))⁵, rank 30 weighs 3.5·10⁻⁸ and rank 1 weighs 0.031, about a million times more (fig. 1). *In plain words: P2.*

![Distance weight: how much quieter far words are](../../figures/en/p8_fig01_weights.png)

*Fig. 1. Computed from the formula, not measured. Weights of ranks 1–30 for three laws, log scale.*

## 2. How the exponent 5 was chosen, and what was wrong with that choice

**Autumn 2025, BPE, one matrix.** I built one co-occurrence matrix with distance weights and tried the exponents 0.1 / 0.5 / 5 / 10. The best was z = 5: at 0.1 and 0.5 accuracy dropped about twofold, at 10 by 2–3 %. I quoted this number in part 1. The report did not keep a table for each z.

When I went through it for this part, it turned out that the grid compared more than exponents. The four matrices of the grid have different numbers of non-zero cells: 311, 349, 819 and 106 million. A weight does not change which cells are non-zero: with the same pairs this number would be the same. So the matrices were counted on different data. The second grid of that time (30.11.2025) shows the same. Judging by matching numbers, its z = 5 row coincides to the hundredth with a run on 100 chunks where the test chunk was part of training, while the 1 / 3 / 10 rows coincide with a run on 700 chunks. On one matrix the series z = 1 / 3 / 5 / 10 is almost flat: 47.00 / 46.34 / 47.05 / 45.81 (Acc@100). "Five wins" was a property of the matrices, not of the exponent.

**July 2026, the champion.** The champion's positional matrix (the sum of ranks 1–30 weighted (1/(d+1))⁵) was built with this exponent and stayed in it, at the stage of window selection in memory.

**December 2026, a grid on one matrix.** In part 6 I scanned the exponent on the same matrices: accuracy grows to a plateau and then does not change. The plateau starts at z = 2 for (1/d)^z and at z = 3 for (1/(d+1))^z. The exponent 5 lies on the plateau. The result: the number 5 turned out to be acceptable, but it was chosen for the wrong reason. In the table of part 1 I added a reference to this section.

## 3. Three ways to apply the weight: a new measurement

*In plain words: P3.*

**Setup.** As in parts 6–7. Chunk 2 is split in halves: tasks of one half are checked on matrices built from the other half (gen within the chunk). 2,820 working tasks of part 2 (the target is among the 1,000 most frequent lemmas). Boundary: end of sentence, hinge; the query is cut by the same rule. Context words are at distances 1–15, as in the champion. Rows are normalised by L2.

- **Way 1, one matrix:** M_z = L2(Σ_d (1/d)^z · ΔF_d), d = 1–15. Every context word votes with a row of M_z. Two query variants: all words vote with weight 1, or the word at distance d votes with weight (1/d)^z.
- **Way 2, rank matrices:** the word at distance d votes with the row of L2(ΔF_d) with weight (1/d)^z. Votes are added.
- **Way 3, a peak at depth:** the word at distance d votes with the row of L2(Σ_k (1/(1+|k−d|))^s · ΔF_k), k = 1–30, with weight (1/d)^z. Here k are the distances of the neighbouring matrices mixed into the matrix of distance d. The peak steepness s sets how many of them are mixed in. Links with k > d are the links "beyond the peak" I wrote about in part 1.

acc@1, % (in brackets: words only, no punctuation):

| z | way 1, weight in the matrix only | way 1, weight in the query too | way 2, sum of votes |
|---:|---:|---:|---:|
| 0 | 11.06 (0.00) | 11.06 (0.00) | 13.55 (3.17) |
| 0.5 | 11.21 (0.27) | 11.63 (0.54) | 14.72 (4.94) |
| 1 | 12.30 (1.88) | 14.15 (4.03) | 17.94 (9.67) |
| 2 | 12.13 (3.81) | 17.87 (12.14) | **19.57** (14.02) |
| 3 | 10.74 (4.89) | 18.51 (13.59) | 19.43 (14.29) |
| 5 | 9.54 (5.42) | 18.87 (14.29) | 19.26 (14.07) |

Way 3 (z = 2): s = 1 → 16.52 %, s = 2 → 19.15 %, s = 3 → **19.72 %**, s = 5 → 19.57 %. Without a weight over d (z = 0) all peak variants give 12.66–13.51 %.

![Three ways to apply the weight](../../figures/en/p8_fig02_three_ways.png)

*Fig. 2. Left: ways 1 and 2 by exponent z, and the part 6 grid in the d+1 numbering; dotted lines: training on chunks 10–19. Right: way 3 at z = 2 by peak steepness. Test: 2,820 tasks of chunk 2.*

What this shows:

- **Way 2 is the best and the simplest.** Plateau from z = 2. The weight is applied only at query time, so trying another exponent does not require rebuilding the matrices.
- **Way 1 needs the weight both in the matrix and in the query.** With the weight in the matrix only, a steep exponent hurts: at z = 5 accuracy is 9.54 %, lower than without a weight (11.06 %). The reason: all 15 context words vote equally loudly with rows dominated by the nearest neighbours of those words. With the weight in the query too, 18.87 %, below way 2. At full scale this variant catches up with way 2 at z ≥ 3 (21.45 % against 21.60 %), but the matrix has to be rebuilt for every exponent. Without a weight the single matrix guesses no words at all (0.00 %): only punctuation wins.
- **The peak at depth gave no gain.** With a steep peak (s ≥ 3) way 3 equals way 2: 19.72 % against 19.57 %, a difference within noise (the standard error is about 0.75 points). With a flat peak it is worse: 16.52 % at s = 1. Mixing in neighbouring distances, including the links "beyond the peak", blurs the address that gives rank matrices their advantage. A check with a window of ±5 ranks instead of ±30 gives the same: 19.65 %. At full scale there is no gain either: 21.17 % against 21.42 % for way 2.
- **Shifted numbering.** The part 6 grid in the d+1 numbering repeats way 2 with the exponent shifted by about one: plateau from z = 3 (19.75 %).

**Full scale.** The same script with training on chunks 10–19 (about 18 million words, 20 times more than half a chunk) and testing on the same 2,820 tasks of chunk 2. Chunk 2 is not part of training; this is gen. The peak was computed only for s = 3, with a window of ±5 ranks.

| z | way 1, weight in the matrix only | way 1, weight in the query too | way 2, sum of votes |
|---:|---:|---:|---:|
| 0 | 11.21 (0.00) | 11.21 (0.00) | 13.51 (3.11) |
| 0.5 | 11.45 (0.16) | 11.84 (0.54) | 15.04 (4.73) |
| 1 | 12.45 (1.99) | 14.08 (3.76) | 18.19 (8.22) |
| 2 | 12.30 (3.60) | 20.39 (13.59) | 21.42 (14.77) |
| 3 | 10.60 (4.35) | 21.45 (15.47) | **21.60** (15.52) |
| 5 | 9.40 (4.62) | 21.38 (15.63) | 21.56 (15.68) |

The picture is the same as on chunk 2, only two points higher: way 2 reaches its plateau from z = 2 (21.42 → 21.60 → 21.56 %), way 1 with the weight in the matrix only falls below the no-weight level (9.40 % at z = 5), and the peak at depth gives no gain.

### Addendum to part 7: full scale

In part 7 I left open the measurement with training on 20 chunks: the July experiment gave the flat matrix an advantage over ranks, and the new measurement on chunk 2 showed the opposite. The same run (training on chunks 10–19, test on chunk 2) also computed the tables of part 7:

| what | chunk 2, halves | training 10–19 |
|---|---:|---:|
| forwards, ranks 1–15, no weight | 13.55 | 13.51 |
| forwards, ranks 1–15, (1/d)² | 19.57 | 21.42 |
| forwards, (1/d)², best number of ranks R | 19.65 (R = 3) | 22.09 (R = 2) |
| backwards via B, ranks 1–15, (1/d)² | 19.83 | 21.28 |
| backwards, normalised F transposed | 0.80 | 0.65 |
| one flat matrix 1–15, (1/d)² / no weight | 11.81 / 11.06 | 11.88 / 11.21 |

acc@1, %; 2,820 tasks forwards, 2,002 backwards. The conclusions of part 7 held at full scale: rank matrices beat the flat one almost twofold (21.42 % against 11.88 %), the model guesses backwards as well as forwards, the order "transpose, then normalise" is mandatory, and with a weight the plateau comes at ranks 2–3. The contradiction with the July measurement remains only for its own setup: there the flat matrix counted pairs over the whole sentence with no distance limit, and the test was on chunk 25.

## 4. Sum and product: the weight as a multiplier or an exponent

In way 2 votes are added. In the champion rows are multiplied: this is the geometric mean, the basis of the G vector (part 11). There the weight behaves differently.

**A multiplier in a product does nothing.** Multiplying a row by a number c adds log c in logarithms, the same for all candidates. The order of candidates does not change. After L2 normalisation the multiplier disappears altogether: (c·M)/‖c·M‖ = M/‖M‖. In a product only a weight used as an **exponent** works: the row of rank d is raised to the power (1/d)^z.

**New measurement.** Same setup, a strict product of rows (10⁻¹⁰⁰ is added to every cell; this is almost a hard intersection):

| weight | z = 0 | z = 2 | z = 5 |
|---|---:|---:|---:|
| multiplier of the row | 13.23 | 13.30 | 13.44 |
| exponent | 13.23 | 15.28 | 18.72 |

The multiplier is neutral: the difference is within noise. The exponent works. At full scale the same: multiplier 12.98 / 12.98 / 12.91 %, exponent 12.98 / 16.74 / 21.49 %. The archive says the same: in direct prediction I tried 8 multiplier values (0 / 0.1 / 0.3 / 0.6 / 0.8 / 1 / 2 / 5), and all gave the same numbers to the hundredth (150 tasks).

**A product needs a steeper weight than a sum.** In a soft product (additive 10⁻⁶) the best exponent on chunk 2 is 3 (19.65 %), at z = 2 it is 18.05 %. In the strict product accuracy grows up to z = 5 (18.72 %), and no plateau is visible yet. At full scale the soft product at z = 5 gives 21.77 %, on a par with the sum (21.56 %), and the strict one 21.49 %; at z = 2 both lag behind (19.68 and 16.74 %). A product is an intersection: far words in it do not just vote, they strike candidates out. They have to be muted more strongly.

![Sum and product](../../figures/en/p8_fig03_sum_product.png)

*Fig. 3. Left: the new measurement on chunk 2, the weight as an exponent and as a multiplier in the strict product, with the sum of votes for comparison. Right: the archive grid of rank weights on top of the champion's G recursion.*

**Double decay.** In the champion's G the decay already comes from the order of traversal: every new context word divides the contribution of all previous ones by its own exponent (part 1, section 6; in detail, part 11). In summer 2026 I added rank weights on top of that. The result was a monotonic decline (leak, chunk 1, 284 tasks):

| z | 0 | 0.5 | 1 | 2 | 3 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| acc@1, % | **41.55** | 40.85 | 36.62 | 26.06 | 23.24 | 20.77 |

At z = 5 rank 2 weighs 1/243 of rank 1, and G degenerates into a bigram: everything beyond the adjacent word is switched off. Lesson: decay must be set in one place. *In plain words: P4.*

## 5. Where Zipf, and where linear weights

The same weights are used not only in matrices but also in memory "bags": sets of words around a retrieved piece of text. Bags are covered in parts 12–13; here only the rule and three numbers:

| where | what was compared | acc@1, % | conditions |
|---|---|---:|---|
| continuation bag: one best word is taken from it (argmax) | Zipf vs linear weight | **46.83** vs 10.92 | leak, chunk 1, 284 tasks |
| window selection bag: compared by cosine | Zipf / binary / linear | 3.52 / 43.31 / **52.82** | leak, chunk 1, 284 tasks |
| cloud union: compared by cosine | weight (1/(pos+1))⁵ vs binary | 4.94 vs **26.16** | leak, chunk 1, 344 tasks, vocabulary v2 |

![Zipf where argmax, linear weights where cosine](../../figures/en/p8_fig04_rule.png)

*Fig. 4. Archive, my July 2026 reports.*

The rule: **Zipf weights where argmax is taken; linear weights where cosine is computed.** In the continuation bag with linear weights the target gets 0.130 and a neighbouring word 0.128: a 1.5 % difference, and argmax errs. With Zipf weights it is 1.0 against 0.031. In a bag compared by cosine it is the opposite: after normalisation a steep weight shrinks the vector to the two or three nearest words, and cosine between such vectors measures the overlap of neighbours, not meaning. *In plain words: P4.*

## 6. The price of steepness: the far zone

With (1/(d+1))⁵, rank 30 weighs 3.5·10⁻⁸. This shows in three archive experiments on the champion (leak, chunk 1):

- **Rank span.** Ranks 1–30, 1–45 and 1–60 gave literally the same result: 74.47 % @1 on content targets, although non-zero cells grew 477 → 521 → 548 million (part 7).
- **A quiet topic cloud.** I added to ranks 1–k a cloud of all far words of the sentence with a weight 10 times smaller than the weight of the last rank, so that the cloud would not "jump over" the ranks. At k = 30 this weight is 3.5·10⁻⁹. After normalisation the cloud vanished: the three matrices for different k coincided numerically, 73.40 % on content targets.
- **A loud topic cloud.** A binary cloud of far ranks (from k+1 to 60, "the word was there or not") as the first factor in G: 75.53 % → 60.6–61.7 % on content targets for any cut-off k = 15 / 30 / 45. Topical words of the text replaced the target; function-word targets suffered most (60.0 % → 50.5 %).

The conclusion of that time: the near zone needs a steep weight, the far zone a flat weight of its own. The requirements "the cloud is quieter than the last rank" and "the cloud affects the answer" are incompatible at z = 5. I am working on this problem, but it remains open. A solution can be sought by analogy with well-known architectures. In transformers the weight of a far word is set not by distance but by its content: the attention mechanism itself decides which word matters for the answer, wherever it stands. There are also schemes where a distance penalty is added to such a content weight. In my model an analogue could be a decay that depends not only on d but also on how strongly the word is tied to the topic of the text. *In plain words: P5.*

## 7. Mistakes that cost me time

**A grid of different matrices.** The conclusion "z = 5 is better" relied on matrices counted on different data (section 2). Lesson: in a parameter grid everything else must be the same, and this has to be checked, for example by the number of non-zero cells.

**Two formulas in one report.** The autumn 2025 report writes the weight as 1/(d+1)^z, and its explanation as exp(−d/z). These are different laws: a power law and an exponential one. The code used the power law.

**A weight in the matrix without a weight in the query.** In way 1 a steep weight in the matrix only is worse than no weight: 9.54 % against 11.06 %.

**A second decay on top of the G recursion.** 41.55 % → 20.77 % (section 4).

**Zipf in bags compared by cosine.** 3.52 % against 52.82 % (section 5).

**Tuning a parameter that affected nothing.** A multiplier of the row in a product is neutral. Eight grid values gave the same numbers before I understood why.

## 8. What has been tested

### What worked

| what | result | conditions |
|---|---|---|
| Weight (1/d)^z in the sum of rank votes (new measurement) | 13.55 % → 19.57 % @1 (z = 0 → 2), plateau from z = 2 | gen within chunk 2, 2,820 tasks |
| The same at full scale | 13.51 % → 21.42 % @1 (z = 0 → 2), plateau from z = 2 | training on chunks 10–19, test 2,820 tasks of chunk 2 |
| Ranks vs the flat matrix at full scale (addendum to part 7) | 21.42 % vs 11.88 % @1; backwards via B 21.28 % | training on chunks 10–19, 2,820 / 2,002 tasks |
| Weight as an exponent in the product of rows (new measurement) | 13.23 % → 18.72 % @1 (z = 0 → 5); at full scale 12.98 % → 21.49 % | chunk 2 and training 10–19, 2,820 tasks |
| One matrix with the weight in both the matrix and the query (new measurement) | 11.06 % → 18.87 % @1 (z = 0 → 5), below way 2; at full scale 21.45 % at z = 3, level with way 2 | chunk 2 and training 10–19, 2,820 tasks |
| Positional matrix weighted (1/(d+1))⁵ vs one matrix and a flat cloud | 17.34 % vs 15.03 % and 8.96 % @1 | vocabulary v2, gen, chunk 2, 346 tasks |
| Zipf in the continuation bag (argmax) | 46.83 % vs 10.92 % with linear weights | leak, chunk 1, 284 tasks |
| Linear weights in the selection bag (cosine) | 52.82 % vs 3.52 % with Zipf | leak, chunk 1, 284 tasks |

### What did not work

| what | result | conditions |
|---|---|---|
| Rank weights on top of the champion's G recursion | 41.55 % → 20.77 % (z = 0 → 5), monotonic | leak, chunk 1, 284 tasks |
| A multiplier of the row in a product | 8 values identical to the hundredth; new measurement 13.23 / 13.30 / 13.44 % (full scale 12.98 / 12.98 / 12.91 %) | direct prediction, 150 tasks; 2,820 tasks |
| A steep weight in the matrix only (way 1, new measurement) | 9.54 % at z = 5 vs 11.06 % without weight (full scale 9.40 % vs 11.21 %) | 2,820 tasks |
| Peak at depth in the sum of votes (new measurement) | 19.72 % vs 19.57 % (s = 3); 16.52 % at s = 1; full scale 21.17 % vs 21.42 % | chunk 2 and training 10–19, 2,820 tasks |
| Zipf in bags compared by cosine | 3.52 % vs 52.82 %; 4.94 % vs 26.16 % | leak, 284 / 344 tasks |
| A quiet topic cloud at z = 5 | invisible: three matrices coincided numerically, 73.40 % | champion, leak, chunk 1 |
| A binary cloud of far ranks as the first factor in G | 75.53 % → 60.6–61.7 % on content targets | champion, leak, chunk 1, 94 content targets |
| Rank span beyond 30 at z = 5 | 1–30 / 1–45 / 1–60: identical, 74.47 % | champion, leak, chunk 1 |
| The old z grid on BPE | the conclusion "5 is better" is not confirmed: the grid's matrices differed | BPE, 200–400 MB of text |

### What has not been measured

- A peak at depth in the product of rows and in the champion; an asymmetric peak (different steepness before and after d).
- A separate flat exponent for the far zone: an exponent that depends on distance.
- Revisiting the exponent 5 in the champion's positional matrix after the new grid. On the plateau there should be no difference, but this has not been checked.

## 9. Invitation: the peak at depth

In part 1 I promised a script stub and a protocol for the third way. The script is `scripts/part08/zipf_ways.py`, variant `way3_peak`. What has been done: a pilot in the sum of votes on chunk 2, with no gain. What is open:

- the peak in the product of rows, where the weight works as an exponent (section 4);
- full scale: the peak at different steepness and with a wide window (my run: s = 3 only, window ±5);
- an asymmetric peak: links "before" and "beyond the peak" with different steepness;
- the peak as a way to give a voice to the far zone (section 6).

I set the success criterion in advance: a gain of more than two standard errors over way 2 at the same exponent, on new text (gen). If you want to take it on, write in @sequence_memory.

## 10. How to reproduce

Everything runs from the root of the clone; default paths are repository folders (path list: [`docs/DATA_PATHS.md`](../../DATA_PATHS.md)). numpy, scipy and matplotlib from `requirements.txt` are needed. Data for chunk 2 are already in the repository.

| command | what it does | time |
|---|---|---|
| `python scripts/part08/zipf_ways.py` | three ways, sum and product, z grid on chunk 2 (tables of sections 3–4) | ~6 min |
| `python scripts/part06/boundary_rules_quality.py --n-tasks 3000 --query rule --rules sent4:hinge --z 0,0.5,1,2,3,5,10 --offset 0,1` | exponent grid in two numberings (part 6) | ~2.5 min |
| `python docs/figures/make_part08_figures.py` | figures of this part | seconds |

Full scale:

| command | what it does | time |
|---|---|---|
| `python scripts/fetch_data.py --what streams --chunks 10-19` | lemma streams of chunks 10–19 from Hugging Face | depends on the network |
| `python scripts/part08/zipf_ways.py --train-chunks 10-19 --peak-s 3 --peak-window 5` | the same tables with training on chunks 10–19 and testing on chunk 2 | ~19 min on my Mac |
| `python scripts/part07/rank_depth_quality.py --train-chunks 10-19` | the table of the addendum to part 7 | ~2 min on my Mac |

The results behind the figures are in `data/part08/` (`zipf_ways_chunk2.json` and `zipf_ways_train10-19.json`), the full-scale results of part 7 in `data/part07/rank_depth_quality_train10-19.json`; the script writes its results to `data/work/part08/`. Archive numbers for figures 3 and 4 are written into the figure script with their source.

## 11. What comes next

Part 9 is about normalisation: why L2 row normalisation alone is not enough, double normalisation by columns and rows, and the path from it to PMI.

---

*Numbers come from my working reports (autumn 2025 — July 2026) and from new runs of the published code on chunk 2. Fig. 1 is computed from the formula; fig. 2 and the left part of fig. 3 are real data: chunk 2 and my run with training on chunks 10–19; the right part of fig. 3 and fig. 4 are numbers from my reports. Figures are rebuilt by `docs/figures/make_part08_figures.py`. Code: PolyForm Noncommercial 1.0.0, free for research, education and non-commercial purposes; commercial use under a licence from the author (see `COMMERCIAL.md`). Chunk 2 data come from Wikipedia, CC BY-SA 4.0. Publications: channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion: group [t.me/sequence_memory](https://t.me/sequence_memory).*
