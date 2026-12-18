# ENGRAMS, part 11. The G vector: the geometric mean is an «AND», a vector of co-activations over the context

*Series «ENGRAMS: sequence memory». Part 11 of 19. The measurement script, results, figures and every number are in the repository, tag `part-11`.*

> ## 🤝 Why we are opening this work
>
> **The goal of this publication is to build a community: people who find this work interesting and would like to join the project.** Code, results and open questions are published so that they can be checked, extended and explored together. If you are interested, write in the discussion group [t.me/sequence_memory](https://t.me/sequence_memory) or open an issue in this repository. Parts of the series are published in the channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion happens in the group @sequence_memory linked to the channel. This way the parts follow each other in the channel and do not get lost among questions and comments.

Parts 7–10 were about training: how to count rank matrices, how to weight distances, how to normalise and how to get PMI. This part opens the block on inference: how to turn the rows of the context words into a prediction. In part 1 (section 6) I promised the G formula, its readings and the tuning of its exponent here. Here G is a stand-alone predictor: we take the candidate with the largest value of G. How G works as the key of window memory comes in parts 13–14.

## In plain words

This section is for readers who do not know the project's terms. No formulas. The rest of the article says the same in detail and with numbers; references like (P2) point here.

What the system does. It reads text and learns to guess the next word. It learns without a neural network: it only counts which words stand near each other and at what distance (parts 1 and 7). For each word and distance it keeps a list: which words followed it at that distance and how often.

### P1. Voting with «and»

Every word before the gap offers its own list of likely continuations. Only candidates that are in every list at once remain. It is like a present that has to suit the whole family: an option that does not suit even one person drops out.

### P2. A check against memory

Staying in the common list means: this combination has already occurred in the texts read so far. The more has been read, the more often the right word passes the check. If the phrase is familiar, the common list shrinks to a few words and always contains the right one. If the phrase is new and little has been read, the right word may fail.

### P3. Who is louder

Inside the common list the neighbouring word has the loudest voice, a far word a quieter one. The weight drops fast: the third word from the gap barely changes the order. But it still decides who stays in the list at all.

### P4. One zero decides

The root of the product of one and zero is zero. If even one context word has never met the candidate at its distance, the candidate drops out.

### P5. Scale when multiplying

Multiplying lists makes the numbers tiny very quickly. Usually scale is restored by multiplying or dividing. After multiplying, the right way is to take a root, that is, raise to a power. That is why the formula has powers: after every new word the result returns to the scale of a single list.

### P6. A knob that changes almost nothing

I tuned the speed at which far words lose weight for a long time. It turned out: it matters that the weight falls. How fast it falls matters very little.

### P7. A bug nobody saw for a long time

For several months the program did not do what the formula says. A candidate missing from the next word's list did not drop out; it kept its previous score. The «and» quietly turned into soft voting.

---

The detailed exposition follows.

## 1. The formula, scale and the unrolled form

*In plain words: P3, P5.*

Context words are taken from the farthest to the nearest. A word at distance d from the gap gives the row vₖ of the rank matrix for distance d (part 7); rows are L2-normalised. Empty rows are skipped.

G₁ = v₁,  Gₖ = (Gₖ₋₁ · vₖ)^(1/pₖ),  pₖ = a(n)·(k − 1) + 1,  a(n) = 3.895 / (n − 2.633)^0.941 (a = 1 for n < 3).

Here n is the length of the left context back to the sentence start (at most 60) and k is the row number in the traversal. The prediction is the candidate with the largest G. The product is element-wise, so a zero in any row zeroes the candidate.

**Scale.** The geometric mean requires rethinking the scaling operation. On a linear scale, scale is changed by multiplication. On a log scale, scaling turns out to be raising to a power. After normalisation every row value is below one, and the product of rows drives G towards zero. The power 1/pₖ at every step iteratively returns G to the original scale of the vectors after multiplying them. That is why the formula needs normalised matrices: on raw counts (values above one) the same power moves values the other way. Section 5 shows what this does in practice.

**Unrolled form.** Unrolling the recursion gives log G = Σ wₖ · log vₖ, where wₖ is the product of the divisors 1/pⱼ of all steps after step k (for the first two rows, from the third step on). The nearest word enters with weight 1/pₘ; each farther word with one more divisor multiplied in.

![G unrolled: who weighs how much](../../figures/en/p11_fig01_weights.png)

Weight shares of the three nearest words (computed, not measured; words in «AND» = min(n, 15)):

| n | nearest | second | third | nearest / second |
|---|---:|---:|---:|---:|
| 5 | 0.82 | 0.13 | 0.03 | 6.2 |
| 15 | 0.82 | 0.14 | 0.03 | 5.8 |
| 30 | 0.68 | 0.21 | 0.07 | 3.3 |
| 60 | 0.50 | 0.24 | 0.12 | 2.1 |

With a short context the weight falls faster than the Zipf weights of part 8 with z = 2 (1, 1/4, 1/9: shares 0.64 / 0.16 / 0.07). At n = 60 it falls slower. Far words barely affect the order of candidates, but they work as an admission condition: a zero in their row drops the candidate.

## 2. Readings of G — a reminder

In part 1 (section 6) I listed seven readings of the formula. Five are needed further on:

1. **A continuous «AND», a vector of co-activations.** A candidate gets weight only if every context word activates it, each at its own distance. This is Hebb's rule at the level of prediction: «neurons that fire together wire together». The support of G is the intersection of the row supports. This is the main reading of this part.
2. **A sum of PMI.** With matrices divided at the candidate, log G is a weighted sum of PMI with every context word (part 9). The strict product is a sum of PMI with a shifted zero (part 10).
3. **Product of experts, naive Bayes.** Every context word is an expert that votes with its own probability.
4. **Binding and geometric activation.** The element-wise product is the binding operation of vector symbolic architectures; the root keeps the scale. The root of a product as a neuron activation function that fires only when its inputs coincide.
5. **Decaying memory.** Exponential smoothing on a log scale: the influence of the past falls with every new word (section 1).

## 3. «AND»: the support of G and the check against memory

*In plain words: P1, P2, P4.*

Setup. The tasks of part 2: 2,820 tasks of chunk 2, the target is one of the 1,000 most frequent words. Matrices: ranks d = 1…15 by the rule of part 6. Two modes (part 2): **leak** — the text of the tasks is in training; **gen** — it is not. Full scale: training on chunks 10–19 (gen) and on 2 + 10–19 (leak).

In strict mode the support of G is small: median 13 candidates (gen) and 14 (leak). On familiar text the right word is always inside the support: 100 %. On unseen text only in 49.4 % of tasks, and in another 7.3 % the support is empty. On half of chunk 2 (even less memory) the right word is inside the support in 25.2 % of tasks and the support is empty in 42.9 %. More memory — admitted more often: 25 % → 49 %.

Split by the number of words in «AND». Tasks are grouped by the number of non-empty context rows. These are different tasks: in group «1–3» the gap is near the start of a sentence, in group «12–15» in the middle or at the end of a long sentence. As a reference there is the **bigram** — a prediction from the single row of the last word, with no check by other words. This is not the last-word filter of window memory (part 13). Without the check by other context words there is no G in it; it serves only as a reference point «one word without AND» on the same tasks. Its accuracy changes across groups only because the tasks in the groups differ.

Full scale, @1, %:

| words in «AND» | 1–3 | 4–7 | 8–11 | 12–15 |
|---|---:|---:|---:|---:|
| tasks | 478 | 487 | 432 | 1,423 |
| G, leak | 17.6 | 27.3 | 31.5 | 36.6 |
| G, gen | 17.8 | 19.7 | 15.1 | 12.8 |
| reference: bigram, leak | 20.3 | 24.2 | 22.9 | 22.6 |
| reference: bigram, gen | 18.8 | 21.4 | 22.0 | 21.6 |

![Accuracy by number of words in «AND»](../../figures/en/p11_fig03_by_words.png)

On familiar text G grows with every word in «AND»: from 17.6 to 36.6 %, while the reference on the same tasks stays at 20–24 %. The gap — 14 points in group «12–15» — is what the check by other words adds.

On unseen text G falls with the number of words. The cause is memory, not the formula. A full combination of 12–15 words often never occurred in ten chunks of the corpus. Then «AND» honestly answers «I do not remember this» and cuts off the right word. This shows when tasks are split into those where the right word passed the check and the rest:

![«AND» checks against memory: the right word must pass](../../figures/en/p11_fig02_and_memory.png)

| words in «AND» | 1–3 | 4–7 | 8–11 | 12–15 |
|---|---:|---:|---:|---:|
| gen: right word passed the check, % of tasks | 80.7 | 31.1 | 13.9 | 6.8 |
| gen: G correct, % of tasks where it passed | 18.3 | 50.0 | 49.3 | 64.8 |
| leak: G correct (always passed) | 25.6 | 42.1 | 56.5 | 69.9 |

*(Half of chunk 2: gen — tasks of one half, matrices from the other; leak — the whole chunk.)*

When the right word passed the check, G is correct more often the more words checked it, on gen just as on leak: from 18 to 65 %. The admissibility check works; it lacks memory. This is the bridge to window memory and switching by match depth (parts 13–16): the strict check is a recognition tool, and what to do when there is nothing to recognise is decided by the switch.

**Order inside the support.** If the support is taken over all words and the order inside it only by the last word's row, the result is leak 32.80 and gen 15.25 — level with G (30.99 and 15.18). With the order by words at distance d ≤ 3 — 25.11 and 13.94. So what matters in G is the support itself: the exact weight of far words inside it changes almost nothing.

**Back-off.** Dropping far words until the intersection is non-empty gives 16.56 against 15.18 on gen. On leak nothing changes: the intersection is never empty there.

## 4. Strict «AND» against the soft one

*In plain words: P4, P7.*

In strict mode a zero in any row drops the candidate. In the soft implementation (the program worked this way until August 2026, section 6) the first row sets the support, and a candidate missing from the next row keeps its previous value. Full scale, @1, %:

| | leak | gen | support, median (leak) |
|---|---:|---:|---:|
| G, strict | 30.99 | 15.18 | 14 |
| G, soft implementation | 22.84 | 20.18 | 38,411 |

On familiar text the strict check adds 8 points. On unseen text the soft one is higher because it does not require the combination to be in memory: the right word is inside its support in 93.1 % of tasks against 49.4 %. The price is a support of 38 thousand candidates instead of 14: the soft implementation checks nothing. In window memory I made the same choice in August 2026: strict 74.31 % against 70.14 % for soft (leak, 144 tasks, G channel without clouds), support 133–136 candidates against 25,105.

## 5. The exponent a(n), traversal order, normalisation

*In plain words: P5, P6.*

**Tuning history.** First grid (December 2025): BPE, vocabulary 32,041, one shared neighbour matrix with Zipf weight z = 5, L2 rows, corpus — Russian Wikipedia from OSCAR. The exponent was tuned for 12 context lengths from 3 to 1,000; the test used consecutive positions from one chunk (1,000 per length in the report's code, 500 in a note from the same month). @1 from 15.0 to 19.3 %; the best exponent fell as a hyperbola: 6.98 / (length − 2.63) − 0.05. Second grid (February 2026, same vocabulary, OSCAR + Wikipedia): 25 lengths from 3 to 2,000. Of four kinds of fit the shifted power law was best by mean squared error: 3.895 / (n − 2.633)^0.941 (error 2.4·10⁻³; rational 2.8·10⁻³, log-log polynomials 7.0·10⁻³ and 0.60). The script and per-point sample size of the second grid were not kept. It also shows that @1 peaks lie in a band ten times wide in the exponent. With a short context (up to 10) @1 barely depends on the exponent; at 25–200 there is a broad maximum; at 500–2,000 @1 oscillates under small shifts of the exponent. Different exponents give different top-10 lists even at equal @1. The formula was then moved to lemmas and rank matrices without re-tuning.

**New measurement: exponent scale.** Divisors pₖ = c · a(n) · (k − 1) + 1, full scale, @1, %:

| c | 0 | 0.5 | 1 (champion) | 2 | 4 | 8 |
|---|---:|---:|---:|---:|---:|---:|
| leak | 20.57 | 28.94 | 30.99 | 31.77 | 32.20 | 32.34 |
| gen | 11.91 | 14.50 | 15.18 | 15.25 | 15.14 | 15.21 |

![Tuning the exponent is a secondary knob](../../figures/en/p11_fig04_exponent.png)

At c = 0 all divisors equal 1: there is no decay and all context words weigh the same. This is clearly worse. From c = 0.5 to 8 the spread is at most 3.4 points on leak and 0.8 on gen. Decay is needed; its exact form barely matters. The best scale on rank matrices is c = 2–8, up to 1.4 points over the champion (leak).

Other forms of decay on the same tasks (leak / gen): a constant exponent α (log G ← (1 − α)·log G + α·log v) — 27.23 / 14.79 at α = 0.5 and 32.23 / 15.39 at α = 0.9; part-8 Zipf weights on the same intersection — 23.76 / 13.48 at z = 1 and 29.08 / 14.65 at z = 2. n = number of non-empty rows instead of length to sentence start — 31.31 / 15.18.

**Traversal order.** Going from the nearest word to the farthest (the nearest word gets the smallest weight) gives 19.15 / 10.89 against 30.99 / 15.18. In my spring measurement on one matrix — 7.60 against 13.87 %. The nearest word must come last.

**Normalisation.** In strict mode raw counts give exactly the same answer as L2 rows: 30.99 / 15.18 on every task. A row constant is the same for all candidates of the common support and cancels. In the soft implementation raw counts wreck the answer: 4.33 / 4.08. There supports differ and the row constant no longer cancels. e^PMI rows (part 9): leak 43.69 (+12.7), gen 9.72 (−5.5) — the same picture as in part 9: dividing at the candidate sharpens recall and does not help generalisation.

## 6. Mistakes that cost time

- **Soft implementation instead of strict** (until August 2026). A missing coordinate kept its previous value; the first row set the support. Formula and code disagreed for several months. Full scale: soft gives leak 22.84 against 30.99. On gen it is higher (20.18 against 15.18) because it filters nothing out (section 4).
- **Different samples per length in the first exponent grid.** Each context length had its own consecutive test positions from one place in the text. So the rise of @1 from 15.0 to 19.3 % with length does not prove that long context helps: different pieces of text were compared.
- **The exponent was tuned on one shared matrix** and moved to rank matrices and lemmas without re-tuning. On rank matrices the best scale is c = 2–8 (section 5). The gain is small, but a(n) is not optimal for the champion.
- **«Row normalisation does not affect G»** holds only in strict mode, where all candidates share one support. In the soft implementation raw counts give 4.33 % instead of 22.84 %.

## 7. The «self-correction» series: readings of surprise and recognition

In spring 2026 I tested whether G can be corrected on the fly: after every context word, compare what G expected with what came. Each technique rests on its own notion of **surprise** (something unexpected came) or **recognition** (something already visible came). Setup: lemmas, one L2 neighbour matrix, context 30, 750 positions, baseline 13.87 % @1 (37.20 % @10). One task is 0.13 points, the standard error of the share is about 1.25 points: gains below 1 point on this sample are at noise level. Each technique below gave a gain, but none entered the champion.

| technique | what counts as surprise or recognition | what was done | @1 |
|---|---|---|---|
| error self-correction | surprise — the gap between G's leader before the word and the word itself | G is multiplied by the ratio of the incoming word's row to the wrong leader's row, raised to a small power | +0.27 … +0.80 |
| upstart correction (ν) | recognition — the right continuation at step t was the context word itself; upstarts are candidates that would overtake it | upstarts are slightly suppressed; those morphologically similar to the context, less (strength 0.18) | +0.53 |
| surprise correction with «effective zeros» | surprise — a candidate G has almost forgotten (G below 1 % of the mean) that the new word names | such candidates are revived, the rest corrected by the sign of the difference between G and the new row (strength 0.005); together with ν | +0.67 |
| contrast with a shuffled context | surprise — what word order adds beyond the set of words | G is divided, to a small power, by G over a shuffled context (5 shuffles). Dividing by G without decay (c = 0), which does not depend on word order, would have been more correct. Not tested | +0.80 (best @1) |
| layers along the G trajectory | recognition — a candidate's stability along the whole path of G | second- and third-order G over intermediate states of G, intersection of layers | +0.67 (@10 +1.20, best @10) |
| weighting words by correlation with G | a word's surprise for the current G | a word's weight in G by its agreement with the current G | +0.53 |
| error matrices | recognition of G's recurring errors in similar contexts | penalty for upstarts from an accumulated error table | +1.20 on another baseline; −2.8 … −6.0 on the main one |
| morphological similarity, spread and entropy filters | recognition of the grammatical role; surprise as G's uncertainty | selection and suppression of candidates | ≈ 0 |
| reversed G, symmetric «AND», Taylor extrapolation, centrality reordering, boosting the last word | — | | decline |

Second group — March 2026: lemmas, 5,000 examples from one chunk, context 10, baseline 5.36 % @1.

| technique | what counts as surprise or recognition | what was done | @1 |
|---|---|---|---|
| predictive coding | surprise — a candidate G has almost forgotten (G ≈ 0) that the new word names; prediction error v / (G + ε) | smoothing on a log scale: log G ← (1 − α)·log(G + ε) + α·log(v + ε), α = 0.73, ε = 10⁻¹⁰⁰ | 6.54 (+1.18; @10 19.56) |
| Kalman filter on the G trajectory | surprise — deviation of the word's row from the inertia of G's path | per-coordinate filter, process noise 1, measurement noise 0.01 | 5.84 (+0.48) |
| RuWordNet hypernyms | recognition through a common kind («dog» → «animal») | hypernym rows added to the context words | decline |
| fatigue of frequent words | a frequent word is expected and carries less surprise | the row is multiplied by (1 − frequency)^γ | decline (6.10 at γ = 0.5) |
| significance threshold | small row values are noise, not surprise | zeroing below a quantile | ≈ 0 |
| bidirectional G | recognition from both sides | a second pass right to left | 3.7 (decline) |
| Taylor extrapolation, block derivatives | surprise — a topic shift between the halves of the context | correcting G by differences of states | decline or 0 |

Predictive coding is the constant exponent α of section 5, only with a small ε instead of zero. On full-scale rank matrices α = 0.9 gives 32.23 / 15.39 against 30.99 / 15.18 for a(n). But ε makes the «AND» soft: a candidate missing from one row does not drop out; it gets a huge penalty log ε. That is no longer a strict check against memory.

The series' main diagnostic: in 96.7 % of misses the right word was inside the support of G. The check admitted it; the order lost. Then, on one shared matrix, that meant: fix the order, not the admission. Today, on rank matrices, the picture on gen is the opposite (section 3): with little memory the main loss is in admission.

## 8. What has been tested

### What worked

| what | result | conditions |
|---|---|---|
| Co-activation on familiar text (new measurement) | growth with the number of words in «AND»: 17.6 → 36.6 %; reference on the same tasks 20–23 % | full scale, leak, 2,820 tasks |
| Admissibility check with enough memory (new measurement) | right word passed the check → G correct in 18 % (1–3 words) … 65 % (12–15), on gen too | half of chunk 2 |
| Strict mode against the soft implementation (new measurement) | 30.99 against 22.84 % (leak); support 14 against 38,411 | full scale |
| The same in window memory, August 2026 | 74.31 against 70.14 % (leak), support 133–136 against 25,105 | G channel, 144 tasks |
| Decay by step number (new measurement) | c = 0 → 1: leak 20.57 → 30.99, gen 11.91 → 15.18 | full scale |
| e^PMI rows in strict G on familiar text (new measurement) | 43.69 against 30.99 % | full scale, leak |
| An exponent that depends on context length | the best one falls with length; the shifted power law fits better than three others | BPE, 32,041; 12 and 25 lengths; 500–1,000 positions of one chunk per length in the first grid |

### What did not work

| what | result | conditions |
|---|---|---|
| Strict «AND» on unseen text with little memory (new measurement) | 15.18 %; the right word passed the check in 49.4 % of tasks, support empty in 7.3 % | training 10–19, gen |
| The same on half a chunk | 8.65 %; passed 25.2 %, empty 42.9 % | chunk 2, gen |
| e^PMI rows in strict G on unseen text (new measurement) | 9.72 against 15.18 % | full scale, gen |
| Reversed traversal order | 19.15 / 10.89 against 30.99 / 15.18 (new measurement); 7.60 against 13.87 % in spring | full scale; one matrix, 750 positions |
| No decay (c = 0, all words equal) (new measurement) | 20.57 / 11.91 against 30.99 / 15.18 | full scale |
| Reweighting rows before the product (gating, contrast, softmax, LayerNorm) | from +0.3 to −22 points | BPE, 1,000 positions |
| A constant α instead of a(n) | 13.20 against 13.47 % in spring; on rank matrices α = 0.9 is level with a(n) | one matrix, 750 positions; full scale |
| The «self-correction» series | gains of 0.3–1.2 points, at the sample's noise level; no correction entered the champion | section 7 |
| Raw counts in the soft implementation (new measurement) | 4.33 / 4.08 % | full scale |

### Not measured

- Tuning a(n) on rank matrices across context lengths.
- Long context (more than 15 words) in G over rank matrices.
- G trained on the whole corpus (584 chunks): the share of tasks where the right word passes the check on gen.
- Back-off instead of strict «AND» in window memory.
- Filters for the non-strict mode (EPS).

## 9. How to reproduce

Everything runs from the root of a clone; default paths are repository folders (path list: [`docs/DATA_PATHS.md`](../../DATA_PATHS.md)). numpy, scipy and matplotlib from `requirements.txt` are needed. Data for chunk 2 are already in the repository.

| command | what it does | time |
|---|---|---|
| `python scripts/part11/g_vector.py` | gen on the halves of chunk 2: all variants of sections 3–5, support and the check by groups | ~1 min |
| `python scripts/part11/g_vector.py --leak` | the same, leak | ~1 min |
| `python docs/figures/make_part11_figures.py` | the figures of this part | seconds |

Full scale:

| command | what it does |
|---|---|
| `python scripts/fetch_data.py --what streams --chunks 10-19` | lemma streams of chunks 10–19 from Hugging Face |
| `python scripts/part11/g_vector.py --train-chunks 10-19` | training on chunks 10–19, test — 2,820 tasks of chunk 2 (gen) |
| `python scripts/part11/g_vector.py --train-chunks 10-19 --leak` | the same with chunk 2 added to training (leak) |

The results behind the tables and figures are in `data/part11/`; the script writes its own results to `data/work/part11/`.

## 10. What comes next

**Open question: the importance of context words instead of monotone decay.** Now the meaning and tone of the context are inherited in the champion through the use of clouds (part 12). However, it is probably possible to change the importance of context words instead of a monotone decay. Now the voice of each next context word turns out stronger than the previous one because of the power scaling, and this leads to a particular ranking in the resulting G vector. But if the voices did not fade monotonically and were proportional to the importance of the words, the result would be re-ranked differently. Besides, the formula works only inside a sentence or phrase, so it takes into account neither the tone nor the content of earlier parts of the context. Even by importing the «zeros» from the G of the preceding context, one could remove from the ranking of the current sentence some words that would not have appeared if G had been built over more than one sentence. This suggests that perhaps the importance of context words should be taken into account, as attention does, so as to inherit the meaning load of the context and its tone. This can be worked on — a good task for anyone who wants to join.

Part 12 — clouds: the meaning of the continuation and the meaning of what came before the gap.

---

*Numbers come from my working reports (December 2025 — August 2026) and from new runs of the published code on chunk 2 and with training on chunks 10–19. Fig. 1 is computed; figs. 2–4 are real data. Figures are rebuilt by `docs/figures/make_part11_figures.py`. Code — PolyForm Noncommercial 1.0.0: free for research, education and non-commercial use; commercial use under the author's licence (see `COMMERCIAL.md`). Chunk 2 data are derived from Wikipedia — CC BY-SA 4.0. Publications: channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion: group [t.me/sequence_memory](https://t.me/sequence_memory).*
