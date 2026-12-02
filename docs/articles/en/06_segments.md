# ENGRAMS, part 6. Segments and pairs: where a link ends

*Series "ENGRAMS: sequence memory". Part 6 of 19. The segmentation code, the new measurements, figures and all numbers are in the repository, tag `part-06`.*

> ## 🤝 Why we are opening this work
>
> **The goal of this publication is to build a community: a group of people who find this work interesting and would like to join the project.** The code, results and open questions are published so that they can be checked, developed and explored together. If you are interested, write in the discussion group [t.me/sequence_memory](https://t.me/sequence_memory) or open an issue in this repository. The parts of the series are published in the channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion takes place in the group @sequence_memory linked to the channel. This way the parts follow each other in the channel and do not get lost among questions and comments.

In parts 3–5 I described where the text comes from, how it becomes a stream of lemmas and why the unit is a lemma. This part closes the "data and objects" block. It answers a question that comes before any counting: are two words at distance d a pair or not?

## In plain words

This section is for readers who do not know the project's terms. No formulas. The detailed text with numbers follows, and links like (P2) lead back here.

### P1. Which words count as neighbours

The model learns by counting pairs of words: which word stands one, two, three places after another. Before counting, it must be decided which pairs count at all.

Take the text «Она шла по улице, а он стоял у окна. Был вечер.» ("She walked down the street, and he stood by the window. It was evening."). The words "window" and "evening" stand next to each other, with one full stop between them. But they come from different sentences, and there is no link in meaning between them. If such pairs are counted, rubbish gets into the tables: chance neighbours from neighbouring sentences.

So the text is cut into pieces, and pairs are counted only inside one piece. The question is where to cut.

### P2. Where to cut: at the full stop or at every comma

I tried several rules. First I did not cut at all, and the tables had rubbish. Then I cut at the end of a sentence. Then at every punctuation mark, including commas and brackets. In the end I came back to the end of a sentence: full stop, question mark, exclamation mark, ellipsis.

Why not at every comma. The pieces between commas are very short, under five words on average. Then hardly any pairs remain at long distances, while my best model looks 15 words back. With sentence-long pieces ten times more long-distance pairs remain.

### P3. What to do with the mark itself

A punctuation mark stands on the border. It can be thrown away. It can be taken as closing the piece. Or it can be made a "hinge": the mark is the last member of one piece and at the same time the first member of the next. Then the mark itself can be an answer, while pairs "word before the mark → word after the mark" do not arise.

I chose the hinge. A measurement showed why: if the mark is thrown away and it stands right before the word to be guessed, that word is left with no pairs at all, and the model stays silent.

### P4. What the new measurement showed

I compared the rules on one and the same simple model. If the voice of distant words weakens with distance, the rules hardly differ: the near words decide, and almost all near pairs survive under any rule. If it does not weaken, borders help noticeably. The sentence border matters where the model looks far back: in the memory that searches for similar pieces of text.

---

The detailed text follows.

## 1. The question that comes before any counting

*In plain words: P1.*

The rank matrix ΔF_d counts how many times lemma j stands exactly d positions after lemma i. I will cover rank matrices in detail in part 7. Here only one thing matters: before counting, I have to decide which pairs are counted at all.

In a stream of lemmas, words from different sentences and words on different sides of a comma end up as neighbours. In the sentence "Она шла по улице, а он стоял у окна. Был вечер." ("She walked down the street, and he stood by the window. It was evening.") the pairs "street → he" and "window → evening" are at distance 2–3, just like pairs inside a phrase. If they are counted, links between different fields of meaning get into the matrix. If they are not, part of the statistics is lost.

The answer decides what goes into every matrix. It cannot be changed later without recounting everything. That is why in my code the segmentation rule lives in one function, and every builder calls it.

![Which pairs are counted under three rules](../../figures/en/p6_fig01_pairs.png)

*Fig. 1. Pairs at distances 1–3 in a two-sentence example under three rules. Pairs are computed by `pair_positions` from `scripts/part06/segments.py`; the lemmas of the example are written by hand.*

## 2. How the rule changed

*In plain words: P2.*

I went round a circle and came back to the sentence boundary, but with a different understanding of why it is needed.

1. **Through-stream** (spring 2026, v2 vocabulary). The script `fit_delta_F.py` counted pairs across any boundary, at distances up to 5. I summed up the result in my report in one phrase: garbage from neighbouring sentences.
2. **Sentence boundary** (June 2026, v2 vocabulary). The script `build_delta_F_sent.py` counted pairs only inside a sentence, with boundaries taken from the spaCy sentence split.
3. **A boundary at every mark** (July 2026, v3 vocabulary). When I rebuilt the vocabulary (part 4), I decided to cut the text into segments between any punctuation marks, 16 of them: `. ! ? …`, `, ; :`, two dashes, brackets `( ) [ ]` and quotes `« » "`. My argument was this: in a complex sentence, crossing a mark takes you into another field of meaning, and pairs across the boundary are noise.
4. **The sentence boundary again** (July 2026, `fit_delta_FS_v3.py`). Only the 4 end-of-sentence marks `. ! ? …` stayed as boundaries; the comma no longer cuts. The champion runs on this rule.

**Why I moved from rule to rule.** The main reason was that acc@1 peaked on boundaries of meaning. A sentence and a segment between marks are units of meaning, and the metric was higher on them than on mechanical windows. Numbers from my reports, all in leak mode (the task window is in memory, see part 2), chunk 1, 284 tasks:

- query up to the end of the sentence vs query up to the first mark: on content targets @1 **75.53% vs 68.09%**, on function targets 60.00% vs 59.47%, access (target in a pool of 100 candidates) 89.44% vs 87.68%;
- sentence boundary vs a hard window of 30 tokens: on content targets **73.40% vs 60.64%**;
- a topic-cloud filter on a boundary of meaning vs a mechanical one: 18.7–19.7% on a sentence and 15.1–18.7% on a paragraph vs 9.2–9.9% on a fixed-length window. This is a standalone argmax without the champion; the absolute values are low, the comparison is what matters.

The second reason is segment length, covered in section 4. With a boundary at every mark, segments are very short and the far ranks are almost empty.

## 3. What to do with the mark itself: drop, close, hinge

*In plain words: P3.*

Once the boundary is on a mark, one has to decide what to do with the mark itself. I considered three modes:

- **drop**: the mark is thrown away; it has neither a row nor a column in the matrix;
- **close**: the mark closes a segment; it can be a target (column) but not a source (no row);
- **hinge**: the mark is both the last token of one segment and the first token of the next. It has a row and a column, but not a single "word before the mark — word after the mark" pair appears.

All three modes are written with one formula. Let cs[k] be the number of separators at positions 0 to k − 1. Then the pair (p, q = p + d) is allowed if:

```
hinge : no separators strictly between p and q   → cs[q]   − cs[p+1] == 0
close : no separators in [p, q−1]                → cs[q]   − cs[p]   == 0
drop  : no separators in [p, q]                  → cs[q+1] − cs[p]   == 0
```

This is the function `pair_positions` from my common module. It is vectorised: one cumulative sum over the whole chunk instead of a loop over segments. It built all ranks of the 584-chunk corpus in 251 seconds. Next to it there is a slow reference implementation that cuts the stream into segments explicitly, and a function `self_test`. On 50 random streams, in all three modes and on 7 ranks, it checks that both give exactly the same set of pairs.

I chose hinge. A punctuation mark takes part both as a source and as a target: a full stop or a comma is itself a frequent and predictable target. At the same time the boundary between fields of meaning holds. On 8 chunks, hinge gave 68.9 million pairs vs 42.5 million for drop.

Back then I chose by the number of pairs and by reasoning. Now the choice is also confirmed by prediction quality (section 6).

## 4. What segments come out

*In plain words: P2.*

A new measurement on chunk 2 (1,815,018 tokens) with the same `pair_positions`, ranks 1–30. Segment length is counted without the marks themselves.

| boundary | segments | length: mean / median / p99 | drop pairs | close pairs | hinge pairs | pairs at rank 15, % of rank 1 |
|---|---:|---|---:|---:|---:|---:|
| every mark (16) | 303,601 | 4.78 / 3 / 19 | 5.47 M | 6.92 M | 8.73 M | 3.4 |
| end of sentence (4) | 99,054 | 17.31 / 14 / 70 | 21.31 M | 22.81 M | 24.39 M | 39.2 |

The hinge-to-drop ratio on chunk 2 (1.60) almost matches the ratio on 8 chunks from my July report (68.9 / 42.5 = 1.62). In that report the segment length for 16 marks was counted together with the hinge mark and came out at 5.63 on average, median 4, over the whole corpus.

![Segment lengths and share of pairs by rank](../../figures/en/p6_fig02_lengths.png)

*Fig. 2. Left: distribution of segment length; right: how many pairs survive to rank R. Chunk 2, hinge mode.*

The main thing is on the right. The champion uses ranks 1–15. With a boundary at every mark, 3.4% of rank-1 pairs remain at rank 15; with a sentence boundary, 39%. Over the whole corpus with 16 marks the picture is the same: 61.3% of pairs remain at rank 3, 38.0% at rank 5, 11.0% at rank 10, 3.1% at rank 15, 0.4% at rank 30.

## 5. On the full corpus

Two versions of the rank matrices built on all 584 chunks, from my reports:

| rule | non-zeros at rank 1 | at rank 30 | at rank 60 | total |
|---|---:|---:|---:|---:|
| every mark (16), ranks 1–30 | 44.6 M | 3.4 M | — | 565 M |
| end of sentence (4), ranks 1–60 | 44.6 M | 35.7 M | 18.5 M | 2,520 M |

Rank 1 matches exactly: 44,602,286 non-zeros in both versions. That is how it should be: with a hinge, adjacent tokens form a pair under any set of boundaries. For me this is a check that the segmentation did not drift. Building the sentence-boundary version took 16 minutes: 584 chunks, 20.0 billion pairs. The limit of 60 ranks was chosen by sentence length: according to my report, the 99th percentile of sentence length is 56 tokens. On chunk 2 a segment between end-of-sentence marks is at most 70 tokens long in 99% of cases (table in section 4): this also includes lists and tables that have no full stops.

## 6. A new measurement: the same predictor under different rules

*In plain words: P4.*

The archive had no direct comparison of the rules on one and the same model. I moved to the sentence boundary based on measurements of the full model with window memory (section 2). So for this part I made a separate measurement on chunk 2.

**Setup.** Tasks from one half of the chunk are tested on matrices built only on the other half, and vice versa. The task window does not get into the matrices: this is gen mode, but inside one chunk. The tasks are all working tasks of part 2 whose target is among the 1000 most frequent lemmas: 2,820 tasks, of which 1,862 are words and 958 are punctuation marks. The model is simple, not the champion: rank matrices 1–15 with rows normalised by L2, and the prediction is a sum of context rows weighted by rank, rank_sum. The query is cut by the same rule as the matrices.

**drop, close, hinge.** acc@1, %, rank weight (1/d)²:

| rule | all | words | marks | tasks without an answer |
|---|---:|---:|---:|---:|
| no boundaries | 19.50 | 14.02 | 30.17 | 0 |
| end of sentence, hinge | 19.57 | 14.02 | 30.38 | 0 |
| end of sentence, close | 18.62 | 12.78 | 29.96 | 170 |
| end of sentence, drop | 17.59 | 12.84 | 26.83 | 396 |
| every mark, hinge | 19.82 | 14.12 | 30.90 | 0 |
| every mark, close | 16.06 | 11.87 | 24.22 | 609 |
| every mark, drop | 11.21 | 15.31 | 3.24 | 1,320 |

Hinge beats close and drop for both sets of marks. The reason is in the last column. If a mark stands right before the target, then in drop and close the target has no pair with the context at all, and the model stays silent. With a boundary at every mark this happens in 1,320 of 2,820 tasks under drop. Besides, in drop mode a mark cannot be a target, so marks are almost never guessed: 3.24%.

**Three rules and the rank weight.** Rank matrices are summed with weight w_d = (1/d)^z or (1/(d + 1))^z. I checked both forms, because both ways of numbering distance occur in my scripts. Exponent z: 0; 0.5; 1; 2; 3; 5; 10.

| weight | no boundaries | end of sentence | every mark |
|---|---:|---:|---:|
| no weight (z = 0) | 11.56 | 13.55 | **16.60** |
| (1/(d+1))¹ | 13.30 | 15.50 | 18.94 |
| (1/(d+1))² | 19.01 | 19.33 | 20.00 |
| (1/(d+1))³ | 19.57 | 19.75 | 19.86 |
| (1/(d+1))⁵ | 19.43 | 19.40 | 19.50 |
| (1/(d+1))¹⁰ | 19.50 | 19.47 | 19.50 |
| (1/d)² | 19.50 | 19.57 | 19.82 |
| (1/d)⁵ | 19.36 | 19.26 | 19.57 |

![Accuracy under three rules and different rank weights](../../figures/en/p6_fig03_weights.png)

*Fig. 3. acc@1 as a function of the rank-weight exponent, two forms of the weight. Chunk 2, 2,820 tasks.*

What this shows:

- **With a flat weight, boundaries help.** Without a weight: 11.56% with no boundaries, 13.55% with the sentence boundary, 16.60% with a boundary at every mark.
- **With a steep weight, the rules do not differ.** From exponent 2 for (1/d)^z and from exponent 3 for (1/(d + 1))^z accuracy reaches a plateau, and the three rules give the same result within noise: the standard error here is about 0.75 points. The reason is simple. With a hinge, all rank-1 pairs survive under any rule (1,815,017 on chunk 2), and a steep weight hands the decision to rank 1.
- **My exponent 5 is on the plateau.** It is no worse than 2 or 3, but it does not stand out either. Shifting the numbering of distance is not the same as changing the exponent: (1/d)² is close in shape to (1/(d + 1))³ (weight of rank 2 relative to rank 1 is 0.25 and 0.30), while (1/(d + 1))⁵ is noticeably steeper (0.13). I will cover weights in detail in part 8.
- **The advantage of the sentence over the comma is not visible on this model.** It is visible in measurements of the full model with window memory and the cloud (section 2), that is, where the model uses long context. My conclusion: the boundary matters for long context, while near ranks with strong decay hardly need it.

Caveats: one chunk, matrices on ~0.9 million tokens, a simple model instead of the champion. Repeating this comparison on the full corpus and on the champion is an open task.

## 7. Mistakes that cost me time

**Two generations of matrices with the same names.** The builders `fit_delta_F_v3.py` (16 marks) and `fit_delta_FS_v3.py` (end of sentence) write files with the same names `delta_F_R{d}.npz`. I spent half a session measuring the wrong matrices. Since then I tell the versions apart by the number of non-zeros, not by name: at rank 30 it is 3.4 million for the 16-mark matrices and 35.7 million for the sentence-boundary ones.

**A mismatch inside the champion.** In one version of the champion, candidate selection used the old matrices (16 marks, ranks up to 30), while reranking used the new ones (end of sentence, ranks up to 15). It worked, but it was inconsistent. In the next version I brought everything to one rule and one length.

**The consistency rule.** Matrices, window memory and the query must be cut by one rule. Breaking it cost me tens of points five times within one series of experiments. Two examples (leak, chunk 1, 284 tasks): trimming the query to the sentence boundary gave 22.54 → 53.87% @1; matching the rank limit of memory and query gave 41.55 → 53.52%. More on this in the part about window memory.

**A retracted conclusion.** By overall @1, a sliding window looked slightly better than the sentence boundary: 64.79% vs 63.73%. I wrote that down. Then I split the targets into content and function words, and the conclusion flipped: on content words the boundary gives 73.40% vs 60.64% for the hard window, and it loses only on function targets (61.05% vs 70.00%). A lesson for anyone repeating this: two thirds of the tasks in overall @1 are function words and marks, and they can outweigh everything else.

## 8. What has been tested

### What worked

| what | result | conditions |
|---|---|---|
| hinge vs drop by number of pairs | 68.9 M pairs vs 42.5 M | 16 marks, 8 chunks |
| hinge vs close and drop by quality | 19.82% vs 16.06% and 11.21% @1 | 16 marks, weight (1/d)², gen inside chunk 2, 2,820 tasks |
| Vectorised segmentation `pair_positions` | all ranks of the corpus in 251 s; matches the reference | `self_test`: 50 streams × 3 modes × 7 ranks |
| Sentence boundary instead of 16 marks for far ranks | 35.7 M non-zeros at rank 30 vs 3.4 M; rank 1 matches exactly | 584 chunks |
| Query up to the end of the sentence vs up to the first mark | content targets 75.53% vs 68.09% @1 | leak, chunk 1, 284 tasks |
| Sentence boundary vs a 30-token window | content targets 73.40% vs 60.64% @1 | leak, chunk 1, 284 tasks (94 content) |
| Topic-cloud filter on a boundary of meaning | 18.7–19.7% vs 9.2–9.9% on a fixed window | standalone argmax, absolute values low |
| Trimming the query to the boundary | 22.54 → 53.87% @1 | leak, chunk 1, 284 tasks |
| Matching the rank limit of memory and query | 41.55 → 53.52% @1 | leak, chunk 1, 284 tasks |
| Boundaries with a flat weight | no weight: 11.56 → 13.55 → 16.60% @1 (none / sentence / 16 marks) | gen inside chunk 2, 2,820 tasks |

### What did not work

| what | result | conditions |
|---|---|---|
| Through-stream without boundaries | "garbage from neighbouring sentences"; no numeric measurement survived | v2 vocabulary |
| A boundary at every mark for far ranks | 3.1% of rank-1 pairs remain at rank 15 (3.4% on chunk 2) | whole corpus / chunk 2 |
| Difference between rules with a steep weight | (1/(d+1))⁵: 19.43 / 19.40 / 19.50%; (1/d)²: 19.50 / 19.57 / 19.82%, within noise | gen inside chunk 2, 2,820 tasks |
| Conclusion "a sliding window beats the boundary" | retracted: 64.79% vs 63.73% by overall @1, the gain is on function targets only | leak, chunk 1, 284 tasks |

### What has not been measured

- Comparison of the rules on the full corpus and on the champion in gen mode. On chunk 2 with a simple model it is done (section 6).
- The article boundary. In the v3 stream articles follow one another, and a pair can join the end of one article with the start of the next. I have not measured the effect.
- `[UNK]` as a boundary. Right now it is an ordinary token with a row and a column.
- From which rank the matrices stop being worth trusting.
- A paragraph as a boundary for ranks. In the cloud the paragraph has been tested (section 2); in the rank matrices it has not.

## 9. How to reproduce

Everything runs from the root of the clone; default paths are repository folders (path list: [`docs/DATA_PATHS.md`](../../DATA_PATHS.md)). You need numpy, scipy and matplotlib from `requirements.txt` and the chunk 2 data, which is already in the repository.

| command | what it does | time |
|---|---|---|
| `python scripts/part06/segments.py` | check: the vectorised segmentation matches the reference in all three modes; an example with a comma | seconds |
| `python scripts/part06/count_pairs.py` | table of section 4: segments and pairs on chunk 2 | ~10 s |
| `python scripts/part06/boundary_rules_quality.py --n-tasks 3000 --query rule` | the drop / close / hinge table from section 6 | ~45 s |
| `python scripts/part06/boundary_rules_quality.py --n-tasks 3000 --query rule --rules none,sent4:hinge,all16:hinge --z 0,0.5,1,2,3,5,10 --offset 0,1` | the weight grid from section 6 | ~2.5 min |
| `python docs/figures/make_part06_figures.py` | figures of this part | ~10 s |

The results the figures are built from are in `data/part06/`. The scripts write their outputs to `data/work/part06/`. The builder of rank matrices for the whole corpus comes in part 7, where it is needed in full.

## 10. What comes next

Part 7: rank matrices ΔF_R and the property B = Fᵀ.

---

*Numbers come from my working reports (June–July 2026) and from new runs of the published code on chunk 2. Figs. 2 and 3 are real chunk 2 data; Fig. 1 is computed by the program on an example. Figures are rebuilt by `docs/figures/make_part06_figures.py`. Code: PolyForm Noncommercial 1.0.0, free for research, education and non-commercial purposes; commercial use under licence from the author (see `COMMERCIAL.md`). Chunk 2 data is derived from Wikipedia, CC BY-SA 4.0. Publications: channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion: group [t.me/sequence_memory](https://t.me/sequence_memory).*
