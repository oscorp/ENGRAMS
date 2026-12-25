# ENGRAMS, part 14. Recall through clouds: how the power β turns search into recognition

*Series «ENGRAMS: sequence memory». Part 14 of 19. The measurement script, results, figures and every number are in the repository, tag `part-14`.*

> ## 🤝 Why we are opening this work
>
> **The goal of this publication is to build a community: people who find this work interesting and would like to join the project.** Code, results and open questions are published so that they can be checked, extended and explored together. If you are interested, write in the discussion group [t.me/sequence_memory](https://t.me/sequence_memory) or open an issue in this repository. Parts of the series are published in the channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion happens in the group @sequence_memory linked to the channel. This way the parts follow each other in the channel and do not get lost among questions and comments.

In part 13 the model searched its memory for similar places, and the ten best voted for the next word. One step I only named there: the vote of each place is multiplied by the cosine of the clouds of the past raised to the power β, and β = 32. Why a power? Why such a large one? And why does it help on familiar text and hurt on unfamiliar text? That is the subject here. Verbatim search, the n-gram, is the subject of part 15, and choosing between the two ways of part 16; here the n-gram appears only for comparison.

## In plain words

This section is for readers who do not know the project's terms. No formulas. The rest of the article says the same in detail and with numbers; references like (P2) point here.

What the system does. It reads text and learns to guess the next word. It learns without a neural network: it only counts and remembers. To answer, it looks for similar places in what it has read and checks what came next there.

### P1. Ten witnesses

Ten similar places have been found. Each suggests its own word, like a witness. The suggestions differ. Whom to believe?

### P2. How similar a place is

We compare what the query and the found place were talking about before this point. The result is a number from 0 to 1. One means the same thing.

### P3. The loudness of a vote

This number can be multiplied by itself many times, that is, raised to a power. One stays one. But 0.80 after thirty-two multiplications becomes 0.0008. A place that matches exactly speaks at full volume, and a place that is merely similar falls silent. This power is **β**: it decides how many witnesses are heard.

### P4. To recall or to assemble

If the model has read this very text, one of the ten is an exact witness, and only that one should be heard. This is recall. If the text is new, there is no exact witness. Then it is better to hear many and add up their suggestions. That is why the same loudness helps in the first case and hurts in the second.

### P5. Mixed-up words

A person recognises a quotation even when a few of its words are wrong. Verbatim search moves back from the end of the query and stops at the first foreign word. A cloud looks at all the words at once, and a few foreign ones do not throw it off.

---

What follows is the detailed account.

## 1. What closure is

*In plain words: P1, P2.*

The windows for the answer have already been selected (part 13): they have the same last word as the query and a similar cloud of the future C_F. Selection asks: «is the same continuation expected here?» **Closure** asks a second question: «was it the same before this point?»

![Closure compares the past, selection compares the future](../../figures/en/p14_fig01_closure.png)

*Fig. 1. The two comparisons between a window and the query.*

1. The query's cloud of the past is the sum of the rows of matrix C_B over its words. C_B is built from B = Fᵀ (parts 7 and 12): it tells what usually stands before a word.
2. The window's cloud of the past is the same kind of sum over the 30 words nearest to the place. Repeated words count as many times as they occur.
3. cb is the cosine of these two clouds.
4. The weight of a window's vote = (similarity by cloud C_F or key G) · cb^β. A negative cosine counts as zero.
5. The ten windows with the largest weights add up their continuation bags. The first word of the sum is the answer.

The normalisation of C_B matters. I compared four: the double one gave 4.59 %, rows L2 only 3.21 %, columns L1 only 2.52 %, columns L2 only 1.83 % (gen, 1,000 tasks, content words, β = 0.5).

## 2. Why a power

*In plain words: P3.*

Compare the votes of two windows. Their ratio is (cb₂/cb₁)^β. So what matters is not the cosine itself but the lead of the first window over the second. The power amplifies this lead.

The same can be written differently: cb^β = exp(β · ln cb). Divided by the sum, this is a softmax over the logarithm of the cosine, with β as the inverse temperature. The extreme cases: at β = 0 the similarity of the past is ignored, and as β → ∞ only the single nearest window votes.

Here is what actually happens to the votes.

| medians over 300 tasks | familiar text | unfamiliar text |
|---|---:|---:|
| cosine of the first window | 1.00 | 0.79 |
| of the second | 0.80 | 0.78 |
| of the tenth | 0.75 | 0.74 |
| windows voting at β = 1 | 9.9 | 10.0 |
| at β = 8 | 3.9 | 9.8 |
| at β = 32 | 1.0 | 7.6 |
| at β = 128 | 1.0 | 2.0 |

«Windows voting» is (Σw)² / Σw²: ten equal votes give 10; one loud and nine quiet votes give 1. Only the factor cb^β is counted here.

![The larger β is, the fewer votes are heard](../../figures/en/p14_fig02_voices.png)

*Fig. 2. Vote shares of the ten nearest windows.*

![β grows from 0 to 64](../../figures/en/p14_anim_beta.gif)

*Animation. The same thing while β grows from 0 to 64.*

On familiar text the second window is far behind, and already at β = 8 the first one takes almost half of the vote, and at β = 32 all of it. On unfamiliar text all windows are about equally similar, and even at β = 32 seven or eight of them vote.

## 3. Two curves

*In plain words: P4.*

**Setup.** As in part 13: the memory is every place of chunk 2; the tasks are the first 300 from the set of part 2, 144 of them on content words. A query gets at most 2,000 windows with the same last word; if there are more, a random sample is taken, and on familiar text the task's own window is always included. The matrices are counted on chunks 10–19; for familiar text chunk 2 is added.

**The numbers have been updated.** In the first version of this article the new measurements were preliminary, with the matrices of a single chunk. Now all tables and figures use matrices from chunks 10–19. The conclusions about β, about the number of windows and about the benefit of the cloud on a damaged query have held. One has changed, about key G, section 5. The earlier results are in `data/part14/closure_chunk2*.json`.

**Familiar text** (leak): the task's window is in memory. **Unfamiliar text** (gen): windows closer than 30 lemmas to the task are removed from memory, and the matrices have never seen chunk 2. Other places of the same article remain in memory.

| β | familiar, all | familiar, content | unfamiliar, all | unfamiliar, content |
|---:|---:|---:|---:|---:|
| 0 | 63.00 | 69.44 | **23.67** | 19.44 |
| 0.25 | 63.67 | 71.53 | 23.00 | 20.14 |
| 1 | 66.33 | 73.61 | 22.00 | 19.44 |
| 2 | 77.33 | 86.11 | 23.33 | **21.53** |
| 4 | 85.67 | 93.75 | 22.33 | 20.83 |
| 8 | 90.67 | 98.61 | 21.67 | 20.14 |
| 16 | 93.00 | 100 | 21.00 | 18.06 |
| 32 | **93.33** | **100** | 19.67 | 16.67 |
| 128 | 93.33 | 100 | 17.33 | 13.89 |
| ∞ | 93.33 | 100 | 15.00 | 12.50 |
| n-gram | 94.67 | 92.36 | 32.33 | 25.00 |

![The same power helps recognition and hurts on unfamiliar text](../../figures/en/p14_fig03_beta.png)

*Fig. 3. First-place accuracy as a function of β, cloud.*

**Familiar text.** Going from β = 0 to β = 32 fixed 91 tasks and broke none. 93.33 % cannot be exceeded: in 20 tasks the right answer is a full stop, and the continuation bags do not contain it (part 13, section 9).

**Unfamiliar text.** The same step fixed 7 tasks and broke 19 (p = 0.03). Up to β = 8 the curve is almost flat; after that it falls.

**Key G shows the same picture.** In the new measurement it grew from 59.67 to 87.67 % on familiar text and went down from 16.67 to 13.67 % on unfamiliar text (9 tasks won, 18 lost; this difference is not significant, p = 0.12). In my reports, with the champion's memory, accuracy on familiar text grew from 86.11 % at β = 0.25 to 99.31 % at β = 32. With the task's neighbourhood removed it fell from 8.33 to 5.56 % at β = 32 and to 2.78 % at β = 64 (300 tasks, 144 on content words). After the move to the strict «AND» the growth became 74.31 to 100 %.

Hence the main conclusion of this part: **β is not a quality setting but a mode switch.** A large β means recall; a small one means assembling the answer from similar places.

**What the numbers on unfamiliar text do and do not say.** The memory here is one chunk of the corpus out of 584. If the model has never met a combination of words, it has nowhere to take the answer from, and low numbers are natural. They are no basis for judging what the method can do. Nor can anything be claimed about large volumes until it is tested.

## 4. What the 100 per cent proves

Less than it seems. On familiar text the task's window is in memory, and its cosine is 1.00. Finding an exact copy is not hard. At β = ∞, that is, by the rule «take the single nearest window», the result is the same 93.33 %. Even without closure the single best window by the selection cloud gives 92.67 %.

So β adds no knowledge. It silences nine superfluous votes. An n-gram can recognise a verbatim quotation too, and more simply. To see how a cloud differs from it, the quotation has to be damaged.

## 5. The damaged query

*In plain words: P5.*

**Setup.** Familiar text, the same 300 tasks. A query has 15 to 30 words. N of them are replaced by random words of the corpus at random places. The last word is left intact: it is used to find the windows. The memory and the matrices are unchanged. Three independent sets of replacements; the table shows the mean; for key G, one set.

| words replaced | n-gram | cloud, β = 0 | cloud, β = 32 | key G, β = 32 | cosine of the own window |
|---:|---:|---:|---:|---:|---:|
| 0 | **94.67** | 63.00 | 93.33 | 87.67 | 1.00 |
| 1 | 84.67 | 62.33 | **93.22** | 86.00 | 0.98 |
| 2 | 75.56 | 62.89 | **93.33** | 85.33 | 0.96 |
| 3 | 69.44 | 62.78 | **92.89** | 85.00 | 0.93 |
| 5 | 57.22 | 62.00 | **91.45** | 82.33 | 0.89 |
| 8 | 44.56 | 50.33 | **71.11** | 61.33 | 0.82 |
| 11 | 36.22 | 34.55 | **41.56** | 35.00 | 0.77 |

![The cloud recognises the place even from a damaged query](../../figures/en/p14_fig04_damaged.png)

*Fig. 4. First-place accuracy when part of the query is replaced by random words.*

On the intact query the difference between the n-gram and the cloud is not significant (p = 0.61). With one replacement the cloud is already ahead; with five the gap is 34 points. For one to eight replaced words the difference is significant in each of the three sets (p at most 0.005). For eleven it is significant in two sets out of three.

Why. An n-gram moves back from the end of the query and needs the words to match in a row. The first foreign word breaks the chain: with five replacements it usually matches only two words. A cloud is a sum over all the words. Five foreign words lower the cosine of the own window from 1.00 to 0.89, while the best of the other windows has about 0.80. The lead remains, and the power amplifies it.

The break comes at about eight replacements: the cosine of the own window falls to 0.82 and almost levels with the others.

~~Key G does not forgive errors: with β = 32 it falls from 64.67 to 41.00 % already at five replacements.~~ Key G with closure holds too: at five replacements it goes down from 87.67 to 82.33 %. (I found this mistake later, when I counted the matrices on chunks 10–19: the earlier conclusion was a consequence of the small matrices of one chunk, where the query's G vector is often empty.) The cloud is still ahead.

So recall through clouds has a place of its own: ~~**remembering from an inexact cue**~~ **remembering when query words dropped out or were reordered**. If words are only replaced, an n-gram that forgives up to three to five foreign words recalls better than the cloud: with five replacements 96.67–100 % vs 92.22 % for the cloud on chunk-2 matrices (91.45 % in the table above). If words dropped out or were shuffled, everything shifts, and forgiveness does not help; the cloud holds 93 %. (I found this mistake later, in part 15: here I compared the cloud only with the plain n-gram.)

## 6. How many windows to call

*In plain words: P1, P4.*

The number of windows and β settle the same question: how many votes are heard.

| windows | familiar, β = 1 | familiar, β = 32 | unfamiliar, β = 1 | unfamiliar, β = 32 |
|---:|---:|---:|---:|---:|
| 1 | 93.33 | 93.33 | 16.00 | 15.00 |
| 3 | 90.67 | 93.33 | 19.33 | 18.00 |
| 10 | 66.33 | 93.33 | 22.00 | 19.67 |
| 25 | 49.33 | 93.00 | **26.67** | 21.33 |
| 100 | 34.00 | 93.00 | 26.33 | **22.67** |

![With a large β it no longer matters how many windows are called](../../figures/en/p14_fig05_windows.png)

*Fig. 5. Accuracy as a function of the number of voting windows, cloud.*

On familiar text at β = 32 the number of windows decides nothing. That is why I removed this setting in the summer and kept ten windows: 5, 10 and 25 windows gave 100, 100 and 99.31 % (key G, content words). The new measurement adds a qualification: on unfamiliar text 25 windows are better than ten, 26.67 against 22.00 % at β = 1 (23 tasks won, 9 lost, p = 0.02).

## 7. How my opinion of β changed

In one month I wrote four different things about β. This is more instructive than the outcome.

1. **7 July.** β = 0.5 gave 63.95 %, β = 1 gave 52.91 %. Conclusion: the backward pass is a mild correction. But the signal was different: not the cosine of clouds but the match of G vectors over the continuation (leak, 344 tasks).
2. **A little later.** The cosine of the clouds of the past. β = 0.5 gave 68.31 %, β = 5 gave 68.90 %. I rejected the large power: «fitting to familiar text, not a mechanism».
3. **Mid-July.** A grid from 0.1 to 2 gave 60.56 to 63.38 %. Conclusion: β decides nothing. Then I split the tasks by word type. Closure gave +2.13 points on content words and −1.05 on function words, and on average the two almost cancelled out (leak, 284 tasks).
4. **End of July.** The matrices and the clouds received the same double normalisation, and I extended the grid to 64. β worked again: 86.11 → 99.31 %. Conclusion: it is a mode switch.

What I took from this. A grid up to 2 does not show what happens at 32. An average over all words hides opposite movements. And the words «fitting to familiar text» were a correct observation with a wrong conclusion: recognising the familiar is useful work in its own right; it just has to be measured separately.

## 8. Can β be chosen on the fly?

There is a sign of the mode, and it is visible before the answer: the largest cosine cb among the selected windows. How well it separates familiar from unfamiliar text is shown by AUC, the probability that a random familiar task scores higher than a random unfamiliar one. In my reports AUC is 0.986, in the new measurement 0.999. A cosine above 0.85 occurs in all familiar tasks and in 24 % of unfamiliar ones.

But choosing β by it is almost useless. I mixed familiar and unfamiliar tasks half and half (content words):

| how β is chosen | @1, % |
|---|---:|
| always 32 | 54.37 |
| by the best sign | 55.00 |
| ideally, knowing the answer | 56.25 |

Even the ideal choice gives less than two points. On familiar text a wrong β costs 13.2 points, on unfamiliar text 2.8. That is why the champion always uses β = 32. It pays more to choose not the power but the way of answering. This is the subject of part 16.

> **Important.** This is probably an effect of a vanishingly small dataset. The memory here is one or two chunks out of 584, less than half a per cent of the Russian Wikipedia, and even the whole of it is vanishingly small next to what large language models are trained on. So, unfortunately, the model's ability to generalise cannot be judged on such a dataset. On unfamiliar text accuracy here is close to zero at any β (8.33 % at 0.25 and 5.56 % at 32), there is almost nothing to lose, and so the choice of β changes almost nothing. The conclusion «choosing β is useless» holds only for this dataset.

## 9. Similar ideas

I compare mechanisms, not names.

- **Dense associative memory** ([Krotov, Hopfield, 2016](https://arxiv.org/abs/1606.01164)). There, too, the similarity to a pattern is amplified by a power, and as it grows the memory moves from common features to individual patterns. The difference: there the patterns are found by training; here the patterns are the places of the corpus themselves.
- **Modern Hopfield networks** ([Ramsauer et al., 2020](https://arxiv.org/abs/2008.02217)). They use a softmax of β · similarity: a small β gives an average of many patterns, a large one a single pattern. Here the exponent is taken of the logarithm of the cosine, hence a power. And what is retrieved is not the pattern itself but what came after it.
- **kNN-LM** ([Khandelwal et al., 2019](https://arxiv.org/abs/1911.00172)). The nearest places of the corpus also vote with their next word, weighted by the exponent of minus the distance. But there a place is described by a hidden vector of a trained neural network; here it is a sum of rows of a count matrix, and one can see which words produced the similarity.

## 10. Mistakes that cost time

- **Mixed-up modes.** I took a whole series of measurements on unfamiliar text (24–33 %) and compared them with numbers on familiar text (68–75 %). It looked like a breakdown that never happened.
- **«Exclude radius 0».** I took it for familiar text. In fact it removed exactly the task's own window, and the run was wasted.
- **Caching the clouds of windows.** It seemed it would speed things up. Of 253,320 lookups not one was useful: different tasks have different windows. Without a limit this cache would have grown to about 100 GB.
- **Three hundred tasks are few.** On unfamiliar text with the champion's memory the cloud gave 27.78 % on 300 tasks and 18.81 % on 2,820; key G with β = 32 gave 29.17 and 19.42 % (content words). So comparisons must be made on the same tasks, looking at how many were won and lost.

## 11. What has been tested

### What worked

| what | result | conditions |
|---|---|---|
| Closure with β = 32, key G | 74.31 → 100 % | leak, 144 content targets, the champion's memory |
| Closure with β = 32, cloud (new measurement) | 63.00 → 93.33 %; content 69.44 → 100 % | leak, 300 tasks |
| Double normalisation of C_B | 4.59 against 3.21, 2.52 and 1.83 % | gen, 1,000 tasks, content words |
| Damaged query, 5 foreign words (new measurement) | 91.45 against 57.22 % for the n-gram | leak, 300 tasks, 3 sets |
| The cosine as a sign of familiar text | AUC 0.986; new measurement 0.999 | 144 content tasks; 300 tasks |
| 25 windows instead of 10 on unfamiliar text (new measurement) | 22.00 → 26.67 % | gen, 300 tasks, β = 1 |

### What did not work

| what | result | conditions |
|---|---|---|
| β = 32 on unfamiliar text, cloud (new measurement) | 23.67 → 19.67 % | gen, 300 tasks |
| The same with the champion's memory, 2 and 8 chunks | 26.67 → 23.67 %; 29.00 → 26.00 % | gen, 300 tasks |
| Choosing β by the sign | +0.63 points out of 1.88 possible | half-and-half mix, content words |
| Backward pass through the distance-weighted matrix instead of the cloud | closure accuracy 3–4 times lower | leak |
| Backward pass as a separate vote | 8.43 % | leak, 344 tasks |
| One normalisation for both directions instead of two | equal on content words, 75.53 %; on all words 64.08 against 65.14 % | leak, 284 tasks |
| Key G instead of the cloud on a damaged query, 5 foreign words (new measurement) | 82.33 against 91.45 % | leak, 300 tasks |

### What has not been measured

- The new measurements with matrices from the whole corpus.
- A damaged last word: at present no window can be found without it.
- Replacing a word by one close in meaning, dropping or reordering words.
- A separate β for content and function words.
- 25 windows with the champion's memory.

## 12. How to reproduce

Everything runs from the root of the clone; the default paths are the repository's folders (the list of paths is in [`docs/DATA_PATHS.md`](../../DATA_PATHS.md)). You need numpy, scipy and matplotlib from `requirements.txt`. The data for chunk 2 is already in the repository. Times are for 4 cores.

| command | what it does | time |
|---|---|---|
| `python scripts/part14/closure.py --leak` | familiar text, matrices from chunk 2: β grid, number of windows, damaged query | ~4 min |
| `python scripts/part14/closure.py` | unfamiliar text, matrices from chunk 2 without the surroundings of the tasks: β grid, number of windows | ~2.5 min |
| `python docs/figures/make_part14_figures.py` | the figures and the animation of this part | ~1 min |

Matrices from chunks 10–19, as in the tables of this article:

| command | what it does |
|---|---|
| `python scripts/fetch_data.py --what streams --chunks 10-19` | lemma streams of chunks 10–19 from Hugging Face |
| `python scripts/part14/closure.py --train-chunks 10-19` | unfamiliar text, 1.5 min on my laptop |
| `python scripts/part14/closure.py --train-chunks 10-19 --leak` | familiar text, chunk 2 added to the matrices; 3.5 min |

The script uses the code of part 13 (`scripts/part13/`). The results behind the tables and figures are in `data/part14/`; the script writes its own results to `data/work/part14/`.

## 13. What comes next

**Open questions.** How can a place be found when the last word is damaged? How many windows should be called when the memory is large? Do content and function words need different β? These are good problems for anyone who wants to join.

Part 15 is recall through n-grams: what match depth gives and where verbatim search is irreplaceable.

---

*The numbers come from my working reports (July–August 2026) and from new runs of the published code: the memory is chunk 2, the matrices are chunks 10–19, plus chunk 2 for familiar text. Figs. 2–5 and the animation show real data of the new runs. The figures are rebuilt by `docs/figures/make_part14_figures.py`. Code: PolyForm Noncommercial 1.0.0, free for research, teaching and non-commercial purposes; commercial use requires a licence from the author (see `COMMERCIAL.md`). The data of chunk 2 is derived from Wikipedia, CC BY-SA 4.0. Publications: channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion: group [t.me/sequence_memory](https://t.me/sequence_memory).*
