# ENGRAMS, part 15. Recall by n-grams: match depth as a measure of familiarity

*Series "ENGRAMS: sequence memory". Part 15 of 19. The measurement script, results, figures and all numbers are in the repository, tag `part-15`.*

> ## 🤝 Why I am opening this work
>
> **The goal of publishing is to build a community: a group of people who are interested in this work and would like to join the project.** The code, results and open questions are published so that we can check, extend and explore them together. If you are interested, write in the discussion group [t.me/sequence_memory](https://t.me/sequence_memory) or open an issue in this repository. The parts of the series come out in the channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion happens in the group @sequence_memory linked to the channel. This way the parts follow each other in the channel and do not get lost among questions and comments.

In parts 13 and 14 the n-gram was only a reference for comparison. Here it is the main subject. How does verbatim search work? What is match depth, and why can it be trusted? How many words should be searched? What should be done with the unknown word `[UNK]` and with a damaged query? And what happens when the memory is all of Wikipedia rather than one chunk? When to use depth to switch to another way of answering is the subject of part 16.

## In plain words

This section is for readers who do not know the project's terms. No formulas. The same material follows in detail and with numbers, and references like (P2) point back here.

What the system does. It reads text and learns to guess the next word. It learns without a neural network: it only counts and remembers. To answer, it looks for similar places in what it has read and checks what came next there.

### P1. Find a quotation

We are given a fragment of a sentence. We look in what we have read for a place with the same last words and check which word came next. A chain of several consecutive words is called an **n-gram**, hence the name of the method.

### P2. Depth

First we take all places with the same last word. There are thousands of them. Then we keep only those where the word before it also matches. Then one more word. The set of places keeps shrinking. The number of consecutive matching words is the **depth**.

### P3. What to trust

Almost anything can follow the word "and". After "economic, social and" the next word is almost always "cultural". The longer the match, the less doubt. The model knows the depth before it answers. So it can say in advance how far its answer can be trusted.

### P4. A foreign word breaks the chain

One unknown or wrong word, and the search goes no further, even if everything else matches. The chain can be allowed to skip a few foreign words. This helps when a word has been replaced by another one. But when a word has dropped out, all words before it have shifted by one place, and such forgiveness no longer helps.

### P5. The more it has read, the deeper it remembers

The bigger the memory, the more often it holds a long match. And a long match deserves more trust.

---

Now in detail.

## 1. How recall works

*In plain words: P1, P2.*

The query is the 30 lemmas (base forms of words, part 4) before the target. The memory is the places of the lemma stream: for each place we know what stood before it and which word stood at it.

1. Take the places preceded by the same word as the last word of the query. This is depth 1. Cloud search (part 13) starts from the same "edge".
2. From right to left, keep the places where the next query word also matches. While at least one place remains, the depth grows. The cap is 12 words.
3. The answer is the word that occurs most often at the places of the deepest set. If votes are tied, the word with the smaller dictionary id wins.

The sets are nested: places of depth 4 are among places of depth 3, those are among places of depth 2, and so on down to the edge. Verbatim search and cloud search share only the first step, the set of places of depth 1. After that they measure different things. The n-gram narrows the set by words that match in a row and takes the deepest set. The cloud is meaning: inside the same set it compares where the whole context of the query leads and where the context of each place led. This is a comparison of trajectories, not of the last pair of words. So the cloud finds a place even when the words do not match in a row.

The n-gram needs no matrices. It needs only the lemma stream and an index "word → places". A sentence boundary does not stop the chain.

![How the set of places shrinks](../../figures/en/p15_fig01_chain.png)

*Fig. 1. A real example from unfamiliar text. After "and" the memory has 45,836 places, and the leader is "in" with two percent of the votes. After "economic, social and" there are four places, and three of them vote for "cultural".*

How many places vote, median over tasks (unfamiliar text): 184 at depth 1, 10 at depth 2, 3 at depth 3, 2 at depth 5, one from depth 6 on.

![Animation: the chain grows from right to left](../../figures/en/p15_anim_chain.gif)

## 2. Depth is a measure of trust

*In plain words: P3.*

**Setup.** The tasks of part 2: 2,820 places of chunk 2 where the target is among the 1,000 most frequent lemmas; the first 300 of them are the ones on which the numbers of parts 13 and 14 were taken. The memory is chunk 2. **Familiar text** (leak): the task's place is in memory. **Unfamiliar text** (gen): places closer than 30 lemmas to the task are removed, the rest of the article stays.

| depth | familiar: tasks | accuracy, % | unfamiliar: tasks | accuracy, % | unfamiliar, content words, % |
|---:|---:|---:|---:|---:|---:|
| 0 | — | — | 35 | 0 | 0 |
| 1 | 101 | 21.8 (15–31) | 712 | 21.6 (19–25) | 9.4 |
| 2 | 97 | 55.7 (46–65) | 1,067 | 24.5 (22–27) | 16.6 |
| 3 | 89 | 84.3 (75–90) | 510 | 35.1 (31–39) | 28.9 |
| 4 | 88 | 94.3 (87–98) | 242 | 37.2 (31–43) | 31.0 |
| 5 | 76 | 97.4 (91–99) | 91 | 57.1 (47–67) | 44.4 |
| 6–7 | 140 | 99.3 (96–100) | 78 | 66.7 (56–76) | 44.4 |
| 8–11 | 254 | 100 (98–100) | 44 | 63.6 (49–76) | 47.4 |
| 12 | 1,975 | 99.7 (99–100) | 41 | 85.4 (72–93) | 76.9 |
| **total** | 2,820 | **94.68** | 2,820 | **30.18** | 21.48 |

Top-1 accuracy; 95 % interval in brackets. On the first 300 tasks the numbers are the same as in parts 13 and 14: 94.67 and 32.33 %.

![Depth is a measure of trust](../../figures/en/p15_fig02_depth.png)

*Fig. 2. Accuracy by match depth.*

On both texts accuracy grows with depth. So depth is an honest measure of trust, and it is known before the answer. In my reports, with all of Wikipedia as memory and the task's neighbourhood removed, the picture was the same: 21.3 % at depth 1, 37.1 at 3, 55.8 at 5, 100 % from 12.

But the same depth means different things on different texts. Depth 3 gives 84 % on familiar text and 35 % on unfamiliar text. A familiar place almost always matches beyond three words, so if it stopped at three, something got in the way. A threshold tuned on one text cannot be carried over to another without checking.

The second sign of trust is agreement between votes. On unfamiliar text, if at depth 6 or more all places vote for one word, accuracy is 84.3 % (121 tasks); if the leading word got less than half of the votes, 0 of 14. At depth 1–2 the same split gives 33.3 and 17.4 %.

## 3. How many words are needed

| depth cap | familiar text | unfamiliar text |
|---:|---:|---:|
| 1 | 26.70 | 23.01 |
| 2 | 56.63 | 29.01 |
| 3 | 80.92 | **30.14** |
| 4 | 89.40 | 30.07 |
| 5 | 92.91 | 30.04 |
| 6 | 93.62 | 30.21 |
| 8 | 94.33 | 30.21 |
| 12 | **94.68** | 30.18 |

![Depth cap](../../figures/en/p15_fig03_cap.png)

*Fig. 3. Accuracy at different depth caps, 2,820 tasks.*

On unfamiliar text searching beyond three words is of little use: overall accuracy with cap 3 is the same as with cap 12. They differ on 47 tasks, 23 one way and 24 the other. The chain gets deeper than three words there in only 496 of 2,820 tasks. This does not contradict section 2: for the tasks where more matched, the answer is more reliable, but there are few of them, and they barely change the overall accuracy.

On familiar text length is recognition itself: from 80.92 % with three words to 94.68 % with twelve.

What my reports had. I measured query length on legal texts that are not in Wikipedia; memory was all of Wikipedia, 322 tasks. A query up to the nearest comma, up to the sentence start and all 30 words gave 28.88, 31.37 and 30.43 %, a difference within noise. At equal depth a short query is no worse than a long one: at depth 3, 28.7, 27.1 and 24.8 %.

## 4. `[UNK]`: the price of the ban

*In plain words: P4.*

`[UNK]` is a word outside the dictionary (part 4). If it is allowed to match, any `[UNK]` matches any other and gives a false depth. So in the champion the chain breaks on it. In part 4 I wrote that the price of this ban was not measured. Now it is measured. Four rules, top-1 accuracy:

| rule | familiar, 300 | familiar, 2,820 | unfamiliar, 300 | unfamiliar, 2,820 |
|---|---:|---:|---:|---:|
| `[UNK]` never matches | 91.00 | 91.74 | 30.33 | 29.50 |
| **as in the champion**: the last query word may be `[UNK]`, further on `[UNK]` breaks the chain | 94.67 | 94.68 | 32.33 | 30.18 |
| `[UNK]` matches `[UNK]` | **100** | **99.75** | 32.33 | 30.07 |
| any word fits in place of `[UNK]` | 99.67 | 99.72 | 32.33 | **30.43** |

![Four rules for UNK](../../figures/en/p15_fig04_unk.png)

*Fig. 4. Accuracy under different rules for `[UNK]`.*

- **On familiar text the ban costs 5 points.** Of 150 n-gram errors, 144 are tasks where the chain was cut by `[UNK]`; on the first 300 tasks, all 16 of 16. The rule "`[UNK]` matches `[UNK]`" fixes 143 tasks and breaks none.
- **On unfamiliar text there is no difference:** 30.18 vs 30.07 % (12 tasks one way, 15 the other, p = 0.7). False depth exists but is small: accuracy at depth 2 drops from 24.5 to 23.1 %, at depth 4 from 37.2 to 35.4 %.
- A caveat. 100 % on familiar text is recognition of the task's own place: if the chain does not break, the own place matches fully under any rule. `[UNK]` deserves no credit here; there is only the price of the ban.

## 5. Who votes and how to break a tie

**How many votes to require.** One can distrust a single witness and back off to a smaller depth until there are at least two votes. This is worse. On unfamiliar text: one vote 30.18 %, at least two 28.83 (43 tasks won, 81 lost, p = 0.0008), three 28.90, five 29.04, ten 28.58 %. On familiar text the drop is to 47.84 %. A single witness on unfamiliar text is right in 38.9 % of cases (571 tasks). This is not much, but more than the mean accuracy at depths 1 and 2 (21.6 and 24.5 %), where such a rule backs off to.

**Ties.** On unfamiliar text, in 586 of 2,820 tasks several words share first place. Accuracy there is 10.8 %. If the tie is broken by a shorter chain (among the tied words we pick the one with more votes one depth lower), accuracy on ties is 16.6 %, and in total 30.18 → **31.38 %** (48 tasks won, 14 lost, p = 0.00002). Mixing all depths at once gave 31.52 % (equal weights) and 31.49 % (Witten–Bell); this does not differ from simple backoff (p = 0.64 and 0.45). On familiar text there are 39 ties, and the rule changes almost nothing: 94.68 → 94.79 %.

**Sentence boundary.** If the chain is not allowed past the start of the sentence, unfamiliar text gives 29.86 vs 30.18 % (p = 0.2), familiar text 87.73 vs 94.68 %. The boundary is not needed here.

## 6. Damaged query: replacement, drop-out, shuffling

*In plain words: P4.*

In part 14 I showed that the cloud recognises its place from a query where five words are replaced by random ones, while the n-gram does not. Here I checked how much of that is a property of the cloud and how much a weakness of the plain n-gram.

**Forgiving n-gram.** The chain continues through foreign words as long as there are no more than k of them. Places with the most matched words win. `[UNK]` in the query counts neither as a match nor as a foreign word. So part of the gain from forgiveness comes from the `[UNK]` rule itself: without forgiveness but with this rule, the intact query gives 100 % instead of 94.67, and five replacements give 59.44 % instead of 57.22.

**Setup.** Familiar text, first 300 tasks, three sets of damage, mean in the table. The last word is intact. Replacement uses the same rule as in part 14. "Dropped": N words are removed, and the query is filled up with words from the text further left. "Shuffled": all query words except the last. The cloud with closure β = 32 uses the matrices of chunk 2: for replaced words these are the numbers of part 14, for dropped and shuffled words it is a new measurement. All cloud rows use the same matrices. In part 14, with matrices from chunks 10–19, the cloud gave 91.45 % with five replacements.

| what is damaged | n-gram | forgives 3 words | forgives 5 words | cloud, β = 32 |
|---|---:|---:|---:|---:|
| nothing | 94.67 | 100 | 100 | 93.33 |
| 1 replaced | 84.67 | 100 | 100 | 93.22 |
| 3 replaced | 69.44 | 100 | 100 | 93.11 |
| 5 replaced | 57.22 | 96.67 | **100** | 92.22 |
| 8 replaced | 44.44 | 80.67 | **92.56** | 74.44 |
| 11 replaced | 36.22 | 58.11 | **64.44** | 43.22 |
| 1 dropped | 87.56 | 87.44 | 84.11 | **93.33** |
| 3 dropped | 70.78 | 67.56 | 62.89 | **93.22** |
| 5 dropped | 59.89 | 53.11 | 49.33 | **93.22** |
| 8 dropped | 46.67 | 39.00 | 37.11 | **91.67** |
| shuffled | 25.33 | 27.33 | 28.11 | **93.33** |

![Replacement, drop-out, shuffling](../../figures/en/p15_fig05_damaged.png)

*Fig. 5. Accuracy on a damaged query.*

- **The forgiving n-gram survives replacement better than the cloud.** A replacement does not shift the other words, and they all stay in their places. 100 % with five replacements and five forgiven words is almost by construction: the own place passes fully. The row "forgives 3 words" is more telling: 96.67 % with five replacements against 92.22 % for the cloud.
- **The n-gram does not survive drop-out and shuffling.** If a word dropped out, all words to its left shifted by one place, and each of them is now "foreign". Forgiveness even lowers accuracy here: with five dropped words 49.33 % vs 59.89 for the plain n-gram. The cloud does not know word order (part 12), and the shift does not matter to it: 93.22 %.
- So the cloud's role is now seen more precisely than in part 14: **it does not depend on word order or shifts.**
- **On unfamiliar text forgiveness does not raise the exact word match:** on the whole query one forgiven word gives 30.46 % (p = 0.63), three 28.72 (p = 0.03), five 27.91 % (p = 0.0009) vs 30.18.

**The last word is damaged.** This is an open question from part 14: the edge is found by the last word, and without it no places are found. Ordinary search gives 4.75 % (familiar text, 2,820 tasks). A simple rule: start the chain from the last, second-to-last or third-from-last word and take the longest one. This gives **95.46 %**. On the whole familiar query this rule is even better than the ordinary one, 98.12 vs 94.68 %: it gets around `[UNK]` at the end. On unfamiliar text the exact word match falls: 30.18 → 24.47 %. A long chain off to the side of the target finds another place. Whether this makes the meaning of the answer worse I did not measure. It suits text that is familiar.

## 7. Memory grows, depth grows

*In plain words: P5.*

**A fraction of one chunk.** Unfamiliar text, 2,820 tasks. A random fraction of 5,000-lemma blocks of chunk 2 is kept, mean over three sets.

| fraction of chunk | accuracy, % | tasks with depth 0–1 / 2 / 3 or more, % |
|---:|---:|---:|
| 1/32 | 16.00 | 67 / 24 / 9 |
| 1/16 | 19.05 | 58 / 28 / 14 |
| 1/8 | 22.33 | 49 / 33 / 19 |
| 1/4 | 24.72 | 41 / 36 / 23 |
| 1/2 | 27.62 | 33 / 38 / 29 |
| 1 | 30.18 | 26 / 38 / 36 |

Each doubling gave 2.4 to 3.3 points. But this line cannot be extended: the blocks come from the same chunk, near the tasks, in the same articles. If not 30 but 10,000 lemmas around the task are removed from memory, accuracy is 27.94 instead of 30.18 %.

**All of Wikipedia.** The remaining 583 chunks are added to chunk 2 one at a time in random order. The lemma streams are those on Hugging Face. For each task the deepest chain wins; at equal depth the votes of the chunks are summed. On unfamiliar text, places closer than 30 lemmas to the task are removed from chunk 2; the rest of Wikipedia is untouched.

| chunks | lemmas, M | unfamiliar, 300 | unfamiliar, 2,820 | content words, 2,820 | mean depth | familiar, 2,820 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.8 | 32.33 | 30.18 | 21.48 | 2.55 | 94.68 |
| 2 | 3.7 | 31.67 | 30.78 | 21.99 | 2.64 | 94.50 |
| 8 | 14.8 | 34.33 | 31.60 | 23.11 | 2.88 | 93.83 |
| 32 | 59.3 | 35.67 | 32.73 | 23.97 | 3.17 | 93.37 |
| 128 | 237.2 | 36.67 | 35.07 | 26.98 | 3.61 | 92.77 |
| 256 | 472.9 | 38.00 | 37.02 | 29.38 | 3.94 | 92.38 |
| 512 | 946.5 | 40.00 | 40.53 | 33.25 | 4.40 | 92.06 |
| **584** | **1,080.1** | **40.67** | **41.31** | **33.93** | **4.49** | 92.02 |

Intermediate points 4, 16 and 64 are in the data.

![Memory grows](../../figures/en/p15_fig06_memory.png)

*Fig. 6. Accuracy and depth with memory from 1 to 584 chunks.*

- **All of Wikipedia vs one chunk: 30.18 → 41.31 %**, 532 tasks won, 218 lost (p < 10⁻³⁰). On content words 21.48 → 33.93 %.
- **The mechanism is depth.** Depth 12 was reached by 41 tasks with one chunk and by 238 with the whole corpus, with 92.0 % accuracy on them. Tasks with depth 0–1 went down from 747 to 165.
- **No saturation is visible yet.** The gain per doubling of memory: 0.6, 0.0, 0.8, −0.3, 1.4, 0.8, 1.6, 2.0, 3.5 points. This is one random order of chunks; I did not check others.
- **The cap of 12 costs almost nothing:** without it 41.35 % instead of 41.31 on unfamiliar text and 92.16 instead of 92.02 on familiar text.
- **On familiar text accuracy drops slightly: 94.68 → 92.02 %** (10 tasks won, 85 lost). The losses are at small depth, where the chain was cut by `[UNK]`: at depth 1 21.8 → 16.8 %, at depth 3 84.3 → 60.7 %. The own place there is one of thousands of similar ones, and other votes drown it out. This is one more argument for lifting the ban on `[UNK]` (section 4).

Check against my reports: with 2 and 8 chunks of memory the n-gram gave 33.67 and 35.00 % (300 tasks), on all of Wikipedia 45.00 % (only 100 tasks). The new measurement agrees with them.

**A caveat.** Wikipedia contains repeats: template phrases, lists, the same paragraphs in different articles. Some of the deep matches on unfamiliar text may be such repeats rather than generalisation. I have not tried to separate them yet.

**Foreign text.** In my reports I checked texts that are not in Wikipedia against memory from all of Wikipedia (the earlier tokenizer, n-gram together with vector G at small depth): legal texts 31.60 % (500 tasks), prose 21.80, poetry 14.29 % (poetry had only 63 tasks). In a later report the n-gram alone, without a depth cap and without candidate truncation, gave 34.16 % on legal texts (322 tasks). The further the text is from Wikipedia, the shallower the matches. Depth shows whether the text is familiar or foreign.

**What the numbers on unfamiliar text do and do not say.** In the main measurements the memory is one chunk of 584, less than half a percent of Russian Wikipedia. Even all of it is vanishingly small next to what large language models are trained on. So the model's ability to generalise cannot be judged from these numbers. Nor can anything be claimed about what will happen at larger volume until it is checked. One more point: accuracy here is a match between the predicted word and the word in the text. It measures reproduction of memory, not generalisation (section 8a).

**n-grams and neural models.** It may seem that verbatim search is memory instead of generalisation, while neural models trained with backpropagation generalise. But n-gram statistics play a large part in them too. Here is what is known and where this knowledge falls short.
- [Nguyen, 2024](https://arxiv.org/abs/2407.12034) built rules from n-gram statistics of the training data and compared them with transformer predictions. The model's top-1 prediction agreed with one of these rules in 79 % of cases on TinyStories and in 68 % on Wikipedia. For each place the best-fitting rule is chosen, so this is an upper estimate of the agreement.
- [Chang, Tu and Bergen, 2024](https://arxiv.org/abs/2308.15419) traced language model training. The model first learns n-gram frequencies, then gradually refines rare continuations.
- [Liu et al., 2024](https://arxiv.org/abs/2401.17377) showed that an ∞-gram (section 9) added to a neural model noticeably lowers its perplexity, a measure of how unexpected a text is for the model. So exact statistics of long matches give the model something it has not learned by itself.
- In a neural model these statistics are hidden in the weights and are recovered approximately. In my model they are stored explicitly: one can see which places in memory voted for the answer and at what depth they matched.

What does not follow from this. The works above show that model predictions often agree with n-gram rules. They do not prove that backpropagation finds nothing beyond these rules. [McCoy et al., 2023](https://aclanthology.org/2023.tacl-1.38) found that short word combinations in model text are novel less often than in human text. In sentence structure, model text is no less novel than human text. Sometimes the model copies passages longer than a thousand words verbatim from the training data. So for me this is an argument that explicit n-gram statistics are an honest foundation. It is not an argument that they replace everything else.

## 8. n-gram and cloud by depth

A bridge to part 16. The cloud here is the search of part 13 with closure β = 32 from part 14. Numbers of part 13: 300 tasks, memory is chunk 2, matrices from chunks 10–19.

| depth | familiar: tasks | n-gram | cloud, β = 32 | unfamiliar: tasks | n-gram | cloud, β = 32 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 20.0 | **90.0** | 73 | **27.4** | 13.7 |
| 2 | 14 | 57.1 | **92.9** | 102 | **24.5** | 19.6 |
| 3 | 6 | 83.3 | 83.3 | 59 | **39.0** | 22.0 |
| 4–5 | 16 | 93.8 | 93.8 | 45 | **42.2** | 22.2 |
| 6 and more | 254 | **100** | 93.7 | 18 | **55.6** | 33.3 |

The cloud's errors on familiar text are exactly the 20 tasks of 300 whose correct answer is a full stop: one each at depths 1, 2, 3 and 4–5, and 16 at depth 6 and more. The full stop is in no right piece of a window, so the cloud cannot choose it (part 13). On the other 280 tasks the cloud is right everywhere, at every depth. On familiar text the cloud is needed at depth 1–2: 24 tasks of 300, and all of them are chains cut by `[UNK]`. On unfamiliar text the n-gram guesses the exact word more often than the cloud at every depth. How to use this is part 16.

### 8a. Why clouds

The table above may suggest that the n-gram is enough. I checked this separately. Unfamiliar text, 2,820 tasks, memory is chunk 2. The cloud matrices are counted from chunks 10 onward, so the task's sentence is not in them.

First, about the measure. Accuracy here is a match between the predicted word and the word in the text. It measures reproduction of memory. It does not assess generalisation: if the model predicts "he" instead of a name, the meaning may be preserved, but there is no match. So I also looked at the wrong answers.

| | correct at first place | correct in first 10 | wrong answer has the same part of speech as the correct word | closeness of the wrong answer to the correct word |
|---|---:|---:|---:|---:|
| n-gram | 30.18 | 49.33 | 40.7 % | 0.112 |
| cloud, β = 0 | 22.30 | 42.73 | 38.3 % | 0.110 |
| random word of the same frequency | — | — | 20–22 % | 0.072–0.076 |

*Cloud matrices: chunks 10–19. Closeness of meaning is computed on other data (chunks 300–303) and in another way (PPMI from part 9 in a ±5 window, cosine), not with the cloud that gives the answer.*

- **The errors of both methods are meaningful.** They match the part of speech twice as often as a random word and are noticeably closer to the correct word in meaning. But by these measures the cloud's errors are not closer in meaning than the n-gram's.
- **The cloud is needed when word order is broken.** With a shuffled query the cloud gives 93.33 % vs 25.33 for the n-gram on familiar text (section 6). On unfamiliar text the gap is small: 22.30 vs 20.28 % (288 tasks in favour of the cloud, 231 in favour of the n-gram, p = 0.014). With dropped words, on familiar text the cloud gives 93.22 % vs 70.78, while on unfamiliar text the n-gram is ahead: 27.87 vs 22.62 % (p < 10⁻⁹).
- **The cloud gives few correct answers of its own.** The cloud is right where the n-gram is wrong in 171 tasks. At least one of the two is right in 36.24 % of tasks. But the n-gram's own second answer gives as much: the correct word in the first two is 38.23 %.
- **The cloud grows with data slowly.** Matrices on 1, 2, 4, 10 and 16 chunks gave the cloud without closure 21.88 / 22.16 / 22.34 / 22.30 / 22.55 % (16 vs 1: p = 0.13), with closure 18.83 / 19.29 / 19.08 / 19.61 / 20.11 % (p = 0.001).
- **The cloud is limited by the sample of places.** Up to 2,000 places are taken from the edge. A sample of 10,000 places gives the cloud without closure +1.6 points (1,000 tasks, p = 0.03), and the cloud with closure +0.5 (p = 0.5). So this measurement does not say how much the cloud would gain from a large memory: I took memory and matrices together only up to five chunks, and with a 2,000-place sample the cloud did not grow on them.

**What is not proven.**
- That the cloud is not needed on unfamiliar text. Only up to 16 chunks of matrices (about 3 % of Wikipedia) and 5 chunks of memory were checked, and the sample of places is truncated.
- That the cloud is needed on unfamiliar text apart from cases with broken word order.
- That the answer preserves meaning. Part of speech and PPMI are crude measures. I did not check the coherence of text that the predictions would produce.
- My assumption that with a corpus a thousand times larger the clouds would be denser, the cosine more accurate, and the trajectory smoother and more sharply tracking a change of context. This is a hypothesis. It cannot be checked on this data.

## 9. Related ideas

I compare mechanisms, not names.

- **∞-gram** ([Liu et al., 2024](https://arxiv.org/abs/2401.17377)). Also the longest matching suffix without a length cap, but over 5 trillion tokens and through a suffix array. By their data, on 47 % of text tokens the ∞-gram gives the correct word a probability above one half; for n-grams up to five words, 29 %; and when 16 or more tokens match, above 75 %. A hit is counted differently there, so the numbers cannot be compared directly. The common conclusion: match length is a measure of trust.
- **PPM and PPM\*** ([Cleary, Teahan, Witten, 1995](https://doi.org/10.1109/DCC.1995.515495)). Text compression by the longest context, backing off to a shorter one when the symbol has not occurred there. My tie rule is the same backoff in a simplified form.
- **Stupid Backoff** ([Brants et al., 2007](https://aclanthology.org/D07-1090/)). A shorter chain gets a constant penalty and always takes part. In my case the shorter chain is needed only on a tie, and a mixture of all depths is no better (section 5).
- **Skip-grams** ([Guthrie et al., 2006](https://aclanthology.org/L06-1210/)). n-grams with gaps as a way to fight data sparsity. In my case foreign words are forgiven during search, not during counting, and this helps only with replaced words (section 6).

What sets my variant apart. Verbatim search and the cloud start from the same set of places. After that the n-gram measures how many words matched in a row, and the cloud measures whether the meaning of the whole context matches. And depth then chooses between them (part 16).

## 10. Mistakes that cost time

- **"Unfamiliar text" that was familiar.** In two series of reports the n-gram index was built over all of Wikipedia together with the task chunk, and the task's own place was in it. I recorded the numbers 63.75, 69.69, 79.38 and 81.6 % as unfamiliar text, but they are largely recognition of the own place: with a 30-word query, 180 of 320 tasks reached depth 12. When the own place was removed, all of Wikipedia gave 45.00 % (100 tasks), and the new measurement gives 41.31 % (2,820 tasks).
- **Candidate truncation.** The search took the first 200,000 places in id order, and the own place dropped out of the sample at random. The number 25.72 % turned out to be a mix of two modes, and I wrote it off.
- **"Depth does not pay off".** I drew this conclusion on unfamiliar text. On familiar text it is the opposite. Details in part 16.
- **The `[UNK]` ban without a measurement.** I recorded it as "necessary by construction". The price is 144 of 150 n-gram errors on familiar text.
- **Ties.** In parts 13 and 14 the order on tied votes was arbitrary. Here the word with the smaller id wins. That is why with eight replacements the n-gram gives 44.44 % here and 44.56 % in part 14: one task in one set.

## 11. What has been tested

### What worked

| what | result | conditions |
|---|---|---|
| Depth as a measure of trust (new measurement) | familiar: 21.8 → 99.7 %; unfamiliar: 21.6 → 85.4 % | memory chunk 2, 2,820 tasks |
| `[UNK]` matches `[UNK]` (new measurement) | familiar: 94.68 → 99.75 % (+143/−0); unfamiliar: 30.18 → 30.07 % (p = 0.7) | 2,820 tasks |
| Tie broken by a shorter chain (new measurement) | 30.18 → 31.38 % (+48/−14, p = 0.00002) | unfamiliar, 2,820 tasks |
| Forgiving foreign words on replacement (new measurement) | 5 replaced: 57.22 → 96.67 % (3 words) and 100 % (5 words); cloud 92.22 % | familiar, 300 tasks, 3 sets |
| Starting the chain not from the last word when it is damaged (new measurement) | 4.75 → 95.46 % | familiar, 2,820 tasks |
| All of Wikipedia instead of one chunk (new measurement) | 30.18 → 41.31 %; mean depth 2.55 → 4.49 | unfamiliar, 2,820 tasks |
| Chunk fraction 1/32 → 1 (new measurement) | 16.00 → 30.18 % | unfamiliar, 2,820 tasks |
| Foreign texts against all of Wikipedia, n-gram alone | legal 34.16 % | 322 tasks, no depth cap and no candidate truncation; own place not in memory |

### What did not work

On unfamiliar text "did not work" means only one thing: the exact word match did not grow (section 8a).

| what | result | conditions |
|---|---|---|
| Requiring at least two votes (new measurement) | unfamiliar: 30.18 → 28.83 %; familiar: 94.68 → 47.84 % | 2,820 tasks |
| Stopping at the sentence boundary (new measurement) | unfamiliar: 30.18 → 29.86 % (p = 0.2); familiar: 94.68 → 87.73 % | 2,820 tasks |
| A search depth cap above three words for overall accuracy on unfamiliar text (new measurement) | cap 3: 30.14 %, cap 12: 30.18 % | 2,820 tasks |
| Forgiving foreign words on unfamiliar text (new measurement) | 3 words 28.72, 5 words 27.91 vs 30.18 % | 2,820 tasks |
| Forgiveness when words dropped out (new measurement) | 5 dropped: 59.89 → 49.33 %; cloud 93.22 % | familiar, 300 tasks, 3 sets |
| Starting not from the last word on a whole unfamiliar query (new measurement) | 30.18 → 24.47 % | 2,820 tasks |
| Familiar text with memory from all of Wikipedia (new measurement) | 94.68 → 92.02 % (+10/−85) | 2,820 tasks |
| Searching only in 200 articles close in topic | 31.60 → 24.60 % (topic by word frequencies) and 15.40 % (weights by word position) | legal texts, 500 tasks |
| Article topic as a filter for ambiguity | 29.3 vs 31.0 % | legal texts |
| Replacing the end of the query with synonyms | 31.0 vs 31.3 % | legal texts |

### Not measured

- Another order of chunks as memory grows.
- How many deep matches on unfamiliar text are repeats inside Wikipedia itself.
- Cloud and key G with memory from all of Wikipedia; the cloud with the full sample of places (section 8a).
- Forgiving a shift: a chain that survives a dropped word.
- The `[UNK]` and tie rules together with switching (part 16).
- Prose and poetry with the current tokenizer.

These are good tasks for anyone who wants to join.

## 12. How to reproduce

Everything runs from the root of the clone; default paths are repository folders (list of paths: [`docs/DATA_PATHS.md`](../../DATA_PATHS.md)). The n-gram needs only numpy; the cloud also needs scipy; the figures need matplotlib. For chunk 2 the data are already in the repository. Times are on 4 cores.

| command | what it does | time |
|---|---|---|
| `python scripts/part15/ngram.py` | unfamiliar text: sections 2–7 except memory from many chunks | ~3 min |
| `python scripts/part15/ngram.py --leak --cloud` | familiar text, with the cloud on queries with dropped and shuffled words | ~5 min |
| `python scripts/fetch_data.py --what streams` | streams of all 584 chunks from Hugging Face (lemmas: 4.1 GB) | — |
| `python scripts/part15/ngram.py --memory-chunks 0-583` | memory from 1 to 584 chunks, familiar and unfamiliar text | ~6 min |
| `python scripts/fetch_data.py --what streams --chunks 10-25` and `--chunks 300-303` | streams for section 8a: cloud matrices and the closeness-of-meaning check | — |
| `python scripts/part15/cloud_compare.py --matrix-chunks 10` | section 8a: n-gram and cloud on unfamiliar text; `--matrix-chunks 1`…`16`: growing matrices, `--memory-extra`: growing memory, `--max-cands 10000 --n 1000`: sample of places | ~35 min |
| `python scripts/part15/cloud_compare.py --summary data/work/part15/cloud_gen_*.json` | section 8a measures: correct word in the first k, part of speech and closeness of errors | ~5 min |
| `python docs/figures/make_part15_figures.py` | figures and animation of this part | ~15 s |

The results behind the tables and figures are in `data/part15/` (section 8a: `cloud_compare_summary.json`); the script writes its own results to `data/work/part15/`. The cloud on replaced words is taken from `data/part14/closure_chunk2_leak.json`.

## 13. What next

**Open questions.** How to make a chain that also survives a dropped word? How to adapt the trust threshold to the text, if depth 3 means 84 % on one text and 35 % on another? How to combine depth and vote agreement into one measure? These are good tasks for anyone who wants to join.

Part 16 is switching: when to recall verbatim, and when to build the answer with a cloud.

---

*Numbers come from my working reports (July–August 2026) and from new runs of the published code: memory is chunk 2, and in section 7 from 1 to 584 chunks. Figs. 1–6 and the animation are real data from the new runs. Figures are rebuilt by `docs/figures/make_part15_figures.py`. Code: PolyForm Noncommercial 1.0.0, free for research, education and non-commercial purposes; commercial use under licence from the author (see `COMMERCIAL.md`). Data derived from Wikipedia, CC BY-SA 4.0. Publications: channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion: group [t.me/sequence_memory](https://t.me/sequence_memory).*
