# ENGRAMS, part 16. Switching: when to recall verbatim and when by meaning

*Series "ENGRAMS: sequence memory". Part 16 of 19. The measurement scripts, the model's answers, text samples, figures and all numbers are in the repository, tag `part-16`.*

> ## 🤝 Why I am opening this work
>
> **The goal of publishing is to build a community: a group of people who are interested in this work and would like to join the project.** The code, results and open questions are published so that we can check, extend and explore them together. If you are interested, write in the discussion group [t.me/sequence_memory](https://t.me/sequence_memory) or open an issue in this repository. The parts of the series come out in the channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion happens in the group @sequence_memory linked to the channel. This way the parts follow each other in the channel and do not get lost among questions and comments.

In part 14 the model recalled by clouds, in part 15 by n-grams. Each way can do what the other cannot. In part 1 I wrote that match depth can choose between them: 98.67 % against 92.00 %. In part 15 it turned out that on unfamiliar text the n-gram hits the exact word more often than the cloud at any depth. Together these two facts raise a question: the rule of part 1 is good on familiar text, but what does it do on unfamiliar text? And one more: what happens if the model writes on its own, word after word?

All answers in this part come from the **champion**: my best model, with matrices built from the whole Russian Wikipedia. It is described in detail in part 17.

## In plain words

This section is for readers who do not know the project's terms. No formulas. The same material follows in detail and with numbers, and references like (P2) point back here.

What the system does. It reads text and learns to guess the next word. It learns without a neural network: it only counts and remembers. To answer, it looks for similar places in what it has read and checks what came next there.

### P1. Two ways to remember

You can recall a phrase verbatim, by its last words. This way is the **n-gram**. You can recall a place where the same thing was talked about, even if the words stood differently. This way is the **cloud**.

### P2. Whom to ask

Imagine two witnesses. One remembers the exact words but gets lost if even one word is changed. The other remembers what the talk was about but gets confused if they never heard that talk. We need a rule for whom to believe.

### P3. The first sign: length of the quotation

If five or more words in a row match, we believe the first witness. There is no need to ask the second.

### P4. The second sign: agreement

If few words match, we ask the second witness. They check ten similar places. If almost all name the same word, we believe it. If they name different words, the witness is guessing, and we go back to the first.

### P5. Writing on

The model need not stop at one word. It can write on, each time leaning on what it has already written. If the text is familiar, it can recall a whole passage even when the opening is damaged. If it is not, the model most often finds someone else's passage with similar words and copies it.

### P6. What the rule cannot do

If the text is unfamiliar, neither witness may have the right answer. The rule chooses between two answers; it does not create a new one.

---

Now in detail.

## 1. Two ways and a shared first step

*In plain words: P1, P2.*

The query is the 30 lemmas (base forms of words, part 4) before the target. Both ways start the same: they take all places in memory preceded by the same word that ends the query. Then they part.

- **The n-gram** (part 15) goes right to left and keeps the places where the next word also matches, while at least one place remains, up to 12 words. The number of words matched in a row is the depth. The answer is the word that most often came next in the deepest set.
- **The cloud** (parts 11–14) compares meaning. First it picks 100 places whose context leads where the context of the query leads. Then each place gets a weight: how similar the forecasts G of the query and of the place are (part 11), multiplied by the cosine of their clouds of the past raised to the power β = 32 (part 14). The ten best places vote for the next word. In my reports this branch of the champion is called `s_fwd` with closure.

![The switching scheme](../../figures/en/p16_fig01_scheme.png)

*Fig. 1. One first step, two ways, two signs, one answer.*

A correction of terms. In part 1 I called the second way composition. More precisely, it is also recall, only by meaning. True composition is the direct vector G from the matrices, without window memory (part 11). It is in section 8.

And a reminder. Accuracy here means the word matches the one in the text, so it measures reproduction of memory. A lower value on unfamiliar text does not mean the answer is worse in meaning: "he" instead of a name may keep the meaning but does not count.

**Setup.** The tasks of part 2: 2,820 places in chunk 2. The champion's memory is chunks 2 and 3, 3,654,081 places. The matrices are built from all 584 chunks of Russian Wikipedia. **Familiar text** (leak): the place of the task is in memory. **Unfamiliar** (gen): places closer than 30 lemmas to the task are removed. Before the measurement the first 300 tasks were checked against the champion's earlier numbers: all ten matched, for example 94.00 % for the n-gram and 100.00 % for the cloud on content words of familiar text.

**A caveat about unfamiliar text.** Places near the task are removed from memory but not from the matrices: those are built from the whole Wikipedia, and the sentence of the task is in them too. For the G branch I checked what changes if the task's own pairs are subtracted: 25.04 → 24.79 % (a later build of the model, 2,069 tasks). For the cloud matrices there is no such check.

## 2. One sign is not enough

*In plain words: P3.*

The rule of part 1: at a depth no smaller than the threshold the n-gram answers, below it the cloud does. Whole query, 2,820 tasks, first-place accuracy:

| the n-gram answers from depth | familiar text, % | unfamiliar text, % |
|---:|---:|---:|
| 1 (almost always the n-gram) | 94.43 | **31.56** |
| 2 | 96.95 | 31.03 |
| 3 | 98.12 | 30.46 |
| 4 | **98.33** | 27.91 |
| 5 | 98.23 | 26.84 |
| 6 | 98.01 | 26.60 |

![A threshold on depth alone](../../figures/en/p16_fig02_one_sign.png)

*Fig. 2. The better the rule for familiar text, the lower the exact-word accuracy on unfamiliar text.*

On familiar text the rule of part 1 is confirmed: with threshold 4 it wins 127 tasks and loses 17. On unfamiliar text exact-word accuracy went down by 3.7 points: 181 tasks won, 284 lost.

The reason is visible at depth 1. There the cloud is right in 90.1 % of tasks on familiar text and in 21.2 % on unfamiliar text. The n-gram is right in 19.8 and 23.5 %. The depth is the same, yet different answers deserve trust.

A shallow depth has two causes. Either the text is unfamiliar. Or it is familiar, but something broke the chain: a foreign word, a gap, an unknown word `[UNK]`. In the first case the cloud is right no more often than the n-gram. In the second it is almost always right. **Depth says whether to trust the n-gram. It does not say whether to trust the cloud.**

## 3. The second sign: agreement of votes

*In plain words: P4.*

I tested signs of the cloud that are known before the answer, on four kinds of query: whole; five words replaced by random ones; three words dropped; all words except the last shuffled. The damage follows the same rule as in part 15.

First the question "is the text familiar?". The table shows the probability that a familiar task has a larger sign than an unfamiliar one, at depth 1–2 (0.5: the sign does not separate them, 1: it always does):

| sign | whole | 5 replaced | 3 dropped | shuffled |
|---|---:|---:|---:|---:|
| depth | 0.43 | 0.53 | 0.53 | 0.50 |
| cosine of the clouds of the past at the best place | 0.966 | 0.820 | 0.947 | 0.979 |
| lead of the best place over the second | 0.854 | 0.839 | 0.889 | 0.931 |
| agreement: share of votes for the first answer | 0.883 | 0.759 | 0.825 | 0.855 |

Agreement separates familiar from unfamiliar text worse than the cosine. But it chooses the answer better: with thresholds tuned for each sign, the mean over all conditions is 59.65 % against 58.48 for the lead and 58.46 for the cosine. I think it is a matter of the question each sign answers. The cosine answers whether the text is familiar. Agreement answers whether this very answer is right. The cloud's accuracy grows with agreement on any text:

| share of votes for the first answer | familiar: tasks | cloud right, % | unfamiliar: tasks | cloud right, % |
|---:|---:|---:|---:|---:|
| below 0.3 | 108 | 8.3 | 1,478 | 8.7 |
| 0.3–0.5 | 179 | 57.5 | 651 | 28.6 |
| 0.5–0.7 | 345 | 86.7 | 324 | 44.8 |
| 0.7–0.9 | 866 | 97.1 | 217 | 66.4 |
| 0.9 and more | 1,322 | 99.0 | 150 | 71.3 |

![Agreement of votes](../../figures/en/p16_fig03_agreement.png)

*Fig. 3. The cloud's accuracy by the share of votes for its first answer, whole query.*

## 4. The rule with two signs

**The rule.** At depth 5 or more the n-gram answers. Otherwise, if the cloud's first answer has half of the votes or more, the cloud answers. Otherwise it is the n-gram again.

**Where the thresholds come from.** I set them before the champion run, from a draft experiment with small matrices on these same tasks. So for the champion this is a test of a ready rule, but not on new tasks. Separately I tuned the thresholds anew on the champion's own answers: on the even tasks, all eight conditions together, familiar and unfamiliar text in equal parts. The result is 4 and 0.22. One threshold serves all columns: the model does not know whether the text is familiar. The table shows only the odd tasks, 1,410 of them. F is familiar text, U unfamiliar.

| | whole, F | whole, U | 5 replaced, F | 5 replaced, U | 3 dropped, F | 3 dropped, U | shuffled, F | shuffled, U | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n-gram only | 94.40 | 32.70 | 58.58 | 28.23 | 70.85 | 29.50 | 23.83 | 20.57 | 44.83 |
| cloud only | 91.13 | 24.89 | 80.14 | 22.27 | 85.74 | 23.90 | 89.08 | 24.11 | 55.16 |
| the champion's fusion | 90.64 | 31.28 | 72.20 | 27.52 | 81.56 | 28.94 | 59.43 | **27.09** | 52.33 |
| depth only, threshold 4 (tuned) | 98.72 | 28.30 | 84.61 | 23.62 | 90.57 | 26.17 | 88.72 | 24.18 | 58.11 |
| **depth 5 and agreement 0.5** (set in advance) | 98.58 | **32.98** | 75.89 | **29.22** | 86.74 | **30.07** | 83.69 | 23.26 | 57.55 |
| depth 4 and agreement 0.22 (tuned) | **98.79** | 30.92 | **84.82** | 27.09 | **90.78** | 29.36 | **89.43** | 25.96 | **59.65** |
| *ceiling: at least one is right* | *99.29* | *39.86* | *90.28* | *36.38* | *95.04* | *38.23* | *92.48* | *32.48* | *65.51* |

The champion's fusion is a fixed sum of ranks in three lists: the n-gram, the cloud without the vector G and closure, and the cloud with both.

![Eight conditions](../../figures/en/p16_fig04_conditions.png)

*Fig. 4. Accuracy in eight conditions, report half. Two signs: thresholds 5 and 0.5.*

The rule with thresholds 5 and 0.5:

- **Its main use is a damaged familiar query.** Five words replaced: 58.58 → 75.89 %. Three dropped: 70.85 → 86.74 %. Shuffled: 23.83 → 83.69 %.
- **On a whole familiar query** it gives 94.40 → 98.58 %: 62 tasks won, 3 lost.
- **On a whole unfamiliar query there is no difference from the n-gram:** 32.70 and 32.98 %, 31 tasks won, 27 lost, p = 0.69. The depth-only rule has lower exact-word accuracy here: 28.30 %.
- **On a shuffled unfamiliar query fusion is better:** 27.09 against 23.26 %, p = 0.0001. In the other unfamiliar conditions the difference from fusion is not proven (p from 0.12 to 0.31); on familiar text the rule is higher everywhere.

And four more observations.

- **On a damaged familiar query depth alone is stronger than thresholds 5 and 0.5:** for example, 84.61 against 75.89 % with five replacements. It pays for this on unfamiliar text, where on a whole query it is 4.7 points lower.
- **The tuned thresholds are lower.** With 4 and 0.22 the rule listens to the cloud more often: a damaged familiar query gains another 4–9 points, while a whole unfamiliar one gives 30.92 % (against the n-gram 72 won, 97 lost, p = 0.065). Which thresholds to take depends on which text is more common (section 5).
- **Halves swapped:** thresholds 4 and 0.26, mean 59.06 % against 43.94 for the n-gram. The conclusion holds.
- **There are six more points to the ceiling.** If the rule always chose whoever is right, the mean would be 65.51 %.

![Animation: words shuffled, the chain breaks, the cloud answers](../../figures/en/p16_anim_switch.gif)

## 5. How much familiar text is needed

What share of the text will be familiar is not known in advance. Here is accuracy on the odd tasks for different shares. The thresholds 5 and 0.5 are the same for the whole table.

| share of familiar text | whole query: n-gram | whole: fusion | whole: two signs | all kinds of query: n-gram | all kinds: fusion | all kinds: two signs |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 32.70 | 31.28 | **32.98** | 27.75 | 28.71 | **28.88** |
| 5 % | 35.78 | 34.24 | **36.26** | 29.46 | 31.07 | **31.75** |
| 10 % | 38.87 | 37.21 | **39.54** | 31.16 | 33.43 | **34.62** |
| 25 % | 48.12 | 46.12 | **49.38** | 36.29 | 40.52 | **43.22** |
| 50 % | 63.55 | 60.96 | **65.78** | 44.83 | 52.33 | **57.55** |
| 100 % | 94.40 | 90.64 | **98.58** | 61.91 | 75.96 | **86.22** |

![Share of familiar text](../../figures/en/p16_fig05_share.png)

*Fig. 5. The more familiar text there is, the more switching gives.*

On entirely unfamiliar text the three ways are almost equal. The more familiar text, the larger the gain. In the second case all four kinds of query are taken equally often. Real shares of damage are different, so this is a guide, not a law.

## 6. How often the rule turns to the cloud

First, what is measured here. There are two different tasks:

- **Reproducing memory:** guessing one next word exactly as it stands in the text. All numbers in this section are about this only.
- **Writing a coherent answer to a context.** Here it is not enough to recall separate n-grams; they must also be put together into a text with one meaning. Clouds reflect meaning, so they should serve to keep a text coherent in meaning. This is a hypothesis, and it needs a separate test: I have not measured it here.

For the first task the rule saves computation. The n-gram is quick to compute, the cloud takes much longer. If five or more words in a row match, the rule takes the n-gram's word at once and does not compute the cloud. At a smaller depth it computes the cloud too.

How often this happens, whole query, 2,820 tasks:

| out of 100 tasks | familiar text | unfamiliar text |
|---|---:|---:|
| the cloud was not computed, the n-gram gave the word | 87 | 10 |
| the cloud was computed | 13 | 90 |
| — of these, the cloud gave the word | 11 | 20 |
| — of these, the cloud's votes were split, the n-gram gave the word | 2 | 70 |

On familiar text the saving is large: the cloud is computed in only 13 tasks out of 100. On unfamiliar text there is almost no saving: long matches are rare, and the cloud is computed in 90 tasks out of 100.

It does not follow from this table that clouds are not needed. It only says when the next word can be recalled without them.

In part 1 I wrote that the second way is computed at only 8 % of positions. Now it is clear that this happens only on familiar text.

## 7. The model writes on its own

*In plain words: P5.*

So far the model guessed one word. Now it writes 30 words in a row: every word it writes becomes the end of the next query. The champion writes, and its memory is the same chunks 2 and 3. The model chooses lemmas. To make the text readable I put in the word forms from the place in memory the word was taken from, so endings may not agree. The texts are in Russian; the examples below are my translation.

### 7a. A familiar opening: recalling a passage

60 openings from chunk 2, each whole and damaged in three ways. On the left: the percentage of texts where all 30 words match the real ones. On the right: how many words in a row are right from the start, on average.

| opening | n-gram | cloud | fusion | two signs |
|---|---:|---:|---:|---:|
| whole | **95.0** / 29.0 | 16.7 / 16.1 | 26.7 / 18.5 | **95.0** / 29.0 |
| 5 words replaced | 48.3 / 14.7 | 11.7 / 9.7 | 18.3 / 12.2 | **60.0** / 18.3 |
| 3 words dropped | 61.7 / 18.7 | 15.0 / 12.8 | 23.3 / 15.2 | **70.0** / 21.3 |
| words shuffled | 5.0 / 1.7 | 11.7 / 13.0 | 10.0 / 5.7 | **58.3** / 18.0 |

![Recall](../../figures/en/p16_fig06_recall.png)

*Fig. 6. The opening is damaged, yet the passage is recovered.*

- **The two ways complement each other.** From a shuffled opening the n-gram alone recovers 5 % of the passages, the cloud alone 11.7 %, and together, by the rule, 58.3 %. The cloud puts the first words: three per text on average, the last of them usually the fourth. After that the chain is whole again and the n-gram continues.
- **The cloud has a ceiling.** It cannot choose a full stop (part 13), and 46 of the 60 passages contain one. So alone it cannot recover more than 14 passages, that is 23.3 %.
- **Not everything is proven with 60 openings.** Against the n-gram alone: shuffled +32/−0, p < 10⁻⁹; five replaced +8/−1, p = 0.039; three dropped +7/−2, p = 0.18. On whole openings the outcome is the same: 57 of 60 for both.
- **Fusion spoils what the n-gram remembers.** On a whole opening it gives 26.7 % against 95.0 %: in writing, one mistake changes all the following queries as well.

An example, the third opening of 60. The words of the opening are shuffled; the words chosen by the cloud are in bold. Before the damage the opening ended like this: "the city suffered badly from the shelling; a direct hit of a rocket on the Rex cinema killed … people,"

- *n-gram:* were wounded. June: in a Latvian town
- *cloud:* which became the deadliest rocket explosion in the Second World War, which became the deadliest rocket explosion in the Second World War, in the year of the world war, where a temporary … operated
- *two signs:* **which became the deadliest** rocket explosion in the Second World War. However, the port itself was not badly damaged and kept working. After the Second World War the city became a major centre of Orthodox …

The third text matches the real one word for word.

### 7b. An unfamiliar opening: carrying on

68 openings from chunk 300: these places are not in memory. But the champion's matrices were built from the whole Wikipedia, this chunk included.

| | words per text | copied in runs of 8+ words, % of words | loops, % of texts | the whole text is one piece of memory, % |
|---|---:|---:|---:|---:|
| n-gram | 21.8 | 97.3 | 1.5 | 97.1 |
| cloud | 28.5 | 39.9 | 5.9 | 1.5 |
| fusion | 30.0 | 62.0 | 25.0 | 2.9 |
| two signs | 30.0 | 97.0 | 1.5 | 51.5 |
| *real text* | *30.0* | *2.0* | *0.0* | *0.0* |

The n-gram breaks off in 34 texts of 68: the next thing in memory is the unknown word `[UNK]`, which cannot be chosen. The cloud breaks off in 8: the last word there is usually an abbreviation, almost always followed in memory by a full stop, which the cloud cannot choose. With fusion and switching the other way answers then.

A loop: more than 30 % of the word triples in the text already occurred in it.

![Writing from an unfamiliar opening](../../figures/en/p16_fig07_writing.png)

*Fig. 7. After an unfamiliar opening the model copies memory or goes in circles.*

- **Switching copies almost everything here:** 97.0 % of the words stand in runs of eight or more words taken from memory. The cloud chooses 7.2 % of the words. It moves the writing to another place in memory, and then the n-gram copies again. In 25 texts of 68 the cloud chose no word at all, and in 56 the text begins with exactly what the n-gram alone wrote.
- **The cloud copies less, 39.9 %, but that is not yet generalisation.** Fewer copies only mean that the words come from different places. The table does not say whether such a text makes sense.

An example, the second opening of 68: "… in … and … he worked as a commentator of television broadcasts on sport dancing on …"

- *real text:* the NTV channel, …, TVS and NTV-Plus. From … to … and in …, chairman of the jury in the show "Dancing with the Stars" on the channel …
- *two signs (here the same as the n-gram):* the territory of the modern American state of Mississippi. Zorin, Alexander. Warriors of the Great Rivers: the Indian wars of French Louisiana …
- *cloud:* the paths of the basin Niger and in the club Zheleznodorozhnik at the oil technical school, in the year …, for a thousand people, in the year …

Here switching caught on the word "on" and copied another passage, a list of references included.

**Whether the texts make sense has not been measured, and here I need your help.** The repository holds a rating sheet: ten random openings, three continuations under each, one of them real (in Russian). Rate them, check against the key and tell the group what you got. Files: [`data/part16/score_sheet_ru.md`](../../../data/part16/score_sheet_ru.md) and [`score_key_ru.md`](../../../data/part16/score_key_ru.md). All texts are in `data/part16/champion_texts.json.gz`.

**Conclusion of this section.** On familiar text switching recovers a passage even from a damaged opening. On unfamiliar text it writes in pieces of other passages, and I saw no generalisation in writing here. Memory is two chunks of 584. What happens with a large memory I have not measured.

## 8. When neither answers

*In plain words: P6.*

On unfamiliar text, in 17 tasks of 2,820 even the last word of the query is not in memory. Both ways are silent. The direct vector G, which needs no memory, could answer. In my reports, on matrices of the whole Wikipedia, it gave 26.33 % against 9.67 % for the memory search of that time (unfamiliar text, 300 tasks). How it would work as a third way in the switching rule I have not measured.

## 9. How I got here

- **Choosing the power β by a sign.** The sign was almost perfect (0.986) but useless: even an ideal choice would give 56.25 instead of 54.37 % (part 14). A sign can separate modes exactly and still give nothing.
- **Choosing between memory and direct G.** 54.17 against 51.39 % on 72 tasks, which is noise.
- **Switching by depth on unfamiliar text.** +0.52 points, 20 tasks won, 17 lost, p = 0.74. Three times I wrote down "does not pay off".
- **The same on familiar text.** 98.67 against 92.00 %, 10 won, 0 lost, p = 0.002. This number went into part 1.
- **What I see now.** 92.00 % is a fixed fusion of the two ways, while the n-gram alone gave 94.00 % in that measurement. Against it switching won 8 tasks and lost 1, p = 0.039. This does not pass the correction for the four signs tested (0.0125, part 2). The new measurement of the champion on 2,820 tasks confirms the gain: 127 against 17. I have added notes to parts 1 and 2.
- **A draft experiment with small matrices.** Before running the champion I tried the rule on matrices of ten chunks. The thresholds 5 and 0.5 come from there. On a whole unfamiliar query the rule fell behind the n-gram there. The champion did not confirm this, so there are no numbers of that model in the article.

Two lessons. Compare with the strongest of the simple ways, not with the one at hand. And draw conclusions about a model from the model itself, not from a reduced copy of it.

## 10. Related ideas

I compare mechanisms, not names.

- **Memory search with an adaptive weight** ([He et al., 2021](https://arxiv.org/abs/2109.04212)). A neural model adds the answer of a memory search to its own. A small trained network decides for each word how much to trust the search and whether it is needed at all. Its inputs include the frequency of the last words and the number of their different continuations. I have two thresholds instead of a trained network, and it is visible why an answer was chosen.
- **Trust by the quality of what was found** ([Drozdov et al., 2022](https://arxiv.org/abs/2210.15859)). The weight of memory depends on how similar the found places are to the query. The cosine is a sign for me too, but agreement of votes chooses the answer better.
- **Backing off to a shorter chain** (part 15). There switching goes on inside one way; here, between two.
- **Two control systems in the brain** ([Daw, Niv, Dayan, 2005](https://doi.org/10.1038/nn1560)). A model where the choice between habit and planning goes to the system that is more certain at the moment. This is an analogy, not evidence.

## 11. What has been tested

The champion everywhere: memory is chunks 2 and 3, matrices are the whole Russian Wikipedia.

### What worked

| what | result | conditions |
|---|---|---|
| Threshold on depth alone, familiar text | 94.43 → 98.33 % (+127/−17) | whole query, threshold 4, 2,820 tasks |
| Two signs on a whole familiar query | 94.40 → 98.58 % (+62/−3) | 1,410 report tasks |
| Two signs on a damaged familiar query | 58.58 → 75.89; 70.85 → 86.74; 23.83 → 83.69 % | 1,410 report tasks |
| Two signs against the champion's fusion | mean 57.55 against 52.33 % | 1,410 report tasks, 8 conditions |
| Thresholds tuned on the champion's answers | mean 59.65 % | tuned on even tasks, reported on odd |
| Switching writes 30 words from a shuffled opening | all words in place: 5.0 → 58.3 % of texts (+32/−0) | familiar, 60 openings |

### What did not work

On unfamiliar text "did not work" means only one thing: exact-word accuracy did not grow.

| what | result | conditions |
|---|---|---|
| Threshold on depth alone, unfamiliar text | 31.56 → 27.91 % (+181/−284) | whole query, threshold 4, 2,820 tasks |
| Two signs on a whole unfamiliar query | 32.70 and 32.98 %, no difference (+31/−27, p = 0.69) | 1,410 report tasks |
| Two signs on a shuffled unfamiliar query | 23.26 % against 27.09 for fusion (p = 0.0001) | 1,410 report tasks |
| Cosine or lead instead of agreement | mean 58.46 and 58.48 against 59.65 % | thresholds tuned for each, 1,410 report tasks |
| Choosing β by a sign | ceiling 56.25 against 54.37 % | report, 144 content-word tasks |
| Fusion writes from a whole opening | all words in place: 26.7 % against 95.0 for the n-gram | familiar, 60 openings |
| Switching writes from an unfamiliar opening | 97.0 % of words copied in runs of 8+ | 68 openings |
| Fusion writes from an unfamiliar opening | loops in 25.0 % of texts | 68 openings |
| Switching writes after three words are dropped | 61.7 → 70.0 % (+7/−2), not proven: p = 0.18 | familiar, 60 openings |

### What has not been measured

- Tasks from another chunk.
- Unfamiliar text that is absent from the matrices too.
- Memory larger than two chunks.
- Texts from elsewhere: legal texts, fiction.
- The direct vector G as a third way.
- Real errors and paraphrase instead of random damage.
- The n-gram that forgives foreign words (part 15) as a third way.
- Whether the model's texts make sense: this needs many openings and many readers.
- Writing with a large memory.

These are good tasks for anyone who wants to join.

### What does not follow from this

- That switching helps on unfamiliar text. On a whole query there is no difference from the n-gram.
- That the cloud is not needed on unfamiliar text. Memory is two chunks of 584, and an exact match does not measure the meaning of an answer.
- That clouds are not needed for coherent text. What is measured here is how the model recalls exact words. How clouds help to put n-grams together into a coherent answer is not measured.
- That the model cannot generalise. An exact match measures memory, and a memory this small cannot tell.
- That thresholds 5 and 0.5 suit another text. They were found on tasks from one chunk and on random damage.

One more limitation. On a whole familiar query the cloud erred in 259 tasks, and in 229 of them the right answer is a full stop. The cloud cannot choose it (part 13).

## 12. How to reproduce

Everything runs from the root of the clone (list of paths: [`docs/DATA_PATHS.md`](../../DATA_PATHS.md)). The champion's matrices take gigabytes, so the repository holds its ready answers to all tasks: `data/part16/champion_answers.json.gz`. From them the tables are recomputed in seconds. The code of the champion itself is the subject of part 17.

| command | what it does | time |
|---|---|---|
| `python scripts/part16/switching.py` | all tables of sections 2–6 | ~2 s |
| `python scripts/part16/writing.py` | tables of section 7 | ~3 s |
| `python scripts/fetch_data.py --what streams --chunks 3` | stream of chunk 3: with it `writing.py` counts copying anew, without it it takes the ready marks | — |
| `python docs/figures/make_part16_figures.py` | figures and animation | ~20 s |

## 13. What next

**The main open question.** Clouds reflect meaning. Do they keep the text the model writes on its own coherent in meaning? This needs a separate experiment: an exact word match is not the yardstick here.

**Other open questions.** How can the thresholds adapt to the text on the fly? How can the n-gram that forgives foreign words join as a third way? What happens to switching when memory is the whole Wikipedia? How can the model write on without copying another place? These are good tasks for anyone who wants to join.

Part 17 is the champion end to end: all parts together, from text to answer.

---

*Numbers come from my working reports (July–August 2026) and from a new run of the champion (December 2026): memory is chunks 2 and 3, matrices are all 584 chunks. Figs. 2–7 and the animation are real data from this run; fig. 1 is a diagram. Figures are rebuilt by `docs/figures/make_part16_figures.py`. Code: PolyForm Noncommercial 1.0.0, free for research, education and non-commercial purposes; commercial use under licence from the author (see `COMMERCIAL.md`). Data derived from Wikipedia, CC BY-SA 4.0. Publications: channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion: group [t.me/sequence_memory](https://t.me/sequence_memory).*
