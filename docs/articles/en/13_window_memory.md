# ENGRAMS, part 13. Window memory: what every place of the corpus remembers and how to find the right one

*Series «ENGRAMS: sequence memory». Part 13 of 19. The memory builder, measurement scripts, results, figures and every number are in the repository, tag `part-13`.*

> ## 🤝 Why we are opening this work
>
> **The goal of this publication is to build a community: people who find this work interesting and would like to join the project.** Code, results and open questions are published so that they can be checked, extended and explored together. If you are interested, write in the discussion group [t.me/sequence_memory](https://t.me/sequence_memory) or open an issue in this repository. Parts of the series are published in the channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion happens in the group @sequence_memory linked to the channel. This way the parts follow each other in the channel and do not get lost among questions and comments.

Part 11 gave the G vector: an exact «AND» over the context words. Part 12 gave clouds: what the text is about. Here they meet the thing everything was built for: **window memory**. What is stored for every place of the corpus? How does a query find the right place among millions? How does a found place turn into an answer? In this part I also publish the memory builder itself. The closure power β is the subject of part 14, match depth of part 15, switching of part 16; here they appear only where the numbers cannot be understood without them.

## In plain words

This section is for readers who do not know the project's terms. No formulas. The rest of the article says the same in detail and with numbers; references like (P2) point here.

What the system does. It reads text and learns to guess the next word. It learns without a neural network: it only counts and remembers. This part is about how it remembers what it has read and how it finds a similar place in it.

### P1. A note on every place

Imagine that a note hangs on every word of the corpus: what stood before it in this sentence and what came next. There are millions of such places. One place together with its note I call a **window**. All the notes together are the window memory.

### P2. First, search by the last word

Suppose the query ends with the word «river». We take only the places that also have «river» right before them. This is how one looks up a word in a dictionary: first open the right letter. It is fast and loses almost nothing useful. Then we check whether the word before it matches too, and one more. The number of words that match in a row is the **depth**.

### P3. Then choose by meaning and by exact match

There are thousands of places with «river». From them we take a hundred that talk about the same thing as the query: this is the work of clouds (part 12). Then these hundred are checked more strictly: do all the words of the query agree with them at once? This is the work of the G vector (part 11).

### P4. The answer is a vote

We take the ten best places and look at what came next in them. Every place votes. The word that stood exactly at the place of the answer weighs far more than the others.

### P5. How a bag of words remembers order

The words of a note lie in a bag: which word, and how much it weighs. An ordinary bag does not remember order. Mine does, and here is how. A nearer word weighs slightly more than a farther one, but the difference is small and does not disturb the comparison of bags. And the very last digits of the weight, which do not affect the comparison, record how many times the word occurred and at which place it stood. It is like a pencil mark in the margin: the text reads the same, but the marks let you restore the order.

### P6. Cut the same way

If the query is cut by sentence and the notes by thirty words, different things are being compared. Accuracy sometimes falls by half, and the mistake is invisible: the program runs and answers something.

### P7. Store little

A full G vector is up to a hundred thousand numbers. The twenty-five largest are enough.

---

What follows is the detailed account.

## 1. What a window stores

*In plain words: P1, P4, P7.*

A window is a place x of the corpus. The word at this place is the **target**: what came next in a similar case. A window is built for every place in a row, with no gaps. Three rows are stored for it.

| what | from what | weights | what for |
|---|---|---|---|
| G vector | left piece | strict «AND» on ranks 1–15, double normalisation, 25 largest coordinates | exact check against the query |
| left bag | left piece | linear: 0.01·n − 0.002·i | the window's cloud, word order |
| right bag | the target and the words after it | Zipf: 1/(i+1)⁵ | the answer |

The **left piece** runs from the start of the sentence to the target. If it is shorter than 15 lemmas, it is extended to the left up to 15; it is never longer than 60. The **right piece** runs from the target to the end of the sentence, at most 60 lemmas away. Here n is the length of the left piece and i is the place of the word counted from the target: 0 is the nearest.

![A window: what stood before a place, what stands on it and what followed](../../figures/en/p13_fig01_window.png)

*Fig. 1. A real window of chunk 2, lemmas translated. On the left the weights are almost flat; on the right the target takes almost all the weight.*

Next to them lies an index: last word of the left piece → list of windows.

**Size.** The champion's memory is 3,654,081 windows, two chunks of the corpus. It takes 0.70 GB, about 190 bytes per window. Full G vectors of the same windows would take 1.46 TB (part 1). A memory of the whole corpus, 1.08 billion windows, would take about 200 GB.

## 2. Linear weights: a bag that remembers order

*In plain words: P5.*

The left bag has two jobs, and they pull in different directions. The cosine of clouds is computed from it, so the word weights should be almost equal. And it must remember word order, so the weights must differ.

**Why the weights are almost flat.** If the weight falls sharply with distance, the bag collapses into the two or three nearest words and the cosine loses its meaning: 3.52 % against 52.82 % (the table in section 5). So the weight falls slowly. The word nearest to the target weighs 0.01·n, each next one 0.002 less, the farthest almost 20 % less than the nearest. For the cosine this is nearly an ordinary word count. But the weight strictly decreases with distance, so the order is already in it.

**Why the decrease alone is not enough.** If a word occurred several times, its weights add up. A word at places 0 and 3 weighs exactly as much as a word at places 1 and 2. The sum alone cannot tell the places apart. I tried: on the test windows 182 places were restored and 389 turned out to be ambiguous.

**The order is in the decimal digits.** All weights are multiples of 0.002, so their significant digits end at the third decimal. The digits beyond are free. There I write a code:

W = Σ (0.01·n − 0.002·i) + (100·k + m) · 10⁻¹².

Here k is how many times the word occurred in the piece and m is its place nearest to the target. Each number gets two digits. The addition is about 10⁻⁹ against a weight of about 10⁻¹, and the cosine does not notice it: window selection gave the same 53.17 %.

![One weight stores three things](../../figures/en/p13_fig02_digits.png)

*Fig. 2. The weight of the word «bread» in the window of figure 1.*

**How to read the order.**

1. The code is the last four digits: (W·10¹² rounded to an integer) mod 10,000. The weight part does not affect them: 0.002·10¹² is divisible by 10,000. The first two digits are k, the last two are m.
2. The piece length n comes from any word with k = 1: n = (W + 0.002·m) / 0.01. The code has been subtracted from W here.
3. A word with k = 1 stands at place m.
4. A word with k = 2 stands at place m and at one more. The sum of the places is S = (k·0.01·n − W) / 0.002, so the second place is S − m. In figure 2: 16 − 5 = 11.
5. For a word with k ≥ 3, the number and the sum of the remaining places are known. The free places are dealt out to such words so that both match. If there is only one way to do it, the order is restored exactly.

**Check.** 20,000 random windows of chunk 2, compared with the real text.

| what is stored | order is unambiguous | of these, wrong |
|---|---:|---:|
| all words of the piece | 94.4 % of windows | 0 |
| 25 words, as in the champion | 92.2 % of windows | 0 |

In the remaining windows more than one layout fits, or the search was stopped at its limit. One window in ten has more than 25 different words. Then the farthest single words fall out of the bag. The remaining ones take their places, and gaps show where the lost ones were.

**What it gave.** The code is used to build the index «last word → windows»: the last word is the one with m = 0. The source text is not needed for that. Order has brought no gain in accuracy so far. Choosing the nearest words of a window by the code instead of by weight gave 62.32 against 63.38 % for five words and 64.08 against 64.44 % for eight. The order is written in the memory and can be read, but the champion does not use it in clouds: a sum of clouds does not depend on order.

## 3. How a window is found

*In plain words: P2, P3, P4.*

1. **Last word.** Take the windows that have the same word before the target as the last word of the query.
2. **Cloud.** Among them, take the 100 windows with the nearest cloud: the cosine between the sums of C_F rows over the left bag and over the query.
3. **Key G.** The dot product of the window's G vector and the query's G vector.
4. **Closure.** The window's weight is multiplied by the cosine of the clouds of the past to the power β. This is the subject of part 14; here β = 32.
5. **Answer.** The right bags of the ten best windows are added up with the windows' weights. The top word of the sum is the answer.

![The search narrows the memory step by step](../../figures/en/p13_fig03_search.png)

*Fig. 3. How many windows remain at each step.*

**Why start with the last word.** At first I searched by cloud in the whole memory at once, 3.65 million windows. On content words, the selected windows put the right answer first in 3.47 % of tasks. With selection by the last word, in 27.78 % (300 tasks, gen). The number of windows per query became 3,172 (median) instead of 3,654,081. The needed pair «last word — answer» was present in memory in 92.7 % of tasks, so the ceiling of this step is high.

Inside the selection the cloud does work: a hundred random windows give 18.67 %, a hundred chosen by cloud 26.67 %. Widening the selection with words close in meaning to the last word turned out to hurt: the best accuracy, 29.17 %, fell to 22.92 % with five neighbours and to 11.81 % with a hundred.

## 4. New measurement

**Setup.** The memory is every place of chunk 2, 1,814,959 windows. The tasks are the first 300 of the set from part 2; 144 of them have a content word as the target. A query gets at most 2,000 windows with the same last word; if there are more, a random sample is taken.

**Modes.** *gen* is unfamiliar text: the matrices are counted on chunks 10–19, and windows closer than 30 lemmas to the task are removed from memory. *leak* is familiar text: the task's window is in memory. Its matrices are counted on chunks 10–19 and 2.

The **n-gram** here is a reference point. It is the vote of the windows where the largest number of last words matched in a row.

| @1, % | gen, all | gen, content | leak, all | leak, content |
|---|---:|---:|---:|---:|
| n-gram | 32.33 | 25.00 | 94.67 | 92.36 |
| cloud | 23.67 | 19.44 | 63.00 | 69.44 |
| cloud × closure | 19.67 | 16.67 | 93.33 | 100.00 |
| key G | 16.67 | 13.89 | 59.67 | 64.58 |
| key G × closure | 13.67 | 9.03 | 87.67 | 93.75 |
| n-gram at depth ≥ 3, otherwise key G × closure | 24.33 | 19.44 | 98.33 | 98.61 |

![Memory recognises what it has read; on unfamiliar text it lacks statistics](../../figures/en/p13_fig04_heads.png)

*Fig. 4. The same numbers.*

What follows from this.

1. **Memory recognises familiar text.** On content words the cloud with closure finds the right window in all 144 tasks out of 144.
2. **On unfamiliar text the numbers are low, as they should be.** The n-gram gives 32.33 %, the cloud 23.67 %, key G 16.67 %. The model builds its answer from what it has read. If it has never met a combination of words, there is nowhere to take the answer from. The memory here is one chunk out of 584, and in 178 tasks out of 300 no more than two last words matched in it. What these numbers do and do not say is discussed below.
3. **Closure helps recognition and hurts generalisation.** On familiar text it lifts the cloud from 63.00 to 93.33 % and key G from 59.67 to 87.67 %. On unfamiliar text it lowers them: the cloud from 23.67 to 19.67 %, key G from 16.67 to 13.67 %. A high power strengthens the most similar windows and silences the rest. My explanation: if the right place is in memory, this helps; if it is not, useful votes are lost. More in part 14.
4. **The strict key G lacks statistics.** On unfamiliar text with matrices from ten chunks the query's G vector is empty in 42 tasks out of 300, on familiar text in 17. With matrices from one chunk 85–87 were empty. More statistics make the key stronger: on familiar text G with closure rose from 64.67 to 87.67 %. With matrices from the whole corpus the champion had no empty ones. So the G rows of this table cannot be compared with the champion's numbers.
5. **On familiar text switching beats both of its parts:** 98.33 % against 94.67 % and 87.67 %. On unfamiliar text it gave 24.33 %, and the n-gram on its own 32.33 %: key G, to which it switches, lacks statistics there. When to switch and to what is the subject of part 16.

**What these numbers say and what they do not.** Here the memory is 0.17 % of the corpus, the matrices 1.7 %, and the corpus itself is an incomplete Russian Wikipedia. Such a model is no basis for judging what the method can do. Large language models are trained on incomparably more text. Why generalisation appears in them on large statistics is not fully understood. Nor is grokking, the case when a network suddenly starts to generalise after long training.

Accuracy grows with volume, and this I have measured: when the champion's memory grew from 2 chunks to 8, the best accuracy on gen rose from 34.00 to 41.33 % (section 8). What would happen on the volume of large models cannot be predicted. Until it has been tested, nothing can be claimed, either way.

**Stored memory and windows on the fly.** The measurement can build windows as it goes or read them from a stored memory, where bags are cut to 25 words. On leak the cloud with closure gave 93.33 % on the fly and 92.67 % from the stored memory, and 100 % on content words in both cases. The n-gram, key G with closure and switching were identical.

## 5. The weights of the two bags

*In plain words: P4, P5.*

| bag | weights | new measurement, leak, 300 tasks | my reports, leak, 284 tasks |
|---|---|---:|---:|
| left, for search | linear | 63.00 | **52.82** |
| | binary | **65.33** | 43.31 |
| | Zipf | 24.33 | 3.52 |
| right, for the answer | Zipf | **63.00** | **46.83** |
| | linear | 16.33 | 10.92 |

![Flat weights for comparing, sharp weights for answering](../../figures/en/p13_fig05_bags.png)

*Fig. 5. The same weighting rule is good on one side and ruinous on the other.*

On the left, linear and binary weights are almost equal in the new measurement: on familiar text binary leads, 65.33 against 63.00 %, on unfamiliar text linear does, 23.67 against 22.00 %. In my reports linear weights won clearly. So the merit of linear weights is not accuracy: they do not disturb the cosine and at the same time keep word order. Sharp Zipf weights on the left are ruinous in both measurements.

The rule is simple: where a cosine is computed, the weights are flat; where one word is chosen, the weights are sharp. In the right bag with linear weights the target and its neighbour differ by one and a half per cent (0.130 and 0.128), and the vote confuses them. With Zipf weights the target weighs 30 times more than its neighbour.

## 6. How much to store

*In plain words: P7.*

I cut the window's G vector to its 25 largest coordinates. The price of the cut depends on closure (the champion's memory, 144 content targets, leak):

| coordinates | 25 | 50 | 100 | 200 | all |
|---|---:|---:|---:|---:|---:|
| without closure | 74.31 | **84.03** | 82.64 | 82.64 | 81.25 |
| with closure, β = 32 | 100 | 100 | 100 | 100 | 100 |

The new measurement confirms it: on familiar text with closure, 25 coordinates and all coordinates give the same 87.67 %; without closure, 59.67 and 61.33 %.

With closure, 25 coordinates are enough. Without it, 50 are better: a long tail already hurts. On gen (1,000 tasks, content words) the accuracy with 2,000, 200, 100, 50 and 25 coordinates is 7.57, 8.49, 8.49, 8.26 and 8.72 %. I have not established why the tail and closure replace each other.

## 7. The matching rule

*In plain words: P6.*

The memory and the query must be built by one rule. In the summer of 2026 I broke it five times in one series of experiments, and each time the program silently carried on (leak, 284 tasks).

| what differed | same | different |
|---|---:|---:|
| memory windows every 1,078 places, tasks at any place | 71.48 | 4.93 |
| context boundary: the sentence in memory, 30 lemmas in the query | 53.87 | 22.54 |
| rank limit: 60 in memory, 15 in the query | 53.52 | 41.55 |
| context minimum introduced in memory only | 56.34 | 53.17 |
| 30-lemma windows on matrices counted inside sentences (content words) | 73.40 | 60.64 |

![If the query and the memory are cut differently, accuracy falls](../../figures/en/p13_fig06_mismatch.png)

*Fig. 6. The last four rows of the table.*

That is why the builder writes a file with the building rules next to the memory, and the measurement compares it with its own rules and stops if they differ.

I chose the context minimum on both sides from a grid: 0, 5, 10, 15 and 20 lemmas gave 56.34, 60.92, 63.03, 63.73 and 57.04 %. Hence 15.

## 8. More memory

Four times more memory, 8 chunks instead of 2, raised the best accuracy on gen from 34.00 to 41.33 % (300 tasks; the task's window and its neighbourhood are removed from memory; the matrices are the same in both measurements, from the whole corpus). Tasks moved to greater depth: there were 66 of them at depth 1 and 50 remained. On familiar text nothing changed: its own window is already there.

The number of windows grew 4.05 times, but the number of different last words only 1.39 times. Memory grows in depth: new windows fall on words that are already known.

## 9. Mistakes that cost time

**The full stop that memory could not predict.** In my reports the clouds on leak hit a ceiling of exactly 93.33 %, 280 tasks out of 300: the same in the first five answers, the first ten and the first hundred, with two chunks of memory and with eight. I recorded it as unexplained. I found the mistake later, while preparing this part. In 20 tasks out of 300 the right answer is a full stop. The right piece of a window ends before the end of the sentence, so no right bag contains a full stop and the vote cannot choose it. In the full set of 2,820 tasks there are 229 of them, 8.1 %. The n-gram reads the text itself and has no such limit. The cure is simple, to include the closing mark in the right bag, but I have not tested it yet.

**Other mistakes.**

- **The conclusion «coverage hurts».** At first I explained the fall from 71.48 to 4.93 % by extra windows in memory. In fact the task's window was simply not in that memory. I withdrew the conclusion.
- **The codes did not survive rounding.** The first build stored weights with seven significant digits (float32), and all the codes were lost. float64 is required.
- **The decoding formula failed at 50 or more repeats.** It silently produced negative piece lengths. The right formula is in section 2; it has been checked on 168 combinations.
- **The «unfamiliar» text was familiar to the matrices.** At first I measured gen with matrices from chunk 2: the task's window is removed from memory, but its sentence stays in the matrices. Key G then gave 29.00 %, and with matrices from chunks 10–19 it gave 16.67 %. Here the matrices changed altogether, so I do not know how much of the difference came from the sentence itself. The champion's matrices are counted on the whole corpus, and its gen numbers mean «the window is removed from memory», not «the text has never been seen anywhere».

## 10. What has been tried

### What worked

| what | result | conditions |
|---|---|---|
| Selection by the last word instead of searching the whole memory | 3.47 → 27.78 % | gen, content words, 3.65 M windows |
| Cloud inside the selection against a random choice | 26.67 against 18.67 % | gen, 300 tasks |
| Linear weights in the left bag (new measurement) | 63.00 against 24.33 % for Zipf | leak, 300 tasks |
| Zipf weights in the right bag (new measurement) | 63.00 against 16.33 % for linear | leak, 300 tasks |
| Place code in the low digits (new measurement) | order is unambiguous in 94.4 % of windows, no errors | 20,000 windows |
| 25 coordinates of G with closure | no loss | leak, 144 content targets |
| Same context boundary | 22.54 → 53.87 % | leak, 284 tasks |
| Same rank limit | 41.55 → 53.52 % | leak, 284 tasks |
| Context minimum of 15 on both sides | 56.34 → 63.73 % | leak, 284 tasks |
| Four times more memory | 34.00 → 41.33 % | gen, 300 tasks |

### What did not work

| what | result | conditions |
|---|---|---|
| Searching the whole memory by cloud | 3.47 % | gen, content words |
| Neighbours of the last word by meaning: 5, 20, 100 | 29.17 → 22.92, 20.14, 11.81 % | gen, content words |
| Selecting windows of the query's length: ±10, ±3 | 29.17 → 29.86, 26.39 % | gen, content words |
| Word order from weights alone, without the code | 182 places restored, 389 ambiguous | test windows |
| Nearest words by the place code instead of weight: 5, 8 words | 63.38 → 62.32, 64.44 → 64.08 % | leak, 284 tasks |
| Closure on unfamiliar text (new measurement) | 23.67 → 19.67 % | gen, 300 tasks, the same small statistics |
| Key G instead of the cloud on unfamiliar text (new measurement) | 16.67 against 23.67 % | gen, small statistics: matrices from 10 chunks, memory of one |
| Linear weights instead of binary for the sake of accuracy (new measurement) | 65.33 → 63.00 % leak, 22.00 → 23.67 % gen | 300 tasks |
| Predicting a full stop with clouds | 0 of 20 | leak, 300 tasks |

### What has not been measured

- The closing mark of the sentence in the right bag.
- More than 8 chunks of memory: the laptop ran out of RAM.
- The benefit of word order on long pieces.
- Neighbours of the last word weighted by closeness.
- The new measurement with matrices from the whole corpus, and a memory of the whole corpus.

## 11. How to reproduce

Everything runs from the root of the clone; default paths are repository folders (the list of paths is in [`docs/DATA_PATHS.md`](../../DATA_PATHS.md)). You need numpy, scipy and matplotlib from `requirements.txt`. The data for chunk 2 are already in the repository. Times are for 4 cores.

| command | what it does | time |
|---|---|---|
| `python scripts/part13/build_memory.py` | builds the window memory of chunk 2: G, two bags, the index; 122 MB on disk | ~4 min |
| `python scripts/part13/window_memory.py --leak` | measurement on familiar text, matrices from chunk 2 | ~2 min |
| `python scripts/part13/window_memory.py --leak --memory data/work/part13/memory_chunk2` | the same measurement on the stored memory | ~2 min |
| `python scripts/part13/word_order.py` | word order from the weights, 20,000 windows | ~1.5 min |
| `python docs/figures/make_part13_figures.py` | the figures of this part | seconds |

Matrices from chunks 10–19:

| command | what it does |
|---|---|
| `python scripts/fetch_data.py --what streams --chunks 10-19` | lemma streams of chunks 10–19 from Hugging Face |
| `python scripts/part13/window_memory.py --train-chunks 10-19` | gen of section 4, 2.5 min on my laptop |
| `python scripts/part13/window_memory.py --train-chunks 10-19 --leak` | leak of section 4 |
| `python scripts/part13/build_memory.py --train-chunks 10-19 --leak` | a memory with these matrices; 175 MB on disk, 2.5 min on my laptop |

The builder follows the rules of my builder of the champion's memory. I compared them on 20,000 windows: the sets of words and coordinates in the three tables matched in every row, the weights up to rounding. Another chunk can be built with the `--chunk` option.

The results behind the tables and figures are in `data/part13/`; the scripts write their own results to `data/work/part13/`.

## 12. What comes next

**Open questions.** How should the end of a sentence be stored so that memory can predict a full stop? Where will the word order of a window be useful? How can the right place be found if the last word is different but the meaning is the same? These are good problems for anyone who wants to join.

Part 14 is about recall by clouds: why the cosine of the clouds of the past, raised to a high power, turns search into recognition.

---

*Numbers come from my working reports (July — August 2026) and from new runs of the published code: the memory is chunk 2, the matrices are from chunk 2 or chunks 10–19. Figs. 1–5 are real data of the new runs, fig. 6 shows numbers from the reports. Figures are rebuilt by `docs/figures/make_part13_figures.py`. Code — PolyForm Noncommercial 1.0.0: free for research, education and non-commercial use; commercial use under the author's licence (see `COMMERCIAL.md`). Chunk 2 data are derived from Wikipedia — CC BY-SA 4.0. Publications: channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion: group [t.me/sequence_memory](https://t.me/sequence_memory).*
