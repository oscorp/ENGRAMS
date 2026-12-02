# ENGRAMS, part 5. Why lemmas, and not BPE or syllables

*Series "ENGRAMS: sequence memory". Part 5 of 19. Code, the BPE tokenizer, the syllable scripts, figures and all numbers are in the repository, tag `part-05`.*

> ## 🤝 Why we are opening this work
>
> **The goal of this publication is to build a community: a group of people who find this work interesting and would like to join the project.** The code, results and open questions are published so that they can be checked, developed and explored together. If you are interested, write in the discussion group [t.me/sequence_memory](https://t.me/sequence_memory) or open an issue in this repository. The parts of the series are published in the channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion takes place in the group @sequence_memory linked to the channel. This way the parts follow each other in the channel and do not get lost among questions and comments.

In part 4 I showed how a line of text becomes a stream of lemmas. This part is about why the unit is a lemma at all: where I started, why I did not go back to BPE even though I very much wanted to, what the attempt with syllables gave, and what I have still not checked.

**What I call the champion.** In this series the champion is the pipeline that produced the highest metrics: rank matrices, double normalisation, window memory and switching by match depth. It appeared only after I moved to lemmas. When I was working with BPE, this pipeline did not exist yet. So every BPE number in this part was obtained with a single matrix and the vector G, and reproducing the champion on BPE is an open question worth working on.

## In plain words

This section is for readers who do not know the project's terms. No formulas. The detailed text with numbers follows, and links like (P2) lead back here.

### P1. What pieces to cut text into

The model counts which pieces of text stand near each other. But what is a piece? It can be a whole word in its dictionary form, as in part 4. It can be a piece of a word: that is what large neural networks do, they cut «Тобольска» ("of Tobolsk") into «Тоб», «оль» and «ска». It can be a syllable. The counting itself works with any pieces. The choice of piece is an engineering decision, and it has to be checked by measurement.

### P2. I started with pieces of words

At first I worked with pieces of words, like neural networks. The numbers there were even higher than later on words. But they cannot be compared. Almost every third piece continues a word already begun. Guessing «оль» after «Тоб» is much easier than guessing the whole next word, yet it counts the same. Besides, the tasks, the text and the vocabulary size were different then.

### P3. Why I moved to words

The main reason is meaning. Meaning appears at the borders of words, not inside them. A vector of a whole word can be assembled from its pieces, but in such vectors antonyms turned out no farther apart than synonyms: the vector reflects the surroundings a word stands in, not what it means. And accuracy on pieces did not tell whether the model understands words. On words both troubles go away.

There is a price. A word in its dictionary form does not say which case to put it in, and rare names do not fit in the vocabulary (part 4).

### P4. Syllables: an attempt to shrink the vocabulary

Syllables sit between a word and a piece: the border is natural, and the vocabulary could be small. I checked the main thing: is one word recognised in its different forms by shared syllables? Before counting I wrote down the threshold: at least 60 syllables in 100 must be shared. The result was under 57. The ending rebuilds the syllables at the end of a word: «Тобольск» and its forms share only the first syllable. So I rejected syllables. But the check is worth repeating after first removing names and titles from the vocabulary.

### P5. How much text to gather statistics over

One more lesson: it matters over what stretch of text the statistics are gathered. For a long time I stretched it up to a whole article and waited for a gain. What worked best was different: counting pairs only inside a sentence and the stretches between punctuation marks. Details in part 6.

---

The detailed text follows.

## 1. The method does not depend on the unit

*In plain words: P1.*

For ENGRAMS an object is just an id in a stream. Co-occurrence matrices, normalisations, the vector G, window memory and switching work with any ids: lemmas, word forms, BPE tokens, WordPiece, SentencePiece, characters, bytes. Nothing in the method requires an id to be a word.

So the choice of unit is an engineering decision, not a principle, and it has to be justified by measurement. Below are the measurements I have, and an honest list of those I do not.

## 2. I started with BPE

*In plain words: P2.*

Until March 2026 all my work used BPE. I trained the byte-level BPE tokenizer myself: 32,000 tokens in the model, 32,041 ids in total with the service ones. It is published as `data/tokenizer_bpe/tokenizer.json`; it is the very file on which I built the matrix and ran the measurement in December 2025.

I trained it with my own script `DeepPavlov.py` on the Hugging Face `tokenizers` library; the script is published in `scripts/part05/bpe/`. A run of exactly this version (31,780 merges) survives in a notebook from December 2025. Parameters: a vocabulary of 32,000, a minimum pair frequency of 2, every fifth Wikipedia chunk by the hash of the file name used for training — 119 of 584 (the list is in `data/tokenizer_bpe/train_subset_119.txt`; chunk 2, used for tests, is not among them), plus 72 tokens for punctuation, mathematical and physical signs. Primitive mode was off.

The script was meant to do more than ordinary BPE. In primitive mode (`--prims on`) it puts the words from a list of primitives into the vocabulary in advance, with all their word forms obtained through pymorphy, so that each word form becomes an indivisible token. In earlier versions it also created for each such word a service token filled with the geometric mean of the vectors of its word forms: those service tokens were supposed to become morpho-primitives. In the version used for the measurement in the report, primitive mode is off: it has only the 72 special tokens.

The structure of the tokenizer can be read from the file itself. It is byte-level BPE from the Hugging Face `tokenizers` library (file format 1.0, trained on 3 November 2025). A space is added before every word, the text is pre-split by a regular expression, as in GPT-2; there is no normalisation, so case and "ё" are kept. The model has 32,000 tokens and 31,780 merges. 72 special tokens are declared separately: 5 service tokens (`[UNK]`, `[CLS]`, `[SEP]`, `[PAD]`, `[MASK]`, as in BERT) and 67 marks and symbols — full stop, comma, brackets, «» quotes, dashes, ×, ÷, arrows, ∑, √, ∞, ≤, ≥, ∈ and others; these marks always stand as separate tokens. 31 of them were already in the model vocabulary and 41 got new ids, hence 32,041 in total. `[UNK]` is formally declared but, because the tokenizer is byte-level, never appears: every byte of text is covered.

The setup:

- **text**: 10–20 chunks of an older Wikipedia export, `wiki_ru_clean`, 200–400 MB (not the v3 corpus of part 3, which came later);
- **matrix**: a single directed one. For each token q and each token k to its right in the same sentence, F[q, k] gets a weight that falls with distance as a power of 5 (the neighbouring token gets weight 1, the next one 1/32, and so on). Rows are L2-normalised. The matrix is 32,041 × 32,041 with 819,325,121 non-zeros, 25% filled;
- **prediction**: the iterative geometric mean G: G₀ = F[t₀], then Gᵢ = (Gᵢ₋₁ · F[tᵢ])^(1/(amp·i + 1)). I grid-searched the exponent amp for each context length; the optimal amp decreases along a hyperbola, amp = 6.9829 / (len − 2.6333) − 0.0515. Of four fits the hyperbola was the most accurate: RMSE 0.11 against 0.34 for a power law, 0.41 for an exponential and 4.39 for a logarithm;
- **test**: 1000 positions of a chunk that was not used for training.

Per-token results:

| context | 3 | 5 | 10 | 30 | 60 | 120 | 250 | 500 | 1000 |
|---|---|---|---|---|---|---|---|---|---|
| @1, % | 15.0 | 16.1 | 16.1 | 16.0 | 16.3 | 16.8 | 17.3 | 18.1 | **19.3** |
| @10, % | 45.4 | 46.4 | 46.4 | 45.6 | 46.0 | 46.2 | 47.7 | 48.0 | 46.1 |
| @100, % | 69.2 | 69.2 | 69.5 | 70.1 | 69.6 | 68.4 | 68.9 | 68.6 | 64.1 |

Some of these numbers already appeared in the table of part 1. I will go through the G mechanism and the exponent search in detail in the parts on the vector G. Here it is the starting point.

## 3. Why these 16–19% cannot be compared with lemmas

*In plain words: P2.*

My first honest point on lemmas, after rebuilding the data as described in part 3: **13.20% at first place** with context 30 (one matrix, 750 positions, chunk 1). With BPE at context 30 it was 16.0%. A gap of 2.8 points, and at first sight BPE wins. But the two numbers were obtained differently, in four ways.

**The unit.** I scored per token, not per word. To see how much this matters, I counted, on chunk 2 of the v3 corpus with the same tokenizer, how many tokens continue a word that has already started:

- of 3,111,314 tokens, **28.9%** are word continuations (the token starts with a letter and is preceded by a letter with no space);
- **39.2%** of words are cut into 2 or more pieces; on average 1.61 tokens per word;
- 891,401 words are one piece, 350,024 are two, 150,996 are three, 54,523 are four.

![How many BPE pieces one word takes](../../figures/en/p5_fig02_bpe_pieces.png)

*Fig. 2. Distribution of BPE pieces per word, chunk 2. Right: a diagram — after "Тоб" the next token "оль" continues the same word.*

Almost every third "next token" in the BPE measurement is the tail of a word already started. Guessing "оль" after "Тоб" is much easier than guessing the next word, yet per-token scoring counts it the same.

**The tasks.** The BPE test used 1000 consecutive positions from the start of one chunk (`range(ctx, ctx + 1000)` in the code). Neighbouring positions in one article are not independent: once the model "gets" the topic of an article, it hits many times in a row. The tasks of part 2 are spread over the chunk and selected by the rules described there.

**The corpus.** BPE was trained on the older `wiki_ru_clean` text, the lemmas on the v3 corpus of part 3, with a different preparation recipe.

**The vocabulary size.** When I built the BPE tokenizer, I did not understand how much the limit on the number of tokens matters. I tried 30 and 60 thousand and settled on 32,000 in the end, but did not compare the variants by the metric. For lemmas I took a 100,000-entry vocabulary straight away. So the BPE experiment was most likely not set up correctly enough: the BPE vocabulary size should have been tuned, perhaps made larger. One concern I have checked now. I thought that with a small BPE vocabulary the metrics might have been ruined by `[UNK]`, which we did not track, and that it might have broken the synchronisation of the streams. This tokenizer does not have that problem: it is byte-level, every byte of text is covered, and on chunk 2 there is not a single `[UNK]` among 3,273,816 tokens. Careful handling of `[UNK]` — the same assignment rule in all streams, and counting it as a token either always or never — became necessary only with lemmas, and these errors are fixed in the v4 tokenizer.

So the 2.8 points do not say that BPE is better. I have not compared BPE and lemmas per word, on one corpus, one task set and one mechanism.

### The length over which statistics are collected

*In plain words: P5.*

There is one more reason why the first lemma metrics were low, and it is one of the most important. While I worked with BPE, I thought little about the semantic length over which to collect statistics: a phrase between punctuation marks, a sentence, a paragraph, a section or a whole article. By its nature BPE does not see that text is divided by punctuation: the marks become part of long BPE tokens.

After the move to lemmas this question came up at once. At first I built co-occurrence matrices over a short distance d, and then made d longer and longer, because I expected the metric to grow with the length. If memory serves, the maximum length was a whole article. But the decay of weights with d by the power of 5 when the matrix is written really affects only the weights of frequent tokens: they occur next to almost everything, their contribution accumulates over long distances, and they get an extra boost in the distribution. This lowered the metrics even further.

So in the end I moved to a semantic length: the stretch of text between punctuation marks and the sentence. It was at this length that the metrics turned out highest. When I rebuilt the data for v3, the requirement was already written down explicitly: matrices are built over stretches between punctuation marks. I have no exact figures for each distance d from those early runs, so here I give only the conclusion.

## 4. Why I did not go back to BPE, although I wanted to

*In plain words: P3.*

The temptation was strong. With BPE, @1 was at first higher than with lemmas. And BPE does not have a problem that lemmas keep: BPE gives the needed word form directly. If @1 is high, the output is a finished word in the right case, while a lemma still has to be turned back into a form.

**The main reason was the word vector.** A vector for a whole word can be assembled from BPE tokens: multiply the matrix rows of all the word's tokens and take the root of the degree equal to the number of tokens, that is, their geometric mean. Vectors of primitives were assembled the same way. Such vectors themselves worked: if you assemble the vectors of all the words of a vocabulary this way, cosine similarity between words is preserved, and words that are close in meaning stay close. The problem was elsewhere. Even the vector of a whole word predicted the next BPE token, not the next word: the columns of the matrix F are tokens, so the mean of its rows is a distribution over tokens as well. Predicting words from words, or primitives from primitives, was impossible without additional operations. Perhaps this is not a problem at all, but at the time it seemed one to me. A lemma removes it at once: one object is one word, and the vector and the prediction live on the same level.

Of the checks of such vectors, one survives in the archive, dated 14 December 2025, on the same BPE matrix (z = 5, rows L2-normalised): the cosine similarity of the mean vectors for 15 synonym pairs and 10 antonym pairs. On average it is 0.58 for synonyms and 0.70 for antonyms (medians 0.63 and 0.74). Similarity is preserved for words that occur in similar surroundings, and antonyms are no further apart than synonyms: such a vector reflects a word's surroundings, not only its meaning. The check is small: in this tokenizer almost all of these words are a single token, and at least one word of the pair is cut into 2 pieces in only 6 of the 25 pairs. The results are in `data/part05/word_vectors_geom_mean_2025-12-14.json`.

The other side of the same problem is the metric. At the BPE level it did not reflect the meaning of words. Meaning shows up at word boundaries, not at the boundaries of word pieces. Section 3 puts this in numbers: almost a third of tokens are word continuations, and the model scores on them without guessing a single new word.

At the same time, moving to lemmas looked impossible to me because of the vocabulary size. In the v3 tokenizer of part 4 I solved this simply: I set the vocabulary size, and everything below it in frequency was cut off. Of 7,339,690 unique lemmas, 1,724,587 occur at least 5 times, and the 100,000 most frequent ones went into the vocabulary; the price is 5.13% `[UNK]`. At the time I did not think about what the cut-off tail consisted of. I studied its content later, with the v4 tokenizer, and found that a large share of the tail lemmas are proper names and titles, while general lemmas are far fewer. I will show this in the part on v4.

I came to lemmas through experiments with primitives. That line did not become part of the final solution, and I do not cover it in this series. I may write about it separately after the main series.

Lemmas have their own price, described in part 4: `[UNK]`, dropped numbers, names distorted by the lemmatiser, and a word form that has to be restored at the output.

![One sentence, three units](../../figures/en/p5_fig01_three_units.png)

*Fig. 1. One Russian sentence ("The residents of Tobolsk were proud of the Tobolsk cathedrals") in three units. BPE pieces, syllables and lemmas are computed by the program when the figure is built; the sentence is an example. BPE cuts "Тобольска" into "Тоб·оль·ска" and "тобольскими" into "т·об·оль·скими": the two related forms share only the piece "оль". Lemmas reduce each word to one object.*

## 5. What else I saw with BPE: domains and synthetic data

These are observations from March 2026, still on BPE. They are not an argument for lemmas, but they will help anyone who repeats the work with other units.

**Domains.** I built 27 matrices on different datasets (Wikipedia, Habr, news, prose, philosophy and religion, law, economics and others) and tested each on Wikipedia and on Dostoevsky's "The Gambler", 1500 positions each. The Wikipedia matrix gave 8.33% @1 on Wikipedia and 4.33% on Dostoevsky. The Wikipedia test very likely overlapped with training, so 8.33% is inflated. On the foreign domain the leaders were matrices on connected narrative text: philosophy and religion 6.73%, Habr 6.27%.

**Synthetic data.** I wrote a small synthetic dataset: a systematic run through verb conjugations ("I walk, you walk, he walks…" in all tenses, persons and numbers) and questions and answers about simple sentences, in both directions ("Mum loves Dad. — Whom does Mum love? — Dad."). Tiny as it was, it raised @1 of a dataset mixture from 8.0% to 12.0%, and @10 from 36.5% to 41.0%. I have published the dataset itself in `data/part05/synthetic/` for anyone who would like to play with it: 29 files, about 160 MB of text, 5.9 MB zipped. The March measurement used two of its parts, conjugations and question–answer pairs; it is published in its current, wider form, with question–answer pairs about Pavel and comparisons of numbers and signs.

**Combining many matrices.** If the predictions of 27 matrices are combined by a geometric mean, G@1 falls to 0.0% on Wikipedia and 0.07% on Dostoevsky: every weak matrix zeroes whatever it does not support. The arithmetic mean stays at 6–8%. Multiplicative combination works well only for a small number of consistent matrices.

The same result explains why, in the leak / gen pair of modes from part 2, leak is in fact no leak at all. The geometric mean zeroes everything that the matrix's knowledge does not support: the model can produce only what is recorded in it. Mowgli, who was never taught to light a fire, cannot light one. In the same way, a model cannot predict what it has never seen. So the task window being in memory is not a hint but the condition of the test: leak checks whether the model can find and use what it knows, and gen checks what it can do when the exact knowledge is not in memory.

## 6. Syllables: can the vocabulary shrink to BPE size?

*In plain words: P4.*

Syllables are essentially a reincarnation of BPE: a unit smaller than a word, but with a natural boundary set by phonetics rather than by frequencies. In summer 2026 I checked whether splitting into syllables could bring the vocabulary down to BPE size, and at the same time let a proper name in different cases do without a separate entry for each form.

### What I built

All scripts are in `scripts/part05/syllab/`:

| script | what it does |
|---|---|
| `syllable_tokenizer.py` | a self-training syllable tokenizer. First a rough split by letter-pair frequencies, then training with a "teacher" (oracle): correct syllables are reinforced, syllables from rejected splits are demoted. Along the way it collects syllable triples (previous, current, next) and "connectors": the last letter of a syllable plus the first letter of the next. The oracle can be the syllabification rule or a person at the console |
| `run_tokenizer.py` | trains `syllable_tokenizer.py` from the command line, with the syllabification rule as oracle |
| `run_syllab.py` | morpheme-preserving split: known prefixes, productive suffixes and the reflexive -ся/-сь stay whole, the root is cut by the syllabification rule ("рас·ска·зать", "от·вя·зать·ся", "го·тов·ность") |
| `branching_syllabifier.py`, `run_detrend.py` | unsupervised split by drops in the continuation frequency of word beginnings and endings; `run_detrend.py` removes the overall slope (prefix frequency falls monotonically with length) so that boundary peaks do not drown in the decline |
| `run_branch.py` | split by neighbour variety: how many different letters attach to a given beginning or tail. A real morpheme has many such neighbours, a fragment inside a word has few |
| `run_share.py` | split by the share of frequencies of the left and right parts at every candidate seam (I ask readers to pay particular attention to this method, see below) |

**I want to draw particular attention to the frequency-share method.** At every candidate seam the word is divided into a left part L and a right part R, and the program counts how many words begin with L and how many end with R. A small share on one side means that the other side is widespread: a common ending or a common beginning, that is, a morpheme seam. These frequencies are interesting, and I think a successful syllable tokenizer can be built on them. In its current form the method gives F1 of at most 0.14 (section 8), but there is probably still something to be invented in it. I have already built one tokenizer on these frequencies, but it was mixed: this algorithm worked in it together with another one. I did not like that it came out somewhat synthetic rather than splitting words organically.

In my files from July 2026 the trained syllable tokenizer collected 62,364 syllables, 3.87 syllables per word on average, and the morpheme-preserving split gave a vocabulary of 80,857 segments.

### The check: do the forms of one word converge?

The main question was not vocabulary size but whether the model recognises the same word in different forms. I declared the criterion before counting: syllables are good enough if the forms of one word share **at least 60%** of their syllable segments.

How I measured (`scripts/part05/probe_syllab_check_v1.py`): 1,573,705 unique words of the corpus; for convergence, up to 3,000 lexemes known to pymorphy3, at least 5 letters long, up to 8 forms each; for each lexeme, the share of segments common to all forms relative to the mean number of segments per form.

Result: **56.75%** against a threshold of 60%. The forms do not converge, and I rejected the syllable route.

![Syllables: forms of one word do not converge](../../figures/en/p5_fig03_syllables.png)

*Fig. 3. Left: forms of two words split into syllables, segments common to all forms in green. The ending rebuilds the syllable split of the word tail: "Тобольск" (Tobolsk) shares only its first syllable with its forms. Right: the result of the check on 1,573,705 words.*

### The soft-sign defect

Along the way I found a defect in the syllabification rule. The soft and hard signs (ь, ъ) are neither vowels nor sonorants, and the cut was placed before them: "кул·ьков" instead of "куль·ков", "о·ста·ли·сь" instead of "о·ста·лись". 103,163 of 1,573,705 words (6.6%) were split wrongly, and 4,040 vocabulary segments began with ь or ъ. The soft and hard signs should attach to the preceding syllable. The problem is not serious: one simple rule removes it, the sign always stands at the end of a syllable, not at the start. That single rule is exactly what I added in the fix.

After the fix the vocabulary shrank from 80,473 to 77,871 segments, and the core (segments that occur in at least 5 different words) from 16,127 to 15,744. On average 4.09 segments per word. Form convergence barely moved: 56.75% before and after the fix.

The lesson from this defect is general. The syllabification rule was the teacher of the trained tokenizer: training corrected the predictions against it. So the tokenizer learned the teacher's defect as the right answer. The teacher has to be checked before training, not after.

### My omission

Before splitting into syllables I did not separate out the tail of proper names and titles, and it was probably what inflated the syllable vocabulary. The probe itself hints at this: there are 77,871 segments in total, but only 15,744 occur in 5 or more different words — fewer than BPE's 32,041. What lies in the remaining 62 thousand segments I did not measure.

The probe is worth repeating after moving names and titles into a separate vocabulary or ontology. Then it will be clear whether the forms of general words converge and how large the syllable vocabulary is without the tail.

## 7. How this relates to A. Kolonin's work

The closest work to my syllable attempts is Anton Kolonin's on unsupervised text segmentation. I compare mechanisms.

- **Transition freedom.** Kolonin and Ramesh (EMNLP 2022) find word boundaries in a character stream from peaks of "transition freedom", the number of distinct continuations of an n-gram. Word segmentation F1: English 0.99, Russian 1.0, Chinese 0.71. My `run_branch.py` computes the same thing inside a word: how many different letters attach to a beginning or a tail. On chunk 2 (a sample of 29,908 words) it gives F1 0.26 against the syllabification rule, so morpheme seams inside a word are found by this signal much worse than word boundaries in a stream.
- **Forward and backward counters.** Transition freedom is the number of non-zeros in a row of the transition matrix. It is a relative of A. Tarasov's observation about the number of shared non-zeros and of the link detector from part 1. Kolonin's forward and backward counters are the same as my F and B = Fᵀ, but on characters rather than on lemmas at distances 1…15.
- **A different task.** Kolonin looks for boundaries, not for the next word. There is no normalisation, geometric mean, window memory or switching.
- **Unsupervised morphological parsing** (so far evaluated only on English: mean F1 0.47 on a sample of long words; a Russian model was built but not evaluated) is a candidate to replace the lemmatiser for languages that have none, and for "morphology at the output": the stem as the object, the ending as a predicted grammatical feature.

References: Kolonin A., Ramesh V. *Unsupervised Tokenization Learning*, EMNLP 2022, arXiv:2205.11443; Kolonin A. *Self-tuning hyper-parameters for unsupervised cross-lingual tokenization*, arXiv:2303.02427; code — [github.com/aigents/pygents](https://github.com/aigents/pygents). I invite discussion of how these approaches connect in the group @sequence_memory.

## 8. What has already been tested

### What worked

| what I tested | result | conditions | details |
|---|---|---|---|
| BPE + one matrix + G (starting point) | @1 from 15.0% (context 3) to 19.3% (1000); @10 45–48% | BPE 32,041; 200–400 MB `wiki_ru_clean`; 1000 consecutive positions of one held-out chunk; per token | section 2 |
| Choice of exponent z on BPE | z = 5 best of 0.1, 0.5, 5, 10 | same setup | part 1 |
| Hyperbola amp(len) | RMSE 0.11 vs 0.34 (power), 0.41 (exponential), 4.39 (log) | 12 context lengths, 15–25 amp values per length | section 2 |
| Synthetic conjugation and question-answer dataset | @1 8.0 → 12.0%; @10 36.5 → 41.0% | BPE, dataset mixture, March 2026; number of positions not recorded for this run | section 5 |
| Lemmas after the data rebuild | 13.20% @1 | one matrix, context 30, 750 positions, chunk 1 | section 3 |
| Share of continuation tokens (new measurement) | 28.9% of tokens; 39.2% of words in 2+ pieces; 1.61 tokens per word | same BPE tokenizer, chunk 2 of the v3 corpus, 3,111,314 tokens | section 3 |
| Collecting statistics over a semantic length: the stretch between punctuation marks, the sentence | the highest lemma metrics of all the lengths I tried | lemmas; exact figures per length from the early runs were not kept | section 3 |
| Morpheme-preserving split | prefixes and suffixes stay whole; on chunk 2 the seam changed the split of 13% of words | 149,571 unique words of chunk 2 | section 6 |

### What did not work

| what I tested | result | conditions | details |
|---|---|---|---|
| Syllables for form convergence | 56.75% shared segments vs a 60% threshold declared before counting | 1,573,705 words; up to 3,000 pymorphy3 lexemes of length ≥ 5, up to 8 forms | section 6 |
| Syllabification with the soft-sign defect | 6.6% of words split wrongly; 4,040 artefact segments; the defect was learned by the tokenizer as the right answer | same sample | section 6 |
| Unsupervised split by neighbour variety | F1 0.26 against the syllabification rule | chunk 2, sample of 29,908 words | section 7 |
| Split by left/right frequency share | F1 no higher than 0.14 | same | section 6 |
| Split by frequency drops with detrending | best variant F1 0.39 against the syllabification rule and 0.42 against the morpheme split | same | section 6 |
| Word vector as the geometric mean of its BPE tokens | the vector can be assembled and is close to words from similar surroundings (mean cosine 0.58 for synonyms, 0.70 for antonyms), but it predicts the next token, not a word; words cannot be predicted from words without additional operations | BPE 32,041, F with z = 5, rows L2; 15 synonym and 10 antonym pairs, December 2025 | section 4 |
| Lemma matrices with a growing distance d, up to a whole article | the metric did not grow with d: with power-5 weights the frequent tokens got an extra boost | lemmas, early runs; exact figures were not kept | section 3 |
| Combining 27 matrices by geometric mean | G@1 down to 0.0% (Wikipedia) and 0.07% (Dostoevsky); arithmetic mean 6–8% | BPE, 1500 positions per domain | section 5 |
| Rank matrices on BPE and a small corpus | −22% at top-10; 0.6–1.1% filled vs 25% | 200–400 MB | part 7 |
| Re-weighting rows before the product (cut-offs, contrast, softmax, LayerNorm + ReLU) | from 0 to +0.3 points at best, from −5 to −22 at worst | BPE, 1000 positions | part 1 |

### Not measured

- **The champion on BPE.** While I worked with BPE this pipeline did not exist yet, and it has never been run on BPE. It is entirely possible to go back to BPE and see how it does.
- **BPE with different vocabulary sizes** (32,000, 60,000 and more) in one and the same setup: how much the vocabulary size changes the metrics.
- **A per-word comparison of BPE and lemmas** on one corpus, one task set and one mechanism: an answer counts only if the whole word is produced.
- **Syllables after separating names and titles** into their own vocabulary: whether vocabulary size and form convergence change.
- **A syllable tokenizer on left/right frequency shares** with no admixture of other algorithms: can it be brought to an organic split?
- **Consecutive positions versus spread-out tasks**: how much the former inflate accuracy.
- **WordPiece, SentencePiece, characters, bytes**: the method applies, no measurements.
- **Kolonin's segmentation** as a replacement for the lemmatiser.

These are good tasks for anyone who wants to join.

## 9. How to reproduce

Everything runs from the root of the clone; default paths are repository folders (see [`docs/DATA_PATHS.md`](../../DATA_PATHS.md)).

```bash
pip install -r requirements.txt
python -m spacy download ru_core_news_lg
```

| command | what it does | time |
|---|---|---|
| `python scripts/part05/bpe_continuation_share.py` | share of continuation tokens on chunk 2 (section 3) | ~1 min |
| `python scripts/part05/probe_syllab_check_v1.py` | the syllable probe on the words of chunk 2 | ~1 min |
| `python scripts/part05/syllab/run_tokenizer.py` | trains the syllable tokenizer on chunk 2 | ~1 min |
| `python scripts/part05/syllab/run_syllab.py` | morpheme-preserving split | ~1 min |
| `python scripts/part05/syllab/run_detrend.py` (`run_branch.py`, `run_share.py`) | unsupervised splits and their F1 against two references | ~1 min each |
| `python scripts/part05/bpe/DeepPavlov.py --vocab-size 32000 --min-freq 2` | retrains the BPE tokenizer on the same 119 chunks (needs the corpus: `python scripts/fetch_data.py --what corpus`); output in `data/work/part05/bpe_tokenizer` | tens of minutes |
| `python scripts/part05/bpe_g_baseline.py` | BPE + one matrix + G: trained on 90% of chunk 2, tested on the rest | ~2 min, ~6 GB RAM |
| `python docs/figures/make_part05_figures.py` | the figures of this part | ~1 min |

On a single chunk the syllable probe gives its own numbers: 149,571 words, form convergence 52.7%. The article's numbers were obtained on the whole corpus. A BPE matrix from one chunk is only 2% filled (against 25% in the first measurement), which is too little for long contexts. Closer to the first measurement is training on ten chunks after `python scripts/fetch_data.py --what corpus`:

```bash
python scripts/part05/bpe_g_baseline.py --train 10-19 --test 2
```

The script reports accuracy separately for targets that continue a word already started and for the rest.

## 10. What's next

Part 6: segments and pairs, punctuation as a boundary.

---

*Numbers come from my working reports (December 2025 – August 2026) and from new runs of the published code on chunk 2. Fig. 2 is real chunk 2 data; figs. 1 and 3 are computed by the program on examples. Figures are rebuilt with `docs/figures/make_part05_figures.py`. Code: PolyForm Noncommercial 1.0.0, free for research, education and non-commercial use; commercial use under a licence from the author (see `COMMERCIAL.md`). The BPE tokenizer was trained on Wikipedia text, CC BY-SA 4.0. Publications: channel [t.me/E_N_G_R_A_M_S](https://t.me/E_N_G_R_A_M_S); discussion: group [t.me/sequence_memory](https://t.me/sequence_memory).*
