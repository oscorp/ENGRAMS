#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_branch.py — разбивка по РАЗНООБРАЗИЮ соседей (accessor variety).

Идея (Олег): в шве считаем не частоту подстроки, а «сколько РАЗНЫХ начал L
прицепляется к данному хвосту R» — у настоящей морфемы (окончание/суффикс)
таких начал много, у огрызка внутри слова мало.

  divR(k) = число разных букв c, для которых c + w[k:] встречается в vocab   (справа)
  divL(k) = число разных букв c, для которых w[:k] + c встречается в vocab   (слева)

Границы = локальные максимумы divR (швы окончаний/суффиксов) и/или divL
(швы приставок). Считается по префикс/суффикс-счётчикам с кэшем по подстрокам.

Замечание: по замерам это НЕ самый точный резак (F1 ~0.27 против оракула на
wordfreq) — сигнал реальный, но пикует и в лишних местах. Инструмент для
исследования; крути --rel.

Пример:
  python scripts/part05/syllab/run_branch.py --first 0 --last 50 --mode both --rel 0.6
"""

import argparse
import os
import re
from collections import Counter

VOWELS = set("аеёиоуыэюя")
SONOR = set("йлмнр")

PREFIXES = sorted(["пере", "пред", "пре", "при", "про", "раз", "рас", "роз", "рос",
    "воз", "вос", "вз", "вс", "без", "бес", "над", "под", "обез", "обес", "об", "от",
    "на", "за", "до", "по", "вы", "из", "ис", "низ", "нис", "недо", "не", "со",
    "сверх", "анти", "контр", "супер", "меж", "около"], key=len, reverse=True)
POSTFIX = ["ся", "сь"]
SUFFIXES = sorted(["изировать", "ировать", "изирование", "ирование", "овать", "ование",
    "евать", "евание", "ывать", "ывание", "ивать", "ивание", "тельность", "ность",
    "ость", "тель", "ение", "ание", "ство", "ник", "чик", "щик", "ация", "изация",
    "изм", "ист", "еск", "чат", "лив", "чив", "ушк", "юшк", "ышк", "онок", "ёнок"],
    key=len, reverse=True)


def log(*a):
    print(*a, flush=True)


def oracle_cuts(w):
    vpos = [k for k, c in enumerate(w) if c in VOWELS]
    if len(vpos) <= 1:
        return set()
    cuts = set()
    for a, b in zip(vpos, vpos[1:]):
        cons = w[a + 1:b]
        m = len(cons)
        cuts.add(a + 1 if m <= 1 else (a + 2 if (cons[0] in SONOR and cons[1] not in SONOR) else a + 1))
    return cuts


def oracle_split(w):
    parts, prev = [], 0
    for k in sorted(oracle_cuts(w)):
        parts.append(w[prev:k]); prev = k
    parts.append(w[prev:])
    return [p for p in parts if p]


def hybrid_cuts(w):
    core, pre, post = w, None, None
    for p in PREFIXES:
        if core.startswith(p) and len(core) - len(p) >= 2:
            pre = p; core = core[len(p):]; break
    for pf in POSTFIX:
        if core.endswith(pf) and len(core) - len(pf) >= 2:
            post = pf; core = core[:-len(pf)]; break
    tail = []
    while True:
        hit = None
        for s in SUFFIXES:
            if core.endswith(s) and len(core) - len(s) >= 2 and any(c in VOWELS for c in core[:-len(s)]):
                hit = s; break
        if not hit:
            break
        tail.insert(0, hit); core = core[:-len(hit)]
    cuts, pos = set(), 0
    if pre:
        pos = len(pre); cuts.add(pos)
    for part in oracle_split(core):
        pos += len(part); cuts.add(pos)
    for s in tail:
        pos += len(s); cuts.add(pos)
    if post:
        cuts.add(len(w) - len(post))
    cuts.discard(0); cuts.discard(len(w))
    return cuts


# ------------------------- accessor variety (с кэшем) --------------------- #
def make_div(prefix, suffix, alphabet):
    cacheR, cacheL = {}, {}

    def divR(Rp):
        v = cacheR.get(Rp)
        if v is None:
            v = sum(1 for c in alphabet if (c + Rp) in suffix)
            cacheR[Rp] = v
        return v

    def divL(Lp):
        v = cacheL.get(Lp)
        if v is None:
            v = sum(1 for c in alphabet if (Lp + c) in prefix)
            cacheL[Lp] = v
        return v

    return divR, divL


def seam_share(words, base_cutter):
    """Для каждого L (левый блок) и R (правый блок): доля случаев, когда подстрока
    встала ИМЕННО на шве, из всех её появлений соответствующей стороной.
      shareL[L] = (# раз L — левый блок на шве) / count(L как начало)
      shareR[R] = (# раз R — правый блок на шве) / count(R как конец)"""
    seamL, seamR = Counter(), Counter()      # сколько раз подстрока стояла швом
    begins, ends = Counter(), Counter()      # сколько раз подстрока — начало / конец
    for w in words:
        cuts = sorted(base_cutter(w))
        # все начала и концы этого слова
        for k in range(1, len(w)):
            begins[w[:k]] += 1
            ends[w[k:]] += 1
        # блоки между швами
        prev = 0
        for k in cuts + [len(w)]:
            block = w[:k]        # левый блок = начало до шва
            if k < len(w):
                seamL[w[:k]] += 1     # w[:k] встал левым блоком (перед швом)
                seamR[w[k:]] += 1     # w[k:] встал правым блоком (после шва)
            prev = k
    shareL = {s: seamL[s] / begins[s] for s in seamL if begins.get(s)}
    shareR = {s: seamR[s] / ends[s] for s in seamR if ends.get(s)}
    return shareL, shareR


def make_cutter(divR, divL, mode, rel):
    def peaks(d):
        if not d:
            return set()
        mx = max(d.values()) or 1
        return {k for k in d
                if d[k] >= d.get(k - 1, -1) and d[k] >= d.get(k + 1, -1)
                and d[k] / mx >= rel and d[k] > 1}

    def cuts(w):
        L = len(w)
        if L <= 1:
            return set()
        dR = {k: divR(w[k:]) for k in range(1, L)}
        dL = {k: divL(w[:k]) for k in range(1, L)}
        if mode == "divR":
            return peaks(dR)
        if mode == "divL":
            return peaks(dL)
        return peaks(dR) | peaks(dL)   # both
    return cuts


def make_filtered_cutter(base_cutter, shareL, shareR, mode, share_thr):
    """2-й проход: шов k оставляем только если левый блок w[:k] ИЛИ правый w[k:]
    подтверждён как морфема (доля-шва >= порога) по всему корпусу."""
    def cuts(w):
        keep = set()
        for k in base_cutter(w):
            okL = shareL.get(w[:k], 0.0) >= share_thr
            okR = shareR.get(w[k:], 0.0) >= share_thr
            if mode == "divL" and okL:
                keep.add(k)
            elif mode == "divR" and okR:
                keep.add(k)
            elif mode == "both" and (okL or okR):
                keep.add(k)
        return keep
    return cuts


def split_from_cuts(w, cuts):
    parts, prev = [], 0
    for k in sorted(cuts):
        parts.append(w[prev:k]); prev = k
    parts.append(w[prev:])
    return [p for p in parts if p]


# ------------------------- корпус ----------------------------------------- #
def collect_words(chunks, cache, first, last, word_re, min_len, use_cache):
    if use_cache and os.path.exists(cache):
        log(f"Читаю кэш слов: {cache}")
        with open(cache, encoding="utf-8") as f:
            words = [w for w in f.read().split("\n") if w]
        log(f"  слов из кэша: {len(words):,}")
        return words
    log(f"Читаю чанки {first}..{last}...")
    pat = re.compile(word_re)
    uniq = set()
    for idx in range(first, last + 1):
        p = f"{chunks}/chunk_{idx:06d}.txt"
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8", errors="ignore") as f:
            uniq.update(m.lower() for m in pat.findall(f.read()))
        if idx % 25 == 0 or idx == last:
            log(f"  чанк {idx}/{last}, уникальных слов: {len(uniq):,}")
    words = [w for w in uniq if len(w) >= min_len]
    if cache:
        d = os.path.dirname(cache)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(cache, "w", encoding="utf-8") as f:
            f.write("\n".join(words))
        log(f"Кэш сохранён: {cache} ({len(words):,} слов)")
    return words


def f1(cutter, ref, sample):
    tp = fp = fn = 0
    for w in sample:
        P = cutter(w); O = ref(w)
        tp += len(P & O); fp += len(P - O); fn += len(O - P)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return 2 * prec * rec / max(prec + rec, 1e-9)


def parse_args():
    p = argparse.ArgumentParser(description="Разбивка по разнообразию соседей (accessor variety).")
    p.add_argument("--chunks", default=os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')), 'data', 'corpus', 'chunks_584'))
    p.add_argument("--cache", default=os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')), 'data', 'work', 'part05', 'syllab', 'uniq_words.txt'))
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--first", type=int, default=2)
    p.add_argument("--last", type=int, default=2)
    p.add_argument("--word-re", default=r"[а-яёА-ЯЁ]+")
    p.add_argument("--min-len", type=int, default=2)
    p.add_argument("--mode", nargs="+", default=["divR", "divL", "both"],
                   choices=["divR", "divL", "both"])
    p.add_argument("--rel", type=float, default=0.6, help="порог: пик >= rel*макс в слове")
    p.add_argument("--share-thr", default="auto",
                   help="порог доли-шва для 2-го прохода: число 0..1 или auto (перцентиль по гибриду)")
    p.add_argument("--share-pct", type=float, default=25.0,
                   help="перцентиль для калибровки порога доли-шва при auto")
    p.add_argument("--min-count", type=int, default=5)
    p.add_argument("--eval-step", type=int, default=5)
    p.add_argument("--sample", nargs="+",
                   default=["молоко", "рассказать", "программировать", "отвязаться",
                            "строительство", "приход", "переезд"])
    return p.parse_args()


def run(args):
    words = collect_words(args.chunks, args.cache, args.first, args.last,
                          args.word_re, args.min_len, not args.no_cache)
    log("Частоты подстрок...")
    prefix, suffix = Counter(), Counter()
    alphabet = set()
    for w in words:
        alphabet.update(w)
        for i in range(1, len(w) + 1):
            prefix[w[:i]] += 1
            suffix[w[-i:]] += 1
    alphabet = sorted(alphabet)
    divR, divL = make_div(prefix, suffix, alphabet)

    sample_eval = words[::max(args.eval_step, 1)]
    log(f"\nсетка accessor variety (F1 против двух эталонов), выборка {len(sample_eval):,}")
    log(f"{'mode':>6} | {'vocab':>9} {'ядро':>7} {'сег/сл':>6} | {'F1 оракул':>9} {'F1 гибрид':>9}")
    log("-" * 60)
    cutters = {}
    for mode in args.mode:
        cut = make_cutter(divR, divL, mode, args.rel)
        vocab = Counter(); nseg = 0
        for w in words:
            parts = split_from_cuts(w, cut(w))
            for s in parts:
                vocab[s] += 1
            nseg += len(parts)
        core = sum(1 for c in vocab.values() if c >= args.min_count)
        f1o = f1(cut, oracle_cuts, sample_eval)
        f1h = f1(cut, hybrid_cuts, sample_eval)
        cutters[mode] = cut
        log(f"{mode:>6} | {len(vocab):>9,} {core:>7,} {nseg / len(words):>6.2f} "
            f"| {f1o:>9.3f} {f1h:>9.3f}")

    # ---- 2-й проход: доля-шва как фильтр ложных L/R ----
    import numpy as np
    base = make_cutter(divR, divL, "both", args.rel)   # грубые швы для оценки доли-шва
    log("\nСчитаю долю-шва (2-я мера) по корпусу...")
    shareL, shareR = seam_share(words, base)

    if args.share_thr == "auto":
        # калибровка порога: доля-шва у РЕАЛЬНЫХ аффиксов (по гибриду), низкий перцентиль
        real = []
        for w in words[::5]:
            hc = sorted(hybrid_cuts(w))
            for k in hc:
                real.append(max(shareL.get(w[:k], 0.0), shareR.get(w[k:], 0.0)))
        thr = float(np.percentile(real, args.share_pct)) if real else 0.3
        log(f"  калибровка: доля-шва реальных морфем p{args.share_pct:.0f} = {thr:.3f} -> порог")
    else:
        thr = float(args.share_thr)
        log(f"  порог доли-шва (задан): {thr:.3f}")

    log(f"\nсетка 2-го прохода (фильтр доля-шва >= {thr:.3f}):")
    log(f"{'mode':>6} | {'vocab':>9} {'ядро':>7} {'сег/сл':>6} | {'F1 оракул':>9} {'F1 гибрид':>9}")
    log("-" * 60)
    cutters2 = {}
    for mode in args.mode:
        b = make_cutter(divR, divL, mode, args.rel)
        cut = make_filtered_cutter(b, shareL, shareR, mode, thr)
        vocab = Counter(); nseg = 0
        for w in words:
            parts = split_from_cuts(w, cut(w))
            for s in parts:
                vocab[s] += 1
            nseg += len(parts)
        core = sum(1 for c in vocab.values() if c >= args.min_count)
        f1o = f1(cut, oracle_cuts, sample_eval)
        f1h = f1(cut, hybrid_cuts, sample_eval)
        cutters2[mode] = cut
        log(f"{mode:>6} | {len(vocab):>9,} {core:>7,} {nseg / len(words):>6.2f} "
            f"| {f1o:>9.3f} {f1h:>9.3f}")

    log("\nпримеры (1-й проход | 2-й проход с фильтром доля-шва):")
    for w in args.sample:
        log(f"  {w}")
        for mode in args.mode:
            s1 = '·'.join(split_from_cuts(w, cutters[mode](w)))
            s2 = '·'.join(split_from_cuts(w, cutters2[mode](w)))
            log(f"      {mode:>5}  {s1:24s} | {s2}")


if __name__ == "__main__":
    run(parse_args())
