#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_share.py — выученная разбивка по ДОЛЕ частот левого и правого.

В позиции k: L=w[:k], R=w[k:].
  count(L) — сколько слов начинается на L (prefix-счётчик),
  count(R) — сколько слов оканчивается на R (suffix-счётчик).
Доли (не частоты):
  share_L = count(L)/count(R)   — какая доля частоты хвоста R приходится на начало L,
  share_R = count(R)/count(L)   — какая доля частоты начала L приходится на хвост R.
Малая доля = другая сторона массовая (общий хвост/общее начало) = морфемный шов.

Критерии границы (--crit):
  shareR   — по share_R (граница окончаний/суффиксов: R общий хвост)
  shareL   — по share_L (граница приставок: L общее начало)
  min      — min(share_L, share_R) мал: любая сторона массовая
  both     — объединение границ shareL и shareR

Границу ставим там, где доля — ЛОКАЛЬНЫЙ МИНИМУМ ниже относительного порога --rel
(доля мала => сильный шов). По умолчанию гоняет сетку crit и сравнивает с двумя
эталонами: оракул (слоги) и гибрид (морфемы).

Пример:
  python scripts/part05/syllab/run_share.py --first 0 --last 50
  python scripts/part05/syllab/run_share.py --crit shareR both --rel 0.5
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


# ------------------------- эталоны ---------------------------------------- #
def oracle_cuts(w):
    vpos = [k for k, c in enumerate(w) if c in VOWELS]
    if len(vpos) <= 1:
        return set()
    cuts = set()
    for a, b in zip(vpos, vpos[1:]):
        cons = w[a + 1:b]
        m = len(cons)
        if m <= 1:
            cuts.add(a + 1)
        elif cons[0] in SONOR and cons[1] not in SONOR:
            cuts.add(a + 2)
        else:
            cuts.add(a + 1)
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


# ------------------------- доли ------------------------------------------- #
def share_arrays(w, prefix, suffix):
    """Для k=1..L-1: share_L=count(L)/count(R), share_R=count(R)/count(L)."""
    L = len(w)
    sL, sR = {}, {}
    for k in range(1, L):
        cL = prefix.get(w[:k], 0)     # сколько слов начинается на L=w[:k]
        cR = suffix.get(w[k:], 0)     # сколько слов оканчивается на R=w[k:]
        sL[k] = cL / cR if cR else 0.0
        sR[k] = cR / cL if cL else 0.0
    return sL, sR


def local_min_cuts(s, rel):
    """Границы там, где доля s[k] — локальный МИНИМУМ и ниже rel*median (мала)."""
    if not s:
        return set()
    vals = sorted(s.values())
    med = vals[len(vals) // 2] or 1.0
    thr = rel * med
    return {k for k in s
            if s[k] <= s.get(k - 1, 1e18) and s[k] <= s.get(k + 1, 1e18) and s[k] <= thr}


def crossover_cuts(w, prefix, suffix):
    """Швы в точках пересечения частот: где count(R) обгоняет count(L) (окончание)
    и где count(L) обгоняет count(R) (приставка)."""
    L = len(w); cuts = set()
    for k in range(1, L):
        if suffix.get(w[k:], 0) >= prefix.get(w[:k], 0):
            cuts.add(k); break
    for k in range(L - 1, 0, -1):
        if prefix.get(w[:k], 0) >= suffix.get(w[k:], 0):
            cuts.add(k); break
    return cuts


def make_cutter(prefix, suffix, crit, rel, extract):
    def cuts(w):
        if len(w) <= 1:
            return set()
        if extract == "crossover":
            return crossover_cuts(w, prefix, suffix)
        sL, sR = share_arrays(w, prefix, suffix)
        if crit == "shareR":
            return local_min_cuts(sR, rel)
        if crit == "shareL":
            return local_min_cuts(sL, rel)
        if crit == "min":
            smin = {k: min(sL[k], sR[k]) for k in sL}
            return local_min_cuts(smin, rel)
        return local_min_cuts(sL, rel) | local_min_cuts(sR, rel)   # both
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


# ------------------------- CLI -------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="Разбивка по доле частот левого/правого.")
    p.add_argument("--chunks", default=os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')), 'data', 'corpus', 'chunks_584'))
    p.add_argument("--cache", default=os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')), 'data', 'work', 'part05', 'syllab', 'uniq_words.txt'))
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--first", type=int, default=2)
    p.add_argument("--last", type=int, default=2)
    p.add_argument("--word-re", default=r"[а-яёА-ЯЁ]+")
    p.add_argument("--min-len", type=int, default=2)
    p.add_argument("--crit", nargs="+", default=["shareR", "shareL", "min", "both"],
                   choices=["shareR", "shareL", "min", "both"],
                   help="какие критерии доли сравнивать")
    p.add_argument("--extract", default="minlocal", choices=["minlocal", "crossover"],
                   help="minlocal — локальный минимум доли; crossover — точка пересечения частот")
    p.add_argument("--rel", type=float, default=0.5,
                   help="порог: доля <= rel*median слова считается малой (шов)")
    p.add_argument("--min-count", type=int, default=5, help="порог 'ядра' словаря")
    p.add_argument("--eval-step", type=int, default=5, help="прореживание выборки для F1")
    p.add_argument("--sample", nargs="+",
                   default=["молоко", "рассказать", "программировать", "перечитывать",
                            "отвязаться", "строительство", "приход"])
    return p.parse_args()


def run(args):
    words = collect_words(args.chunks, args.cache, args.first, args.last,
                          args.word_re, args.min_len, not args.no_cache)
    log("Частоты подстрок (prefix/suffix)...")
    prefix, suffix = Counter(), Counter()
    for w in words:
        for i in range(1, len(w) + 1):
            prefix[w[:i]] += 1
            suffix[w[-i:]] += 1

    sample_eval = words[::max(args.eval_step, 1)]
    log(f"\nсетка критериев доли (F1 против двух эталонов), выборка {len(sample_eval):,} слов")
    log(f"{'crit':>8} | {'vocab':>8} {'ядро':>7} {'сег/сл':>6} | {'F1 оракул':>9} {'F1 гибрид':>9}")
    log("-" * 60)
    cutters = {}
    for crit in args.crit:
        cut = make_cutter(prefix, suffix, crit, args.rel, args.extract)
        vocab = Counter(); nseg = 0
        for w in words:
            parts = split_from_cuts(w, cut(w))
            for s in parts:
                vocab[s] += 1
            nseg += len(parts)
        core = sum(1 for c in vocab.values() if c >= args.min_count)
        f1o = f1(cut, oracle_cuts, sample_eval)
        f1h = f1(cut, hybrid_cuts, sample_eval)
        cutters[crit] = cut
        log(f"{crit:>8} | {len(vocab):>8,} {core:>7,} {nseg / len(words):>6.2f} "
            f"| {f1o:>9.3f} {f1h:>9.3f}")

    log("\nпримеры (crit):")
    for w in args.sample:
        log(f"  {w}")
        for crit, cut in cutters.items():
            log(f"      {crit:>7} {'·'.join(split_from_cuts(w, cut(w)))}")


if __name__ == "__main__":
    run(parse_args())
