#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_detrend.py — ВЫУЧЕННАЯ разбивка по частотам подстрок с выпрямлением тренда.

Проблема: частота префикса монотонно падает с длиной (наклон), и локальные
экстремумы «съезжают» — пик границы тонет в спаде. Решение: снять тренд
(detrend), искать экстремумы уже в «горизонте».

Направления детрендятся ПО ОТДЕЛЬНОСТИ (у каждого свой наклон):
  forward  — log-частота начала  w[:k]  (правые границы)
  backward — log-частота конца    w[k:]  (левые границы)
Границы объединяются (mode=union) либо берутся по одному направлению.

Методы detrend (--detrend):
  log        — вычесть средний наклон (base = mean лог-спада)
  movavg     — вычесть скользящее среднее спада (окно --movavg-win)
  curvature  — проминенс: спад минус полусумма соседей (пик над локальным фоном)
  ratio      — мультипликативный detrend: спад / средний спад

По умолчанию гоняет сетку detrend×mode и сравнивает с двумя эталонами:
  оракул  — фонологический слогораздел
  гибрид  — морфемо-сохраняющая разбивка (приставки/суффиксы/-ся целые)

Пример:
  python scripts/part05/syllab/run_detrend.py --first 0 --last 50
  python scripts/part05/syllab/run_detrend.py --detrend log curvature --mode union --rel 0.3
"""

import argparse
import math
import os
import re
from collections import Counter

VOWELS = set("аеёиоуыэюя")
SONOR = set("йлмнр")

# --- аффиксы для эталона-гибрида (как в run_syllab) ----------------------- #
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
    cuts = sorted(oracle_cuts(w))
    parts, prev = [], 0
    for k in cuts:
        parts.append(w[prev:k]); prev = k
    parts.append(w[prev:])
    return [p for p in parts if p]


def hybrid_cuts(w):
    core, pre, post, off = w, None, None, 0
    for p in PREFIXES:
        if core.startswith(p) and len(core) - len(p) >= 2:
            pre = p; core = core[len(p):]; off = len(p); break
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
    # собрать позиции границ
    cuts = set()
    pos = 0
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


# ------------------------- частоты и detrend ------------------------------ #
def drop_forward(w, prefix):
    L = len(w)
    G = [math.log(prefix.get(w[:j], 0) + 1) for j in range(1, L + 1)]
    d = {k: G[k - 1] - G[k] for k in range(1, L)}
    return d


def drop_backward(w, suffix):
    L = len(w)
    H = [math.log(suffix.get(w[L - j:], 0) + 1) for j in range(1, L + 1)]
    d = {k: H[L - k - 1] - H[L - k] for k in range(1, L)}
    return d


def detrend(d, method, win):
    if not d:
        return {}
    ks = sorted(d)
    vals = [d[k] for k in ks]
    mean = sum(vals) / len(vals)
    if method == "log":
        return {k: d[k] - mean for k in ks}
    if method == "ratio":
        base = mean or 1.0
        return {k: d[k] / base for k in ks}
    if method == "movavg":
        b = {}
        for k in ks:
            lo, hi = k - win, k + win
            nb = [d[j] for j in range(lo, hi + 1) if j in d]
            b[k] = d[k] - (sum(nb) / len(nb) if nb else 0.0)
        return b
    if method == "curvature":
        b = {}
        for k in ks:
            left = d.get(k - 1, d[k])
            right = d.get(k + 1, d[k])
            b[k] = d[k] - 0.5 * (left + right)
        return b
    raise ValueError(method)


def local_max_cuts(b, rel):
    if not b:
        return set()
    mx = max(b.values()) or 1.0
    return {k for k in b
            if b[k] > 0 and b[k] >= b.get(k - 1, -1e9) and b[k] >= b.get(k + 1, -1e9)
            and b[k] / mx >= rel}


def make_cutter(prefix, suffix, method, mode, rel, win):
    def cuts(w):
        L = len(w)
        if L <= 1:
            return set()
        bF = detrend(drop_forward(w, prefix), method, win)
        bB = detrend(drop_backward(w, suffix), method, win)
        if mode == "forward":
            return local_max_cuts(bF, rel)
        if mode == "backward":
            return local_max_cuts(bB, rel)
        if mode == "sum":
            allk = set(bF) | set(bB)
            return local_max_cuts({k: bF.get(k, 0) + bB.get(k, 0) for k in allk}, rel)
        return local_max_cuts(bF, rel) | local_max_cuts(bB, rel)   # union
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
    p = argparse.ArgumentParser(description="Выученная разбивка: detrend частот подстрок.")
    p.add_argument("--chunks", default=os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')), 'data', 'corpus', 'chunks_584'))
    p.add_argument("--cache", default=os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')), 'data', 'work', 'part05', 'syllab', 'uniq_words.txt'))
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--first", type=int, default=2)
    p.add_argument("--last", type=int, default=2)
    p.add_argument("--word-re", default=r"[а-яёА-ЯЁ]+")
    p.add_argument("--min-len", type=int, default=2)
    p.add_argument("--detrend", nargs="+", default=["log", "movavg", "curvature", "ratio"],
                   choices=["log", "movavg", "curvature", "ratio"],
                   help="какие методы detrend сравнивать")
    p.add_argument("--mode", nargs="+", default=["forward", "union"],
                   choices=["forward", "backward", "union", "sum"],
                   help="какие направления сравнивать")
    p.add_argument("--rel", type=float, default=0.3, help="относительный порог экстремума")
    p.add_argument("--movavg-win", type=int, default=2, help="окно скользящего среднего")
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
    log(f"\nсетка detrend×mode (F1 против двух эталонов), выборка {len(sample_eval):,} слов")
    log(f"{'detrend':>10} {'mode':>8} | {'vocab':>8} {'ядро':>7} {'сег/сл':>6} "
        f"| {'F1 оракул':>9} {'F1 гибрид':>9}")
    log("-" * 74)

    cutters = {}
    for method in args.detrend:
        for mode in args.mode:
            cut = make_cutter(prefix, suffix, method, mode, args.rel, args.movavg_win)
            vocab = Counter()
            nseg = 0
            for w in words:
                parts = split_from_cuts(w, cut(w))
                for s in parts:
                    vocab[s] += 1
                nseg += len(parts)
            core = sum(1 for c in vocab.values() if c >= args.min_count)
            f1o = f1(cut, oracle_cuts, sample_eval)
            f1h = f1(cut, hybrid_cuts, sample_eval)
            cutters[(method, mode)] = cut
            log(f"{method:>10} {mode:>8} | {len(vocab):>8,} {core:>7,} "
                f"{nseg / len(words):>6.2f} | {f1o:>9.3f} {f1h:>9.3f}")

    log("\nпримеры (detrend/mode):")
    for w in args.sample:
        log(f"  {w}")
        for (method, mode), cut in cutters.items():
            log(f"      {method:>10}/{mode:<7} {'·'.join(split_from_cuts(w, cut(w)))}")


if __name__ == "__main__":
    run(parse_args())
