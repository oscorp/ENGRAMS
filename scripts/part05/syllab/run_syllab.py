#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_syllab.py — морфемо-сохраняющая слоговая разбивка.

Гибрид: известные аффиксы задают морфемные швы (приставка, продуктивные
суффиксы и постфикс -ся/-сь остаются ЦЕЛЫМИ — чтобы ловить их родство между
словами), а корень слогируется правилом русского слогораздела.
Детерминированный, корпус нужен только для сбора словаря и примеров.

  прочитать       -> про·чи·тать        рассказать      -> рас·ска·зать
  программировать -> про·грамм·ировать   строительство   -> стро·и·тель·ство
  отвязаться      -> от·вя·зать·ся       готовность      -> го·тов·ность

Списки аффиксов правятся в PREFIXES_DEFAULT / SUFFIXES_DEFAULT ниже
или флагами --extra-prefixes / --extra-suffixes.

Примеры:
  python scripts/part05/syllab/run_syllab.py --first 0 --last 583
  python scripts/part05/syllab/run_syllab.py --min-count 5 --save-vocab data/work/part05/syllab/vocab_morph.json
"""

import argparse
import os
import re
from collections import Counter

# приставки (len>=2), сортируются от длинных к коротким
PREFIXES_DEFAULT = [
    "пере", "пред", "пре", "при", "про", "раз", "рас", "роз", "рос", "воз", "вос",
    "вз", "вс", "без", "бес", "над", "под", "обез", "обес", "об", "от", "на", "за",
    "до", "по", "вы", "из", "ис", "низ", "нис", "недо", "не", "со", "сверх",
    "анти", "контр", "супер", "меж", "около",
]
# постфиксы
POSTFIX = ["ся", "сь"]
# продуктивные суффиксы; глагольные — ВМЕСТЕ с инфинитивом/номинализацией
# (голый -ть не снимаем, иначе рушится 'зать'); снимаются итеративно справа
SUFFIXES_DEFAULT = [
    "изировать", "ировать", "изирование", "ирование", "овать", "ование",
    "евать", "евание", "ывать", "ывание", "ивать", "ивание",
    "тельность", "ность", "ость", "тель", "ение", "ание", "ство",
    "ник", "чик", "щик", "ация", "изация", "изм", "ист", "еск",
    "чат", "лив", "чив", "ушк", "юшк", "ышк", "онок", "ёнок",
]
MIN_ROOT = 2

VOWELS = set("аеёиоуыэюя")
SONOR = set("йлмнр")


def log(*a):
    print(*a, flush=True)


def has_vowel(s):
    return any(c in VOWELS for c in s)


# ------------------------- слогораздел корня ------------------------------ #
def oracle_split(w):
    vpos = [k for k, c in enumerate(w) if c in VOWELS]
    if len(vpos) <= 1:
        return [w] if w else []
    bounds = []
    for a, b in zip(vpos, vpos[1:]):
        cons = w[a + 1:b]
        m = len(cons)
        if m <= 1:
            cut = a + 1
        elif cons[0] in SONOR and cons[1] not in SONOR:
            cut = a + 2
        else:
            cut = a + 1
        bounds.append(cut)
    parts, prev = [], 0
    for cut in bounds:
        parts.append(w[prev:cut])
        prev = cut
    parts.append(w[prev:])
    return [p for p in parts if p]


# ------------------------- гибрид ----------------------------------------- #
def make_segmenter(prefixes, suffixes, keep_affix_whole=True):
    prefixes = sorted(prefixes, key=len, reverse=True)
    suffixes = sorted(suffixes, key=len, reverse=True)

    def peel_suffixes(core):
        tail = []
        while True:
            hit = None
            for s in suffixes:
                if (core.endswith(s) and len(core) - len(s) >= MIN_ROOT
                        and has_vowel(core[:-len(s)])):
                    hit = s
                    break
            if not hit:
                break
            tail.insert(0, hit)
            core = core[:-len(hit)]
        return core, tail

    def emit(affix):
        return [affix] if keep_affix_whole else oracle_split(affix)

    def segment(w):
        core, pre, post = w, None, None
        for p in prefixes:
            if core.startswith(p) and len(core) - len(p) >= 2:
                pre, core = p, core[len(p):]
                break
        for pf in POSTFIX:
            if core.endswith(pf) and len(core) - len(pf) >= 2:
                post, core = pf, core[:-len(pf)]
                break
        core, tail = peel_suffixes(core)
        out = []
        if pre:
            out += emit(pre)
        out += oracle_split(core)
        for s in tail:
            out += emit(s)
        if post:
            out += emit(post)
        return out

    return segment


# ------------------------- корпус (с кэшем) ------------------------------- #
def collect_words(chunks, cache, first, last, word_re, min_len, use_cache):
    if use_cache and os.path.exists(cache):
        log(f"Читаю кэш слов: {cache}")
        with open(cache, encoding="utf-8") as f:
            words = [w for w in f.read().split("\n") if w]
        log(f"  слов из кэша: {len(words):,}")
        return words
    log(f"Читаю чанки {first}..{last} (разово, потом из кэша)...")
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


# ------------------------- CLI -------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="Морфемо-сохраняющая слоговая разбивка.")
    p.add_argument("--chunks", default=os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')), 'data', 'corpus', 'chunks_584'),
                   help="каталог с чанками chunk_000000.txt ...")
    p.add_argument("--cache", default=os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')), 'data', 'work', 'part05', 'syllab', 'uniq_words.txt'),
                   help="файл кэша уникальных слов")
    p.add_argument("--no-cache", action="store_true", help="перечитать чанки, игнорируя кэш")
    p.add_argument("--first", type=int, default=2, help="первый чанк")
    p.add_argument("--last", type=int, default=2, help="последний чанк")
    p.add_argument("--word-re", default=r"[а-яёА-ЯЁ]+", help="regex слова")
    p.add_argument("--min-len", type=int, default=2, help="мин. длина слова")
    p.add_argument("--min-count", type=int, default=5, help="порог частоты для 'ядра' словаря")
    p.add_argument("--extra-prefixes", nargs="*", default=[], help="добавить свои приставки")
    p.add_argument("--extra-suffixes", nargs="*", default=[], help="добавить свои суффиксы")
    p.add_argument("--no-suffixes", action="store_true",
                   help="не снимать суффиксы (только приставки и -ся)")
    p.add_argument("--syllabify-affixes", action="store_true",
                   help="слогировать и аффиксы тоже (по умолчанию они целые)")
    p.add_argument("--log-every", type=int, default=100000, help="частота строк прогресса (0 — молча)")
    p.add_argument("--save-vocab", default=None, help="файл для сохранения словаря (json)")
    p.add_argument("--sample", nargs="+",
                   default=["молоко", "рассказать", "отвязаться", "переезд",
                            "программировать", "перечитывать", "строительство",
                            "готовность", "приход", "расход"],
                   help="слова для показа примеров")
    return p.parse_args()


def run(args):
    words = collect_words(args.chunks, args.cache, args.first, args.last,
                          args.word_re, args.min_len, not args.no_cache)
    prefixes = PREFIXES_DEFAULT + list(args.extra_prefixes)
    suffixes = [] if args.no_suffixes else SUFFIXES_DEFAULT + list(args.extra_suffixes)
    segment = make_segmenter(prefixes, suffixes, keep_affix_whole=not args.syllabify_affixes)
    plain = make_segmenter([], [], keep_affix_whole=True)   # чистый оракул для сравнения

    vocab = Counter()
    nseg = changed = 0
    n = len(words)
    for i, w in enumerate(words, 1):
        parts = segment(w)
        for s in parts:
            vocab[s] += 1
        nseg += len(parts)
        if parts != plain(w):
            changed += 1
        if args.log_every and i % args.log_every == 0:
            log(f"  сегментация: {i:,}/{n:,}")

    core = sum(1 for c in vocab.values() if c >= args.min_count)
    log(f"\nслов:            {n:,}")
    log(f"словарь (всего): {len(vocab):,}")
    log(f"ядро (>= {args.min_count}):   {core:,}")
    log(f"сег/слово:       {nseg / n:.2f}")
    log(f"морфемный шов изменил разбивку у: {changed:,} слов ({changed / n:.0%})")

    if args.save_vocab:
        import json
        d = os.path.dirname(args.save_vocab)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.save_vocab, "w", encoding="utf-8") as f:
            json.dump(dict(vocab.most_common()), f, ensure_ascii=False)
        log(f"словарь сохранён: {args.save_vocab}")

    log("\nпримеры:")
    for w in args.sample:
        log(f"  {w:16s} -> {'·'.join(segment(w))}")


if __name__ == "__main__":
    run(parse_args())
