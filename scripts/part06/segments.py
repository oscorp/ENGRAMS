# -*- coding: utf-8 -*-
"""
segments.py — правило нарезки потока на отрезки и выбор пар на ранге R.

Это часть моего общего модуля common_v4.py, которым собирались все матрицы v3,
без упаковки морфологии (она описана в части 4).

ПРАВИЛО (через число разделителей между p и q = p+R):
  cs[k] = сколько разделителей на позициях [0, k-1]
  число разделителей на отрезке [a, b] включительно = cs[b+1] - cs[a]

  hinge : разделителей СТРОГО МЕЖДУ p и q нет  → cs[q]   - cs[p+1] == 0
          (знак = последний токен предыдущего отрезка И первый следующего:
           получает и строку, и столбец в ΔF_R)
  close : разделителей в [p, q-1] нет          → cs[q]   - cs[p]   == 0
          (знак замыкает отрезок: только столбец, строки нет)
  drop  : разделителей в [p, q] нет            → cs[q+1] - cs[p]   == 0
          (знак выброшен: ни строки, ни столбца)

Правило одно и живёт здесь: все сборщики матриц и памяти зовут pair_positions()
отсюда и не реализуют нарезку у себя.
"""
from __future__ import annotations
import numpy as np

# ─────────────────────────────────────────────────────────────
# РАЗДЕЛИТЕЛИ (; и : я включил в границы отдельным решением)
# ─────────────────────────────────────────────────────────────
SEPARATOR_CHARS = [
    ".", "!", "?", "…",
    ",", ";", ":",
    "—", "–",
    "(", ")", "[", "]",
    "«", "»", '"',
]

SENTENCE_END_CHARS = [".", "!", "?", "…"]

PUNCT_MODES = ("hinge", "close", "drop")
PUNCT_MODE_DEFAULT = "hinge"
MIN_SEGMENT_LEN = 2


def build_separator_ids(lemma2id) -> set:
    return {lemma2id[c] for c in SEPARATOR_CHARS if c in lemma2id}


def sep_cumsum(tokens, sep_ids):
    """cs[k] = число разделителей на позициях [0, k-1]. len(cs) = N+1."""
    tok = np.asarray(tokens)
    sep_arr = np.fromiter(sep_ids, dtype=np.int64, count=len(sep_ids))
    is_sep = np.isin(tok, sep_arr)
    cs = np.zeros(len(tok) + 1, dtype=np.int64)
    np.cumsum(is_sep, out=cs[1:])
    return cs, is_sep


def pair_positions(cs, R, mode=PUNCT_MODE_DEFAULT):
    """
    🔴 ЕДИНСТВЕННЫЙ источник правды о том, какие пары учитывать.

    cs   : результат sep_cumsum (длина N+1)
    R    : ранг (дистанция), R >= 1
    mode : 'hinge' | 'close' | 'drop'

    Возвращает массив ЛЕВЫХ позиций p (правые — p + R).
    """
    N = len(cs) - 1
    if R < 1 or R >= N:
        return np.empty(0, dtype=np.int64)

    p = np.arange(N - R, dtype=np.int64)
    q = p + R

    if mode == "hinge":
        n_sep = cs[q] - cs[p + 1]
    elif mode == "close":
        n_sep = cs[q] - cs[p]
    elif mode == "drop":
        n_sep = cs[q + 1] - cs[p]
    else:
        raise ValueError(f"Неизвестный punct-mode: {mode!r} (ожидается {PUNCT_MODES})")

    return p[n_sep == 0]


# ─────────────────────────────────────────────────────────────
# ЭТАЛОННАЯ (медленная) реализация — только для автотеста
# ─────────────────────────────────────────────────────────────
def split_by_punct(tokens, sep_ids, mode=PUNCT_MODE_DEFAULT, min_len=MIN_SEGMENT_LEN):
    """Отрезки как списки ПОЗИЦИЙ. Эталон для self_test, в проде не использовать."""
    segments, cur = [], []
    for pos, t in enumerate(tokens):
        if int(t) in sep_ids:
            if mode in ("close", "hinge"):
                cur.append(pos)
            if len(cur) >= min_len:
                segments.append(cur)
            cur = [pos] if mode == "hinge" else []
        else:
            cur.append(pos)
    if len(cur) >= min_len:
        segments.append(cur)
    return segments


def _pairs_from_segments(segments, R):
    out = set()
    for seg in segments:
        for k in range(len(seg) - R):
            if seg[k + R] - seg[k] == R:      # отрезки непрерывны
                out.add(seg[k])
    return out


def self_test(verbose=True):
    """Доказывает эквивалентность pair_positions и split_by_punct во всех режимах."""
    rng = np.random.default_rng(0)
    sep_ids = {1, 2, 3}
    ok = True
    for trial in range(50):
        N = int(rng.integers(5, 120))
        toks = rng.integers(0, 12, size=N)
        cs, _ = sep_cumsum(toks, sep_ids)
        for mode in PUNCT_MODES:
            segs = split_by_punct(toks, sep_ids, mode)
            for R in range(1, 8):
                a = set(pair_positions(cs, R, mode).tolist())
                b = _pairs_from_segments(segs, R)
                if a != b:
                    ok = False
                    if verbose:
                        print(f"  ✗ РАСХОЖДЕНИЕ mode={mode} R={R} trial={trial}")
                        print(f"    только вектор: {sorted(a - b)}")
                        print(f"    только эталон: {sorted(b - a)}")
                    return False
    if verbose:
        print("  ✓ self_test: pair_positions == split_by_punct во всех режимах (50 прогонов)")
    return ok


if __name__ == '__main__':
    print("segments self-test")
    assert self_test(), "ЭКВИВАЛЕНТНОСТЬ НАРУШЕНА"
    # демонстрация: Она шла по улице , а он стоял у окна .
    lem = {'она': 10, 'идти': 11, 'по': 12, 'улица': 13, ',': 2, 'а': 14,
           'он': 15, 'стоять': 16, 'у': 17, 'окно': 18, '.': 1}
    inv = {v: k for k, v in lem.items()}
    toks = np.array([10, 11, 12, 13, 2, 14, 15, 16, 17, 18, 1])
    sep = build_separator_ids(lem)
    cs, _ = sep_cumsum(toks, sep)
    for mode in PUNCT_MODES:
        print(f"\n  {mode}:")
        for R in (1, 2):
            p = pair_positions(cs, R, mode)
            pr = [f"{inv[int(toks[x])]}→{inv[int(toks[x+R])]}" for x in p]
            print(f"    R={R}: {len(p):2} пар   {'  '.join(pr)}")
