"""
branching_syllabifier.py
========================
Сегментация слов по двусторонней частотности подстрок (метод Олега).

  Массив 1 (прямой):  падение частоты продолжения начала  w[:k] -> w[:k+1]  -> ПРАВЫЕ границы.
  Массив 2 (обратный): падение частоты продолжения конца   w[k:] -> w[k-1:]  -> ЛЕВЫЕ границы.
  Граница = локальный максимум сигнала падения.

Режимы (mode):
  'forward'   — только массив 1
  'backward'  — только массив 2
  'union'     — объединение границ обоих массивов (по отдельности, потом вместе)
  'sum'       — старое поведение: локальные максимумы суммы массивов

Только счётчики подстрок, O(len) на слово. Прогресс отключаемый; без tqdm печати в цикле нет.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable

import numpy as np

try:
    from tqdm.auto import tqdm
    _HAS_TQDM = True
except Exception:
    _HAS_TQDM = False


def _iter(seq, desc, progress):
    if progress and _HAS_TQDM:
        return tqdm(seq, total=len(seq), desc=desc)
    return seq


class FreqExtremaSyllabifier:
    """rel — относительный порог (доля от макс. сигнала в слове);
    sharpen — обострение экстремумов (score**sharpen после нормировки);
    mode — 'forward' | 'backward' | 'union' | 'sum'."""

    def __init__(self, rel=0.5, sharpen=1.0, mode="union", progress=True):
        assert mode in ("forward", "backward", "union", "sum"), mode
        self.rel = rel
        self.sharpen = sharpen
        self.mode = mode
        self.progress = progress
        self.prefix = Counter()
        self.suffix = Counter()
        self.n_words = 0

    def fit(self, words):
        words = list(words)
        self.n_words = len(words)
        for w in _iter(words, "fit (частоты)", self.progress):
            for i in range(1, len(w) + 1):
                self.prefix[w[:i]] += 1
                self.suffix[w[-i:]] += 1
        return self

    # ---- два раздельных сигнала падения --------------------------------- #
    def _signals(self, w):
        L = len(w)
        s_fwd = np.zeros(L + 1)   # массив 1: падение продолжения начала
        s_bwd = np.zeros(L + 1)   # массив 2: падение продолжения конца
        for k in range(1, L):
            s_fwd[k] = 1.0 - self.prefix[w[:k + 1]] / max(self.prefix[w[:k]], 1)
            s_bwd[k] = 1.0 - self.suffix[w[k - 1:]] / max(self.suffix[w[k:]], 1)
        return s_fwd, s_bwd

    def _local_max_cuts(self, s, L):
        mx = s.max() or 1.0
        s_norm = (s / mx) ** self.sharpen
        return {k for k in range(1, L)
                if s[k] > 0 and s[k] >= s[k - 1] and s[k] >= s[k + 1] and s_norm[k] >= self.rel}

    # ---- три массива из описания (для инспекции) ------------------------- #
    def freq_arrays(self, w):
        L = len(w)
        a1 = np.array([self.prefix.get(w[:i + 1], 0) for i in range(L)], float)
        a2 = np.array([self.suffix.get(w[i:], 0) for i in range(L)], float)
        a3 = a1 / max(self.n_words, 1) + a2 / max(self.n_words, 1)
        return a1, a2, a3

    # ---- сегментация ----------------------------------------------------- #
    def cut_positions(self, w):
        L = len(w)
        if L <= 1:
            return set()
        s_fwd, s_bwd = self._signals(w)
        if self.mode == "forward":
            return self._local_max_cuts(s_fwd, L)
        if self.mode == "backward":
            return self._local_max_cuts(s_bwd, L)
        if self.mode == "union":
            return self._local_max_cuts(s_fwd, L) | self._local_max_cuts(s_bwd, L)
        # sum
        return self._local_max_cuts(s_fwd + s_bwd, L)

    def segment(self, w):
        if len(w) <= 1:
            return [w]
        parts, prev = [], 0
        for k in sorted(self.cut_positions(w)):
            parts.append(w[prev:k])
            prev = k
        parts.append(w[prev:])
        return parts

    def build_vocab(self, words, min_count=1, progress=None):
        words = list(words)
        show = self.progress if progress is None else progress
        vocab = Counter()
        for w in _iter(words, "сегментация", show):
            for part in self.segment(w):
                vocab[part] += 1
        if min_count > 1:
            vocab = Counter({s: c for s, c in vocab.items() if c >= min_count})
        return vocab


# --------------------------------------------------------------------------- #
#  эталон для оценки: правило русского слогораздела
# --------------------------------------------------------------------------- #
class RuleBasedRuOracle:
    VOWELS = set("аеёиоуыэюя")
    SONOR = set("йлмнр")

    def split(self, word):
        w = word.lower()
        vpos = [k for k, c in enumerate(w) if c in self.VOWELS]
        if len(vpos) <= 1:
            return [w]
        bounds = []
        for a, b in zip(vpos, vpos[1:]):
            cons = w[a + 1:b]
            m = len(cons)
            if m <= 1:
                cut = a + 1
            elif cons[0] in self.SONOR and cons[1] not in self.SONOR:
                cut = a + 2
            else:
                cut = a + 1
            bounds.append(cut)
        parts, prev = [], 0
        for cut in bounds:
            parts.append(w[prev:cut])
            prev = cut
        return [p for p in parts if p]

    def cut_positions(self, w):
        cuts, pos = set(), 0
        for p in self.split(w)[:-1]:
            pos += len(p)
            cuts.add(pos)
        return cuts
