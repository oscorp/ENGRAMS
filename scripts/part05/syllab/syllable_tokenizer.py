"""
syllable_tokenizer.py
=====================
Самообучающийся токенизатор русского текста, который собирает словарь слогов
и учится разбивать слова на слоги.

Идея (перенос из наивного прототипа, переписанный начисто):

  1. bootstrap (unsupervised): первичная гипотеза разбиения по частотам биграмм
     символов; для каждого слога копится "позиционная плотность" — где в слове он
     обычно стоит — и счётчик появлений;
  2. review / train (supervised): внешний ОРАКУЛ (человек в консоли ИЛИ база/сервис
     разбивки) подтверждает правильную разбивку. Верные слоги подкрепляются,
     слоги из отвергнутых вариантов понижаются. Параллельно копятся:
        - триплеты слогов (prev, cur, next)  — синтагматика слогов,
        - "коннекторы" (последняя буква слога + первая буква следующего) и их триплеты.

Каналы статистики (Store) одинаковы для слогов и коннекторов, поэтому весь
апдейт/скоринг обобщён.

Отличия от прототипа (осознанные исправления, помечены [FIX]):
  [FIX] триплеты — разреженный Counter по (prev,cur,next) вместо плотного 3D-массива
        (у прототипа он объявлялся размером до 4000^3 и порядок индексов при записи
        и чтении не совпадал);
  [FIX] позиции коннекторов масштабируются в [0, array_size) как у слогов
        (в прототипе брались сырые индексы символов и выходили за длину массива);
  [FIX] инвертированный индекс слог->слова строится один раз (с ограничением
        по числу примеров), а не пересчитывается перебором всего словаря;
  оракул вынесен в интерфейс: ConsoleOracle (человек) и RuleBasedRuOracle
  (авто-разбивка по слогоразделу) взаимозаменяемы; сюда же встанет база/сервис.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional, Protocol, Sequence

import numpy as np

try:
    from tqdm.auto import tqdm            # прогресс-бар (Jupyter/консоль)
except Exception:                          # фолбэк без tqdm
    def tqdm(it=None, total=None, desc="", **kw):
        if it is None:
            return None
        step = max((total or 0) // 20, 1) if total else 100000
        for i, x in enumerate(it, 1):
            if i % step == 0:
                print(f"  {desc}: {i:,}" + (f"/{total:,}" if total else ""), flush=True)
            yield x


# --------------------------------------------------------------------------- #
#  Конфигурация
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    array_size: int = 40            # разрешение позиционной плотности слога в слове
    gain: int = 1                   # базовое подкрепление (bootstrap)
    reinforce: int = 1000           # подкрепление подтверждённого слога
    compromise: int = -1000         # мягкое понижение конкурентов
    remove: int = -1_000_000        # запрет слога в данной позиции
    min_review_len: int = 4         # слоги длиннее — кандидаты на ручную проверку
    max_index_examples: int = 200   # сколько слов-примеров хранить на слог
    max_enum_candidates: int = 64   # предел числа переборных разбиений
    max_enum_word_len: int = 20     # длиннее — перебор не запускаем (только эвристика)
    word_re: str = r"[а-яёА-ЯЁ]+"   # что считать словом

    def compile_word_re(self) -> re.Pattern:
        return re.compile(self.word_re)


# --------------------------------------------------------------------------- #
#  Хранилище статистики одного канала (слоги ИЛИ коннекторы)
# --------------------------------------------------------------------------- #
@dataclass
class Store:
    density: dict[str, np.ndarray] = field(default_factory=dict)   # токен -> плотность позиций
    count: dict[str, int] = field(default_factory=dict)           # токен -> подтверждённые появления
    sid: dict[str, int] = field(default_factory=dict)             # токен -> целочисленный id
    tri: Counter = field(default_factory=Counter)                 # (prev,cur,next) id -> счёт
    tri_prev: Counter = field(default_factory=Counter)            # prev id -> суммарная масса (знаменатель)

    def ensure_id(self, tok: str) -> int:
        return self.sid.setdefault(tok, len(self.sid))


# --------------------------------------------------------------------------- #
#  Интерфейс оракула разбивки
# --------------------------------------------------------------------------- #
class Oracle(Protocol):
    """Возвращает правильную разбивку слова на слоги.

    Контракт:
      - список слогов (list[str])  — принять эту разбивку;
      - None                        — пропустить слово;
      - "STOP"                      — прекратить обучение.
    Аргумент ranked (опционально) — ранжированные кандидаты [(score, split), ...].
    """
    def split(self, word: str, ranked: Optional[Sequence] = None): ...


# --------------------------------------------------------------------------- #
#  Токенизатор
# --------------------------------------------------------------------------- #
class SyllableTokenizer:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.syl = Store()                  # канал слогов
        self.con = Store()                  # канал коннекторов
        self.bigram: Counter = Counter()    # частоты биграмм символов (для эвристики)
        self.index: dict[str, set[str]] = {}  # слог -> слова-примеры (ограниченно)
        # агрегированная статистика длин
        self.avg_syl_per_word: float = 1.0
        self.avg_syl_len: float = 1.0
        self.max_syl_per_word: int = 1
        self._len_n = 0          # бегущие счётчики для средних (без хранения списка)
        self._len_tot_syl = 0
        self._len_tot_len = 0

    # ---------------- эвристическая разбивка (bootstrap) ------------------- #
    def split_by_frequency(self, word: str) -> list[str]:
        """Первичная гипотеза: граница ставится в 'провал' частоты биграмм.
        Перенос исходной word2slogi (тот же результат, чистая реализация)."""
        if len(word) <= 1:
            return [word] if word else []
        bg = [word[i:i + 2] for i in range(len(word) - 1)]
        freq = {b: self.bigram.get(b, 1) for b in bg}
        marked = list(bg)
        for i in range(len(bg) - 1):
            if freq[bg[i]] > freq[bg[i + 1]]:
                marked[i + 1] = "-" + marked[i + 1][1]      # 1-я буква уходит влево
            elif freq[bg[i]] < freq[bg[i + 1]]:
                marked[i] = marked[i][0] + "-"              # 2-я буква уходит вправо
        marked = [m for m in marked if m != "--"]
        while any("-" in m for m in marked):
            marked = self._merge(marked)
        return marked

    @staticmethod
    def _merge(frag: list[str]) -> list[str]:
        i = 0
        while i < len(frag):
            if "-" not in frag[i]:
                if i + 1 < len(frag) and frag[i + 1].startswith("-"):
                    frag[i] += frag[i + 1][1:]
                    frag[i + 1] = "--"
                if i > 0 and frag[i - 1].endswith("-"):
                    frag[i] = frag[i - 1][:-1] + frag[i]
                    frag[i - 1] = "--"
            i += 1
            frag = [f for f in frag if f != "--"]
        return frag

    # ---------------- позиции и апдейт плотности --------------------------- #
    def _span(self, prefix_len: int, tok_len: int, word_len: int) -> tuple[int, int]:
        a = round(self.cfg.array_size * (prefix_len - tok_len) / max(word_len, 1))
        b = round((self.cfg.array_size - 1) * prefix_len / max(word_len, 1))
        a = max(0, min(a, self.cfg.array_size))
        b = max(a, min(b, self.cfg.array_size))
        return a, b

    def _reinforce(self, store: Store, tok: str, a: int, b: int, reward: int) -> None:
        """Насыщающееся подкрепление плотности и счётчика (семантика прототипа)."""
        cfg = self.cfg
        if tok not in store.density:
            store.density[tok] = np.zeros(cfg.array_size, dtype=np.int64)
            store.count[tok] = 0
            store.ensure_id(tok)
            store.density[tok][a:b] += reward
            store.count[tok] += reward
            return
        d = store.density[tok]
        if reward == cfg.remove:
            d[a:b] = cfg.remove
            return
        seg = d[a:b]
        c = store.count[tok]
        if reward > 0:
            boost = (seg < reward) & (seg > cfg.compromise)
            d[a:b] = np.where(boost, seg + reward + 1, seg + 1)
            store.count[tok] = c + (reward + 1 if (cfg.compromise < c < reward) else 1)
        elif reward < 0:
            damp = (seg > reward) & (seg < cfg.reinforce)
            d[a:b] = np.where(damp, seg + reward + 1, seg + 1)
            store.count[tok] = c + (reward + 1 if (reward < c < cfg.reinforce) else 1)

    def _observe_split(self, store: Store, split: Sequence[str], reward: int,
                       remember_index: bool = False) -> None:
        word = "".join(split)
        prefix = ""
        for tok in split:
            prefix += tok
            a, b = self._span(len(prefix), len(tok), len(word))
            self._reinforce(store, tok, a, b, reward)
            if remember_index:
                bucket = self.index.setdefault(tok, set())
                if len(bucket) < self.cfg.max_index_examples:
                    bucket.add(word)

    # ---------------- коннекторы ------------------------------------------- #
    def _connectors(self, split: Sequence[str]) -> list[tuple[str, int]]:
        """Стыки слогов: (последняя буква + первая буква следующего, позиция стыка)."""
        padded = [" ", *split, " "]
        cons, pos = [], 0
        for i in range(len(padded) - 1):
            pos += len(padded[i])
            cons.append((padded[i][-1] + padded[i + 1][0], pos))
        return cons

    def _observe_connectors(self, split: Sequence[str], reward: int) -> None:
        word_len = max(len("".join(split)), 1)
        prev = " "
        seq_ids: list[int] = []
        for con, pos in self._connectors(split):
            c = round((self.cfg.array_size - 1) * pos / word_len)   # [FIX] масштаб позиции
            a = max(c - 1, 0)
            b = min(c + 1, self.cfg.array_size)
            self._reinforce(self.con, con, a, b, reward)
            seq_ids.append(self.con.ensure_id(con))
        self._update_triplets(self.con, [" ", *[c for c, _ in self._connectors(split)], " "], reward)

    # ---------------- триплеты (разреженные) ------------------------------- #
    def _update_triplets(self, store: Store, tokens: Sequence[str], reward: int) -> None:
        for i in range(1, len(tokens) - 1):
            ids = (store.ensure_id(tokens[i - 1]),
                   store.ensure_id(tokens[i]),
                   store.ensure_id(tokens[i + 1]))
            store.tri[ids] += reward
            store.tri_prev[ids[0]] += reward

    def _triplet_prob(self, store: Store, prev: str, cur: str, nxt: str) -> float:
        pi = store.sid.get(prev)
        if pi is None:
            return 0.0
        denom = store.tri_prev.get(pi, 0)
        if denom <= 0:
            return 0.0
        key = (pi, store.sid.get(cur, -1), store.sid.get(nxt, -1))
        return store.tri.get(key, 0) / denom

    # ---------------- скоринг разбивки ------------------------------------- #
    def score(self, split: Sequence[str]) -> tuple[float, bool]:
        """Оценка близости разбивки к 'подтверждённой'. Возвращает (score, killed)."""
        cfg = self.cfg
        if not split:
            return cfg.remove, True
        padded = [" ", *split, " "]
        word = "".join(split)
        s_count = s_pos = s_seq = 0.0
        prefix = ""
        for i in range(1, len(padded) - 1):
            tok = padded[i]
            if self.syl.count.get(tok, 0) <= cfg.remove // 2:      # слог фактически запрещён
                return cfg.remove, True
            s_seq += self._triplet_prob(self.syl, padded[i - 1], tok, padded[i + 1])
            s_count += self.syl.count.get(tok, 0) / (cfg.reinforce * len(padded))
            prefix += tok
            a, b = self._span(len(prefix), len(tok), len(word))
            dens = self.syl.density.get(tok)
            if dens is not None:
                norm = max(len(tok) / max(len(word), 1), 1e-9) * cfg.reinforce
                s_pos += float(dens[a:b].sum()) / norm

        s_con = self._score_connectors(split)
        s_stat = self._score_length(split)
        return s_count + s_pos + s_seq + s_con + s_stat, False

    def _score_connectors(self, split: Sequence[str]) -> float:
        cfg = self.cfg
        cons = self._connectors(split)
        toks = [" ", *[c for c, _ in cons], " "]
        s = 0.0
        word_len = max(len("".join(split)), 1)
        for i in range(1, len(toks) - 1):
            con = toks[i]
            if self.con.count.get(con, 0) <= cfg.remove // 2:
                return cfg.remove
            s += self._triplet_prob(self.con, toks[i - 1], con, toks[i + 1])
            s += self.con.count.get(con, 0) / (cfg.reinforce * len(toks))
            pos = cons[i - 1][1]
            c = round((cfg.array_size - 1) * pos / word_len)
            a, b = max(c - 1, 0), min(c + 1, cfg.array_size)
            dens = self.con.density.get(con)
            if dens is not None:
                s += float(dens[a:b].sum()) / cfg.reinforce
        return s

    def _score_length(self, split: Sequence[str]) -> float:
        cfg = self.cfg
        n = len(split)
        # штраф за отклонение числа слогов и длины слогов от средних по корпусу
        num = -abs(n - self.avg_syl_per_word) * cfg.reinforce
        length = -sum(abs(len(s) - self.avg_syl_len) for s in split) * abs(cfg.compromise)
        return num + length

    # ---------------- перебор разбиений известным словарём ----------------- #
    def enumerate_splits(self, word: str) -> list[list[str]]:
        if len(word) > self.cfg.max_enum_word_len:
            return []
        # односимвольные слоги в переборе не участвуют — иначе разбивка уезжает к буквам
        vocab = tuple(k for k in self.syl.density.keys() if len(k) >= 2)
        results: list[list[str]] = []

        def rec(s: str, acc: list[str]):
            if len(results) >= self.cfg.max_enum_candidates:
                return
            if not s:
                results.append(list(acc))
                return
            for syl in vocab:
                if s.startswith(syl):
                    acc.append(syl)
                    rec(s[len(syl):], acc)
                    acc.pop()

        rec(word, [])
        return results

    def candidates(self, word: str) -> list[list[str]]:
        cands = self.enumerate_splits(word)
        heur = self.split_by_frequency(word)
        if heur and heur not in cands:
            cands.append(heur)
        return cands or [heur]

    def rank(self, splits: Sequence[Sequence[str]]) -> list[tuple[float, list[str]]]:
        scored = []
        for sp in splits:
            score, killed = self.score(sp)
            if not killed:
                scored.append((score, list(sp)))
        scored.sort(key=lambda t: t[0], reverse=True)
        return scored

    # ---------------- обучение --------------------------------------------- #
    def fit_bigrams(self, words) -> None:
        words = list(words)
        for w in tqdm(words, total=len(words), desc='биграммы'):
            seen = set()
            for i in range(len(w) - 1):
                bg = w[i:i + 2]
                if bg not in seen:                 # раз на слово, как в прототипе
                    self.bigram[bg] += 1
                    seen.add(bg)

    def bootstrap(self, words: Iterable[str]) -> None:
        """Unsupervised: эвристическая разбивка + плотность/счётчик/индекс."""
        words = list(words)
        for w in tqdm(words, total=len(words), desc='bootstrap'):
            split = self.split_by_frequency(w)
            self._observe_split(self.syl, split, self.cfg.gain, remember_index=True)

    def _record_length(self, split: Sequence[str]) -> None:
        word_len = len("".join(split))
        if word_len == 0:
            return
        self._len_n += 1                     # инкрементально, без пересчёта всего списка
        self._len_tot_syl += len(split)
        self._len_tot_len += word_len
        self.max_syl_per_word = max(self.max_syl_per_word, len(split))
        self.avg_syl_per_word = self._len_tot_syl / self._len_n
        self.avg_syl_len = self._len_tot_len / max(self._len_tot_syl, 1)

    def apply_correction(self, word: str, correct: Sequence[str],
                         rejected: Sequence[Sequence[str]] = ()) -> None:
        """Подтверждаем верную разбивку и понижаем слоги из отвергнутых вариантов."""
        correct = list(correct)
        self._record_length(correct)
        # подкрепляем верную разбивку по всем каналам
        self._observe_split(self.syl, correct, self.cfg.reinforce, remember_index=True)
        self._update_triplets(self.syl, [" ", *correct, " "], reward=1)
        self._observe_connectors(correct, self.cfg.reinforce)
        # контраст: слоги из отвергнутых разбиений, которых нет в верной, понижаем
        correct_set = set(correct)
        for cand in rejected:
            for syl in set(cand) - correct_set:
                if syl in self.syl.density:
                    c = self.syl.count.get(syl, 0)
                    self.syl.count[syl] = c + self.cfg.compromise

    def review(self, oracle: Oracle, checked_path: Path | None = None) -> None:
        """Supervised-ревизия подозрительных длинных слогов (аналог исходного supervised()).
        Подходит для человека-в-цикле."""
        checked = self._load_checked(checked_path)
        for syl in list(self.syl.density.keys()):
            if syl in checked or len(syl) < self.cfg.min_review_len or self.syl.count.get(syl, 0) <= 0:
                continue
            for word in list(self.index.get(syl, ())):
                if syl not in self.split_by_frequency(word):
                    continue
                cands = self.candidates(word)
                ranked = self.rank(cands)
                answer = oracle.split(word, ranked)
                if answer is None:
                    continue
                if answer == "STOP":
                    self._save_checked(checked, checked_path)
                    return
                self.apply_correction(word, answer, rejected=cands)
            checked.add(syl)
            self._save_checked(checked, checked_path)

    def train_with_oracle(self, words: Iterable[str], oracle: Oracle,
                          log_every: int = 100_000) -> None:
        """Автоматическое обучение: для каждого слова берём разбивку у оракула и
        подкрепляем её. Основной путь для прогонки по большому корпусу."""
        words = list(words)
        n = 0
        for w in tqdm(words, total=len(words), desc='обучение оракулом'):
            answer = oracle.split(w)
            if answer in (None, "STOP") or not answer:
                if answer == "STOP":
                    break
                continue
            self.apply_correction(w, answer)
            n += 1
            if log_every and n % log_every == 0:
                print(f"  обучено слов: {n:,} | слогов в словаре: {len(self.syl.density):,}")

    # ---------------- инференс --------------------------------------------- #
    def tokenize(self, word: str) -> list[str]:
        ranked = self.rank(self.candidates(word))
        return ranked[0][1] if ranked else self.split_by_frequency(word)

    # ---------------- сохранение / загрузка -------------------------------- #
    def save(self, data_dir: str | Path) -> None:
        d = Path(data_dir)
        d.mkdir(parents=True, exist_ok=True)
        _save_store(self.syl, d, "syllables")
        _save_store(self.con, d, "connectors")
        _write_json(d / "bigram.json", dict(self.bigram))
        _write_json(d / "index.json", {k: sorted(v) for k, v in self.index.items()})
        _write_json(d / "stats.json", {
            "avg_syl_per_word": self.avg_syl_per_word,
            "avg_syl_len": self.avg_syl_len,
            "max_syl_per_word": self.max_syl_per_word,
        })

    @classmethod
    def load(cls, data_dir: str | Path, cfg: Config | None = None) -> "SyllableTokenizer":
        d = Path(data_dir)
        t = cls(cfg)
        t.syl = _load_store(d, "syllables")
        t.con = _load_store(d, "connectors")
        t.bigram = Counter(_read_json(d / "bigram.json", {}))
        t.index = {k: set(v) for k, v in _read_json(d / "index.json", {}).items()}
        st = _read_json(d / "stats.json", {})
        t.avg_syl_per_word = st.get("avg_syl_per_word", 1.0)
        t.avg_syl_len = st.get("avg_syl_len", 1.0)
        t.max_syl_per_word = st.get("max_syl_per_word", 1)
        return t

    # ---------------- служебное -------------------------------------------- #
    @staticmethod
    def _load_checked(path: Path | None) -> set[str]:
        if path and Path(path).exists():
            return set(Path(path).read_text(encoding="utf-8").split())
        return set()

    @staticmethod
    def _save_checked(checked: set[str], path: Path | None) -> None:
        if path:
            Path(path).write_text("\n".join(sorted(checked)), encoding="utf-8")


# --------------------------------------------------------------------------- #
#  Оракулы
# --------------------------------------------------------------------------- #
class ConsoleOracle:
    """Человек-в-цикле: показывает ранжированные варианты и читает ответ."""
    def split(self, word: str, ranked: Optional[Sequence] = None):
        print(f"\nСлово: {word}")
        if ranked:
            for i, (sc, sp) in enumerate(ranked, 1):
                print(f"  {i}. {' · '.join(sp)}   (score={sc:.3f})")
        raw = input("Enter=принять #1 | № | слоги через пробел | s=пропуск | stop: ").strip()
        if raw == "":
            return ranked[0][1] if ranked else None
        low = raw.lower()
        if low == "s":
            return None
        if low == "stop":
            return "STOP"
        if raw.isdigit() and ranked:
            k = int(raw) - 1
            return ranked[k][1] if 0 <= k < len(ranked) else None
        parts = [p for p in raw.split() if p.strip()]
        return parts or None


class RuleBasedRuOracle:
    """Авто-оракул: русский слогораздел (приближение по правилу открытого слога
    с учётом сонорных). Временная замена базе/сервису для прогонки корпуса."""
    VOWELS = set("аеёиоуыэюя")
    SONOR = set("йлмнр")

    def split(self, word: str, ranked: Optional[Sequence] = None):
        w = word.lower()
        vpos = [k for k, c in enumerate(w) if c in self.VOWELS]
        if len(vpos) <= 1:
            return [w]
        bounds = []
        for a, b in zip(vpos, vpos[1:]):
            cons = w[a + 1:b]                     # согласные между гласными
            m = len(cons)
            if m <= 1:
                cut = a + 1                        # открытый слог / стечение гласных
            elif cons[0] in self.SONOR and cons[1] not in self.SONOR:
                cut = a + 2                        # сонорный закрывает предыдущий слог
            else:
                cut = a + 1
            bounds.append(cut)
        parts, prev = [], 0
        for cut in bounds:
            parts.append(w[prev:cut])
            prev = cut
        parts.append(w[prev:])
        return [p for p in parts if p]


# --------------------------------------------------------------------------- #
#  I/O утилиты
# --------------------------------------------------------------------------- #
def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _read_json(path: Path, default):
    if Path(path).exists():
        return json.loads(Path(path).read_text(encoding="utf-8"))
    return default


def _save_store(store: Store, d: Path, name: str) -> None:
    _write_json(d / f"{name}_density.json",
                {k: v.astype(int).tolist() for k, v in store.density.items()})
    _write_json(d / f"{name}_count.json", store.count)
    _write_json(d / f"{name}_sid.json", store.sid)
    _write_json(d / f"{name}_tri.json", [[*k, c] for k, c in store.tri.items()])
    _write_json(d / f"{name}_triprev.json", dict(store.tri_prev))


def _load_store(d: Path, name: str) -> Store:
    s = Store()
    dens = _read_json(d / f"{name}_density.json", {})
    s.density = {k: np.array(v, dtype=np.int64) for k, v in dens.items()}
    s.count = {k: int(v) for k, v in _read_json(d / f"{name}_count.json", {}).items()}
    s.sid = {k: int(v) for k, v in _read_json(d / f"{name}_sid.json", {}).items()}
    s.tri = Counter({(a, b, c): cnt for a, b, c, cnt in _read_json(d / f"{name}_tri.json", [])})
    s.tri_prev = Counter({int(k): v for k, v in _read_json(d / f"{name}_triprev.json", {}).items()})
    return s


# --------------------------------------------------------------------------- #
#  Работа с корпусом (chunks_584)
# --------------------------------------------------------------------------- #
def iter_chunk_words(chunks_dir: str | Path, cfg: Config,
                     first: int = 0, last: int = 583) -> Iterable[str]:
    """Генератор слов из чанков chunk_000000.txt .. chunk_000583.txt (нижний регистр)."""
    pat = cfg.compile_word_re()
    base = Path(chunks_dir)
    for idx in range(first, last + 1):
        path = base / f"chunk_{idx:06d}.txt"
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for m in pat.findall(text):
            yield m.lower()


def collect_unique_words(chunks_dir: str | Path, cfg: Config,
                         first: int = 0, last: int = 583) -> set[str]:
    """Уникальные словоформы по диапазону чанков (для bootstrap-статистики биграмм)."""
    pat = cfg.compile_word_re()
    base = Path(chunks_dir)
    uniq: set[str] = set()
    for idx in tqdm(range(first, last + 1), total=last - first + 1, desc='чтение чанков'):
        path = base / f"chunk_{idx:06d}.txt"
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        uniq.update(m.lower() for m in pat.findall(text))
    return uniq


def run_pipeline(chunks_dir: str, data_dir: str,
                 oracle: Oracle | None = None,
                 first: int = 0, last: int = 583,
                 cfg: Config | None = None) -> SyllableTokenizer:
    """Полный прогон: биграммы -> bootstrap -> обучение оракулом -> сохранение."""
    cfg = cfg or Config()
    oracle = oracle or RuleBasedRuOracle()
    tok = SyllableTokenizer(cfg)

    print("Сбор уникальных словоформ...")
    words = collect_unique_words(chunks_dir, cfg, first, last)
    print(f"  уникальных слов: {len(words):,}")

    print("Частоты биграмм символов...")
    tok.fit_bigrams(words)

    print("Bootstrap (эвристическая разбивка)...")
    tok.bootstrap(words)
    print(f"  слогов в словаре: {len(tok.syl.density):,}")

    print(f"Обучение оракулом ({type(oracle).__name__})...")
    tok.train_with_oracle(words, oracle)

    print("Сохранение...")
    tok.save(data_dir)
    print(f"Готово. Слогов: {len(tok.syl.density):,} | коннекторов: {len(tok.con.density):,}")
    return tok


# --------------------------------------------------------------------------- #
#  Пример запуска (Jupyter: раскомментировать нужный блок)
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    CHUNKS = os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')), 'data', 'corpus', 'chunks_584')
    DATA = os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')), 'data', 'work', 'part05', 'syllab')

    # --- Автоматическое обучение по всему корпусу (правило слогораздела) ---
    tok = run_pipeline(CHUNKS, DATA, oracle=RuleBasedRuOracle(), first=2, last=2)

    # --- Ручная ревизия сомнительных длинных слогов (человек-в-цикле) ---
    # tok = SyllableTokenizer.load(DATA)
    # tok.review(ConsoleOracle(), checked_path=Path(DATA) / "checked.txt")
    # tok.save(DATA)

    # --- Проверка инференса ---
    # for w in ["молоко", "карта", "сестра", "программирование"]:
    #     print(w, "->", tok.tokenize(w))
