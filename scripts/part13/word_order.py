# -*- coding: utf-8 -*-
"""
word_order.py — порядок слов левого куска из весов мешка слева (часть 13, раздел 2).

Вес слова в мешке: сумма (0,01·n − 0,002·pos) по всем его местам + код (k·100 + min_pos)·1e-12.
Восстановление:
  k и min_pos читаются из младших разрядов;
  n (длина куска) — из любого слова с k = 1;
  k = 1: место = min_pos;  k = 2: второе место = сумма позиций − min_pos;
  k ≥ 3: известны число и сумма остальных мест; свободные места раскладываются перебором.
Порядок однозначен, если раскладка ровно одна. Ответ сверяется с настоящим текстом фрагмента 2.

Запуск из корня репозитория (4 процесса, около минуты):
  python scripts/part13/word_order.py [--n 20000]
"""
import argparse, json, os, sys, time
from collections import Counter
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_memory as bm  # noqa

LIMIT = 200_000                      # узлов перебора на окно
_P = None


class Stop(Exception):
    pass


def restore(tokens, weights):
    """→ (n, раскладки). Раскладка — список слов от цели влево, −1 — место выпавшего слова. Раскладок не больше двух.
    n = None, если в мешке нет ни одного слова с k = 1."""
    k, mp = bm.decode(weights)
    one = np.flatnonzero(k == 1)
    if len(one) == 0:
        return None, []
    n = int(round((weights[one[0]] + bm.LIN_P * mp[one[0]]) / bm.LIN_MAX))
    place, big = [None] * n, []
    for t, w, kk, m in zip(tokens.tolist(), weights.tolist(), k.tolist(), mp.tolist()):
        place[m] = t
        if kk >= 2:
            rest = round((kk * bm.LIN_MAX * n - w) / bm.LIN_P) - m      # сумма остальных позиций слова
            if kk == 2:
                place[rest] = t
            else:
                big.append((t, kk - 1, rest, m))
    free = [i for i in range(n) if place[i] is None]
    lost = n - int(k.sum())                                             # сколько мест занимали выпавшие слова
    far = int(mp[one].max())                                            # выпадают самые дальние одиночные слова
    F = len(free); pre = np.r_[0, np.cumsum(free)].astype(int).tolist(); memo, nodes = {}, [0]

    def go(j, st, b):
        if j == F:
            return [()] if b == 0 and all(c == 0 for c, _ in st) else []
        key = (j, st, b)
        if key in memo:
            return memo[key]
        nodes[0] += 1
        if nodes[0] > LIMIT:
            raise Stop
        out, f = [], free[j]
        if all((c == 0 and s == 0) or (0 < c <= F - j and pre[j + c] - pre[j] <= s <= pre[F] - pre[F - c]) for c, s in st):
            for q, (c, s) in enumerate(st):
                if c and f > big[q][3] and s >= f:
                    out += [(big[q][0],) + r for r in go(j + 1, st[:q] + ((c - 1, s - f),) + st[q + 1:], b)]
                    if len(out) >= 2:
                        break
            if len(out) < 2 and b and f > far:
                out += [(-1,) + r for r in go(j + 1, st, b - 1)]
        memo[key] = out[:2]
        return memo[key]

    sols = []
    for r in go(0, tuple((c, s) for _, c, s, _ in big), lost):
        p = list(place)
        for f, t in zip(free, r):
            p[f] = t
        sols.append(p)
    return n, sols


def _init():
    global _P
    _, V, SE = bm.load_vocab(); ids = bm.load_stream(bm.STREAMS, 2); _P = (bm.Pieces(ids, SE), V)


def work(xs):
    P, V = _P; l0 = P.left_start(xs); full = bm.bag_left_coded(P.ids, l0, xs, V); out = []
    for name, m in (('все слова', full), ('25 слов', bm.keep_top(full, 25))):
        for i, x in enumerate(xs):
            tok, w = m.indices[m.indptr[i]:m.indptr[i + 1]], m.data[m.indptr[i]:m.indptr[i + 1]]
            seq = P.ids[l0[i]:x][::-1].tolist(); kept = set(tok.tolist())
            truth = [t if t in kept else -1 for t in seq]
            try:
                n, s = restore(tok, w)
                r = 'нет слова с k = 1' if n is None else 'однозначно' if len(s) == 1 else 'несколько раскладок' if s else 'НЕТ РЕШЕНИЯ'
                if len(s) == 1 and s[0] != truth:
                    r = 'ОДНА, НО НЕВЕРНА'
            except Stop:
                r = 'перебор прерван'
            out.append((name, r, max(Counter(seq).values()) >= 3, len(set(seq)) > len(kept)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20000); ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(bm.ROOT, 'data/work/part13/word_order.json'))
    a = ap.parse_args(); t0 = time.time()
    N = len(bm.load_stream(bm.STREAMS, 2)); xs = np.random.default_rng(0).integers(100, N, a.n)
    with Pool(a.procs, _init) as p:
        R = [r for b in p.imap(work, np.array_split(xs, max(1, a.n // 200))) for r in b]
    res = {}
    for name in ('все слова', '25 слов'):
        for g, f in (('все окна', lambda r: True), ('есть слово с k ≥ 3', lambda r: r[2]), ('слов больше, чем хранится', lambda r: r[3])):
            c = Counter(r[1] for r in R if r[0] == name and f(r)); n = sum(c.values())
            if n:
                res[f'{name} · {g}'] = {'окон': n, 'однозначно, %': round(100 * c['однозначно'] / n, 1), **c}
    print(json.dumps(res, ensure_ascii=False, indent=1), f'{time.time() - t0:.0f} с')
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
