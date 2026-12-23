# -*- coding: utf-8 -*-
"""
clouds.py — облака (часть 12): поиск куска текста по смыслу.

Запрос — 30 лемм подряд из фрагмента 2. «Свой» кусок — 30 лемм, которые стоят через 100 лемм после запроса.
«Чужие» — свои куски других запросов, не ближе 5 000 лемм. Знаки и [UNK] выброшены. Всего 2 000 запросов.
Мера @1 — свой кусок ближе всех чужих; percentile — доля чужих, которые дальше своего (50 — случайно).
«без общих слов» — из каждого кандидата выброшены все слова запроса, 100 чужих на запрос
(поэтому @1 здесь нельзя сравнивать с @1 обычного режима, percentile — можно).

Облако куска = Σ строк C по его словам. C = Σ_{d=1..R} (1/d)^z · ΔF_d; C_B = Cᵀ, транспонирование до нормировки.
Нормировки: l2r — строки L2; l1c+l2r — столбцы L1, потом строки L2.

  python scripts/part12/clouds.py                                 # gen: матрица по другой половине фрагмента 2
  python scripts/part12/clouds.py --leak                          # матрица по всему фрагменту 2
  python scripts/part12/clouds.py --train-chunks 10-19 [--leak]   # матрица по фрагментам 10–19 [+ фрагмент 2]
  python scripts/part12/clouds.py --grid                          # сетка глубины R и затухания z
Фрагменты 10–19 скачивает scripts/fetch_data.py. Итог: data/work/part12/clouds[_train10-19][_grid][_leak].json
"""
import os, sys, json, time, argparse
import numpy as np
from scipy.sparse import coo_matrix, diags
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'part06'))
from segments import sep_cumsum, pair_positions, SENTENCE_END_CHARS  # noqa: E402

L, GAP, NQ, FAR, NF, PUNCT = 30, 100, 1000, 5000, 100, 99946
# (направление, R, z, нормировка, показатель веса слова 1/частота^al)
SPEC = [('F', 15, 0, 'l2r', 0), ('F', 15, 5, 'l2r', 0), ('F', 15, 0, 'l1c', 0), ('F', 15, 0, 'l1c+l2r', 0), ('F', 15, 5, 'l1c+l2r', 0),
        ('F', 1, 0, 'l1c+l2r', 0), ('B', 15, 0, 'l1c+l2r', 0), ('F', 15, 0, 'l1c+l2r', .5), ('B', 15, 0, 'l1c+l2r', .5), ('F', 15, 0, 'l2r', .5)]

# --grid: глубина R, затухание z и остальные нормировки
GRID = [('F', 15, 0, 'raw', 0), ('F', 15, 0, 'l2c+l2r', 0), ('F', 15, 2, 'l2r', 0), ('F', 1, 0, 'l1c+l2r', 0), ('F', 5, 0, 'l1c+l2r', 0),
        ('F', 15, 0, 'l1c+l2r', 0), ('F', 30, 0, 'l1c+l2r', 0), ('F', 15, 1, 'l1c+l2r', 0), ('F', 15, 2, 'l1c+l2r', 0), ('F', 15, 5, 'l1c+l2r', 0)]


def wsum(streams, R, z, V):
    s = None
    for ids, cs, lo, hi in streams:
        for d in range(1, R + 1):
            p = pair_positions(cs, d, 'hinge'); p = p[(p >= lo) & (p + d < hi)]
            m = coo_matrix((np.full(len(p), (1.0 / d) ** z), (ids[p], ids[p + d])), shape=(V, V)).tocsr()
            s = m if s is None else s + m
    return s


def inv(s):
    s = np.asarray(s, float).ravel(); o = np.zeros_like(s); o[s > 0] = 1 / s[s > 0]; return o


def norm(m, k):
    if 'l1c' in k: m = (m @ diags(inv(m.sum(0)))).tocsr()
    if 'l2c' in k: m = (m @ diags(inv(np.sqrt(m.multiply(m).sum(0))))).tocsr()
    if 'l2r' in k: m = (diags(inv(np.sqrt(m.multiply(m).sum(1)))) @ m).tocsr()
    return m


def gram(A, block=4096, dense=0.03):
    """A·Aᵀ: заполненные столбцы перемножаются плотно, редкие — разреженно (результат тот же, быстрее)."""
    A = A.astype(np.float32).tocsc(); nz = np.diff(A.indptr); D = np.flatnonzero(nz > dense * A.shape[0])
    S = A[:, np.flatnonzero((nz > 0) & (nz <= dense * A.shape[0]))].tocsr(); K = (S @ S.T).toarray()
    for c in range(0, len(D), block):
        B = A[:, D[c:c + block]].toarray(); K += B @ B.T
    return K


def evaluate(K, qs, cw, pos, drop):
    n = len(qs); own, oth, pct, hit = [], [], [], 0
    cix = np.concatenate([c[0] for c in cw]); cwt = np.concatenate([c[1] for c in cw])
    ln = [len(c[0]) for c in cw]; owner = np.repeat(np.arange(n), ln); st = np.r_[0, np.cumsum(ln)]
    full = None if drop else np.array([w @ K[np.ix_(i, i)] @ w for i, w in cw])
    for i, (qi, qw) in enumerate(qs):
        kq = qw @ K[qi]; keep = ~np.isin(cix, qi) if drop else np.ones(len(cix), bool)
        num = np.bincount(owner, kq[cix] * cwt * keep, n); far = np.flatnonzero(np.abs(pos - pos[i]) >= FAR)
        if drop:
            far = np.random.default_rng(i).choice(far, NF, replace=False); den = np.zeros(n)
            for j in np.r_[i, far]:
                s = slice(st[j], st[j + 1]); ix = cix[s][keep[s]]; w = cwt[s][keep[s]]; den[j] = w @ K[np.ix_(ix, ix)] @ w
        else:
            den = full
        c = np.where(den > 0, num / np.sqrt(np.maximum(den, 1e-30) * max(kq[qi] @ qw, 1e-30)), 0)
        o, f = c[i], c[far]
        pct.append((f < o - 1e-12).mean() + (np.abs(f - o) <= 1e-12).mean() / 2)
        hit += not (f >= o - 1e-12).any(); own.append(o); oth.append(np.median(f))
    return [100 * hit / n, 100 * np.mean(pct), np.median(own), np.median(oth)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--streams-dir', default=os.path.join(ROOT, 'data/streams_v3/lemmas_npy_v3'))
    ap.add_argument('--lemma2id', default=os.path.join(ROOT, 'data/tokenizer_v3/lemma2id.json'))
    ap.add_argument('--train-chunks', default=''); ap.add_argument('--leak', action='store_true'); ap.add_argument('--grid', action='store_true', help='сетка R и z вместо основной таблицы')
    ap.add_argument('--out', default='')
    a = ap.parse_args(); t0 = time.time()
    l2i = json.load(open(a.lemma2id, encoding='utf-8')); V = max(l2i.values()) + 1
    SE = {l2i[c] for c in SENTENCE_END_CHARS if c in l2i}

    def load(i):
        x = np.load(os.path.join(a.streams_dir, f'chunk_{i:06d}.npy')).astype(np.int64); return x, sep_cumsum(x, SE)[0], 0, len(x)
    ids, cs, _, N = load(2); mid = N // 2
    ext = []
    if a.train_chunks:
        lo, hi = map(int, a.train_chunks.split('-')); ext = [load(i) for i in range(lo, hi + 1)]
    halves = []
    for h, (ql, qh) in enumerate([(0, mid), (mid, N)]):
        rng = np.random.default_rng(42 + h); pos = np.sort(rng.choice(np.arange(ql, qh - 2 * L - GAP), NQ, replace=False))

        def piece(p):
            x = ids[p:p + L]; x = x[(x != 0) & (x < PUNCT)]; u, c = np.unique(x, return_counts=True); return u, c.astype(float)
        halves.append((pos, [piece(p) for p in pos], [piece(p + L + GAP) for p in pos]))
    tr = lambda h: ext + ([(ids, cs, 0, N)] if a.leak else []) if a.train_chunks else [(ids, cs, 0, N)] if a.leak else [(ids, cs, *((mid, N) if h == 0 else (0, mid)))]
    acc = {}
    groups = [(tr(0), [0, 1])] if (a.leak or a.train_chunks) else [(tr(0), [0]), (tr(1), [1])]
    for streams, hs in groups:
        cnt = sum(np.bincount(s[0][s[2]:s[3]], minlength=V) for s in streams).astype(float)
        uniq = np.unique(np.concatenate([x[0] for h in hs for x in halves[h][1] + halves[h][2]])); ux = np.full(V, -1); ux[uniq] = np.arange(len(uniq))
        conv = {h: ([(ux[u], w) for u, w in halves[h][1]], [(ux[u], w) for u, w in halves[h][2]]) for h in hs}

        def run(name, K, drops):
            for drop in drops:
                nm = name + (' | без общих слов' if drop else '')
                for h in hs:
                    acc.setdefault(nm, []).append(evaluate(K, *conv[h], halves[h][0], drop))
                print(f'{nm:<70}', np.round(acc[nm][-1], 4).tolist(), f'{time.time() - t0:.0f} с', flush=True)
        v = 1 / np.sqrt(cnt[uniq] + 1)
        run('мешок слов', np.eye(len(uniq)), (False,)); run('мешок слов, вес слова 1/частота^0.5', np.diag(v ** 2), (False,))
        base = {}; K = None; prev = None
        for s in (GRID if a.grid else SPEC):
            dr, R, z, k, al = s
            if (R, z) not in base: base[R, z] = wsum(streams, R, z, V)
            if prev != s[:4]:
                m = base[R, z].T.tocsr() if dr == 'B' else base[R, z]; K = gram(norm(m, k)[uniq]); prev = s[:4]
            w = ((cnt[uniq] + 1) ** -al).astype(np.float32)
            run(f'облако {dr} R={R} z={z} {k}' + (f', вес слова 1/частота^{al}' if al else ''), K if not al else K * w[None] * w[:, None], (False, True))
    res = {n: dict(zip(('acc1', 'percentile', 'cos_own', 'cos_other'), [round(float(x), 4) for x in np.mean(r, 0)])) for n, r in acc.items()}
    out = a.out or os.path.join(ROOT, 'data/work/part12', 'clouds' + (f'_train{a.train_chunks}' if a.train_chunks else '') + ('_grid' if a.grid else '') + ('_leak' if a.leak else '') + '.json')
    out = os.path.abspath(out); os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({'meta': {'train': a.train_chunks or 'chunk 2', 'leak': a.leak, 'queries': 2 * NQ, 'seconds': round(time.time() - t0)}, 'results': res},
              open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('→', out)


if __name__ == '__main__':
    main()
