# -*- coding: utf-8 -*-
"""
ngram.py — замер части 15: воспоминание n-граммами и глубина совпадения.

Память — места потока лемм. Запрос — 30 лемм перед целью. Поиск, как в частях 13–14:
  1) места с тем же последним словом (глубина 1);
  2) справа налево оставляем места, где совпало и следующее слово; глубина — сколько слов совпало подряд, предел 12;
  3) ответ — самое частое продолжение самого глубокого набора; при равенстве голосов — слово с меньшим номером.
Правило для [UNK] (номер 0), как в коде чемпиона: последнее слово запроса может быть [UNK], дальше [UNK] обрывает цепочку;
[UNK] не бывает ответом.

leak — место задачи есть в памяти; gen — места ближе 30 лемм к задаче выброшены.

Что считается (память — фрагмент 2):
  точность по глубине; предел глубины; четыре правила для [UNK]; сколько голосов требовать и доля согласных голосов;
  ничьи; остановка на границе предложения; испорченный запрос — замена, пропуск, перестановка слов, испорченное последнее
  слово, «прощение» k чужих слов; только для gen — доля памяти (блоки по 5 000 лемм) и радиус исключения.
  --cloud (только с --leak): облако с замыканием β = 32 на запросе с пропущенными и переставленными словами
  (матрицы по фрагменту 2, код частей 13–14, нужен scipy).

Память из многих фрагментов (только n-грамма; нужны потоки, python scripts/fetch_data.py --what streams):
  python scripts/part15/ngram.py --memory-chunks 0-583       # к фрагменту 2 по одному добавляются остальные, кривая 1…584

Запуск из корня репозитория:
  python scripts/part15/ngram.py [--leak] [--cloud]
Нужен numpy (и scipy для --cloud).
"""
import argparse, json, os, sys, time
from math import comb
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
STREAMS = os.path.join(ROOT, 'data/streams_v3/lemmas_npy_v3')
NEAR, CAP, N_CTX = 30, 12, 30
SENT_END = '.!?…'
FUNC = set("""
в на с из к по за под над о об от до для при про через без между у во со ко
и а но или либо да же ли бы б не ни то что чтобы как когда где куда пока если хотя
я ты он она оно мы вы они себя свой мой твой наш ваш этот тот такой который какой
весь всякий каждый сам самый другой иной один
быть мочь стать являться бывать
уже ещё еще тоже также лишь только даже вот именно почти просто разве
""".split())
DEPTH_BINS = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 7), (8, 11), (12, 12), (13, 30)]


# ───────────── данные ─────────────
def load_stream(d, i):
    f = os.path.join(d, f'chunk_{i:06d}.npy')
    if not os.path.exists(f):
        sys.exit(f'нет {f}\nскачать: python scripts/fetch_data.py --what streams --chunks {i}')
    return np.load(f).astype(np.int64)


def load_tasks(streams_dir):
    l2i = json.load(open(os.path.join(ROOT, 'data/tokenizer_v3/lemma2id.json'), encoding='utf-8'))
    i2l = {v: k for k, v in l2i.items()}
    ids = load_stream(streams_dir, 2)
    top = set(json.load(open(os.path.join(ROOT, 'data/tasks/top_lemmas_1000.json')))['top_ids'])
    tasks = json.load(open(os.path.join(ROOT, 'data/tasks/chunk_000002_tasks_3000.json')))['tasks']
    Q = np.array([t['position'] + 30 for t in tasks if int(ids[t['position'] + 30]) in top])
    tgt = ids[Q]
    content = np.array([t < 99946 and i2l.get(int(t), '').lower() not in FUNC for t in tgt])
    se = {l2i[c] for c in SENT_END if c in l2i}
    return ids, Q, tgt, content, se


class Memory:
    """Места одного потока, сгруппированные по слову перед местом (по «краю»)."""

    def __init__(self, ids):
        self.ids = ids; self.win = np.arange(N_CTX, len(ids))
        self.order = np.argsort(ids[self.win - 1], kind='stable'); self.srt = ids[self.win - 1][self.order]

    def edge(self, a, x=None, start=1, keep=None, near=NEAR):
        """Места, перед которыми стоит слово a. start > 1 — слово a стоит на start мест левее цели."""
        w = self.win[self.order[np.searchsorted(self.srt, a):np.searchsorted(self.srt, a, 'right')]] + start - 1
        if start > 1:
            w = w[w < len(self.ids)]
        if x is not None:
            w = w[np.abs(w - x) > near]
        return w if keep is None else w[keep[w]]

    def chain(self, ctx, x=None, rule='champion', cap=CAP, start=1, keep=None, near=NEAR):
        """Вложенные наборы мест: S[k] — места, где совпали последние start + k слов запроса.
        rule: champion — как в чемпионе; strict — [UNK] не совпадает нигде; same — [UNK] совпадает с [UNK];
        hole — на месте [UNK] подходит любое слово."""
        ids = self.ids
        if rule == 'strict' and ctx[-start] == 0:
            return []
        w = self.edge(int(ctx[-start]), x, start, keep, near); S = []; d = start
        while len(w):
            S.append(w); d += 1
            if d > min(cap, len(ctx)):
                break
            c = int(ctx[-d])
            if c == 0 and rule in ('champion', 'strict'):
                break
            if c == 0 and rule == 'hole':
                continue
            w = w[ids[w - d] == c]
        return S


def vote(ids, w):
    c = ids[w]; c = c[c != 0]
    if not len(c):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    u, n = np.unique(c, return_counts=True); o = np.argsort(-n, kind='stable')
    return u[o], n[o]


def first(ids, w):
    u, _ = vote(ids, w)
    return int(u[0]) if len(u) else -1


# ───────────── счёт ─────────────
def acc(h, content):
    h = np.asarray(h, bool); r = {'300': [round(100 * h[:300].mean(), 2), round(100 * h[:300][content[:300]].mean(), 2)]}
    if len(h) > 300:
        r['all'] = [round(100 * h.mean(), 2), round(100 * h[content].mean(), 2)]
    return r


def mcnemar(a, b):
    """a против b на тех же задачах: сколько выиграно, проиграно, двусторонний точный p."""
    a, b = np.asarray(a, bool), np.asarray(b, bool); p, m = int((a & ~b).sum()), int((b & ~a).sum()); n = p + m
    pv = min(1.0, 2 * sum(comb(n, i) for i in range(min(p, m) + 1)) / 2 ** n) if n else 1.0
    return {'выиграно': p, 'проиграно': m, 'p': float(f'{pv:.2g}')}


def wilson(k, n, z=1.96):
    if not n:
        return [None, None]
    p = k / n; c = (p + z * z / 2 / n) / (1 + z * z / n); w = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return [round(100 * (c - w), 1), round(100 * (c + w), 1)]


def by_depth(dep, h, content):
    out = {}
    for lo, hi in DEPTH_BINS:
        m = (dep >= lo) & (dep <= hi)
        if m.any():
            mc = m & content
            out[f'{lo}-{hi}'] = {'задач': int(m.sum()), 'из первых 300': int(m[:300].sum()), '@1': round(100 * h[m].mean(), 1),
                                 'интервал 95 %': wilson(int(h[m].sum()), int(m.sum())), 'смысловых': int(mc.sum()),
                                 '@1 смысловые': round(100 * h[mc].mean(), 1) if mc.any() else None}
    return out


def backoff(ids, S):
    """Ничью на самой глубокой цепочке решает более короткая."""
    if not S:
        return -1
    u, n = vote(ids, S[-1])
    if not len(u):
        return -1
    c = u[n == n[0]]
    for w in S[-2::-1]:
        if len(c) == 1:
            break
        uu, nn = vote(ids, w); m = np.isin(uu, c)
        if m.any():
            c = uu[m][nn[m] == nn[m].max()]
    return int(c[0])


def mix_all(ids, S, witten_bell=True):
    """Смесь всех глубин: Уиттен — Белл (вес короткой цепочки = доля новых слов) или поровну."""
    sc = {}
    for w in S:
        u, n = vote(ids, w)
        if not len(u):
            continue
        N, t = n.sum(), len(u)
        if witten_bell:
            sc = {k: v * t / (N + t) for k, v in sc.items()}; f = 1 / (N + t)
        else:
            f = 1 / N
        for a, k in zip(u.tolist(), n.tolist()):
            sc[a] = sc.get(a, 0) + k * f
    return min(sc, key=lambda a: (-sc[a], a)) if sc else -1


def forgiving(mem, ctx, x, ks, near=NEAR):
    """n-грамма с прощением: цепочка идёт дальше через чужие слова, пока их не больше k; побеждают места,
    где совпало больше всего слов. [UNK] в запросе не считается ни за, ни против."""
    e = mem.edge(int(ctx[-1]), x, near=near)
    if not len(e):
        return {k: -1 for k in ks}
    p = np.arange(2, len(ctx) + 1); q = ctx[-p]; real = q != 0
    M = mem.ids[e[:, None] - p] == q; miss = np.cumsum(~M & real, 1); out = {}
    for k in ks:
        sc = ((miss <= k) & M & real).sum(1); out[k] = first(mem.ids, e[sc == sc.max()])
    return out


def sentence_len(ctx, se):
    cut = [j for j in range(len(ctx) - 1) if int(ctx[j]) in se]
    return len(ctx) - 1 - cut[-1] if cut else len(ctx)


# ───────────── облако с замыканием (часть 14) ─────────────
class Cloud:
    def __init__(self, ids, V, SE):
        sys.path.insert(0, os.path.join(ROOT, 'scripts', 'part13'))
        import build_memory as bm
        import window_memory as wm
        self.bm, self.wm, self.ids, self.V = bm, wm, ids, V
        R, self.CF, self.CB = bm.matrices(STREAMS, [2], V, SE); del R
        self.nF, self.nB = wm.CloudNorms(self.CF), wm.CloudNorms(self.CB); self.P = bm.Pieces(ids, SE)

    def prepare(self, edge, x, qi):
        from scipy.sparse import coo_matrix
        bm, ids = self.bm, self.ids; cand = edge
        if len(cand) > 2000:                                   # как в частях 13–14: не больше 2 000, своё место всегда в выборке
            k = np.random.default_rng(1000 + qi).choice(len(cand), 2000, replace=False)
            cand = cand[np.unique(np.r_[k, np.flatnonzero(cand == x)])]
        l0 = self.P.left_start(cand); WF = bm.bag(ids, l0, cand, self.V, 'linear', True)
        r, t, _, _ = bm.flat_pieces(ids, np.maximum(l0, cand - 30), cand, True)
        WB = coo_matrix((np.ones(len(r)), (r, t)), shape=(len(cand), self.V)).tocsr()
        return cand, WF, WB, self.nF(WF), self.nB(WB)

    def _cos(self, W, C, n, ctx):
        q = self.wm.cloud(C, ctx); qn = np.linalg.norm(q); u = np.unique(W.indices)
        return np.where(n > 0, (W[:, u] @ (C[u] @ q)) / np.where(n > 0, n, 1), 0) / (qn or 1)

    def answer(self, prep, ctx, beta=32):
        cand, WF, WB, fn, bn = prep
        cf = self._cos(WF, self.CF, fn, ctx); s = np.argsort(-cf)[:100]
        ww = cf[s] * np.maximum(self._cos(WB, self.CB, bn, ctx)[s], 0) ** beta; acc = {}
        for j in np.argsort(-ww)[:10]:
            for pos, tk in enumerate(self.P.right(int(cand[s[j]]))):
                if tk:
                    acc[int(tk)] = acc.get(int(tk), 0) + ww[j] / (pos + 1) ** 5
        return max(acc, key=acc.get) if acc else -1


# ───────────── замер на фрагменте 2 ─────────────
def measure_chunk2(a):
    t0 = time.time(); ids, Q, tgt, con, SE = load_tasks(a.streams_dir); mem = Memory(ids); leak = a.leak
    X = [None if leak else int(x) for x in Q]; C = [ids[x - N_CTX:x] for x in Q]
    R = {'meta': {'mode': 'leak' if leak else f'gen (места ближе {NEAR} лемм к задаче выброшены)', 'memory': 'фрагмент 2',
                  'tasks': len(Q), 'content': [int(con[:300].sum()), int(con.sum())], 'cap': CAP}}
    H = lambda S_list, f=lambda S: first(ids, S[-1]) if S else -1: np.array([f(S) == g for S, g in zip(S_list, tgt)])
    S0 = [mem.chain(c, x) for c, x in zip(C, X)]; dep = np.array([len(s) for s in S0]); base = H(S0)
    R['n-грамма'] = acc(base, con); R['по глубине'] = by_depth(dep, base, con)
    nv = np.array([int((ids[s[-1]] != 0).sum()) if s else 0 for s in S0])
    R['голосующих мест, медиана по глубине'] = {str(k): float(np.median(nv[np.minimum(dep, 6) == k])) for k in range(1, 7) if (np.minimum(dep, 6) == k).any()}

    R['предел глубины'] = {}
    for D in (1, 2, 3, 4, 5, 6, 8, 12):
        h = H(S0, lambda S: first(ids, S[min(D, len(S)) - 1]) if S else -1)
        R['предел глубины'][str(D)] = acc(h, con) | {'против 12': mcnemar(h, base)}

    R['[UNK]'] = {}
    for rule in ('strict', 'champion', 'same', 'hole'):
        S = [mem.chain(c, x, rule) for c, x in zip(C, X)]; h = H(S); d = np.array([len(s) for s in S])
        R['[UNK]'][rule] = acc(h, con) | {'против champion': mcnemar(h, base), 'против champion, 300': mcnemar(h[:300], base[:300]),
                                          'средняя глубина': round(d.mean(), 2), 'по глубине': {k: [v['задач'], v['@1']] for k, v in by_depth(d, h, con).items()}}
    cut = np.array([len(s) < CAP and ids[x - len(s) - 1] == 0 for s, x in zip(S0, Q)])
    R['ошибки'] = {'всего, 300 / все': [int((~base)[:300].sum()), int((~base).sum())],
                   'цепочку оборвал [UNK], 300 / все': [int((~base & cut)[:300].sum()), int((~base & cut).sum())]}

    R['сколько голосов требовать'] = {}
    for mv in (2, 3, 5, 10):
        def f(S, mv=mv):
            if not S:
                return -1
            k = len(S) - 1
            while k > 0 and (ids[S[k]] != 0).sum() < mv:
                k -= 1
            return first(ids, S[k])
        h = H(S0, f); R['сколько голосов требовать'][str(mv)] = acc(h, con) | {'против 1': mcnemar(h, base)}
    sh = np.array([(lambda n: n[0] / n.sum() if len(n) else 0)(vote(ids, s[-1])[1]) if s else 0 for s in S0])
    R['доля согласных голосов'] = {}
    for lo, hi in ((1, 2), (3, 5), (6, 30)):
        for a_, b_, nm in ((0, .5, 'меньше половины'), (.5, .999, 'больше половины'), (.999, 2, 'все за одно')):
            m = (dep >= lo) & (dep <= hi) & (sh >= a_) & (sh < b_)
            if m.any():
                R['доля согласных голосов'][f'глубина {lo}-{hi}, {nm}'] = [int(m.sum()), round(100 * base[m].mean(), 1)]
    R['один голос'] = [int((nv == 1).sum()), round(100 * base[nv == 1].mean(), 1) if (nv == 1).any() else None]

    hb = H(S0, lambda S: backoff(ids, S))
    tie = np.array([len(v := vote(ids, s[-1])[1]) > 1 and v[0] == v[1] if s else False for s in S0])
    R['ничьи'] = {'задач, 300 / все': [int(tie[:300].sum()), int(tie.sum())], '@1 на ничьих': round(100 * base[tie].mean(), 1) if tie.any() else None,
                  '@1 на ничьих после отхода': round(100 * hb[tie].mean(), 1) if tie.any() else None,
                  'отход к короткой цепочке': acc(hb, con) | {'против n-граммы': mcnemar(hb, base)}}
    for nm, wb in (('смесь глубин поровну', False), ('смесь глубин, Уиттен — Белл', True)):
        h = H(S0, lambda S, wb=wb: mix_all(ids, S, wb)); R['ничьи'][nm] = acc(h, con) | {'против n-граммы': mcnemar(h, base), 'против отхода': mcnemar(h, hb)}

    L = [sentence_len(c, SE) for c in C]
    h = np.array([(first(ids, S[min(len(S), l) - 1]) if S else -1) == g for S, l, g in zip(S0, L, tgt)])
    R['остановка на границе предложения'] = acc(h, con) | {'против n-граммы': mcnemar(h, base)}
    print('основа', round(time.time() - t0), 'с', flush=True)

    # испорченное последнее слово: начинать цепочку с последнего, предпоследнего или третьего слова, брать самую длинную
    rep = ids[np.random.default_rng(1500).integers(0, len(ids), len(Q))]
    auto = lambda c, x: max((mem.chain(c, x, start=s) for s in (1, 2, 3)), key=len)
    R['последнее слово'] = {}
    for nm, bad in (('целый запрос', False), ('последнее слово заменено', True)):
        cc = [np.r_[c[:-1], r] if bad else c for c, r in zip(C, rep)]
        h1 = H([mem.chain(c, x) for c, x in zip(cc, X)]); h2 = H([auto(c, x) for c, x in zip(cc, X)])
        R['последнее слово'][nm] = {'обычный поиск': acc(h1, con), 'с выбором начала': acc(h2, con) | {'против обычного': mcnemar(h2, h1)}}

    KS = (0, 1, 2, 3, 5, 99)
    F = [forgiving(mem, c, x, KS) for c, x in zip(C, X)]
    R['прощение, целый запрос'] = {str(k): acc(np.array([f[k] for f in F]) == tgt, con) | {'против n-граммы': mcnemar(np.array([f[k] for f in F]) == tgt, base)} for k in KS}

    # испорченный запрос, первые 300 задач, три набора; замена — тем же правилом, что в части 14
    cl = Cloud(ids, int(max(json.load(open(os.path.join(ROOT, 'data/tokenizer_v3/lemma2id.json'), encoding='utf-8')).values()) + 1), SE) if a.cloud and leak else None
    R['испорченный запрос'] = {}; hits = {}
    for qi, x in enumerate(Q[:300]):
        ll = max(L[qi], 15); prep = cl.prepare(mem.edge(int(C[qi][-1])), int(x), qi) if cl else None
        for seed in range(3):
            rng = np.random.default_rng([7000 + qi, seed]); where = rng.permutation(ll - 1) + 1; repl = ids[rng.integers(0, len(ids), 30)]
            variants = []
            for N in (1, 2, 3, 5, 8, 11):
                q = C[qi].copy()
                for j in where[:N]:
                    q[-1 - j] = repl[j]
                variants.append((f'заменено {N}', q, q[-ll:]))
            rng2 = np.random.default_rng([7500 + qi, seed]); where2 = rng2.permutation(ll - 1) + 1
            for N in (1, 2, 3, 5, 8):
                long = ids[x - 2 * N_CTX:x]; q = np.delete(long, [2 * N_CTX - 1 - j for j in where2[:N]])[-N_CTX:]
                variants.append((f'выпало {N}', q, q[-(ll - N):]))
            q = C[qi].copy(); q[-ll:-1] = rng2.permutation(q[-ll:-1]); variants.append(('перемешаны все, кроме последнего', q, q[-ll:]))
            if seed == 0:
                variants.append(('целый', C[qi], C[qi][-ll:]))
            for nm, q, ctx in variants:
                S = mem.chain(q, X[qi]); row = {'n-грамма': first(ids, S[-1]) if S else -1}
                for k, v in forgiving(mem, q, X[qi], (0, 3, 5, 99)).items():
                    row[f'прощается {k}'] = v
                if cl and (nm.startswith('выпало') or nm.startswith('перемешаны') or nm == 'целый'):
                    row['облако, β = 32'] = cl.answer(prep, ctx)
                for k, v in row.items():
                    hits.setdefault(nm, {}).setdefault(k, {}).setdefault(seed, []).append(int(v == tgt[qi]))
        if (qi + 1) % 50 == 0:
            print(f'испорченный запрос {qi + 1}/300 {time.time() - t0:.0f} с', flush=True)
    for nm, d in hits.items():
        R['испорченный запрос'][nm] = {k: {'среднее': round(100 * np.mean([np.mean(s) for s in v.values()]), 2),
                                            'по наборам': [round(100 * np.mean(s), 2) for s in v.values()]} for k, v in d.items()}

    if not leak:
        R['доля памяти'] = {}
        for fr in (32, 16, 8, 4, 2):
            r3, ra, ds = [], [], []
            for sd in range(3):
                keep = np.repeat(np.random.default_rng(100 + sd).random(len(ids) // 5000 + 1) < 1 / fr, 5000)[:len(ids)]
                S = [mem.chain(c, x, keep=keep) for c, x in zip(C, X)]; h = H(S)
                r3.append(100 * h[:300].mean()); ra.append(100 * h.mean()); ds.append(np.bincount(np.minimum([len(s) for s in S], 6), minlength=7) / len(Q) * 100)
            R['доля памяти'][f'1/{fr}'] = {'@1, 300': round(np.mean(r3), 2), '@1, все': round(np.mean(ra), 2), 'доля задач по глубине 0..6+, %': np.round(np.mean(ds, 0), 1).tolist()}
        R['доля памяти']['1'] = {'@1, 300': R['n-грамма']['300'][0], '@1, все': R['n-грамма']['all'][0],
                                 'доля задач по глубине 0..6+, %': np.round(np.bincount(np.minimum(dep, 6), minlength=7) / len(Q) * 100, 1).tolist()}
        R['радиус исключения'] = {}
        for rad in (30, 300, 1000, 3000, 10000):
            S = [mem.chain(c, x, near=rad) for c, x in zip(C, X)]; h = H(S)
            R['радиус исключения'][str(rad)] = acc(h, con) | {'против 30': mcnemar(h, base), 'средняя глубина': round(np.mean([len(s) for s in S]), 2)}
    R['meta']['seconds'] = round(time.time() - t0)
    return R


# ───────────── память из многих фрагментов ─────────────
_G = {}


def _one(c):
    """Для каждой задачи — самая глубокая цепочка во фрагменте c и счёт продолжений на ней."""
    Q, C, sd, cap = _G['Q'], _G['C'], _G['sd'], _G['cap']
    mem = Memory(load_stream(sd, c)); out = {}
    for mode in (('leak', 'gen') if c == 2 else ('other',)):
        res = []
        for x, ctx in zip(Q, C):
            S = mem.chain(ctx, int(x) if mode == 'gen' else None, cap=cap)
            if S:
                u, n = vote(mem.ids, S[-1]); res.append((len(S), u.astype(np.int32), n.astype(np.int32)))
            else:
                res.append((0, np.zeros(0, np.int32), np.zeros(0, np.int32)))
        out[mode] = res
    return c, out, len(mem.ids)


def measure_memory(a):
    from multiprocessing import Pool
    t0 = time.time(); ids, Q, tgt, con, _ = load_tasks(a.streams_dir)
    lo, hi = (int(z) for z in (a.memory_chunks.split('-') * 2)[:2])
    rest = [c for c in range(lo, hi + 1) if c != 2]
    order = [2] + [int(c) for c in np.random.default_rng(15).permutation(rest)]
    points = sorted({k for k in [2 ** i for i in range(11)] if k <= len(order)} | {len(order)})
    _G.update(Q=Q, C=[ids[x - N_CTX:x] for x in Q], sd=a.streams_dir, cap=a.cap)
    got, size = {}, {}
    with Pool(a.workers) as p:
        for c, r, n in p.imap_unordered(_one, order, chunksize=2):
            got[c] = r; size[c] = n
            if len(got) % 50 == 0:
                print(f'{len(got)}/{len(order)} фрагментов, {time.time() - t0:.0f} с', flush=True)
    R = {'meta': {'порядок фрагментов': order, 'tasks': len(Q), 'content': [int(con[:300].sum()), int(con.sum())], 'cap': a.cap,
                  'правило': 'самая большая глубина побеждает, при равной глубине голоса фрагментов складываются'}}
    for mode in ('gen', 'leak'):
        st = [(0, {}) for _ in Q]; R[mode] = {}; prev = None
        for k, c in enumerate(order, 1):
            for i, (d, u, n) in enumerate(got[c][mode if c == 2 else 'other']):
                D, cnt = st[i]
                if d > D:
                    st[i] = (d, dict(zip(u.tolist(), n.tolist())))
                elif d == D and d:
                    for x_, y_ in zip(u.tolist(), n.tolist()):
                        cnt[x_] = cnt.get(x_, 0) + y_
            if k in points:
                pred = np.array([min(cnt, key=lambda z: (-cnt[z], z)) if cnt else -1 for _, cnt in st]); h = pred == tgt
                dep = np.array([d for d, _ in st])
                R[mode][str(k)] = acc(h, con) | {'лемм памяти': int(sum(size[z] for z in order[:k])), 'средняя глубина': round(dep.mean(), 2),
                                                 'по глубине': {b: [v['задач'], v['@1']] for b, v in by_depth(dep, h, con).items()},
                                                 'против 1 фрагмента': mcnemar(h, R[mode]['1_hits']) if prev is not None else None}
                if prev is None:
                    R[mode]['1_hits'] = h; prev = h
                print(mode, k, R[mode][str(k)]['300'], R[mode][str(k)]['all'], R[mode][str(k)]['средняя глубина'], flush=True)
        R[mode].pop('1_hits')
    R['meta']['seconds'] = round(time.time() - t0)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--leak', action='store_true')
    ap.add_argument('--cloud', action='store_true', help='с --leak: облако на запросе с пропущенными и переставленными словами')
    ap.add_argument('--memory-chunks', default='', help='например 0-583: память из многих фрагментов')
    ap.add_argument('--cap', type=int, default=CAP, help='предел глубины для --memory-chunks')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--streams-dir', default=STREAMS)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    if a.memory_chunks:
        R = measure_memory(a); name = f'ngram_memory_{a.memory_chunks}' + (f'_cap{a.cap}' if a.cap != CAP else '')
    else:
        R = measure_chunk2(a); name = 'ngram_chunk2' + ('_leak' if a.leak else '')
    out = a.out or os.path.join(ROOT, 'data/work/part15', name + '.json')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(R, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('→', out, R['meta']['seconds'], 'с')


if __name__ == '__main__':
    main()
