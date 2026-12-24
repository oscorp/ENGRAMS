# -*- coding: utf-8 -*-
"""
closure.py — замер части 14: замыкание облаком прошлого и степень β.

Окна ищутся, как в части 13: то же последнее слово, затем 100 ближайших по облаку будущего C_F.
Замыкание: вес окна умножается на cb^β, где cb — косинус облаков прошлого (матрица C_B) запроса и окна.
Десять лучших окон голосуют мешками справа с весами Ципфа.

Что считается:
  1) сетка β от 0 до ∞ для облака, для ключа G и для одного cb^β;  β = ∞ — голосует одно ближайшее окно;
  2) число голосующих окон: 1, 3, 10, 25, 100;
  3) как делятся голоса десяти первых окон при разных β;
  4) испорченный запрос (только --leak): N слов заменены случайными словами корпуса, последнее слово не тронуто,
     три независимых набора замен.

leak — окно задачи есть в памяти. gen — окна ближе 30 лемм к задаче выброшены; если матрицы считаются по самому
фрагменту 2, из них вырезаны и куски по 60 лемм в обе стороны от каждой задачи.

Запуск из корня репозитория:
  python scripts/part14/closure.py [--leak]                       # матрицы по фрагменту 2
  python scripts/part14/closure.py --train-chunks 10-19 [--leak]  # матрицы по фрагментам 10–19 (+2 при leak)
"""
import argparse, json, os, sys, time
from math import comb
import numpy as np
from scipy.sparse import coo_matrix

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'part13'))
import build_memory as bm  # noqa
from window_memory import CloudNorms, cloud, FUNC, PUNCT, POOL, KOUT  # noqa
from segments import sep_cumsum, pair_positions  # noqa

BETAS = [0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 'inf']
OUTS, NOISE, SEEDS, NEAR, CUT = [1, 3, 10, 25, 100], [0, 1, 2, 3, 5, 8, 11], 3, 30, 60


def matrices(streams_dir, chunks, V, SE, cut_around):
    """Ранговые матрицы и два облака с двойной нормировкой. cut_around — места фрагмента 2, вокруг которых пары не считаются."""
    streams = []
    for c in chunks:
        x = bm.load_stream(streams_dir, c); keep = np.ones(len(x), bool)
        if c == 2:
            for q in cut_around:
                keep[max(0, q - CUT):q + CUT + 1] = False
        streams.append((x, sep_cumsum(x, SE)[0], keep))
    R, total = {}, None
    for d in range(1, bm.MAX_RANK + 1):
        m = None
        for x, cs, keep in streams:
            p = pair_positions(cs, d, 'hinge'); p = p[keep[p] & keep[p + d]]
            mm = coo_matrix((np.ones(len(p)), (x[p], x[p + d])), shape=(V, V)).tocsr()
            m = mm if m is None else m + mm
        R[d] = bm.double_norm(m); total = m if total is None else total + m
    return R, bm.double_norm(total), bm.double_norm(total.T.tocsr())


def powered(cb, beta):
    """cb^β, поделённое на наибольшее значение (на порядок и на голосование деление не влияет)."""
    c = np.maximum(cb, 0)
    if beta == 0 or not len(c) or c.max() == 0:
        return np.ones(len(c))
    return (c == c.max()).astype(float) if beta == 'inf' else (c / c.max()) ** beta


def mcnemar(a, b):
    """Парное сравнение по задачам: выиграно, проиграно, p."""
    w, l = int((b & ~a).sum()), int((a & ~b).sum()); n = w + l
    return {'из': round(100 * a.mean(), 2), 'в': round(100 * b.mean(), 2), 'выиграно': w, 'проиграно': l,
            'p': float(f'{min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n):.2g}')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--leak', action='store_true')
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--max-cands', type=int, default=2000)
    ap.add_argument('--train-chunks', default='')
    ap.add_argument('--streams-dir', default=bm.STREAMS)
    ap.add_argument('--out', default='')
    a = ap.parse_args(); t0 = time.time()
    l2i, V, SE = bm.load_vocab(); i2l = {v: k for k, v in l2i.items()}
    ids = bm.load_stream(a.streams_dir, 2); P = bm.Pieces(ids, SE)
    top = set(json.load(open(os.path.join(ROOT, 'data/tasks/top_lemmas_1000.json')))['top_ids'])
    tasks = json.load(open(os.path.join(ROOT, 'data/tasks/chunk_000002_tasks_3000.json')))['tasks']
    Q = [t['position'] + 30 for t in tasks if int(ids[t['position'] + 30]) in top][:a.n]
    tgt = np.array([int(ids[x]) for x in Q])
    content = np.array([t < PUNCT and i2l.get(t, '').lower() not in FUNC for t in map(int, tgt)])
    train = bm.train_list(a.train_chunks, a.leak, 2)
    R, CF, CB = matrices(a.streams_dir, train, V, SE, [] if a.leak else Q)
    G = bm.GVector(R); del R
    nF, nB = CloudNorms(CF), CloudNorms(CB)
    print(f'матрицы по фрагментам {train}: {time.time() - t0:.0f} с', flush=True)

    win = np.arange(bm.CTX, len(ids)); win = win[np.argsort(ids[win - 1], kind='stable')]; last = ids[win - 1]
    g_cache, r_cache, hits = {}, {}, {}
    first, second, tenth, votes, empty_g, max_cb = [], [], [], {b: [] for b in BETAS}, 0, []
    own = {n: {'в сотне': 0, 'косинус': []} for n in NOISE}; depth_n = {n: [] for n in NOISE}

    def g_window(x):
        if x not in g_cache:
            g_cache[x] = bm.top_l2(G(P.left(x)), 25)
        return g_cache[x]

    def right(x):
        if x not in r_cache:
            r = P.right(x); k = np.flatnonzero(r != 0)
            r_cache[x] = (r[k].tolist(), (1 / (k + 1.0) ** bm.ZP).tolist())
        return r_cache[x]

    def readout(pool, w, kout=KOUT):
        acc = {}
        for j in np.argsort(-w, kind='stable')[:kout]:
            if w[j] > 0:
                for t, v in zip(*right(int(pool[j]))):
                    acc[t] = acc.get(t, 0.0) + w[j] * v
        return [t for t, _ in sorted(acc.items(), key=lambda z: -z[1])[:10]]

    def hit(name, qi, pred):
        h = hits.setdefault(name, np.zeros((2, len(Q)), bool)); p = [int(z) for z in pred[:10]]
        h[0, qi] = bool(p) and p[0] == tgt[qi]; h[1, qi] = int(tgt[qi]) in p

    def side(W, C, norms):
        """Всё, что зависит только от окон: нормы их облаков и строки C слов, которые в них есть."""
        u = np.unique(W.indices); return W[:, u], C[u], norms(W)

    def cosines(S, C, ctx):
        W, Cu, n = S; q = cloud(C, ctx); qn = np.linalg.norm(q)
        return np.where(n > 0, (W @ (Cu @ q)) / np.where(n > 0, n, 1), 0) / (qn if qn > 0 else 1)

    for qi, x in enumerate(Q):
        raw = ids[x - 30:x]
        cut = [j for j in range(29) if int(raw[j]) in SE]
        L = max(30 - (cut[-1] + 1) if cut else 30, bm.MIN_CTX)              # длина запроса — до порчи
        s, e = np.searchsorted(last, [raw[-1], raw[-1] + 1]); edge = np.sort(win[s:e])
        if not a.leak:
            edge = edge[np.abs(edge - x) > NEAR]
        if not len(edge):
            continue
        cand = edge
        if len(cand) > a.max_cands:
            k = np.random.default_rng(1000 + qi).choice(len(cand), a.max_cands, replace=False)
            if a.leak:
                k = np.unique(np.r_[k, np.flatnonzero(cand == x)])
            cand = cand[np.sort(k)]
        l0 = P.left_start(cand)
        WF = bm.bag(ids, l0, cand, V, 'linear', True)                        # мешок отбора — линейные веса
        r, t, _, _ = bm.flat_pieces(ids, np.maximum(l0, cand - 30), cand, True)
        WB = coo_matrix((np.ones(len(r)), (r, t)), shape=(len(cand), V)).tocsr()  # прошлое окна: 30 ближайших слов
        SF, SB = side(WF, CF, nF), side(WB, CB, nB)

        for seed in range(SEEDS if a.leak else 1):
            rng = np.random.default_rng([7000 + qi, seed]); where = rng.permutation(L - 1) + 1; repl = ids[rng.integers(0, len(ids), 30)]
            for n in NOISE if a.leak else [0]:
                if n == 0 and seed:
                    continue
                q = raw.copy()
                for j in where[:n]:
                    q[-1 - j] = repl[j]
                ctx = q[-L:]; tag = f'заменено {n}, набор {seed + 1}: ' if n else ''
                deep, depth = edge, 1                                        # n-грамма: голос самого глубокого набора
                while depth < 12 and int(q[-1 - depth]) != 0:
                    m = ids[deep - 1 - depth] == q[-1 - depth]
                    if not m.any():
                        break
                    deep = deep[m]; depth += 1
                cont = ids[deep]; u, c = np.unique(cont[cont != 0], return_counts=True)
                hit(tag + 'n-грамма', qi, u[np.argsort(-c)]); depth_n[n].append(depth)
                cf, cb_all = cosines(SF, CF, ctx), cosines(SB, CB, ctx)
                sel = np.argsort(-cf)[:POOL]; pool, cw, cb = cand[sel], cf[sel], cb_all[sel]
                if a.leak:
                    j = np.flatnonzero(pool == x); own[n]['в сотне'] += len(j); own[n]['косинус'] += cb[j].tolist()
                if n:
                    for b in (0, 8, 32):
                        hit(tag + f'облако β={b}', qi, readout(pool, cw * powered(cb, b)))
                    if seed:
                        continue
                sg = np.zeros(len(pool)); gq = bm.top_l2(G(ctx), 0)
                if gq is not None:
                    d = np.zeros(V, np.float32); d[gq[0]] = gq[1]
                    for j, w in enumerate(pool):
                        g = g_window(int(w))
                        if g is not None:
                            sg[j] = float(g[1] @ d[g[0]])
                if n:
                    hit(tag + 'ключ G β=32', qi, readout(pool, sg * powered(cb, 32)))
                    continue
                empty_g += gq is None
                for b in BETAS:
                    f = powered(cb, b)
                    hit(f'облако β={b}', qi, readout(pool, cw * f)); hit(f'ключ G β={b}', qi, readout(pool, sg * f))
                    hit(f'только cb^β β={b}', qi, readout(pool, f))
                    for k in OUTS:
                        hit(f'облако, окон {k}, β={b}', qi, readout(pool, cw * f, k))
                o = np.argsort(-cb_all)[:POOL]
                hit('без отбора по C_F, β=32', qi, readout(cand[o], powered(cb_all[o], 32)))
                z = np.sort(np.maximum(cb, 0))[::-1]
                max_cb.append(round(float(z[0]), 4))
                if len(z) >= 10:
                    first.append(z[0]); second.append(z[1]); tenth.append(z[9])
                    for b in BETAS:
                        w = powered(z[:10], b); votes[b].append(w / w.sum())
        if (qi + 1) % 50 == 0:
            print(f'{qi + 1}/{len(Q)} {time.time() - t0:.0f} с', flush=True)

    pc = lambda v: round(100 * float(v.mean()), 2) if len(v) else None
    res = {n: {'acc1': pc(h[0]), 'acc10': pc(h[1]), 'content_acc1': pc(h[0][content]), 'function_acc1': pc(h[0][~content])} for n, h in hits.items()}
    H = lambda n: hits[n][0]
    tests = {'облако: β 0 → 32': mcnemar(H('облако β=0'), H('облако β=32')), 'облако: β 1 → 32': mcnemar(H('облако β=1'), H('облако β=32')),
             'ключ G: β 0 → 32': mcnemar(H('ключ G β=0'), H('ключ G β=32')),
             'окон 10 → 25 при β = 1': mcnemar(H('облако β=1'), H('облако, окон 25, β=1')),
             'n-грамма → облако β=32': mcnemar(H('n-грамма'), H('облако β=32'))}
    noise = {}
    if a.leak:
        for n in NOISE:
            tags = [f'заменено {n}, набор {s + 1}: ' for s in range(SEEDS)] if n else ['']
            row = {h: {'среднее': round(float(np.mean([res[t + h]['acc1'] for t in tags])), 2), 'по наборам': [res[t + h]['acc1'] for t in tags],
                       'смысловые': round(float(np.mean([res[t + h]['content_acc1'] for t in tags])), 2)}
                   for h in ('n-грамма', 'облако β=0', 'облако β=8', 'облако β=32')}
            row['ключ G β=32 (набор 1)'] = res[tags[0] + 'ключ G β=32']['acc1']
            row['n-грамма → облако β=32, по наборам'] = [mcnemar(H(t + 'n-грамма'), H(t + 'облако β=32')) for t in tags]
            row['своё окно в сотне, % задач'] = round(100 * own[n]['в сотне'] / len(tags) / len(Q), 1)
            row['косинус своего окна, медиана'] = round(float(np.median(own[n]['косинус'])), 4)
            row['глубина n-граммы, медиана'] = float(np.median(depth_n[n])); noise[str(n)] = row
    voices = {str(b): {'доли десяти голосов, медианы': [round(float(z), 5) for z in np.median(np.array(v), 0)],
                       'сколько окон голосует, медиана': round(float(np.median([1 / (w ** 2).sum() for w in v])), 2)} for b, v in votes.items()}
    out = a.out or os.path.join(ROOT, 'data/work/part14', 'closure' + (f'_train{a.train_chunks}' if a.train_chunks else '_chunk2') + ('_leak' if a.leak else '') + '.json')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    data = {'meta': {'mode': 'leak' if a.leak else 'gen', 'tasks': len(Q), 'content_tasks': int(content.sum()), 'max_cands': a.max_cands,
                     'train_chunks': train, 'cut_around_tasks': 0 if a.leak or 2 not in train else CUT, 'seconds': round(time.time() - t0)},
            'info': {'задач без окон': len(Q) - len(max_cb), 'G запроса пуст': int(empty_g),
                     'косинус прошлого, медианы: 1-е, 2-е, 10-е окно': [round(float(np.median(v)), 4) for v in (first, second, tenth)]},
            'results': res, 'tests': tests, 'noise': noise, 'voices': voices, 'max_cb': max_cb}
    json.dump(data, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(data['info'], ensure_ascii=False))
    for n in [f'{h} β={b}' for h in ('облако', 'ключ G') for b in BETAS] + ['n-грамма']:
        print(f"{n:<24} @1 {res[n]['acc1']:6.2f}  смысловые {res[n]['content_acc1']:6.2f}")
    for n, r in noise.items():
        print(f"заменено слов {n:>2}:  n-грамма {r['n-грамма']['среднее']:6.2f}  облако β=32 {r['облако β=32']['среднее']:6.2f}")
    print('→', out, f'{time.time() - t0:.0f} с')


if __name__ == '__main__':
    main()
