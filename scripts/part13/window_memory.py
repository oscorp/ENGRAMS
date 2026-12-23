# -*- coding: utf-8 -*-
"""
window_memory.py — замер части 13: память окон на задачах части 2.

Память — все места фрагмента 2 (шаг 1). Окно = место x (цель), его части описаны в build_memory.py.
Запрос — 30 лемм перед целью, приведённые к началу предложения (не меньше 15).

Поиск идёт, как у чемпиона:
  1) край: окна с тем же последним словом; глубина — сколько слов подряд совпало справа налево (до 12);
  2) n-грамма: голос продолжений самого глубокого набора;
  3) облако: среди окон края (не больше --max-cands, случайная подвыборка) — косинус облаков, пул 100;
  4) ключ: G(окна) · G(запроса); замыкание — косинус облаков прошлого в степени 32 (часть 14);
  5) выдача: сумма мешков справа десяти лучших окон.

leak — окно задачи есть в памяти; gen — окна ближе 30 лемм к задаче выброшены.

Запуск из корня репозитория:
  python scripts/part13/window_memory.py [--leak]                       # матрицы по фрагменту 2
  python scripts/part13/window_memory.py --train-chunks 10-19 [--leak]  # матрицы по фрагментам 10–19 (+2 при leak)
  python scripts/part13/window_memory.py ... --memory ПАПКА             # окна читаются из памяти, собранной build_memory.py
Без --memory окна строятся на лету, мешки не усечены.
"""
import argparse, json, os, sys, time
import numpy as np
from scipy.sparse import load_npz

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_memory as bm  # noqa

PUNCT, POOL, KOUT, BETA, HOT = 99946, 100, 10, 32, 2000
FUNC = set("""
в на с из к по за под над о об от до для при про через без между у во со ко
и а но или либо да же ли бы б не ни то что чтобы как когда где куда пока если хотя
я ты он она оно мы вы они себя свой мой твой наш ваш этот тот такой который какой
весь всякий каждый сам самый другой иной один
быть мочь стать являться бывать
уже ещё еще тоже также лишь только даже вот именно почти просто разве
""".split())


class CloudNorms:
    """‖Σ w_u · C[u]‖ для многих окон сразу.

    Почти в каждом окне есть «и», «в», запятая, а их строки в C длинные; складывать их заново в каждом окне дорого.
    Поэтому сумма делится на две части: HOT самых длинных строк (h) и остальные (t):
        ‖h + t‖² = h·h + 2 h·t + t·t.
    Скалярные произведения любой строки с длинными считаются один раз на слово и запоминаются (KH);
    t складывается прямо, это короткие строки."""

    def __init__(self, C):
        self.C = C.astype(np.float32); V = C.shape[0]
        self.hot = np.sort(np.argsort(-np.diff(C.indptr), kind='stable')[:min(HOT, V)])
        self.is_hot = np.zeros(V, bool); self.is_hot[self.hot] = True
        self.HT = self.C[self.hot].T.toarray(order='C')                    # словарь × HOT
        self.KH = np.zeros((V, len(self.hot)), np.float32); self.done = np.zeros(V, bool)
        self._fill(self.hot)

    def _fill(self, new):
        for s in range(0, len(new), 2000):
            b = new[s:s + 2000]; self.KH[b] = self.C[b] @ self.HT
        self.done[new] = True

    def __call__(self, W):
        U = np.unique(W.indices); self._fill(U[~self.done[U]])
        rare = U[~self.is_hot[U]]
        Wh, Wt = W[:, self.hot], W[:, rare]
        hh = np.asarray(Wh.multiply(Wh @ self.KH[self.hot]).sum(1)).ravel()
        ht = np.asarray(Wh.multiply(Wt @ self.KH[rare]).sum(1)).ravel()
        T = Wt @ self.C[rare]; tt = np.asarray(T.multiply(T).sum(1)).ravel()
        return np.sqrt(np.maximum(hh + 2 * ht + tt, 0))


def cloud(M, seq):
    v = np.zeros(M.shape[1], np.float32)
    for t in seq:
        s, e = M.indptr[t], M.indptr[t + 1]
        v[M.indices[s:e]] += M.data[s:e]
    return v


def row(m, i):
    return m.indices[m.indptr[i]:m.indptr[i + 1]], m.data[m.indptr[i]:m.indptr[i + 1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--leak', action='store_true')
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--max-cands', type=int, default=2000)
    ap.add_argument('--train-chunks', default='')
    ap.add_argument('--memory', default='', help='папка памяти из build_memory.py')
    ap.add_argument('--streams-dir', default=bm.STREAMS)
    ap.add_argument('--out', default='')
    a = ap.parse_args(); t0 = time.time()
    l2i, V, SE = bm.load_vocab(); i2l = {v: k for k, v in l2i.items()}
    ids = bm.load_stream(a.streams_dir, 2); P = bm.Pieces(ids, SE)
    top = set(json.load(open(os.path.join(ROOT, 'data/tasks/top_lemmas_1000.json')))['top_ids'])
    tasks = json.load(open(os.path.join(ROOT, 'data/tasks/chunk_000002_tasks_3000.json')))['tasks']
    Q = [t['position'] + 30 for t in tasks if int(ids[t['position'] + 30]) in top][:a.n]

    train = bm.train_list(a.train_chunks, a.leak, 2)
    win = np.arange(bm.CTX, len(ids)); mem = None
    if a.memory:
        # правило согласования: память и запрос обязаны быть построены одинаково
        meta = json.load(open(os.path.join(a.memory, 'meta.json'), encoding='utf-8'))
        want = {'chunk': 2, 'train_chunks': train, 'min_ctx': bm.MIN_CTX, 'max_seg': bm.MAX_SEG, 'max_rank': bm.MAX_RANK, 'g_mode': 'strict'}
        bad = {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}
        if bad:
            sys.exit(f'память и запрос построены по-разному (память, запрос): {bad}')
        mem = {n: load_npz(os.path.join(a.memory, n + '.npz')).tocsr() for n in ('g_left', 'bag_left', 'bag_right')}
        win = win[:meta['windows']]
    R, CF, CB = bm.matrices(a.streams_dir, train, V, SE)
    G = bm.GVector(R); del R
    norms = CloudNorms(CF)
    print(f'матрицы по фрагментам {train}: {time.time() - t0:.0f} с', flush=True)

    # край: окна по последнему слову
    if mem is None:
        o = np.argsort(ids[win - 1], kind='stable')
        words, starts = np.unique(ids[win - 1][o], return_index=True)
        E = {'words': words, 'starts': np.r_[starts, len(o)], 'windows': o}
    else:
        E = dict(np.load(os.path.join(a.memory, 'edge_index.npz')))
    e2i = {int(u): i for i, u in enumerate(E['words'])}
    g_cache, heads, info, empty, n_content = {}, {}, {}, 0.0, 0
    n_edge, has_pair, in_pool = [], [], []

    def g_window(x, top_m):
        if mem is not None and top_m == 25:
            i, v = row(mem['g_left'], x - bm.CTX)
            return (i, v) if len(i) else None
        if x not in g_cache:
            g_cache[x] = G(P.left(x))
        return bm.top_l2(g_cache[x], top_m)

    def hit(name, pred, tgt, cflag, depth):
        e = heads.setdefault(name, {'n': 0, 'h1': 0, 'h10': 0, 'cn': 0, 'c1': 0, 'dep': {}})
        h1 = bool(len(pred)) and int(pred[0]) == tgt; h10 = tgt in set(int(z) for z in pred[:10])
        e['n'] += 1; e['h1'] += h1; e['h10'] += h10
        if cflag:
            e['cn'] += 1; e['c1'] += h1
        d = e['dep'].setdefault(str(min(depth, 6)), [0, 0]); d[0] += 1; d[1] += h1

    def readout(cand, ww, kind='zipf'):
        acc = {}
        for j in np.argsort(-ww)[:KOUT] if len(cand) else []:
            if ww[j] <= 0:
                continue
            x = int(cand[j])
            if mem is not None and kind == 'zipf':
                tok, val = row(mem['bag_right'], x - bm.CTX); o = np.argsort(-val, kind='stable')
                pairs = zip(tok[o], val[o])
            else:
                r = P.right(x); n = len(r)
                pairs = ((t, bm.LIN_MAX * n - bm.LIN_P * p if kind == 'linear' else 1.0 / (p + 1) ** bm.ZP) for p, t in enumerate(r))
            for t, v in pairs:
                if t != 0:
                    acc[int(t)] = acc.get(int(t), 0.0) + ww[j] * float(v)
        return [t for t, _ in sorted(acc.items(), key=lambda z: -z[1])]

    for qi, x in enumerate(Q):
        tgt = int(ids[x]); cflag = tgt < PUNCT and i2l.get(tgt, '').lower() not in FUNC; n_content += cflag
        ctx_raw = ids[x - 30:x]
        cut = [j for j in range(len(ctx_raw) - 1) if int(ctx_raw[j]) in SE]
        ctx = ctx_raw[cut[-1] + 1:] if cut else ctx_raw
        ctx = ctx if len(ctx) >= bm.MIN_CTX else ctx_raw[-bm.MIN_CTX:]

        # 1) край и глубина
        k = e2i.get(int(ctx_raw[-1]))
        wid = win[E['windows'][E['starts'][k]:E['starts'][k + 1]]] if k is not None else np.zeros(0, np.int64)
        if not a.leak:
            wid = wid[np.abs(wid - x) > 30]
        cand, deep, depth = wid, wid, int(len(wid) > 0)
        while depth and depth < 12 and int(ctx_raw[-1 - depth]) != 0:
            m = ids[deep - 1 - depth] == ctx_raw[-1 - depth]
            if not m.any():
                break
            deep = deep[m]; depth += 1
        b = 'глубина ' + ('6+' if depth >= 6 else str(depth)); info[b] = info.get(b, 0) + 1
        n_edge.append(len(wid)); has_pair.append(bool((ids[wid] == tgt).any()))

        # 2) n-грамма
        cont = ids[deep]; u, c = np.unique(cont[cont != 0], return_counts=True)
        ngram = u[np.argsort(-c)]
        hit('n-грамма', ngram, tgt, cflag, depth)
        if depth == 0:                                     # края нет — ответа нет ни у одной головы
            continue
        if len(cand) > a.max_cands:
            keep = np.random.default_rng(1000 + qi).choice(len(cand), a.max_cands, replace=False)
            if a.leak:
                keep = np.unique(np.r_[keep, np.flatnonzero(cand == x)])
            cand = cand[np.sort(keep)]

        # 3) облако: cos(Σ w_u C_F[u], Σ C_F[t]) — длина запроса на порядок не влияет
        l0 = P.left_start(cand); q = CF @ cloud(CF, ctx); cos = {}
        for kind in ('linear', 'binary', 'zipf'):
            if mem is not None and kind == 'linear':
                W = mem['bag_left'][cand - bm.CTX]
            else:
                W = bm.bag(ids, l0, cand, V, kind, True)
            nb = norms(W); cos[kind] = np.where(nb > 0, (W @ q) / np.where(nb > 0, nb, 1), 0)
            o = np.argsort(-cos[kind])[:POOL]
            hit({'linear': 'облако', 'binary': 'облако, мешок слева бинарный', 'zipf': 'облако, мешок слева Ципф'}[kind],
                readout(cand[o], cos[kind][o]), tgt, cflag, depth)
        o = np.argsort(-cos['linear'])[:POOL]; pool, cw = cand[o], cos['linear'][o]
        in_pool.append(bool((ids[pool] == tgt).any()))
        hit('облако, выдача линейными весами', readout(pool, cw, 'linear'), tgt, cflag, depth)

        # замыкание: косинус облаков прошлого, 30 ближайших слов окна
        qb = cloud(CB, ctx); qbn = np.linalg.norm(qb); cb = np.zeros(len(pool))
        for j, w in enumerate(pool):
            lf = P.left(int(w))[-30:] if mem is None else np.repeat(*(lambda r: (r[0], bm.decode(r[1])[0]))(row(mem['bag_left'], int(w) - bm.CTX)))
            v = cloud(CB, lf); nn = np.linalg.norm(v)
            cb[j] = float(qb @ v / (qbn * nn)) if nn > 0 and qbn > 0 else 0.0
        cl = np.maximum(cb, 0) ** BETA

        # 4) ключ G
        def key(gq, top_m):
            s = np.zeros(len(pool)); d = np.zeros(V, np.float32)
            if gq is not None:
                d[gq[0]] = gq[1]
                for j, w in enumerate(pool):
                    g = g_window(int(w), top_m)
                    if g is not None:
                        s[j] = float(g[1] @ d[g[0]])
            return s
        gq = bm.top_l2(G(ctx), 0)
        info['G запроса пуст'] = info.get('G запроса пуст', 0) + (gq is None)
        if gq is not None:
            empty += np.mean([g_window(int(w), 25) is None for w in pool]); info['_q'] = info.get('_q', 0) + 1
        s25, sall = key(gq, 25), key(gq, 0)
        best = readout(pool, s25 * cl)
        hit('облако · замыкание', readout(pool, cw * cl), tgt, cflag, depth)
        hit('G окна', readout(pool, s25), tgt, cflag, depth)
        hit('G окна · замыкание', best, tgt, cflag, depth)
        hit('G окна, все координаты', readout(pool, sall), tgt, cflag, depth)
        hit('G окна, все координаты · замыкание', readout(pool, sall * cl), tgt, cflag, depth)
        hit('запрос 30 лемм без границы предложения · замыкание', readout(pool, key(bm.top_l2(G(ctx_raw), 0), 25) * cl), tgt, cflag, depth)
        for h0 in (2, 3, 4, 6):
            hit(f'переключение: n-грамма при глубине ≥ {h0}', ngram if depth >= h0 else best, tgt, cflag, depth)
        if (qi + 1) % 25 == 0:
            print(f'{qi + 1}/{len(Q)} {time.time() - t0:.0f} с', flush=True)

    info['G окон пула пусто, % (при непустом G запроса)'] = round(100 * empty / max(info.pop('_q', 0), 1), 1)
    info['окон с тем же последним словом, медиана'] = int(np.median(n_edge))
    info['пара «последнее слово — ответ» есть в памяти, % задач'] = round(100 * sum(has_pair) / len(Q), 1)
    info['ответ есть среди 100 отобранных окон, % задач'] = round(100 * sum(in_pool) / len(Q), 1)
    res = {}
    for nm, e in heads.items():
        if e['n'] < len(Q):                                # задачи без края входят в знаменатель
            e['dep']['0'] = [len(Q) - e['n'], 0]; e['n'] = len(Q); e['cn'] = n_content
        res[nm] = {'n': e['n'], 'acc1': round(100 * e['h1'] / e['n'], 2), 'acc10': round(100 * e['h10'] / e['n'], 2),
                   'content_n': e['cn'], 'content_acc1': round(100 * e['c1'] / max(e['cn'], 1), 2),
                   'by_depth': {b: [v[0], round(100 * v[1] / v[0], 1)] for b, v in sorted(e['dep'].items())}}
        print(f"{nm:<52} @1 {res[nm]['acc1']:6.2f} @10 {res[nm]['acc10']:6.2f} смысловые @1 {res[nm]['content_acc1']:6.2f}", flush=True)
    out = a.out or os.path.join(ROOT, 'data/work/part13', 'window_memory' + (f'_train{a.train_chunks}' if a.train_chunks else '_chunk2')
                                + ('_leak' if a.leak else '') + ('_stored' if a.memory else '') + '.json')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump({'meta': {'mode': 'leak' if a.leak else 'gen (окна ближе 30 выброшены)', 'tasks': len(Q), 'max_cands': a.max_cands,
                        'memory': 'собранная, мешки до 25 слов' if a.memory else 'все места фрагмента 2, на лету',
                        'train_chunks': train, 'seconds': round(time.time() - t0)},
               'info': dict(sorted(info.items())), 'results': res}, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('→', out, f'{time.time() - t0:.0f} с')


if __name__ == '__main__':
    main()
