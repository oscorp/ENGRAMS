"""Часть 15, раздел 8а: зачем облака. n-грамма и облако на незнакомом тексте (gen).

Память — фрагмент 2 (места ближе 30 лемм к задаче выброшены); с --memory-extra к ней добавляются
фрагменты 10 … 10+K−1. Матрицы облаков — фрагменты 10 … 10+K−1 (K = --matrix-chunks): фрагмента 2 в них нет.
Для каждой задачи и трёх запросов (целый, выпало 3 слова, перемешаны все, кроме последнего) записываются
первые 10 ответов n-граммы и облака (β = 0 и β = 32, как в частях 13–14).

Оценки (--summary): верное слово в первых 1/5/10; у ошибочного первого ответа — та же часть речи,
что у верного слова в тексте, и близость смысла к верному слову: косинус строк PPMI (окно ±5) по фрагментам
300–303 — другие данные и другое построение, чем у облака. Сравнение — со случайным словом той же частоты.

Запуск из корня клона (нужны потоки: python scripts/fetch_data.py --what streams --chunks 10-25
 и python scripts/fetch_data.py --what streams --chunks 300-303):
    python scripts/part15/cloud_compare.py --matrix-chunks 10
    python scripts/part15/cloud_compare.py --matrix-chunks 4 --memory-extra
    python scripts/part15/cloud_compare.py --matrix-chunks 10 --max-cands 10000 --n 1000
    python scripts/part15/cloud_compare.py --summary data/work/part15/cloud_gen_m10.json [ещё файлы]
    python scripts/part15/cloud_compare.py --compare data/work/part15/cloud_gen_m16.json data/work/part15/cloud_gen_m1.json
"""
import argparse, json, os, sys, time
import numpy as np
from scipy.sparse import coo_matrix, diags

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'part15')); sys.path.insert(0, os.path.join(ROOT, 'scripts', 'part13'))
import ngram as ng
import build_memory as bm
import window_memory as wm

OUT = os.path.join(ROOT, 'data', 'work', 'part15')
VARIANTS = ('целый', 'выпало 3', 'перемешаны')


def vocab_size():
    return int(max(json.load(open(os.path.join(ROOT, 'data/tokenizer_v3/lemma2id.json'), encoding='utf-8')).values()) + 1)


class CloudK(ng.Cloud):
    """Облако части 14 на матрицах фрагментов 10 … 10+K−1 и с выборкой до max_cands мест края."""

    def __init__(self, ids, V, SE, sd, K, max_cands):
        self.bm, self.wm, self.ids, self.V, self.maxc = bm, wm, ids, V, max_cands
        total = None
        for c in range(10, 10 + K):
            x = bm.load_stream(sd, c); cs = bm.sep_cumsum(x, SE)[0]
            for d in range(1, bm.MAX_RANK + 1):
                p = bm.pair_positions(cs, d, 'hinge')
                m = coo_matrix((np.ones(len(p), np.float32), (x[p], x[p + d])), shape=(V, V)).tocsr()
                total = m if total is None else total + m
        total.sum_duplicates()
        self.CF, self.CB = bm.double_norm(total), bm.double_norm(total.T.tocsr())
        self.nF, self.nB = wm.CloudNorms(self.CF), wm.CloudNorms(self.CB); self.P = bm.Pieces(ids, SE)

    def prepare(self, edge, x, qi):
        cand = edge
        if len(cand) > self.maxc:                       # как в частях 13–14, своё место всегда в выборке
            k = np.random.default_rng(1000 + qi).choice(len(cand), self.maxc, replace=False)
            cand = cand[np.unique(np.r_[k, np.flatnonzero(cand == x)])]
        l0 = self.P.left_start(cand); WF = bm.bag(self.ids, l0, cand, self.V, 'linear', True)
        r, t, _, _ = bm.flat_pieces(self.ids, np.maximum(l0, cand - 30), cand, True)
        WB = coo_matrix((np.ones(len(r)), (r, t)), shape=(len(cand), self.V)).tocsr()
        return cand, WF, WB, self.nF(WF), self.nB(WB)

    def rank(self, prep, ctx, beta, top=10):
        cand, WF, WB, fn, bn = prep
        if not len(cand):
            return []
        cf = self._cos(WF, self.CF, fn, ctx); o = np.argsort(-cf)[:100]
        ww = cf[o] * (np.maximum(self._cos(WB, self.CB, bn, ctx)[o], 0) ** beta if beta else 1); acc = {}
        for j in np.argsort(-ww)[:10]:
            for pos, tk in enumerate(self.P.right(int(cand[o[j]]))):
                if tk:
                    acc[int(tk)] = acc.get(int(tk), 0) + ww[j] / (pos + 1) ** 5
        return [k for k, _ in sorted(acc.items(), key=lambda kv: -kv[1])[:top]]


def run(a):
    t0 = time.time(); ids, Q, tgt, con, SE = ng.load_tasks(ng.STREAMS); V = vocab_size()
    if a.memory_extra:
        ids = np.concatenate([ids] + [bm.load_stream(a.streams_dir, c) for c in range(10, 10 + a.matrix_chunks)])
    mem = ng.Memory(ids); cl = CloudK(ids, V, SE, a.streams_dir, a.matrix_chunks, a.max_cands)
    print(f'матрицы {a.matrix_chunks} фрагм., память {len(ids)} лемм, {time.time() - t0:.0f} с', flush=True)

    def nrank(S, top=10):
        if not S:
            return []
        u, _ = ng.vote(ids, S[-1]); return [int(t) for t in u[:top]]
    rows = []
    for qi in range(min(a.n, len(Q))):
        x = int(Q[qi]); C = ids[x - 30:x]; ll = max(ng.sentence_len(C, SE), 15)
        prep = cl.prepare(mem.edge(int(C[-1]), x), x, qi)
        rng2 = np.random.default_rng([7500 + qi, 0]); where2 = rng2.permutation(ll - 1) + 1     # как в ngram.py, набор 0
        qd = np.delete(ids[x - 60:x], [59 - j for j in where2[:3]])[-30:]
        qs = C.copy(); qs[-ll:-1] = rng2.permutation(qs[-ll:-1])
        rec = {'tgt': int(tgt[qi]), 'pos': int(x)}
        for nm, q, ctx in (('целый', C, C[-ll:]), ('выпало 3', qd, qd[-(ll - 3):]), ('перемешаны', qs, qs[-ll:])):
            S = mem.chain(q, x)
            rec[nm] = {'depth': len(S), 'ngram': nrank(S), 'cloud0': cl.rank(prep, ctx, 0), 'cloud32': cl.rank(prep, ctx, 32)}
        rows.append(rec)
        if (qi + 1) % 200 == 0:
            print(f'{qi + 1} задач, {time.time() - t0:.0f} с', flush=True)
    name = f'cloud_gen_m{a.matrix_chunks}' + ('_mem' if a.memory_extra else '') + (f'_c{a.max_cands}' if a.max_cands != 2000 else '') + (f'_n{a.n}' if a.n < len(Q) else '')
    os.makedirs(OUT, exist_ok=True); f = os.path.join(OUT, name + '.json')
    json.dump({'meta': {'matrix_chunks': list(range(10, 10 + a.matrix_chunks)), 'memory_extra': a.memory_extra,
                        'max_cands': a.max_cands, 'tasks': len(rows), 'seconds': round(time.time() - t0)}, 'rows': rows},
              open(f, 'w', encoding='utf-8'), ensure_ascii=False)
    print('→', os.path.relpath(f, ROOT))


def summary(a):
    ids, Q, tgt, con, SE = ng.load_tasks(ng.STREAMS); V = vocab_size()
    morph = np.load(os.path.join(ROOT, 'data/streams_v3/morph_npy_v3/chunk_000002.npy')).astype(np.int64) >> 13
    cnt = np.zeros((V, 8), np.int64); np.add.at(cnt, (ids, morph), 1); lpos = cnt.argmax(1); lpos[cnt.sum(1) == 0] = -1
    tpos = morph[Q]
    M = None; freq = np.zeros(V)
    for c in (300, 301, 302, 303):
        x = bm.load_stream(a.streams_dir, c); cs = bm.sep_cumsum(x, SE)[0]; freq += np.bincount(x, minlength=V)
        for d in range(1, 6):
            p = bm.pair_positions(cs, d, 'hinge'); m = coo_matrix((np.ones(len(p)), (x[p], x[p + d])), shape=(V, V)).tocsr()
            M = m + m.T if M is None else M + m + m.T
    M.sum_duplicates(); tot = M.sum(); r = np.asarray(M.sum(1)).ravel()
    M = M.tocoo(); v = np.log(M.data * tot / (r[M.row] * r[M.col])); k = v > 0
    P = coo_matrix((v[k], (M.row[k], M.col[k])), shape=(V, V)).tocsr()
    n = np.sqrt(np.asarray(P.multiply(P).sum(1)).ravel()); P = (diags(np.where(n > 0, 1 / np.maximum(n, 1e-12), 0)) @ P).tocsr()
    order = np.argsort(-freq); frank = np.empty(V, np.int64); frank[order] = np.arange(V)

    def sim(x, y):
        ra, rb = P[x], P[y]
        return float(ra.multiply(rb).sum()) if ra.nnz and rb.nnz else np.nan
    res = {}
    for f in a.summary:
        D = json.load(open(f, encoding='utf-8'))['rows']; T = np.array([d['tgt'] for d in D]); n = len(D)
        rng = np.random.default_rng(0)

        def rand_like(x):
            lo, hi = max(0, frank[x] - 50), min(V - 1, frank[x] + 50); c = order[rng.integers(lo, hi + 1)]
            while c == x or c == 0 or c >= 99946:
                c = order[rng.integers(lo, hi + 1)]
            return int(c)
        R = {'задач': n}
        for var in VARIANTS:
            dep = np.array([d[var]['depth'] for d in D]); R[var] = {}
            hit1 = {}
            for meth in ('ngram', 'cloud0', 'cloud32'):
                L = [d[var][meth] for d in D]
                h = {kk: np.array([t in l[:kk] for t, l in zip(T, L)]) for kk in (1, 2, 5, 10)}; hit1[meth] = h[1]
                wrong = [i for i in range(n) if L[i] and L[i][0] != T[i]]
                rnd = [rand_like(L[i][0]) for i in wrong]
                s1 = np.array([sim(L[i][0], T[i]) for i in wrong]); s0 = np.array([sim(c, T[i]) for c, i in zip(rnd, wrong)])
                ok = np.isfinite(s1) & np.isfinite(s0)
                R[var][meth] = {'верно в 1/2/5/10': [round(100 * h[kk].mean(), 2) for kk in (1, 2, 5, 10)],
                                'ошибок': len(wrong),
                                'часть речи ошибки, % (случайное слово)': [round(100 * np.mean([lpos[L[i][0]] == tpos[i] for i in wrong]), 1),
                                                                           round(100 * np.mean([lpos[c] == tpos[i] for c, i in zip(rnd, wrong)]), 1)],
                                'близость ошибки (случайное слово)': [round(float(np.mean(s1[ok])), 3), round(float(np.mean(s0[ok])), 3)],
                                'по глубине, верно на 1-м': {f'{lo}-{hi}': [int(((dep >= lo) & (dep <= hi)).sum()), round(100 * h[1][(dep >= lo) & (dep <= hi)].mean(), 1)]
                                                             for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 4), (5, 99)) if ((dep >= lo) & (dep <= hi)).any()}}
            for meth in ('cloud0', 'cloud32'):
                c, g = hit1[meth], hit1['ngram']
                R[var][meth]['против n-граммы'] = ng.mcnemar(c, g)
                R[var][meth]['только облако / только n-грамма / хотя бы один, %'] = [int((c & ~g).sum()), int((g & ~c).sum()), round(100 * (c | g).mean(), 2)]
        res[os.path.basename(f)] = R
        print(os.path.basename(f), json.dumps({v: {m: R[v][m]['верно в 1/2/5/10'] for m in ('ngram', 'cloud0', 'cloud32')} for v in VARIANTS}, ensure_ascii=False), flush=True)
    os.makedirs(OUT, exist_ok=True); f = os.path.join(OUT, 'cloud_compare_summary.json')
    json.dump(res, open(f, 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print('→', os.path.relpath(f, ROOT))


def compare(a):
    """Два прогона на одних задачах: облако A против облака B (верно на первом месте), точный тест Мак-Немара."""
    A, B = (json.load(open(f, encoding='utf-8'))['rows'] for f in a.compare); n = min(len(A), len(B))
    for var in VARIANTS:
        for meth in ('ngram', 'cloud0', 'cloud32'):
            h = [np.array([bool(r[var][meth]) and r[var][meth][0] == r['tgt'] for r in X[:n]]) for X in (A, B)]
            print(f'{var:10s} {meth:7s} {100 * h[0].mean():.2f} против {100 * h[1].mean():.2f} ({n} задач): {ng.mcnemar(h[0], h[1])}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--matrix-chunks', type=int, default=10)
    ap.add_argument('--memory-extra', action='store_true')
    ap.add_argument('--max-cands', type=int, default=2000)
    ap.add_argument('--n', type=int, default=2820)
    ap.add_argument('--streams-dir', default=ng.STREAMS)
    ap.add_argument('--summary', nargs='*')
    ap.add_argument('--compare', nargs=2)
    a = ap.parse_args()
    compare(a) if a.compare else summary(a) if a.summary else run(a)


if __name__ == '__main__':
    main()
