# -*- coding: utf-8 -*-
"""
zipf_ways.py — веса Ципфа: три способа приложить вес расстояния, сумма голосов против произведения строк.

Вес расстояния d: (1/d)^z (ранг 1 — соседнее слово). Строки нормированы только по L2
(двойная нормировка — в частях 9–10). Пара (контекст, цель) входит в запрос, только если её
разрешает правило нарезки части 6 (конец предложения, шарнир) — то же правило, по которому
собраны матрицы. Слова контекста — на расстояниях 1..R от цели (R = 15, как в чемпионе).

Варианты (для каждого z из --z):
  way1_matrix_only   — способ 1, одна матрица: L2(Σ_d (1/d)^z · ΔF_d), d = 1..R;
                       в запросе все слова контекста голосуют с весом 1;
  way1_matrix_query  — то же, но и в запросе слово на расстоянии d голосует с весом (1/d)^z;
  way2_sum           — способ 2, ранговые матрицы: Σ_d (1/d)^z · L2(ΔF_d)[слово на расстоянии d];
  way2_prod_soft     — произведение строк: Σ_d (1/d)^z · log(L2(ΔF_d)[...] + 1e-6), вес — показатель степени;
  way2_prod_strict   — то же с добавкой 1e-100 (почти строгое пересечение);
  way2_prod_scalar   — строгое произведение, вес — множитель ПЕРЕД строкой: log((1/d)^z · L2(ΔF_d)[...] + 1e-100).
Способ 3, пик на глубине (для s из --peak-s, z из --peak-z):
  way3_peak          — слово на расстоянии d голосует строкой L2(Σ_k (1/(1+|k−d|))^s · ΔF_k),
                       k в пределах d ± --peak-window и 1..--peak-ranks; голоса складываются с весом (1/d)^z.
                       Связи с k > d — это связи «за пиком».

Задачи: рабочие задачи части 2 (data/tasks/chunk_000002_tasks_3000.json, цель на position+30, цель в top-1000).

Режимы обучения:
  по умолчанию — половины фрагмента 2: задачи одной половины проверяются на матрицах другой (gen внутри фрагмента);
  --train-chunks 10-19 — матрицы по фрагментам 10–19 (потоки: python scripts/fetch_data.py --what streams --chunks 10-19),
                         тест — все задачи фрагмента 2.

Запуск из корня репозитория:
  python scripts/part08/zipf_ways.py                       # ≈ 4 мин
  python scripts/part08/zipf_ways.py --train-chunks 10-19 --peak-s 3 --peak-window 5
Итог: data/work/part08/zipf_ways.json (или _train10-19.json)
"""
import os, sys, json, time, argparse
import numpy as np
from scipy.sparse import coo_matrix

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'part06'))
from segments import sep_cumsum, pair_positions, SENTENCE_END_CHARS, self_test  # noqa: E402

PUNCT_FROM = 99946   # id знаков в словаре v3 начинаются отсюда


def count_pairs(streams, d, V):
    rows, cols = [], []
    for ids, cs, lo, hi in streams:
        p = pair_positions(cs, d, 'hinge')
        p = p[(p >= lo) & (p + d < hi)]
        rows.append(ids[p]); cols.append(ids[p + d])
    r = np.concatenate(rows); c = np.concatenate(cols)
    m = coo_matrix((np.ones(len(r), np.float64), (r, c)), shape=(V, V)).tocsr()
    m.sum_duplicates()
    return m


def combine(parts):
    """parts: список (indices, data, weight) → L2-нормированная сумма (indices, data)."""
    parts = [(i, v, w) for i, v, w in parts if len(i) and w > 0]
    if not parts:
        return None
    if len(parts) == 1:
        i, v, _ = parts[0]; s = v.copy()
    else:
        idx = np.concatenate([i for i, _, _ in parts])
        val = np.concatenate([v * w for _, v, w in parts])
        i, inv = np.unique(idx, return_inverse=True)
        s = np.bincount(inv, weights=val)
    n = np.sqrt((s * s).sum())
    return (i, s / n) if n > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stream', default=os.path.join(ROOT, 'data/streams_v3/lemmas_npy_v3/chunk_000002.npy'))
    ap.add_argument('--streams-dir', default=os.path.join(ROOT, 'data/streams_v3/lemmas_npy_v3'))
    ap.add_argument('--train-chunks', default='', help='например 10-19; пусто — половины фрагмента 2')
    ap.add_argument('--lemma2id', default=os.path.join(ROOT, 'data/tokenizer_v3/lemma2id.json'))
    ap.add_argument('--tasks', default=os.path.join(ROOT, 'data/tasks/chunk_000002_tasks_3000.json'))
    ap.add_argument('--top-lemmas', default=os.path.join(ROOT, 'data/tasks/top_lemmas_1000.json'))
    ap.add_argument('--R', type=int, default=15)
    ap.add_argument('--z', default='0,0.5,1,2,3,5')
    ap.add_argument('--scalar-z', default='2,5')
    ap.add_argument('--peak-s', default='1,2,3,5')
    ap.add_argument('--peak-z', default='0,2')
    ap.add_argument('--peak-ranks', type=int, default=30)
    ap.add_argument('--peak-window', type=int, default=30)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    assert self_test(verbose=False), 'segments.self_test не прошёл'
    t0 = time.time()

    ids = np.load(a.stream).astype(np.int64); N = len(ids)
    l2i = json.load(open(a.lemma2id, encoding='utf-8')); V = max(l2i.values()) + 1
    S = {l2i[c] for c in SENTENCE_END_CHARS if c in l2i}
    cs, _ = sep_cumsum(ids, S)
    top = set(json.load(open(a.top_lemmas, encoding='utf-8'))['top_ids'])
    tasks = json.load(open(a.tasks, encoding='utf-8'))['tasks']
    R = a.R
    zs = [float(x) for x in a.z.split(',')]
    szs = [float(x) for x in a.scalar_z.split(',') if x]
    pss = [float(x) for x in a.peak_s.split(',') if x]
    pzs = [float(x) for x in a.peak_z.split(',') if x]
    D = max(R, a.peak_ranks if pss else R)

    groups = {}
    mid = N // 2
    for t in tasks:
        q = t['position'] + 30
        if int(ids[q]) not in top:
            continue
        if a.train_chunks:
            groups.setdefault(0, []).append(q)
        elif q + 1 <= mid:
            groups.setdefault(0, []).append(q)
        elif q - D >= mid:
            groups.setdefault(1, []).append(q)

    if a.train_chunks:
        lo_, hi_ = (a.train_chunks.split('-') + [a.train_chunks])[:2]
        rng = range(int(lo_), int(hi_) + 1)
        assert 2 not in rng, 'фрагмент 2 — тестовый, его нельзя брать в обучение'
        train = []
        for i in rng:
            fp = os.path.join(a.streams_dir, f'chunk_{i:06d}.npy')
            if not os.path.exists(fp):
                sys.exit(f'нет {fp}: python scripts/fetch_data.py --what streams --chunks {a.train_chunks}')
            x = np.load(fp).astype(np.int64); xc, _ = sep_cumsum(x, S)
            train.append((x, xc, 0, len(x)))
        raw = {0: {d: count_pairs(train, d, V) for d in range(1, D + 1)}}
        split = f'train chunks {a.train_chunks}, test chunk 2'
    else:
        raw = {0: {d: count_pairs([(ids, cs, mid, N)], d, V) for d in range(1, D + 1)},
               1: {d: count_pairs([(ids, cs, 0, mid)], d, V) for d in range(1, D + 1)}}
        split = 'halves of chunk 2: tasks of one half, matrices on the other half'
    print(f'матрицы готовы ({time.time() - t0:.0f} с), задач {sum(len(v) for v in groups.values())}', flush=True)

    names = []
    for z in zs:
        names += [f'way1_matrix_only z={z:g}', f'way1_matrix_query z={z:g}', f'way2_sum z={z:g}',
                  f'way2_prod_soft z={z:g}', f'way2_prod_strict z={z:g}']
    names += [f'way2_prod_scalar z={z:g}' for z in szs]
    names += [f'way3_peak s={s:g} z={z:g}' for s in pss for z in pzs]
    H = {n: [0, 0, 0, 0, 0] for n in names}   # @1, @10, n, слова n, слова @1
    LOG_SOFT, LOG_STRICT = np.log(1e-6), np.log(1e-100)

    def ok(p, q):
        return cs[q] - cs[p + 1] == 0

    for h, pos in groups.items():
        cache = {}

        def rows(tok):
            r = cache.get(tok)
            if r is None:
                r = []
                for d in range(1, D + 1):
                    m = raw[h][d]; s, e = m.indptr[tok], m.indptr[tok + 1]
                    r.append((m.indices[s:e], m.data[s:e]))
                cache[tok] = r
            return r

        for x in pos:
            tgt = int(ids[x])
            ctx = [(d, int(ids[x - d])) for d in range(1, R + 1) if x - d >= 0 and ok(x - d, x)]
            rk = {}   # L2-строки рангов
            for d, tok in ctx:
                i, v = rows(tok)[d - 1]
                rk[d] = combine([(i, v, 1.0)])
            acc = {n: np.zeros(V) for n in names}
            for z in zs:
                w = {d: (1.0 / d) ** z for d in range(1, D + 1)}
                for d, tok in ctx:
                    one = combine([(i, v, w[dd]) for dd, (i, v) in enumerate(rows(tok)[:R], 1)])
                    if one is not None:
                        acc[f'way1_matrix_only z={z:g}'][one[0]] += one[1]
                        acc[f'way1_matrix_query z={z:g}'][one[0]] += w[d] * one[1]
                    if rk[d] is not None:
                        i, v = rk[d]
                        acc[f'way2_sum z={z:g}'][i] += w[d] * v
                        acc[f'way2_prod_soft z={z:g}'][i] += w[d] * (np.log(v + 1e-6) - LOG_SOFT)
                        acc[f'way2_prod_strict z={z:g}'][i] += w[d] * (np.log(v + 1e-100) - LOG_STRICT)
            for z in szs:
                for d, tok in ctx:
                    if rk[d] is not None:
                        i, v = rk[d]
                        acc[f'way2_prod_scalar z={z:g}'][i] += np.log((1.0 / d) ** z * v + 1e-100) - LOG_STRICT
            for s in pss:
                for d, tok in ctx:
                    rr = rows(tok)
                    lo = max(1, d - a.peak_window); hi = min(a.peak_ranks, d + a.peak_window)
                    pk = combine([(rr[dd - 1][0], rr[dd - 1][1], (1.0 / (1 + abs(dd - d))) ** s) for dd in range(lo, hi + 1)])
                    if pk is None:
                        continue
                    for z in pzs:
                        acc[f'way3_peak s={s:g} z={z:g}'][pk[0]] += (1.0 / d) ** z * pk[1]
            for n in names:
                v = acc[n]; e = H[n]; e[2] += 1
                hit1 = False
                if v.any():
                    t10 = np.argpartition(-v, 10)[:10]
                    best = int(t10[np.argmax(v[t10])])
                    hit1 = best == tgt
                    e[0] += hit1; e[1] += tgt in set(t10.tolist())
                if tgt < PUNCT_FROM:
                    e[3] += 1; e[4] += hit1
        print(f'половина {h}: {len(pos)} задач, {time.time() - t0:.0f} с', flush=True)

    res = {}
    for n in names:
        e = H[n]
        res[n] = {'n': e[2], 'acc1': round(100 * e[0] / e[2], 2), 'acc10': round(100 * e[1] / e[2], 2),
                  'word_n': e[3], 'word_acc1': round(100 * e[4] / max(e[3], 1), 2)}
        print(f"  {n:<28} @1 {res[n]['acc1']:6.2f}  @10 {res[n]['acc10']:6.2f}  слова @1 {res[n]['word_acc1']:6.2f}", flush=True)

    out = a.out or os.path.join(ROOT, 'data/work/part08',
                                'zipf_ways' + (f'_train{a.train_chunks}' if a.train_chunks else '') + '.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    meta = {'script': 'scripts/part08/zipf_ways.py', 'split': split, 'tokens_test_chunk': N,
            'rule': 'sentence end (4 marks), hinge', 'R': R, 'weight': '(1/d)^z, d = 1 for the adjacent word',
            'peak': f'row for distance d = L2(sum_k (1/(1+|k-d|))^s * dF_k), k in d±{a.peak_window}, 1..{a.peak_ranks}',
            'normalisation': 'L2 by rows only', 'tasks': sum(len(v) for v in groups.values()),
            'seconds': round(time.time() - t0, 1)}
    json.dump({'meta': meta, 'results': res}, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n→', os.path.relpath(out, ROOT), f'({meta["seconds"]} с)')


if __name__ == '__main__':
    main()
