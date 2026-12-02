# -*- coding: utf-8 -*-
"""
rank_depth_quality.py — сколько рангов нужно, работает ли B = Fᵀ назад, и ранги против одной плоской матрицы.

Модель — та же простая, что в части 6 (rank_sum): каждое слово контекста на расстоянии d
от цели голосует строкой своей ранговой матрицы,
    score = Σ_d (1/d)^z · L2(M_d)[слово на расстоянии d],
строки нормированы только по L2 (двойная нормировка — в частях 9–10).
Пара (контекст, цель) входит в запрос, только если её разрешает правило нарезки
(конец предложения, шарнир) — то же правило, по которому собраны матрицы.

Четыре варианта:
  forward_F       — вперёд: цель = следующее слово, контекст слева, M_d = ΔF_d;
  backward_B      — назад: цель = предыдущее слово, контекст справа, M_d = B_d = (ΔF_d)ᵀ,
                    транспонированы СЫРЫЕ счётчики, потом L2 по строкам;
  backward_FnormT — назад, но транспонирована уже нормированная матрица: (L2(ΔF_d))ᵀ;
  forward_flat    — вперёд, одна плоская матрица: сумма сырых счётчиков рангов 1..--flat-R,
                    L2 по строкам, одна и та же для любого расстояния.
Для каждой задачи считаются все глубины из --cuts за один проход (ранги добавляются по одному).

Задачи: рабочие задачи части 2 (data/tasks/chunk_000002_tasks_3000.json, цель в top-1000).
Вперёд цель стоит на position+30. Назад цель — первое слово окна задачи (position), тоже из top-1000.

Режимы обучения:
  по умолчанию — половины фрагмента 2: задачи одной половины проверяются на матрицах второй (gen внутри фрагмента);
  --train-chunks 10-19 — матрицы по фрагментам 10–19 (нужны их потоки: python scripts/fetch_data.py --what streams --chunks 10-19),
                         все задачи фрагмента 2 (фрагмент 2 в обучение не входит, это gen).

Запуск из корня репозитория:
  python scripts/part07/rank_depth_quality.py                       # ≈ 5 мин
  python scripts/part07/rank_depth_quality.py --train-chunks 10-19  # полный масштаб, ≈ 1 ч и ≈ 16 ГБ памяти
Итог: data/work/part07/rank_depth_quality.json (или _train10-19.json)
"""
import os, sys, json, time, argparse
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'part06'))
from segments import sep_cumsum, pair_positions, SENTENCE_END_CHARS, self_test  # noqa: E402

PUNCT_FROM = 99946   # id знаков в словаре v3 начинаются отсюда


def l2rows(c):
    c = c.astype(np.float32).tocsr()
    nrm = np.sqrt(np.asarray(c.multiply(c).sum(1)).ravel()); nrm[nrm == 0] = 1
    return csr_matrix((c.data / np.repeat(nrm, np.diff(c.indptr)).astype(np.float32), c.indices, c.indptr), shape=c.shape)


def count_pairs(streams, d, V):
    """streams: список (ids, cs, lo, hi) — сырые счётчики ранга d."""
    rows, cols = [], []
    for ids, cs, lo, hi in streams:
        p = pair_positions(cs, d, 'hinge')
        p = p[(p >= lo) & (p + d < hi)]
        rows.append(ids[p]); cols.append(ids[p + d])
    r = np.concatenate(rows); c = np.concatenate(cols)
    m = coo_matrix((np.ones(len(r), np.float32), (r, c)), shape=(V, V)).tocsr()
    m.sum_duplicates()
    return m


def build(streams, V, R, flat_R, variants):
    M = {k: {} for k in variants}
    flat = None
    for d in range(1, R + 1):
        c = count_pairs(streams, d, V)
        if 'forward_F' in variants or 'backward_FnormT' in variants:
            Fn = l2rows(c)
            if 'forward_F' in variants:
                M['forward_F'][d] = Fn
            if 'backward_FnormT' in variants:
                M['backward_FnormT'][d] = Fn.T.tocsr()
        if 'backward_B' in variants:
            M['backward_B'][d] = l2rows(c.T)
        if 'forward_flat' in variants and d <= flat_R:
            flat = c if flat is None else flat + c
    if 'forward_flat' in variants:
        fl = l2rows(flat)
        M['forward_flat'] = {d: fl for d in range(1, R + 1)}
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stream', default=os.path.join(ROOT, 'data/streams_v3/lemmas_npy_v3/chunk_000002.npy'))
    ap.add_argument('--streams-dir', default=os.path.join(ROOT, 'data/streams_v3/lemmas_npy_v3'))
    ap.add_argument('--train-chunks', default='', help='например 10-19; пусто — половины фрагмента 2')
    ap.add_argument('--lemma2id', default=os.path.join(ROOT, 'data/tokenizer_v3/lemma2id.json'))
    ap.add_argument('--tasks', default=os.path.join(ROOT, 'data/tasks/chunk_000002_tasks_3000.json'))
    ap.add_argument('--top-lemmas', default=os.path.join(ROOT, 'data/tasks/top_lemmas_1000.json'))
    ap.add_argument('--R', type=int, default=60)
    ap.add_argument('--flat-R', type=int, default=15)
    ap.add_argument('--cuts', default='1,2,3,5,8,10,15,20,30,45,60')
    ap.add_argument('--z', default='0,2')
    ap.add_argument('--variants', default='forward_F,backward_B,backward_FnormT,forward_flat')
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
    cuts = [int(x) for x in a.cuts.split(',') if int(x) <= a.R]
    zs = [float(x) for x in a.z.split(',')]
    variants = a.variants.split(',')
    R = a.R

    def ok(p, q):   # пара (p, q), p < q, разрешена правилом «конец предложения, шарнир»
        return cs[q] - cs[p + 1] == 0

    # задачи: вперёд — цель на position+30; назад — цель на position
    fw, bw = {}, {}
    mid = N // 2
    for t in tasks:
        p = t['position']; q = p + 30
        if a.train_chunks:
            if int(ids[q]) in top:
                fw.setdefault(0, []).append(q)
            if int(ids[p]) in top and p + R < N:
                bw.setdefault(0, []).append(p)
        else:
            if int(ids[q]) in top:
                if q + 1 <= mid: fw.setdefault(0, []).append(q)
                elif q - R >= mid: fw.setdefault(1, []).append(q)
            if int(ids[p]) in top:
                if p + R < mid: bw.setdefault(0, []).append(p)
                elif p >= mid: bw.setdefault(1, []).append(p)

    # обучение
    if a.train_chunks:
        lo_, hi_ = (a.train_chunks.split('-') + [a.train_chunks])[:2]
        train = []
        for i in range(int(lo_), int(hi_) + 1):
            fp = os.path.join(a.streams_dir, f'chunk_{i:06d}.npy')
            if not os.path.exists(fp):
                sys.exit(f'нет {fp}: python scripts/fetch_data.py --what streams --chunks {a.train_chunks}')
            x = np.load(fp).astype(np.int64); xc, _ = sep_cumsum(x, S)
            train.append((x, xc, 0, len(x)))
        assert 2 not in range(int(lo_), int(hi_) + 1), 'фрагмент 2 — тестовый, его нельзя брать в обучение'
        mats = {0: build(train, V, R, a.flat_R, variants)}
        split = f'train chunks {a.train_chunks}, test chunk 2'
    else:
        mats = {0: build([(ids, cs, mid, N)], V, R, a.flat_R, variants),
                1: build([(ids, cs, 0, mid)], V, R, a.flat_R, variants)}
        split = 'halves of chunk 2: tasks of one half, matrices on the other half'
    print(f'матрицы готовы ({time.time() - t0:.0f} с)', flush=True)

    res = {}
    for var in variants:
        backward = var.startswith('backward')
        groups = bw if backward else fw
        H = {(z, c): [0, 0, 0] for z in zs for c in cuts}
        nw = {(z, c): [0, 0, 0, 0] for z in zs for c in cuts}   # слова n, слова @1, знаки n, знаки @1
        for h, pos in groups.items():
            M = mats[h][var]
            for x in pos:
                tgt = int(ids[x])
                if backward:
                    ctx = [(d, int(ids[x + d])) for d in range(1, R + 1) if x + d < N and ok(x, x + d)]
                else:
                    ctx = [(d, int(ids[x - d])) for d in range(1, R + 1) if x - d >= 0 and ok(x - d, x)]
                for z in zs:
                    acc = np.zeros(V, np.float64); j = 0
                    for c in cuts:
                        while j < len(ctx) and ctx[j][0] <= c:
                            d, tok = ctx[j]; row = M[d][tok]
                            if row.nnz:
                                acc[row.indices] += (1.0 / d) ** z * row.data
                            j += 1
                        e = H[(z, c)]; e[2] += 1
                        hit1 = False
                        if acc.any():
                            t10 = np.argpartition(-acc, 10)[:10]
                            best = int(t10[np.argmax(acc[t10])])
                            hit1 = best == tgt
                            e[0] += hit1; e[1] += tgt in set(t10.tolist())
                        k = nw[(z, c)]
                        if tgt >= PUNCT_FROM: k[2] += 1; k[3] += hit1
                        else: k[0] += 1; k[1] += hit1
        res[var] = []
        for (z, c), e in sorted(H.items()):
            k = nw[(z, c)]
            res[var].append({'z': z, 'R': c, 'n': e[2], 'acc1': round(100 * e[0] / e[2], 2), 'acc10': round(100 * e[1] / e[2], 2),
                             'word_n': k[0], 'word_acc1': round(100 * k[1] / max(k[0], 1), 2),
                             'punct_n': k[2], 'punct_acc1': round(100 * k[3] / max(k[2], 1), 2)})
        print(f'\n{var}  (n = {res[var][0]["n"]})', flush=True)
        for r in res[var]:
            print(f"  z={r['z']:g}  R={r['R']:>2}  @1 {r['acc1']:6.2f}  @10 {r['acc10']:6.2f}  "
                  f"слова @1 {r['word_acc1']:6.2f}  знаки @1 {r['punct_acc1']:6.2f}", flush=True)

    out = a.out or os.path.join(ROOT, 'data/work/part07',
                                'rank_depth_quality' + (f'_train{a.train_chunks}' if a.train_chunks else '') + '.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    meta = {'script': 'scripts/part07/rank_depth_quality.py', 'split': split, 'tokens_test_chunk': N,
            'rule': 'sentence end (4 marks), hinge', 'R': R, 'flat_R': a.flat_R,
            'model': 'rank_sum: sum_d (1/d)^z * L2rows(M_d)[context word at distance d]; only L2 by rows',
            'forward_tasks': sum(len(v) for v in fw.values()), 'backward_tasks': sum(len(v) for v in bw.values()),
            'seconds': round(time.time() - t0, 1)}
    json.dump({'meta': meta, 'results': res}, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n→', os.path.relpath(out, ROOT), f'({meta["seconds"]} с)')


if __name__ == '__main__':
    main()
