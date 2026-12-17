# -*- coding: utf-8 -*-
"""
norm_pmi.py — нормировка ранговых матриц и PMI: виды нормировки × два потребителя (сумма голосов, строгое произведение).

Матрицы: ранги d = 1..R по правилу части 6 (конец предложения, шарнир). Каждая ранговая матрица нормируется отдельно:
  raw        сырые счётчики
  l2r, l1r   строки (L2 / L1)
  l2c, l1c   столбцы (L2 / L1)
  l1c_l2r    сначала столбцы L1, потом строки L2 (двойная нормировка чемпиона)
  l2c_l2r    сначала столбцы L2, потом строки L2
  l1r_l1c    сначала строки L1, потом столбцы L1 (обратный порядок)
  pmi        exp(PMI) = M·N/(R_t·C_c) на исходных суммах строк и столбцов
  ppmi       PMI, только пары с PMI > 0 (в сумме голосов — значение PMI, в произведении — exp(PMI))
  aX_l2r     столбцы делятся на C_c^X (X = 0.25, 0.5, 0.75), потом строки L2: X = 0 — без деления у кандидата, X = 1 — PMI
Потребители (слово на расстоянии d весит (1/d)^z):
  sum   Σ_d w_d · строка_d[j]
  prod  строгое произведение строк: Σ_d w_d · (log(строка_d[j] + 1e-100) − log 1e-100), как в части 8
Нули нигде не заменяются: деление выполняется только для ненулевых сумм, логарифм берётся только от хранимых значений.

Режимы:
  по умолчанию — gen внутри фрагмента 2: задачи одной половины, матрицы по другой половине;
  --leak       — матрицы по всему фрагменту 2, задачи внутри (окно задачи есть в обучении);
  --train-chunks 10-19 — матрицы по фрагментам 10–19, тест — задачи фрагмента 2 (gen);
                 вместе с --leak фрагмент 2 добавляется в обучение.
Без --train-chunks скрипт сначала проверяет тождества на всём фрагменте 2: exp(PMI) == «строки L1 → столбцы L1 × N»;
остаток log(двойная) − PMI постоянен внутри строки, у обратного порядка — внутри столбца; доля пар с PMI > 0.

Запуск из корня репозитория:
  python scripts/part09/norm_pmi.py            # gen, ≈ 2 мин
  python scripts/part09/norm_pmi.py --leak     # leak, ≈ 2 мин
  python scripts/part09/norm_pmi.py --train-chunks 10-19 [--leak]
Итог: data/work/part09/norm_pmi[_train10-19][_leak].json
"""
import os, sys, json, time, argparse
import numpy as np
from scipy.sparse import coo_matrix, diags

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'part06'))
from segments import sep_cumsum, pair_positions, SENTENCE_END_CHARS, self_test  # noqa: E402

PUNCT_FROM = 99946   # id знаков в словаре v3 начинаются отсюда
NORMS = ['raw', 'l2r', 'l1r', 'l2c', 'l1c', 'l1c_l2r', 'l2c_l2r', 'l1r_l1c', 'pmi', 'ppmi',
         'a0.25_l2r', 'a0.5_l2r', 'a0.75_l2r']
LOG_STRICT = np.log(1e-100)


def count_pairs(streams, d, V):
    rows, cols = [], []
    for ids, cs, lo, hi in streams:
        p = pair_positions(cs, d, 'hinge')
        p = p[(p >= lo) & (p + d < hi)]
        rows.append(ids[p]); cols.append(ids[p + d])
    r = np.concatenate(rows); c = np.concatenate(cols)
    m = coo_matrix((np.ones(len(r)), (r, c)), shape=(V, V)).tocsr()
    m.sum_duplicates()
    return m


def _inv(s):
    s = np.asarray(s, float); out = np.zeros_like(s); nz = s > 0; out[nz] = 1.0 / s[nz]
    return out


def rowscale(m, s): return (diags(_inv(s)) @ m).tocsr()
def colscale(m, s): return (m @ diags(_inv(s))).tocsr()
def rl1(m): return np.asarray(m.sum(1)).ravel()
def cl1(m): return np.asarray(m.sum(0)).ravel()
def rl2(m): return np.sqrt(np.asarray(m.multiply(m).sum(1)).ravel())
def cl2(m): return np.sqrt(np.asarray(m.multiply(m).sum(0)).ravel())


def normalise(m, kind):
    if kind == 'raw': return m
    if kind == 'l2r': return rowscale(m, rl2(m))
    if kind == 'l1r': return rowscale(m, rl1(m))
    if kind == 'l2c': return colscale(m, cl2(m))
    if kind == 'l1c': return colscale(m, cl1(m))
    if kind == 'l1c_l2r': x = colscale(m, cl1(m)); return rowscale(x, rl2(x))
    if kind == 'l2c_l2r': x = colscale(m, cl2(m)); return rowscale(x, rl2(x))
    if kind == 'l1r_l1c': x = rowscale(m, rl1(m)); return colscale(x, cl1(x))
    if kind.startswith('a') and kind.endswith('_l2r'):
        x = colscale(m, cl1(m) ** float(kind[1:-4])); return rowscale(x, rl2(x))
    p = colscale(rowscale(m, rl1(m)), cl1(m)); p.data *= m.sum()      # exp(PMI)
    if kind == 'pmi': return p
    if kind == 'ppmi':
        q = p.copy(); q.data = np.log(q.data); q.data[q.data <= 0] = 0; q.eliminate_zeros(); return q
    raise ValueError(kind)


def spread(keys, vals, V):
    mx = np.full(V, -np.inf); mn = np.full(V, np.inf)
    np.maximum.at(mx, keys, vals); np.minimum.at(mn, keys, vals)
    k = np.isfinite(mx)
    return float((mx[k] - mn[k]).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stream', default=os.path.join(ROOT, 'data/streams_v3/lemmas_npy_v3/chunk_000002.npy'))
    ap.add_argument('--streams-dir', default=os.path.join(ROOT, 'data/streams_v3/lemmas_npy_v3'))
    ap.add_argument('--train-chunks', default='', help='например 10-19; пусто — фрагмент 2')
    ap.add_argument('--leak', action='store_true')
    ap.add_argument('--lemma2id', default=os.path.join(ROOT, 'data/tokenizer_v3/lemma2id.json'))
    ap.add_argument('--tasks', default=os.path.join(ROOT, 'data/tasks/chunk_000002_tasks_3000.json'))
    ap.add_argument('--top-lemmas', default=os.path.join(ROOT, 'data/tasks/top_lemmas_1000.json'))
    ap.add_argument('--R', type=int, default=15)
    ap.add_argument('--z', default='0,2')
    ap.add_argument('--norms', default=','.join(NORMS))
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
    R = a.R; zs = [float(x) for x in a.z.split(',')]; norms = a.norms.split(',')
    mid = N // 2

    # ---- 1. тождества на всём фрагменте 2
    ident = {}
    if not a.train_chunks:
        for d in range(1, R + 1):
            m = count_pairs([(ids, cs, 0, N)], d, V)
            Nm = m.sum(); r = rl1(m); c = cl1(m); coo = m.tocoo()
            pmi = np.log(coo.data * Nm / (r[coo.row] * c[coo.col]))
            p = normalise(m, 'pmi').tocoo()
            assert np.array_equal(p.row, coo.row) and np.array_equal(p.col, coo.col)
            b = normalise(m, 'l1c_l2r').tocoo(); y = normalise(m, 'l1r_l1c').tocoo()
            ident[d] = {'nnz': int(m.nnz), 'pairs': int(Nm),
                        'share_pmi_pos': round(100 * float((pmi > 0).mean()), 2),
                        'max_abs_err_expPMI_vs_l1r_l1c_N': float(np.max(np.abs(np.log(p.data) - pmi))),
                        'row_residual_spread_max_l1c_l2r': spread(coo.row, np.log(b.data) - pmi, V),
                        'col_residual_spread_max_l1r_l1c': spread(coo.col, np.log(y.data) - pmi, V)}
            e = ident[d]
            print(f"d={d:2d}: ненулевых {e['nnz']:,}  PMI>0 {e['share_pmi_pos']}%  "
                  f"ошибка {e['max_abs_err_expPMI_vs_l1r_l1c_N']:.1e}  остаток в строке "
                  f"{e['row_residual_spread_max_l1c_l2r']:.1e}  в столбце {e['col_residual_spread_max_l1r_l1c']:.1e}", flush=True)

    # ---- 2. задачи и обучение
    groups = {}
    for t in tasks:
        q = t['position'] + 30
        if int(ids[q]) not in top:
            continue
        if a.train_chunks or a.leak:
            groups.setdefault(0, []).append(q)
        elif q + 1 <= mid:
            groups.setdefault(0, []).append(q)
        elif q - R >= mid:
            groups.setdefault(1, []).append(q)

    if a.train_chunks:
        lo_, hi_ = (a.train_chunks.split('-') + [a.train_chunks])[:2]
        rng = range(int(lo_), int(hi_) + 1)
        assert 2 not in rng, 'фрагмент 2 — тестовый; для leak используйте --leak'
        train = []
        for i in rng:
            fp = os.path.join(a.streams_dir, f'chunk_{i:06d}.npy')
            if not os.path.exists(fp):
                sys.exit(f'нет {fp}: python scripts/fetch_data.py --what streams --chunks {a.train_chunks}')
            x = np.load(fp).astype(np.int64); xc, _ = sep_cumsum(x, S)
            train.append((x, xc, 0, len(x)))
        if a.leak:
            train.append((ids, cs, 0, N))
        train_of = {0: train}
        split = f'train chunks {a.train_chunks}' + (' + chunk 2 (leak)' if a.leak else '') + ', test chunk 2'
    elif a.leak:
        train_of = {0: [(ids, cs, 0, N)]}
        split = 'leak: matrices on the whole chunk 2, tasks inside'
    else:
        train_of = {0: [(ids, cs, mid, N)], 1: [(ids, cs, 0, mid)]}
        split = 'gen: halves of chunk 2, tasks of one half, matrices on the other half'

    def ok(p, q):
        return cs[q] - cs[p + 1] == 0

    names = [f'{nm} {cons} z={z:g}' for nm in norms for cons in ('sum', 'prod') for z in zs]
    H = {n: [0, 0, 0, 0, 0] for n in names}   # @1, @10, задач, задач на слова, слова @1
    inter = {nm: [0, 0] for nm in ('raw', 'ppmi') if nm in norms}

    for h, pos in groups.items():
        raw = {d: count_pairs(train_of[h], d, V) for d in range(1, R + 1)}
        print(f'часть {h}: матрицы {time.time() - t0:.0f} с, задач {len(pos)}', flush=True)
        ctxs = [(x, [(d, int(ids[x - d])) for d in range(1, R + 1) if x - d >= 0 and ok(x - d, x)]) for x in pos]
        for nm in norms:
            mats = {d: normalise(raw[d], nm) for d in raw}
            for x, ctx in ctxs:
                tgt = int(ids[x])
                rows = []
                for d, tok in ctx:
                    mm = mats[d]; s, e = mm.indptr[tok], mm.indptr[tok + 1]
                    if e > s:
                        rows.append((d, mm.indices[s:e], mm.data[s:e]))
                if nm in inter and rows:
                    cnt = np.zeros(V, np.int32)
                    for _, i, _ in rows:
                        cnt[i] += 1
                    inter[nm][0] += int((cnt == len(rows)).any()); inter[nm][1] += 1
                for z in zs:
                    acc_s = np.zeros(V); acc_p = np.zeros(V)
                    for d, i, v in rows:
                        w = (1.0 / d) ** z
                        acc_s[i] += w * v
                        # в произведении — логарифм значения; у ppmi хранится сам PMI = log(exp(PMI))
                        acc_p[i] += w * ((v - LOG_STRICT) if nm == 'ppmi' else (np.log(v + 1e-100) - LOG_STRICT))
                    for cons, acc in (('sum', acc_s), ('prod', acc_p)):
                        e_ = H[f'{nm} {cons} z={z:g}']; e_[2] += 1; hit = False
                        if acc.any():
                            t10 = np.argpartition(-acc, 10)[:10]; best = int(t10[np.argmax(acc[t10])])
                            hit = best == tgt; e_[0] += hit; e_[1] += tgt in set(t10.tolist())
                        if tgt < PUNCT_FROM:
                            e_[3] += 1; e_[4] += hit
            del mats
            print(f'  {nm}: {time.time() - t0:.0f} с', flush=True)

    res = {}
    for n in names:
        e = H[n]
        res[n] = {'n': e[2], 'acc1': round(100 * e[0] / e[2], 2), 'acc10': round(100 * e[1] / e[2], 2),
                  'word_n': e[3], 'word_acc1': round(100 * e[4] / max(e[3], 1), 2)}
        print(f"  {n:<24} @1 {res[n]['acc1']:6.2f}  @10 {res[n]['acc10']:6.2f}  слова @1 {res[n]['word_acc1']:6.2f}", flush=True)
    inter_res = {k: {'tasks': v[1], 'nonempty_intersection_pct': round(100 * v[0] / max(v[1], 1), 2)} for k, v in inter.items()}
    print('пересечение всех строк контекста непусто:', inter_res)

    tag = (f'_train{a.train_chunks}' if a.train_chunks else '') + ('_leak' if a.leak else '')
    out = a.out or os.path.join(ROOT, 'data/work/part09', f'norm_pmi{tag}.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    meta = {'script': 'scripts/part09/norm_pmi.py', 'split': split, 'R': R, 'z': zs,
            'rule': 'sentence end (4 marks), hinge', 'weight': '(1/d)^z, d = 1 for the adjacent word',
            'prod': 'strict product: sum_d w_d * (log(v + 1e-100) - log 1e-100)',
            'tasks': sum(len(v) for v in groups.values()), 'seconds': round(time.time() - t0, 1)}
    json.dump({'meta': meta, 'identities_chunk2': ident, 'results': res, 'intersection': inter_res},
              open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n→', os.path.relpath(out, ROOT), f'({meta["seconds"]} с)')


if __name__ == '__main__':
    main()
