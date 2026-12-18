# -*- coding: utf-8 -*-
"""
g_vector.py — вектор G (часть 11): «И» по словам контекста, показатель a(n), порядок обхода, нормировка.

Матрицы: ранги d = 1..R по правилу части 6 (конец предложения, шарнир), строки L2 (если не сказано иное).
Задачи части 2: цель на position+30, цель в top-1000 лемм.

G чемпиона. Строки слов контекста берутся от дальнего слова к ближнему; слово на расстоянии d читается
из матрицы ранга d. Пустые строки пропускаются.
  G_1 = v_1,   G_k = (G_{k-1} · v_k)^(1/p_k),   p_k = c · a(n) · (k − 1) + 1,
  a(n) = 3,895 / (n − 2,633)^0,941  (a = 1 при n < 3),
  n — длина левого контекста до начала предложения (не больше 60), c = 1 у чемпиона.
Считается в логарифмах: lg_k = (lg_{k-1} + log v_k) / p_k.
strict — носитель G = пересечение строк (ноль в любой строке выбрасывает кандидата);
impl   — старая мягкая реализация: носитель = первая строка, отсутствующая координата
         сохраняет прежнее значение (ноль ничего не выбрасывает).

Варианты (все на одних задачах):
  G strict c=…            масштаб показателя c · a(n), c = 0 … 8
  G impl (мягкая)         мягкая реализация
  G strict raw / impl raw сырые счётчики вместо L2 по строкам
  G strict PMI            строки e^PMI (часть 9)
  G strict обратный порядок  обход от ближнего слова к дальнему
  G strict с откатом      дальние слова отбрасываются, пока пересечение не станет непустым
  G strict n=строки       n = число непустых строк
  И по всем, ранг по d≤k  носитель — пересечение всех строк, порядок — по строкам слов с d ≤ k
  Ципф strict z=…         носитель — пересечение, порядок — Σ (1/d)^z · log v (веса части 8)
  G alpha=…               постоянный показатель: lg ← (1 − α)·lg + α·log v
  биграмма (d=1)          опорная строка: только строка последнего слова, без проверки другими словами

Режимы:
  по умолчанию — gen внутри фрагмента 2: задачи одной половины, матрицы по другой половине;
  --leak       — матрицы по всему фрагменту 2 (окно задачи есть в обучении);
  --train-chunks 10-19 — матрицы по фрагментам 10–19, задачи фрагмента 2 (gen);
                 вместе с --leak фрагмент 2 добавляется в обучение.

Запуск из корня репозитория:
  python scripts/part11/g_vector.py                 # gen, ≈ 1 мин
  python scripts/part11/g_vector.py --leak          # leak, ≈ 1 мин
  python scripts/part11/g_vector.py --train-chunks 10-19 [--leak]   # полный масштаб, ≈ 3 мин каждый
Фрагменты 10–19 скачивает scripts/fetch_data.py.
Итог: data/work/part11/g_vector[_train10-19][_leak].json
"""
import os, sys, json, time, argparse
import numpy as np
from scipy.sparse import coo_matrix, diags

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'part06'))
from segments import sep_cumsum, pair_positions, SENTENCE_END_CHARS, self_test  # noqa: E402

PUNCT_FROM = 99946   # id знаков в словаре v3 начинаются отсюда
BUCKETS = [(1, 3), (4, 7), (8, 11), (12, 15)]
CS = [0, 0.5, 1, 2, 4, 8]
ALPHAS = [0.1, 0.3, 0.5, 0.7, 0.9]


def count_pairs(streams, d, V):
    rows, cols = [], []
    for ids, cs, lo, hi in streams:
        p = pair_positions(cs, d, 'hinge')
        p = p[(p >= lo) & (p + d < hi)]
        rows.append(ids[p]); cols.append(ids[p + d])
    r = np.concatenate(rows); c = np.concatenate(cols)
    m = coo_matrix((np.ones(len(r), np.float64), (r, c)), shape=(V, V)).tocsr()
    m.sum_duplicates(); m.sort_indices()
    return m


def _inv(s):
    s = np.asarray(s, float); o = np.zeros_like(s); nz = s > 0; o[nz] = 1.0 / s[nz]; return o


def norm(m, kind):
    if kind == 'raw':
        return m
    if kind == 'l2r':
        return (diags(_inv(np.sqrt(np.asarray(m.multiply(m).sum(1)).ravel()))) @ m).tocsr()
    if kind == 'pmi':   # e^PMI = M·N / (R_t·C_c)
        r = np.asarray(m.sum(1)).ravel(); c = np.asarray(m.sum(0)).ravel()
        p = (diags(_inv(r)) @ m @ diags(_inv(c))).tocsr(); p.data *= m.sum(); return p
    raise ValueError(kind)


def amp_of(n):
    return 1.0 if n < 3 else 3.895 / max((n - 2.633) ** 0.941, 1e-6)


def isect(a, b):
    return np.intersect1d(a, b, assume_unique=True, return_indices=True)


def g_strict(rows, ps):
    """rows: [(индексы, log значения)] от дальнего к ближнему; ps: делители p_k (ps[0] не используется)."""
    idx, lg = rows[0][0], rows[0][1].copy()
    for k in range(1, len(rows)):
        c, a_, b_ = isect(idx, rows[k][0])
        if len(c) == 0:
            return None, None
        idx = c; lg = (lg[a_] + rows[k][1][b_]) / ps[k]
    return idx, lg


def g_impl(rows, ps):
    idx, lg = rows[0][0], rows[0][1].copy()
    for k in range(1, len(rows)):
        c, a_, b_ = isect(idx, rows[k][0])
        lg[a_] = (lg[a_] + rows[k][1][b_]) / ps[k]
    return idx, lg


def g_alpha(rows, al):
    idx, lg = rows[0][0], rows[0][1].copy()
    for k in range(1, len(rows)):
        c, a_, b_ = isect(idx, rows[k][0])
        if len(c) == 0:
            return None, None
        idx = c; lg = (1 - al) * lg[a_] + al * rows[k][1][b_]
    return idx, lg


def closed_weights(ps):
    """Показатели строк в раскрытой формуле: log G = Σ w_k log v_k, w_k = Π_{j ≥ max(k,1)} 1/p_j."""
    m = len(ps)
    return np.array([np.prod([1.0 / ps[j] for j in range(max(k, 1), m)]) for k in range(m)])


def strict_logsum(rows, w):
    """Носитель — пересечение всех строк; порядок — Σ w_k · log v_k."""
    idx, acc = rows[0][0], w[0] * rows[0][1]
    for k in range(1, len(rows)):
        c, a_, b_ = isect(idx, rows[k][0])
        if len(c) == 0:
            return None, None
        idx = c; acc = acc[a_] + w[k] * rows[k][1][b_]
    return idx, acc


def load_train(streams_dir, spec, SE):
    a, b = (int(x) for x in spec.split('-'))
    out = []
    for i in range(a, b + 1):
        f = os.path.join(streams_dir, f'chunk_{i:06d}.npy')
        assert os.path.exists(f), f'нет {f}: запусти python scripts/fetch_data.py'
        x = np.load(f).astype(np.int64); xc, _ = sep_cumsum(x, SE); out.append((x, xc, 0, len(x)))
    return out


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
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    assert self_test(verbose=False), 'segments.self_test не прошёл'
    t0 = time.time()

    ids = np.load(a.stream).astype(np.int64); N = len(ids)
    l2i = json.load(open(a.lemma2id, encoding='utf-8')); V = max(l2i.values()) + 1
    SE = {l2i[c] for c in SENTENCE_END_CHARS if c in l2i}
    cs, _ = sep_cumsum(ids, SE)
    top = set(json.load(open(a.top_lemmas, encoding='utf-8'))['top_ids'])
    tasks = json.load(open(a.tasks, encoding='utf-8'))['tasks']
    R = a.R; mid = N // 2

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
        tr = load_train(a.streams_dir, a.train_chunks, SE)
        if a.leak:
            tr = tr + [(ids, cs, 0, N)]
        streams = {0: tr}
    elif a.leak:
        streams = {0: [(ids, cs, 0, N)]}
    else:
        streams = {0: [(ids, cs, mid, N)], 1: [(ids, cs, 0, mid)]}
    KINDS = ['l2r', 'pmi', 'raw']
    nm = {}
    for h, st in streams.items():
        nm[h] = {k: {} for k in KINDS}
        for d in range(1, R + 1):
            m = count_pairs(st, d, V)
            for k in KINDS:
                nm[h][k][d] = norm(m, k)
    print(f'матрицы готовы ({time.time() - t0:.0f} с), задач {sum(len(v) for v in groups.values())}', flush=True)

    H = {}
    sup = {'strict': [], 'impl': []}
    empty = 0; in_sup = {'strict': 0, 'impl': 0}
    bstat = {str(b): {'n': 0, 'in_support': 0, 'empty': 0, 'hit_in_support': 0} for b in BUCKETS}
    nrows = []

    def rec(name, idx, val, tgt, nb):
        e = H.setdefault(name, {'n': 0, 'h1': 0, 'h10': 0, 'wn': 0, 'wh1': 0,
                                'b': {str(b): [0, 0] for b in BUCKETS}})
        e['n'] += 1
        hit1 = hit10 = False
        if idx is not None and len(idx):
            k = min(10, len(idx))
            t10 = np.argpartition(-val, k - 1)[:k]
            hit1 = idx[t10[np.argmax(val[t10])]] == tgt
            hit10 = tgt in set(idx[t10].tolist())
        e['h1'] += hit1; e['h10'] += hit10
        if tgt < PUNCT_FROM:
            e['wn'] += 1; e['wh1'] += hit1
        for b in BUCKETS:
            if b[0] <= nb <= b[1]:
                e['b'][str(b)][0] += 1; e['b'][str(b)][1] += hit1
        return hit1

    def same_sentence(p, q):
        return cs[q] - cs[p + 1] == 0

    for h, pos in groups.items():
        for x in pos:
            tgt = int(ids[x])
            nfull = 0
            while nfull < 60 and x - nfull - 1 >= 0 and same_sentence(x - nfull - 1, x):
                nfull += 1
            ctx = [(d, int(ids[x - d])) for d in range(1, R + 1) if x - d >= 0 and same_sentence(x - d, x)]
            rows = {}
            for k in KINDS:
                rr = []
                for d, tok in sorted(ctx, key=lambda z: -z[0]):        # от дальнего к ближнему
                    m = nm[h][k][d]; s, e_ = m.indptr[tok], m.indptr[tok + 1]
                    if e_ > s:
                        rr.append((d, m.indices[s:e_], np.log(m.data[s:e_])))
                rows[k] = rr
            L = rows['l2r']; nb = len(L)
            if nb == 0:
                continue
            nrows.append(nb)
            lg2 = [(i, v) for _, i, v in L]
            lgp = [(i, v) for _, i, v in rows['pmi']]
            lgr = [(i, v) for _, i, v in rows['raw']]
            amp = amp_of(nfull)
            for c in CS:
                ps = [c * amp * k + 1.0 for k in range(nb)]
                i_, v_ = g_strict(lg2, ps)
                hit = rec(f'G strict c={c:g}', i_, v_, tgt, nb)
                if c != 1:
                    continue
                bk = next(str(b) for b in BUCKETS if b[0] <= nb <= b[1])
                bstat[bk]['n'] += 1
                if i_ is None:
                    empty += 1; bstat[bk]['empty'] += 1
                else:
                    sup['strict'].append(len(i_))
                    if tgt in set(i_.tolist()):
                        in_sup['strict'] += 1; bstat[bk]['in_support'] += 1; bstat[bk]['hit_in_support'] += hit
                ii, vv = g_impl(lg2, ps)
                rec('G impl (мягкая)', ii, vv, tgt, nb)
                sup['impl'].append(len(ii)); in_sup['impl'] += tgt in set(ii.tolist())
                rec('G strict raw', *g_strict(lgr, ps), tgt, nb)
                rec('G impl raw', *g_impl(lgr, ps), tgt, nb)
                if len(lgp) == nb:
                    rec('G strict PMI', *g_strict(lgp, ps), tgt, nb)
                rec('G strict обратный порядок', *g_strict(lg2[::-1], ps), tgt, nb)
                m_ = nb
                while m_ > 1:
                    idx = lg2[nb - m_][0]
                    for ri, _ in lg2[nb - m_ + 1:]:
                        idx = np.intersect1d(idx, ri, assume_unique=True)
                        if len(idx) == 0:
                            break
                    if len(idx):
                        break
                    m_ -= 1
                rec('G strict с откатом', *g_strict(lg2[nb - m_:], [amp * k + 1.0 for k in range(m_)]), tgt, nb)
                ar = amp_of(nb)
                rec('G strict n=строки', *g_strict(lg2, [ar * k + 1.0 for k in range(nb)]), tgt, nb)
                for kk in (1, 3):
                    w = np.array([1.0 if d <= kk else 0.0 for d, _, _ in L])
                    rec(f'И по всем, ранг по d≤{kk}', *strict_logsum(lg2, w), tgt, nb)
                for z in (0, 1, 2):
                    w = np.array([(1.0 / d) ** z for d, _, _ in L])
                    rec(f'Ципф strict z={z}', *strict_logsum(lg2, w), tgt, nb)
            for al in ALPHAS:
                rec(f'G alpha={al:g}', *g_alpha(lg2, al), tgt, nb)
            d1 = [(i, v) for d, i, v in L if d == 1]
            rec('биграмма (d=1)', *(d1[0] if d1 else (None, None)), tgt, nb)
        print(f'группа {h}: {len(pos)} задач, {time.time() - t0:.0f} с', flush=True)

    res = {}
    for name, e in H.items():
        res[name] = {'n': e['n'], 'acc1': round(100 * e['h1'] / e['n'], 2), 'acc10': round(100 * e['h10'] / e['n'], 2),
                     'word_n': e['wn'], 'word_acc1': round(100 * e['wh1'] / max(e['wn'], 1), 2),
                     'by_rows': {b: [v[0], round(100 * v[1] / max(v[0], 1), 2)] for b, v in e['b'].items()}}
        print(f"  {name:<28} @1 {res[name]['acc1']:6.2f}  @10 {res[name]['acc10']:6.2f}  "
              + ' '.join(f"{b}:{v[1]:.1f}" for b, v in res[name]['by_rows'].items()), flush=True)
    n = len(nrows)
    by_rows_support = {b: {'n': v['n'],
                           'target_in_support': round(100 * v['in_support'] / max(v['n'], 1), 2),
                           'empty': round(100 * v['empty'] / max(v['n'], 1), 2),
                           'acc1_when_in_support': round(100 * v['hit_in_support'] / max(v['in_support'], 1), 2)}
                       for b, v in bstat.items()}
    stats = {'tasks_with_rows': n, 'rows_median': float(np.median(nrows)),
             'support_strict_median': float(np.median(sup['strict'])) if sup['strict'] else None,
             'support_impl_median': float(np.median(sup['impl'])),
             'empty_strict_share': round(100 * empty / n, 2),
             'target_in_support_strict': round(100 * in_sup['strict'] / n, 2),
             'target_in_support_impl': round(100 * in_sup['impl'] / n, 2),
             'by_rows_strict': by_rows_support}
    print(json.dumps(stats, ensure_ascii=False))
    cw = {str(nn): [round(x, 4) for x in closed_weights([amp_of(nn) * k + 1.0 for k in range(min(nn, R))])]
          for nn in (3, 5, 10, 15, 30, 60)}
    tag = (f'_train{a.train_chunks}' if a.train_chunks else '') + ('_leak' if a.leak else '')
    out = a.out or os.path.join(ROOT, 'data/work/part11', f'g_vector{tag}.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    split = (f'train chunks {a.train_chunks}' + (' + chunk 2' if a.leak else '') + ', tasks of chunk 2') if a.train_chunks \
        else ('leak: whole chunk 2' if a.leak else 'gen: halves of chunk 2')
    json.dump({'meta': {'split': split, 'R': R, 'rule': 'sentence end, hinge', 'norm': 'L2 rows unless stated',
                        'seconds': round(time.time() - t0, 1)},
               'stats': stats, 'closed_weights_far_to_near': cw, 'results': res},
              open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('→', out)


if __name__ == '__main__':
    main()
