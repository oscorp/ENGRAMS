# -*- coding: utf-8 -*-
"""
pmi_restore.py — PMI без счётчиков: восстановление по двум нормированным формам, хранение с вектором поправок,
опора 1/V и потребитель «сумма значений PMI» со сдвигом нуля.

Две формы одной матрицы счётчиков M (вторая ступень — L1):
  B = «столбцы → строки»:  B = exp(PMI) / rowsum(exp PMI)
  Y = «строки → столбцы»:  Y = exp(PMI) / colsum(exp PMI)
  log(B/Y) = b_c − a_t  — решается итеративной центровкой на носителе;
  PMI = log B + a_t + θ, где θ — одна постоянная на компоненту связности двудольного графа носителя.
Постоянная θ без внешнего итога (уточнение 25.12.2026): X = B·exp(a_t) = exp(PMI)/exp(θ). Взвешенное по частотам строк
среднее каждого столбца exp(PMI) равно 1, поэтому решение Xᵀ·p̂ = 1 имеет сумму Σp̂ = exp(θ).
Проверка по истинному PMI (только для отчёта): отклонение от постоянной, нарушения порядка на 2 млн случайных пар.

Режимы (из корня репозитория):
  python scripts/part10/pmi_restore.py --selftest           # пример 3×3 и случайные матрицы, секунды
  python scripts/part10/pmi_restore.py                      # фрагмент 2: 15 ранговых матриц + сумма PMI, gen и leak, ≈ 6 мин
  python scripts/part10/pmi_restore.py --train-chunks 10-19 # обучение на фрагментах 10–19, задачи фрагмента 2 (gen)
  python scripts/part10/pmi_restore.py --constant           # постоянная θ из самих двух форм, 15 ранговых матриц фрагмента 2, ≈ 1 мин
  python scripts/part10/pmi_restore.py --raw путь/delta_F_R01.npz   # одна готовая матрица счётчиков (scipy.sparse .npz)
Итог: data/work/part10/pmi_restore[_train10-19|_raw].json, для --constant — pmi_constant_chunk2.json
Нули нигде не заменяются: деление только на ненулевые суммы, логарифм только от хранимых значений.
"""
import os, sys, json, time, argparse
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'part06'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'part09'))
from segments import sep_cumsum, SENTENCE_END_CHARS, self_test  # noqa: E402
from norm_pmi import count_pairs, PUNCT_FROM  # noqa: E402

SHIFTS = [1, 2, 3, 5, 10]


def restore(M, rng, check=True, n_pairs=2_000_000):
    """M — счётчики (csr). Возвращает носитель, оценку log e^PMI без постоянной, метки компонент и статистику."""
    M = sp.csr_matrix(M, dtype=np.float64); M.eliminate_zeros(); M.sort_indices()
    V, K = M.shape
    row = np.repeat(np.arange(V), np.diff(M.indptr)); col = M.indices.astype(np.int64)
    R = np.asarray(M.sum(1)).ravel(); C = np.asarray(M.sum(0)).ravel(); N = M.data.sum()
    a_ = M.data / C[col]; logB = np.log(a_) - np.log(np.bincount(row, a_, minlength=V)[row]); del a_
    x_ = M.data / R[row]; logY = np.log(x_) - np.log(np.bincount(col, x_, minlength=K)[col]); del x_
    L = logB - logY; del logY
    G = sp.coo_matrix((np.ones(len(row), np.int8), (row, col + V)), shape=(V + K, V + K))
    _, lab = connected_components(G, directed=False); del G
    comp = lab[row]; labs, sizes = np.unique(comp, return_counts=True); big = labs[np.argmax(sizes)]
    a = np.zeros(V); b = np.zeros(K)
    nr = np.maximum(np.bincount(row, minlength=V), 1).astype(float)
    nc = np.maximum(np.bincount(col, minlength=K), 1).astype(float)
    for it in range(1, 5001):
        a -= np.bincount(row, L - b[col] + a[row], minlength=V) / nr
        b += np.bincount(col, L - b[col] + a[row], minlength=K) / nc
        err = float(np.max(np.abs(L - b[col] + a[row])))
        if err < 1e-12:
            break
    del L
    est = logB + a[row]
    st = {'nnz': int(M.nnz), 'components': int(len(labs)), 'largest_share': float(sizes.max() / M.nnz),
          'pairs_outside_largest': int(M.nnz - sizes.max()), 'iterations': it, 'max_residual': err}
    out = {'row': row, 'col': col, 'est': est, 'comp': comp, 'big': big, 'logB': logB, 'stats': st}
    if check:
        pmi = np.log(M.data * N / (R[row] * C[col])); mk = comp == big
        diff = pmi[mk] - est[mk]; theta = diff.mean()
        idx = np.flatnonzero(mk); i = rng.choice(idx, n_pairs); j = rng.choice(idx, n_pairs)
        s1 = np.sign(pmi[i] - pmi[j]); s2 = np.sign(est[i] - est[j])
        st.update({'max_dev_from_const': float(np.max(np.abs(diff - theta))),
                   'lambda_times_V_in_this_gauge': float(np.exp(theta) * V),
                   'order_violations': int(((s1 != 0) & (s2 != 0) & (s1 != s2)).sum()), 'order_pairs': int((s1 != 0).sum()),
                   'share_pmi_pos': float((pmi > 0).mean())})
        out.update({'pmi': pmi, 'theta': theta, 'R': R, 'C': C, 'N': N, 'data': M.data})
    return out


def find_constant(o, iters=1000, tol=1e-10):
    """θ из самих двух форм, без N и итогов. Крупнейшая компонента; p̂ > 0, p ← p·(X·(1/Xᵀp))/(X·1).
    Точное p̂ = exp(θ)·p(t); Σp̂ = exp(θ)·(доля пар компоненты)."""
    mk = o['comp'] == o['big']
    _, i = np.unique(o['row'][mk], return_inverse=True); _, j = np.unique(o['col'][mk], return_inverse=True)
    g = o['est'][mk].mean()                                   # только масштаб вычислений
    X = sp.csr_matrix((np.exp(o['est'][mk] - g), (i, j))); Xt = X.T.tocsr()
    s = np.asarray(X.sum(1)).ravel(); p = 1.0 / s; p *= X.shape[1] / (Xt @ p).sum()
    for it in range(1, iters + 1):
        y = Xt @ p; p *= (X @ (1.0 / y)) / s
        if it % 10 == 0 and np.max(np.abs(Xt @ p - 1)) < tol:
            break
    theta = float(np.log(p.sum()) - g); st = {'steps': it, 'theta_from_two_forms': theta}
    if 'data' in o:                                           # сравнение с истиной — только для отчёта
        mass = float(o['data'][mk].sum() / o['N'])
        st.update({'pair_share_of_component': mass, 'theta_true': float(o['theta']),
                   'log_error_within_component': float(theta - o['theta'] - np.log(mass)),
                   'log_error_vs_total_N': float(theta - o['theta'])})
    return st


def storage_check(o, V):
    """Одна форма «столбцы L1 → строки L2» + вектор ρ (float64); та же форма в float32."""
    row, data, R, C, N = o['row'], o['data'], o['R'], o['C'], o['N']
    a_ = data / C[o['col']]; S = np.sqrt(np.bincount(row, a_ * a_, minlength=len(R)))
    Bv = a_ / S[row]; rho = np.zeros(len(R)); nz = R > 0
    rho[nz] = np.log(S[nz]) + np.log(N) - np.log(R[nz])
    p64 = np.log(Bv) + rho[row]; p32 = np.log(Bv.astype(np.float32).astype(np.float64)) + rho[row]
    rng = np.random.default_rng(1); i = rng.integers(0, len(Bv), 2_000_000); j = rng.integers(0, len(Bv), 2_000_000)
    pmi = o['pmi']; s1 = np.sign(pmi[i] - pmi[j]); s2 = np.sign(p32[i] - p32[j])
    rs = np.log(R[row] * V / N); anc = np.log(V * a_); vne = int((R > 0).sum()); anc2 = np.log(vne * a_)
    k = rng.choice(len(pmi), min(200_000, len(pmi)), replace=False)
    return {'anchor_1V_spearman_with_pmi': float(spearmanr(anc[k], pmi[k]).correlation),
            'anchor_1Vnonempty_rows': vne,
            'anchor_1Vnonempty_share_above': float((anc2 > 0).mean()),
            'anchor_1Vnonempty_sign_agree_with_pmi': float(((anc2 > 0) == (pmi > 0)).mean()),'f64_max_err': float(np.max(np.abs(p64 - pmi))), 'f32_max_err': float(np.max(np.abs(p32 - pmi))),
            'f32_order_violations': int(((s1 != 0) & (s2 != 0) & (s1 != s2)).sum()),
            'rho_vector_MB': round(len(R) * 8 / 2 ** 20, 2),
            'anchor_1V_rowshift_p10_p50_p90': [float(x) for x in np.percentile(rs, [10, 50, 90])],
            'anchor_1V_share_above': float((np.log(V * a_) > 0).mean()),
            'anchor_1V_sign_agree_with_pmi': float(((np.log(V * a_) > 0) == (pmi > 0)).mean())}


def selftest():
    rng = np.random.default_rng(0); ok = True
    M = sp.csr_matrix(np.array([[3, 1, 0], [0, 2, 2], [1, 1, 4]], float))
    for n in (3, 60, 150, 500):
        D = M if n == 3 else sp.csr_matrix(rng.poisson(0.7, (n, n)).astype(float))
        D = D[np.asarray(D.sum(1)).ravel() > 0][:, np.asarray(D.sum(0)).ravel() > 0]
        o = restore(D, rng, n_pairs=200_000); s = o['stats']
        print(f"{n}×{n}: ненулевых {s['nnz']}, компонент {s['components']}, итераций {s['iterations']}, "
              f"отклонение {s['max_dev_from_const']:.1e}, нарушений {s['order_violations']}")
        ok &= s['max_dev_from_const'] < 1e-9 and s['order_violations'] == 0
        if n == 3:
            k = find_constant(o); print(f"     постоянная из двух форм: ошибка ln λ {k['log_error_within_component']:.1e} за {k['steps']} шагов")
            ok &= abs(k['log_error_within_component']) < 1e-9
    print('САМОПРОВЕРКА', 'ПРОЙДЕНА' if ok else 'НЕ ПРОЙДЕНА')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--constant', action='store_true', help='только постоянная θ из двух форм, фрагмент 2')
    ap.add_argument('--raw', default='', help='готовая матрица счётчиков .npz: только восстановление и проверка')
    ap.add_argument('--stream', default=os.path.join(ROOT, 'data/streams_v3/lemmas_npy_v3/chunk_000002.npy'))
    ap.add_argument('--streams-dir', default=os.path.join(ROOT, 'data/streams_v3/lemmas_npy_v3'))
    ap.add_argument('--train-chunks', default='')
    ap.add_argument('--lemma2id', default=os.path.join(ROOT, 'data/tokenizer_v3/lemma2id.json'))
    ap.add_argument('--tasks', default=os.path.join(ROOT, 'data/tasks/chunk_000002_tasks_3000.json'))
    ap.add_argument('--top-lemmas', default=os.path.join(ROOT, 'data/tasks/top_lemmas_1000.json'))
    ap.add_argument('--R', type=int, default=15)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    t0 = time.time(); rng = np.random.default_rng(0)
    res = {'meta': {'script': 'scripts/part10/pmi_restore.py', 'R': a.R, 'rule': 'sentence end (4 marks), hinge',
                    'consumer': 'sum over context rows of w_d * value, w_d = (1/d)^z; candidates absent from all rows excluded'}}
    if a.raw:
        o = restore(sp.load_npz(a.raw), rng); s = o['stats']; s['constant'] = find_constant(o)
        s['seconds'] = round(time.time() - t0, 1)
        res['raw'] = {os.path.basename(a.raw): s}; print(s)
        out = a.out or os.path.join(ROOT, 'data/work/part10/pmi_restore_raw.json')
        os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(res, open(out, 'w'), ensure_ascii=False, indent=1)
        print('→', out); return
    assert self_test(verbose=False), 'segments.self_test не прошёл'
    ids = np.load(a.stream).astype(np.int64); N = len(ids)
    l2i = json.load(open(a.lemma2id, encoding='utf-8')); V = max(l2i.values()) + 1
    SE = {l2i[c] for c in SENTENCE_END_CHARS if c in l2i}; cs, _ = sep_cumsum(ids, SE)
    R = a.R

    if a.constant:
        del res['meta']['consumer']; res['constant_chunk2'] = {}
        for d in range(1, R + 1):
            k = find_constant(restore(count_pairs([(ids, cs, 0, N)], d, V), rng)); res['constant_chunk2'][d] = k
            print(f"d={d:2d}: шагов {k['steps']}, ошибка ln λ внутри компоненты {k['log_error_within_component']:+.1e}, "
                  f"относительно всего N {k['log_error_vs_total_N']:+.1e}, доля пар компоненты {100 * k['pair_share_of_component']:.3f}%", flush=True)
        res['meta']['seconds'] = round(time.time() - t0, 1)
        out = a.out or os.path.join(ROOT, 'data/work/part10/pmi_constant_chunk2.json')
        os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(res, open(out, 'w'), ensure_ascii=False, indent=1)
        print('→', out); return

    # ---- 1. восстановление на матрицах всего фрагмента 2
    if not a.train_chunks:
        res['restore_chunk2'] = {}
        for d in range(1, R + 1):
            o = restore(count_pairs([(ids, cs, 0, N)], d, V), rng); s = o['stats']; s.update(storage_check(o, V))
            res['restore_chunk2'][d] = s
            print(f"d={d:2d}: ненулевых {s['nnz']:,}, компонент {s['components']} (вне крупнейшей {s['pairs_outside_largest']} пар), "
                  f"итераций {s['iterations']}, отклонение {s['max_dev_from_const']:.1e}, нарушений {s['order_violations']}/{s['order_pairs']}, "
                  f"float32 {s['f32_max_err']:.1e}/{s['f32_order_violations']}, PMI>0 {100 * s['share_pmi_pos']:.2f}%, "
                  f"1/V выше {100 * s['anchor_1V_share_above']:.1f}% совп {100 * s['anchor_1V_sign_agree_with_pmi']:.2f}%", flush=True)
        # restored scatter sample for the figure (d = 1)
        o = restore(count_pairs([(ids, cs, 0, N)], 1, V), rng)
        k = rng.choice(len(o['pmi']), 20000, replace=False)
        res['scatter_d1'] = {'pmi': np.round(o['pmi'][k], 4).tolist(), 'restored': np.round(o['est'][k] + o['theta'], 4).tolist(),
                             'in_largest': (o['comp'][k] == o['big']).tolist(),
                             'rowshift': np.round(np.log(o['R'][o['row']] * V / o['N']), 3)[rng.choice(len(o['row']), 20000, replace=False)].tolist()}

    # ---- 2. сумма значений PMI
    top = set(json.load(open(a.top_lemmas, encoding='utf-8'))['top_ids'])
    tasks = json.load(open(a.tasks, encoding='utf-8'))['tasks']
    mid = N // 2
    if a.train_chunks:
        lo, hi = (a.train_chunks.split('-') + [a.train_chunks])[:2]
        train = []
        for i in range(int(lo), int(hi) + 1):
            fp = os.path.join(a.streams_dir, f'chunk_{i:06d}.npy')
            if not os.path.exists(fp):
                sys.exit(f'нет {fp}: python scripts/fetch_data.py --what streams --chunks {a.train_chunks}')
            x = np.load(fp).astype(np.int64); xc, _ = sep_cumsum(x, SE); train.append((x, xc, 0, len(x)))
        modes = {'gen': ({0: train}, {0: [t['position'] + 30 for t in tasks]})}
    else:
        g = {0: [], 1: []}
        for t in tasks:
            q = t['position'] + 30
            if q + 1 <= mid: g[0].append(q)
            elif q - R >= mid: g[1].append(q)
        modes = {'gen': ({0: [(ids, cs, mid, N)], 1: [(ids, cs, 0, mid)]}, g),
                 'leak': ({0: [(ids, cs, 0, N)]}, {0: [t['position'] + 30 for t in tasks]})}
    VAR = ['pmi', 'restored', 'one_order', 'anchor_1V', 'share90'] + [f'pmi+{s}' for s in SHIFTS]

    def ok(p, q): return cs[q] - cs[p + 1] == 0
    res['sum_pmi'] = {}
    for mode, (train_of, pos_of) in modes.items():
        H = {f'{v} z={z}': [0, 0, 0, 0, 0] for v in VAR for z in (0, 2)}
        for h, train_h in train_of.items():
            mats = {v: {} for v in VAR}
            for d in range(1, R + 1):
                o = restore(count_pairs(train_h, d, V), rng, n_pairs=10)
                pmi, est, mk = o['pmi'], o['est'], o['comp'] == o['big']
                rest = est + o['theta']; rest[~mk] = pmi[~mk]     # якорь N; у малых компонент — свой якорь
                vals = {'pmi': pmi, 'restored': rest, 'one_order': o['logB'],
                        'anchor_1V': np.log(V * o['data'] / o['C'][o['col']]),
                        'share90': est - np.quantile(est[mk], 0.10)}
                vals.update({f'pmi+{s}': pmi + s for s in SHIFTS})
                for v in VAR:
                    x = sp.csr_matrix((vals[v], (o['row'], o['col'])), shape=(V, V)); x.sort_indices(); mats[v][d] = x
            pos = [q for q in pos_of[h] if int(ids[q]) in top]
            print(f'{mode} часть {h}: матрицы {time.time() - t0:.0f} с, задач {len(pos)}', flush=True)
            for x in pos:
                tgt = int(ids[x]); ctx = [(d, int(ids[x - d])) for d in range(1, R + 1) if x - d >= 0 and ok(x - d, x)]
                for v in VAR:
                    for z in (0, 2):
                        acc = np.zeros(V); tch = np.zeros(V, bool)
                        for d, tok in ctx:
                            mm = mats[v][d]; s_, e_ = mm.indptr[tok], mm.indptr[tok + 1]
                            if e_ > s_:
                                acc[mm.indices[s_:e_]] += (1.0 / d) ** z * mm.data[s_:e_]; tch[mm.indices[s_:e_]] = True
                        e = H[f'{v} z={z}']; e[2] += 1; hit = False
                        if tch.any():
                            sc = np.where(tch, acc, -np.inf); t10 = np.argpartition(-sc, 10)[:10]
                            best = int(t10[np.argmax(sc[t10])]); hit = best == tgt
                            e[0] += hit; e[1] += tgt in set(t10.tolist())
                        if tgt < PUNCT_FROM:
                            e[3] += 1; e[4] += hit
            del mats
        r = {}
        for k, e in H.items():
            r[k] = {'n': e[2], 'acc1': round(100 * e[0] / e[2], 2), 'acc10': round(100 * e[1] / e[2], 2),
                    'word_n': e[3], 'word_acc1': round(100 * e[4] / max(e[3], 1), 2)}
            print(f"  {mode} {k:<16} @1 {r[k]['acc1']:6.2f}  @10 {r[k]['acc10']:6.2f}  слова @1 {r[k]['word_acc1']:6.2f}", flush=True)
        res['sum_pmi'][mode] = r
    res['meta']['split'] = (f'train chunks {a.train_chunks}, test chunk 2 (gen)' if a.train_chunks
                            else 'gen: halves of chunk 2; leak: matrices on the whole chunk 2')
    res['meta']['seconds'] = round(time.time() - t0, 1)
    out = a.out or os.path.join(ROOT, 'data/work/part10', 'pmi_restore' + (f'_train{a.train_chunks}' if a.train_chunks else '') + '.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, 'w'), ensure_ascii=False, indent=1)
    print('\n→', os.path.relpath(out, ROOT), f"({res['meta']['seconds']} с)")


if __name__ == '__main__':
    main()
