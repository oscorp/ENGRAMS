# -*- coding: utf-8 -*-
"""
boundary_rules_quality.py — какое правило границ даёт лучшее предсказание.

Одна и та же модель, меняется только правило, по которому пара (p, p+d) попадает в счёт:
  none      — границ нет, пары идут сквозь знаки и предложения;
  sent4     — граница только на конце предложения (. ! ? …);
  all16     — граница на каждом из 16 знаков (segments.SEPARATOR_CHARS);
для sent4 и all16 — три режима знака: drop, close, hinge (segments.py).

Модель: ранговые матрицы ΔF_d, d = 1..R (счёт пар на расстоянии d по правилу,
L2 по строкам), предсказание rank_sum = Σ_d w_d · ΔF_d[ctx[-d]], w_d = (1/(d+offset))^z
(offset = 1 — вес моих матриц (1/(d+1))^z, offset = 0 — (1/d)^z).
Запрос режется тем же правилом, что и матрицы: токен контекста на расстоянии d
от цели участвует, только если пара (p, цель) разрешена правилом
(вариант --query full отключает это и берёт все R токенов контекста).

Задачи: рабочие задачи части 2 (data/tasks/chunk_000002_tasks_3000.json, цель в
top_lemmas_1000), первые --n-tasks. Нарезка «половины»: задачи из первой половины
фрагмента 2 проверяются на матрицах, собранных только на второй половине, и наоборот.
Окно задачи в матрицы не попадает (режим gen, но на одном фрагменте).

Запуск из корня репозитория:
  python scripts/part06/boundary_rules_quality.py
Итог: data/work/part06/boundary_rules_quality.json
"""
import os, sys, json, time, argparse
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from segments import (sep_cumsum, pair_positions, build_separator_ids,  # noqa: E402
                      SENTENCE_END_CHARS, self_test)

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
PUNCT_FROM = 99946   # id знаков в словаре v3 начинаются отсюда


def allowed(cs, p, q, mode):
    """разрешена ли пара (p, q), p < q, — то же условие, что pair_positions."""
    if mode == 'hinge':
        return cs[q] - cs[p + 1] == 0
    if mode == 'close':
        return cs[q] - cs[p] == 0
    return cs[q + 1] - cs[p] == 0


def build(ids, cs, lo, hi, V, R, mode):
    M = {}
    for d in range(1, R + 1):
        p = pair_positions(cs, d, mode)
        p = p[(p >= lo) & (p + d < hi)]
        c = coo_matrix((np.ones(len(p), np.float32), (ids[p], ids[p + d])), shape=(V, V)).tocsr()
        c.sum_duplicates()
        nrm = np.sqrt(np.asarray(c.multiply(c).sum(1)).ravel()); nrm[nrm == 0] = 1
        M[d] = csr_matrix((c.data / np.repeat(nrm, np.diff(c.indptr)).astype(np.float32),
                           c.indices, c.indptr), shape=(V, V))
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stream', default=os.path.join(ROOT, 'data/streams_v3/lemmas_npy_v3/chunk_000002.npy'))
    ap.add_argument('--lemma2id', default=os.path.join(ROOT, 'data/tokenizer_v3/lemma2id.json'))
    ap.add_argument('--tasks', default=os.path.join(ROOT, 'data/tasks/chunk_000002_tasks_3000.json'))
    ap.add_argument('--top-lemmas', default=os.path.join(ROOT, 'data/tasks/top_lemmas_1000.json'))
    ap.add_argument('--n-tasks', type=int, default=300)
    ap.add_argument('--R', type=int, default=15)
    ap.add_argument('--z', default='0,2', help='показатели веса ранга через запятую')
    ap.add_argument('--offset', default='0', help='w_d = (1/(d+offset))^z; 0 — (1/d)^z, 1 — (1/(d+1))^z как в моих матрицах; через запятую')
    ap.add_argument('--rules', default='', help='напр. none,sent4:hinge,all16:hinge; пусто — все')
    ap.add_argument('--query', default='rule,full', help='rule — запрос режется правилом; full — все R токенов')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data/work/part06/boundary_rules_quality.json'))
    a = ap.parse_args()
    assert self_test(verbose=False), 'segments.self_test не прошёл'

    t0 = time.time()
    ids = np.load(a.stream).astype(np.int64)
    N = len(ids)
    l2i = json.load(open(a.lemma2id, encoding='utf-8'))
    V = max(l2i.values()) + 1
    top = set(json.load(open(a.top_lemmas, encoding='utf-8'))['top_ids'])
    tasks = [t for t in json.load(open(a.tasks, encoding='utf-8'))['tasks'] if int(t['target']) in top][:a.n_tasks]
    mid = N // 2
    halves = {0: [t for t in tasks if t['position'] + 31 <= mid],
              1: [t for t in tasks if t['position'] >= mid]}
    n_used = len(halves[0]) + len(halves[1])

    rules = [('none', set(), 'hinge')]
    seps = {'sent4': {l2i[c] for c in SENTENCE_END_CHARS if c in l2i},
            'all16': build_separator_ids(l2i)}
    for name in ('sent4', 'all16'):
        for mode in ('drop', 'close', 'hinge'):
            rules.append((name, seps[name], mode))
    if a.rules:
        want = set(a.rules.split(','))
        rules = [r for r in rules if (r[0] if r[0] == 'none' else f'{r[0]}:{r[2]}') in want]
    zs = [(float(z), float(o)) for o in a.offset.split(',') for z in a.z.split(',')]
    queries = a.query.split(',')

    res = []
    for name, S, mode in rules:
        cs, _ = sep_cumsum(ids, S)
        hits = {(z, q): {'at1': 0, 'at10': 0, 'word_n': 0, 'word_at1': 0, 'punct_n': 0, 'punct_at1': 0, 'empty': 0}
                for z in zs for q in queries}
        for h, ts in halves.items():
            lo, hi = (mid, N) if h == 0 else (0, mid)
            M = build(ids, cs, lo, hi, V, a.R, mode)
            for t in ts:
                q_pos = t['position'] + 30
                tgt = int(ids[q_pos]); assert tgt == int(t['target'])
                for qmode in queries:
                    ds = [d for d in range(1, a.R + 1)
                          if qmode == 'full' or allowed(cs, q_pos - d, q_pos, mode)]
                    for z in zs:
                        acc = np.zeros(V)
                        for d in ds:
                            row = M[d][int(ids[q_pos - d])]
                            if row.nnz:
                                acc[row.indices] += (1.0 / (d + z[1])) ** z[0] * row.data
                        H = hits[(z, qmode)]
                        if not acc.any():
                            H['empty'] += 1
                            top10 = []
                        else:
                            top10 = np.argsort(-acc)[:10].tolist()
                        ok1 = bool(top10) and top10[0] == tgt
                        H['at1'] += ok1; H['at10'] += tgt in top10
                        k = 'punct' if tgt >= PUNCT_FROM else 'word'
                        H[k + '_n'] += 1; H[k + '_at1'] += ok1
        for (z, qmode), H in hits.items():
            row = {'rule': name, 'mode': mode if name != 'none' else '-', 'z': z[0], 'offset': z[1], 'query': qmode,
                   'n': n_used, 'acc1': round(100 * H['at1'] / n_used, 2), 'acc10': round(100 * H['at10'] / n_used, 2),
                   'word_n': H['word_n'], 'word_acc1': round(100 * H['word_at1'] / max(H['word_n'], 1), 2),
                   'punct_n': H['punct_n'], 'punct_acc1': round(100 * H['punct_at1'] / max(H['punct_n'], 1), 2),
                   'empty_predictions': H['empty']}
            res.append(row)
            print(f"{name:6} {row['mode']:5} w=(1/(d+{z[1]:g}))^{z[0]:g} query={qmode:4}  @1 {row['acc1']:6.2f}  @10 {row['acc10']:6.2f}  "
                  f"words @1 {row['word_acc1']:6.2f} (n={H['word_n']})  punct @1 {row['punct_acc1']:6.2f} (n={H['punct_n']})  empty {H['empty']}",
                  flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    meta = {'script': 'scripts/part06/boundary_rules_quality.py', 'stream': os.path.relpath(a.stream, ROOT),
            'tokens': N, 'split': 'halves of chunk_000002: tasks of one half, matrices on the other half',
            'tasks_used': n_used, 'tasks_half0': len(halves[0]), 'tasks_half1': len(halves[1]),
            'R': a.R, 'model': 'rank_sum, rows L2-normalised, weight (1/(d+offset))^z', 'seconds': round(time.time() - t0, 1)}
    json.dump({'meta': meta, 'results': res}, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('→', os.path.relpath(a.out, ROOT), f'({meta["seconds"]} с)')


if __name__ == '__main__':
    main()
