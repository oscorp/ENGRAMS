# -*- coding: utf-8 -*-
"""
check_transpose.py — проверка B = Fᵀ: подсчёт на перевёрнутом потоке даёт ровно транспонированную матрицу.

F_d считается по потоку фрагмента как обычно (пары «слово → слово через d позиций»).
Затем тот же поток переворачивается, и пары считаются тем же правилом ещё раз.
Если B = Fᵀ, вторая матрица совпадает с F_dᵀ во всех клетках. Шарнир симметричен,
поэтому равенство должно быть точным, а не приблизительным.

Запуск из корня репозитория:
  python scripts/part07/check_transpose.py
Итог: data/work/part07/transpose_check.json
"""
import os, sys, json, argparse
import numpy as np
from scipy.sparse import coo_matrix

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'part06'))
from segments import sep_cumsum, pair_positions, SENTENCE_END_CHARS  # noqa: E402


def counts(ids, cs, d, V):
    p = pair_positions(cs, d, 'hinge')
    c = coo_matrix((np.ones(len(p), np.int64), (ids[p], ids[p + d])), shape=(V, V)).tocsr()
    c.sum_duplicates()
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stream', default=os.path.join(ROOT, 'data/streams_v3/lemmas_npy_v3/chunk_000002.npy'))
    ap.add_argument('--lemma2id', default=os.path.join(ROOT, 'data/tokenizer_v3/lemma2id.json'))
    ap.add_argument('--ranks', default='1,2,5,15,30,60')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data/work/part07/transpose_check.json'))
    a = ap.parse_args()
    ids = np.load(a.stream).astype(np.int64)
    l2i = json.load(open(a.lemma2id, encoding='utf-8'))
    V = max(l2i.values()) + 1
    S = {l2i[c] for c in SENTENCE_END_CHARS if c in l2i}
    cs, _ = sep_cumsum(ids, S)
    rid = ids[::-1].copy()
    rcs, _ = sep_cumsum(rid, S)
    res = {}
    for d in [int(x) for x in a.ranks.split(',')]:
        F = counts(ids, cs, d, V)
        Brev = counts(rid, rcs, d, V)
        diff = Brev - F.T.tocsr()
        diff.eliminate_zeros()
        res[f'R{d:02d}'] = {'nnz': int(F.nnz), 'pairs': int(F.sum()), 'cells_differ': int(diff.nnz)}
        print(f"R{d:02d}: пар {res[f'R{d:02d}']['pairs']:>9,}  ненулевых {F.nnz:>8,}  клеток с расхождением: {diff.nnz}")
    ok = all(r['cells_differ'] == 0 for r in res.values())
    print('✓ B = Fᵀ точно' if ok else '✗ есть расхождения')
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({'meta': {'script': 'scripts/part07/check_transpose.py', 'stream': os.path.relpath(a.stream, ROOT),
                        'tokens': int(len(ids)), 'rule': 'sentence end (4 marks), hinge', 'all_equal': ok},
               'ranks': res}, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('→', os.path.relpath(a.out, ROOT))


if __name__ == '__main__':
    main()
