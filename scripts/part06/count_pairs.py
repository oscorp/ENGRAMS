# -*- coding: utf-8 -*-
"""
count_pairs.py — сколько отрезков и пар даёт каждое правило границ (часть 6, раздел 4).

Поток лемм фрагмента 2 режется двумя наборами разделителей:
  all16 — 16 знаков (segments.SEPARATOR_CHARS), граница на каждом знаке;
  sent4 — только конец предложения (. ! ? …);
и для каждого считаются: число отрезков и их длина (без самих знаков),
пары на рангах 1..R в режимах drop / close / hinge (функция pair_positions),
доля пар, доживших до ранга R, от пар первого ранга.

Запуск из корня репозитория:
  python scripts/part06/count_pairs.py
Итог: data/work/part06/count_pairs_chunk2.json (копия для рисунков — data/part06/).
"""
import os, sys, json, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from segments import (sep_cumsum, pair_positions, build_separator_ids,  # noqa: E402
                      SENTENCE_END_CHARS, PUNCT_MODES, self_test)

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stream', default=os.path.join(ROOT, 'data/streams_v3/lemmas_npy_v3/chunk_000002.npy'))
    ap.add_argument('--lemma2id', default=os.path.join(ROOT, 'data/tokenizer_v3/lemma2id.json'))
    ap.add_argument('--max-rank', type=int, default=30)
    ap.add_argument('--out', default=os.path.join(ROOT, 'data/work/part06/count_pairs_chunk2.json'))
    a = ap.parse_args()
    assert self_test(verbose=False), 'segments.self_test не прошёл'

    ids = np.load(a.stream)
    l2i = json.load(open(a.lemma2id, encoding='utf-8'))
    rules = {'all16': build_separator_ids(l2i),
             'sent4': {l2i[c] for c in SENTENCE_END_CHARS if c in l2i}}
    out = {'meta': {'stream': os.path.relpath(a.stream, ROOT), 'tokens': int(len(ids)),
                    'max_rank': a.max_rank, 'script': 'scripts/part06/count_pairs.py',
                    'length_note': 'segment length counted without separators'},
           'rules': {}}
    for name, S in rules.items():
        cs, is_sep = sep_cumsum(ids, S)
        idx = np.flatnonzero(is_sep)
        seg = np.diff(np.r_[-1, idx, len(ids)]) - 1
        seg = seg[seg > 0]
        hist = np.bincount(np.minimum(seg, 101))[1:].tolist()      # длины 1..100, последний — 101 и больше
        r = {'separators': len(S), 'segments': int(len(seg)),
             'len_mean': round(float(seg.mean()), 2), 'len_median': float(np.median(seg)),
             'len_p99': float(np.percentile(seg, 99)), 'len_max': int(seg.max()),
             'len_hist_1_100_plus': hist, 'pairs': {}}
        print(f"{name}: {len(S)} знаков, отрезков {len(seg):,}, длина среднее {seg.mean():.2f}, "
              f"медиана {np.median(seg):g}, p99 {np.percentile(seg, 99):g}, максимум {seg.max()}")
        for mode in PUNCT_MODES:
            per = [int(len(pair_positions(cs, R, mode))) for R in range(1, a.max_rank + 1)]
            r['pairs'][mode] = {'per_rank': per, 'total': int(sum(per)),
                                'survival': [round(x / per[0], 5) for x in per]}
            print(f"   {mode:5}: пар на рангах 1..{a.max_rank} {sum(per) / 1e6:.2f} млн; "
                  f"R15 / R1 = {100 * per[14] / per[0]:.1f} %; R30 / R1 = {100 * per[29] / per[0]:.1f} %")
        out['rules'][name] = r
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('→', os.path.relpath(a.out, ROOT))


if __name__ == '__main__':
    main()
