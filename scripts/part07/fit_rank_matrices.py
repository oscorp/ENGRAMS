# -*- coding: utf-8 -*-
"""
fit_rank_matrices.py — ранговые матрицы ΔF_R для всего корпуса (или его части).

ΔF_R[i, j] = сколько раз лемма j стояла ровно через R позиций после леммы i
             внутри одного отрезка (правило — scripts/part06/segments.py).

Это мой сборщик fit_delta_FS_v3.py, которым собраны матрицы чемпиона,
с двумя изменениями: пути идут от корня репозитория, и правило нарезки
берётся из segments.py части 6 (та же функция pair_positions).
По умолчанию граница — только конец предложения (. ! ? …), режим «шарнир»,
ранги 1–60: ровно так собраны матрицы чемпиона.

Счёт идёт в int64 (точно), на выходе float32. float32 хранит целые точно
только до 2^24 = 16 777 216; если счётчик больше, скрипт предупредит.

ЭТАПЫ
  1. фрагмент → один промежуточный файл со всеми рангами (параллельно;
     уже готовые фрагменты пропускаются, поэтому прерванную сборку можно продолжить);
  2. сумма по фрагментам → delta_F_R{RR}.npz (CSR, сырые счётчики, без нормировки).

Запуск из корня репозитория:
  python scripts/part07/fit_rank_matrices.py --chunks 2            # только фрагмент 2 (есть в git, секунды)
  python scripts/part07/fit_rank_matrices.py                       # весь корпус: сначала
                                                                    #   python scripts/fetch_data.py --what streams
Итог: data/work/part07/delta_FS/delta_F_R01.npz … R60.npz и meta.json.
Весь корпус: ≈ 16 минут на моём Mac; 2,52 млрд ненулевых клеток — до ~20 ГБ без сжатия
(save_npz сжимает), плюс промежуточные файлы фрагментов.
"""
from __future__ import annotations
import os, sys, json, argparse, time
import multiprocessing as mp
from glob import glob
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'part06'))
from segments import (sep_cumsum, pair_positions, build_separator_ids,  # noqa: E402
                      SENTENCE_END_CHARS, PUNCT_MODES, self_test)

FLOAT32_EXACT_MAX = 2 ** 24      # 16 777 216


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--streams', default=str(ROOT / 'data/streams_v3/lemmas_npy_v3'))
    p.add_argument('--lemma2id', default=str(ROOT / 'data/tokenizer_v3/lemma2id.json'))
    p.add_argument('--out-dir', default=str(ROOT / 'data/work/part07/delta_FS'))
    p.add_argument('--tmp-dir', default=None, help='промежуточные файлы (по умолчанию out-dir/chunks)')
    p.add_argument('--chunks', default='', help='диапазон фрагментов, например 2 или 10-19; пусто — все')
    p.add_argument('--max-dist', type=int, default=60)
    p.add_argument('--boundary', default='sent4', choices=['sent4', 'all16'],
                   help='sent4 — граница только на конце предложения (чемпион); all16 — на каждом из 16 знаков')
    p.add_argument('--punct-mode', default='hinge', choices=list(PUNCT_MODES))
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--agg-workers', type=int, default=2, help='каждый держит в памяти один ранг (до ~2 ГБ)')
    p.add_argument('--agg-block', type=int, default=50, help='схлопывать накопитель каждые N фрагментов')
    p.add_argument('--out-dtype', default='float32', choices=['float32', 'float64', 'int32'])
    return p.parse_args()


def chunk_files(streams, chunks):
    files = sorted(glob(os.path.join(streams, 'chunk_*.npy')))
    if chunks:
        a, b = (chunks.split('-') + [chunks])[:2]
        want = {f'chunk_{i:06d}.npy' for i in range(int(a), int(b) + 1)}
        files = [f for f in files if os.path.basename(f) in want]
    return files


# ── этап 1: фрагмент → тройки (i, j, счётчик) для всех рангов ──
def process_chunk(task):
    lem_path, out_path, sep_list, max_dist, mode, vocab = task
    name = Path(lem_path).stem
    if os.path.exists(out_path):
        return {'chunk': name, 'skipped': True, 'pairs': 0}
    tokens = np.load(lem_path)
    cs, _ = sep_cumsum(tokens, set(sep_list))
    arrays, pairs_total = {}, 0
    for R in range(1, max_dist + 1):
        p = pair_positions(cs, R, mode)
        li = tokens[p].astype(np.int64)
        lj = tokens[p + R].astype(np.int64)
        uk, uc = np.unique(li * vocab + lj, return_counts=True)
        arrays[f'R{R:02d}_i'] = (uk // vocab).astype(np.int32)
        arrays[f'R{R:02d}_j'] = (uk % vocab).astype(np.int32)
        arrays[f'R{R:02d}_v'] = uc.astype(np.int64)
        pairs_total += int(len(p))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + '.part'
    with open(tmp, 'wb') as fh:          # np.savez(путь) дописал бы '.npz' к имени
        np.savez(fh, **arrays)
    os.replace(tmp, out_path)
    return {'chunk': name, 'skipped': False, 'pairs': pairs_total}


# ── этап 2: сумма одного ранга по всем фрагментам ──
def _collapse(keys, vals):
    uk, inv = np.unique(keys, return_inverse=True)
    uc = np.bincount(inv, weights=vals.astype(np.float64)).astype(np.int64)   # float64 точен до 2^53
    return uk, uc


def aggregate_rank(task):
    R, files, vocab, out_dir, out_dtype, block = task
    from scipy.sparse import csr_matrix, save_npz
    acc_k = np.zeros(0, np.int64); acc_v = np.zeros(0, np.int64)
    buf_k, buf_v = [], []
    for n, fp in enumerate(files, 1):
        with np.load(fp) as z:
            i, j, v = z[f'R{R:02d}_i'], z[f'R{R:02d}_j'], z[f'R{R:02d}_v']
        if len(i):
            buf_k.append(i.astype(np.int64) * vocab + j.astype(np.int64)); buf_v.append(v)
        if (n % block == 0 or n == len(files)) and buf_k:
            acc_k, acc_v = _collapse(np.concatenate([acc_k] + buf_k), np.concatenate([acc_v] + buf_v))
            buf_k, buf_v = [], []
    max_count = int(acc_v.max()) if len(acc_v) else 0
    M = csr_matrix((acc_v.astype(np.dtype(out_dtype)), ((acc_k // vocab).astype(np.int32), (acc_k % vocab).astype(np.int32))),
                   shape=(vocab, vocab))
    M.sort_indices()
    save_npz(os.path.join(out_dir, f'delta_F_R{R:02d}.npz'), M)
    return {'R': R, 'nnz': int(len(acc_k)), 'total_pairs': int(acc_v.sum()), 'max_count': max_count,
            'float32_exact': bool(max_count <= FLOAT32_EXACT_MAX)}


def main():
    a = parse_args()
    t0 = time.time()
    if not self_test(verbose=False):
        sys.exit('✗ self_test нарезки не прошёл — сборку не начинаю')
    print('✓ self_test нарезки пройден')

    l2i = json.load(open(a.lemma2id, encoding='utf-8'))
    VOCAB = max(l2i.values()) + 1
    seps = ({l2i[c] for c in SENTENCE_END_CHARS if c in l2i} if a.boundary == 'sent4'
            else build_separator_ids(l2i))
    files = chunk_files(a.streams, a.chunks)
    if not files:
        sys.exit(f'нет потоков в {a.streams} (весь корпус: python scripts/fetch_data.py --what streams)')
    out_dir = Path(a.out_dir); tmp_dir = Path(a.tmp_dir) if a.tmp_dir else out_dir / 'chunks'
    out_dir.mkdir(parents=True, exist_ok=True); tmp_dir.mkdir(parents=True, exist_ok=True)
    print(f'словарь {VOCAB:,} | разделителей {len(seps)} ({a.boundary}) | режим {a.punct_mode} | '
          f'ранги 1–{a.max_dist} | фрагментов {len(files)} | выход {out_dir}')

    tasks = [(fp, str(tmp_dir / (Path(fp).stem + '.npz')), sorted(seps), a.max_dist, a.punct_mode, VOCAB)
             for fp in files]
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=a.workers) as pool:
        res = []
        for r in pool.imap_unordered(process_chunk, tasks):
            res.append(r)
            if len(res) % 10 == 0 or len(res) == len(tasks):
                print(f'  этап 1: {len(res)}/{len(tasks)}  ({time.time() - t0:.0f} с)', flush=True)
    mid_files = [t[1] for t in tasks]

    stats = []
    with ctx.Pool(processes=a.agg_workers) as pool:
        for r in pool.imap_unordered(aggregate_rank, [(R, mid_files, VOCAB, str(out_dir), a.out_dtype, a.agg_block)
                                                      for R in range(1, a.max_dist + 1)]):
            stats.append(r)
            print(f"  R{r['R']:02d}  nnz {r['nnz']:>12,}  пар {r['total_pairs']:>14,}  max {r['max_count']:>11,}"
                  f"{'' if r['float32_exact'] else '  ⚠ больше 2^24'}  ({time.time() - t0:.0f} с)", flush=True)
    stats.sort(key=lambda s: s['R'])
    inexact = [s['R'] for s in stats if not s['float32_exact']]
    if inexact and a.out_dtype == 'float32':
        print(f'⚠ ранги {inexact}: счётчики больше 2^24, float32 их округлит — пересобери с --out-dtype float64')
    else:
        print(f'✓ все счётчики точно представимы в {a.out_dtype}')

    from scipy.sparse import load_npz
    M1 = load_npz(out_dir / 'delta_F_R01.npz'); M1c = M1.tocsc()
    checks = {}
    for w in ['и', 'а', 'в', 'с', 'о', 'у', 'я', ',', '.']:
        if w in l2i:
            i = l2i[w]
            checks[w] = {'id': i, 'row_nnz': int(M1[i].nnz), 'col_nnz': int(M1c[:, i].nnz)}
            print(f"  «{w}»  строка {checks[w]['row_nnz']:>7,}  столбец {checks[w]['col_nnz']:>7,}")

    meta = {'script': 'scripts/part07/fit_rank_matrices.py', 'vocab_size': VOCAB, 'max_dist': a.max_dist,
            'boundary': a.boundary, 'punct_mode': a.punct_mode, 'separators': sorted(seps),
            'counting_dtype': 'int64', 'out_dtype': a.out_dtype, 'n_chunks': len(files),
            'chunks': [Path(f).stem for f in files], 'segments_rule': 'scripts/part06/segments.py: pair_positions',
            'ranks': {f"R{s['R']:02d}": {k: s[k] for k in ('nnz', 'total_pairs', 'max_count', 'float32_exact')} for s in stats},
            'total_nnz': sum(s['nnz'] for s in stats), 'total_pairs': sum(s['total_pairs'] for s in stats),
            'service_word_checks_R01': checks, 'seconds': round(time.time() - t0, 1)}
    json.dump(meta, open(out_dir / 'meta.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f"→ {out_dir / 'meta.json'}  ({meta['seconds']} с). Промежуточные файлы в {tmp_dir} нужны только для продолжения.")


if __name__ == '__main__':
    main()
