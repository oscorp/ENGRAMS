#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bpe_g_baseline.py — исходная точка части 5: BPE + одна матрица + вектор G.

Что делает
  1. Строит направленную матрицу встречаемости F на токенах BPE: для каждого
     токена q и токена k правее него в том же предложении на расстоянии d
     F[q, k] += (1/d)^z  (z = 5; соседний токен d = 1 получает вес 1).
     Предложения режутся razdel, как при первом замере.
  2. Нормирует строки F по L2.
  3. Предсказывает следующий токен итеративным геометрическим средним
         G0 = F[t0],   Gi = (G(i-1) * F[ti]) ^ (1 / (amp * i + 1)),
     amp(len) = 6.9829 / (len - 2.6333) - 0.0515 (гипербола из подбора amp).
  4. Считает @1/@10/@100 на подряд идущих позициях тестового текста, как в
     первом замере, и отдельно — на целях, которые ПРОДОЛЖАЮТ начатое слово,
     и на остальных целях (начала слов, знаки, числа).

Первый замер (декабрь 2025) шёл на старом тексте wiki_ru_clean (200–400 МБ).
Здесь матрица строится на фрагментах корпуса v3, поэтому цифры будут другими.

Запуск из корня репозитория (по умолчанию — только фрагмент 2, он в git):
    python scripts/part05/bpe_g_baseline.py
Обучение на первых 90 % строк фрагмента 2, тест — на последних 10 %.
Ближе к первому замеру (после python scripts/fetch_data.py --what corpus):
    python scripts/part05/bpe_g_baseline.py --train 10-19 --test 2
(или --chunks-dir с вашей копией 584 фрагментов). Нужно ~6 ГБ памяти.
Итог: data/work/part05/bpe_g_baseline.json
"""
import argparse
import json
import os
import time
from datetime import datetime

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHUNKS = os.path.join(ROOT, 'data', 'corpus', 'chunks_584')  # меняется ключом --chunks-dir
VERSION = 'bpe_g_baseline / 1.0 / 2026-11-29'


def amp_of(length):
    return 6.9829 / (length - 2.6333) - 0.0515


def parse_range(s):
    out = []
    for part in s.split(','):
        if '-' in part:
            a, b = part.split('-')
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def chunk_path(i, d=None):
    return os.path.join(d or CHUNKS, f'chunk_{i:06d}.txt')


def read_lines(path):
    with open(path, encoding='utf-8', errors='ignore') as f:
        return [s for s in f.read().split('\n') if s.strip()]


def build_F(texts, tok, vocab, max_dist, z, batch_pairs=40_000_000):
    """Направленная F внутри предложений: F[q, k] += (1/d)^z, d = 1..max_dist.

    Плотная матрица float32 (32 041 x 32 041 = 4,1 ГБ), строки затем нормируются по L2.
    """
    from razdel import sentenize
    w = ((1.0 / np.arange(1, max_dist + 1, dtype=np.float64)) ** z).astype(np.float32)
    F = np.zeros((vocab, vocab), dtype=np.float32)
    flat = F.reshape(-1)
    idx, val, n_pairs = [], [], 0

    def flush():
        nonlocal idx, val, n_pairs
        if idx:
            i = np.concatenate(idx); v = np.concatenate(val)
            u, inv = np.unique(i, return_inverse=True)
            flat[u] += np.bincount(inv, weights=v).astype(np.float32)
        idx, val, n_pairs = [], [], 0

    for ti, text in enumerate(texts):
        sents = [s.text for s in sentenize(text)]
        for enc in tok.encode_batch(sents):
            ids = np.asarray(enc.ids, dtype=np.int64)
            n = len(ids)
            for d in range(1, min(max_dist, n - 1) + 1):
                idx.append(ids[:-d] * vocab + ids[d:])
                val.append(np.full(n - d, w[d - 1], dtype=np.float32))
                n_pairs += n - d
            if n_pairs > batch_pairs:
                flush()
        flush()
        print(f'  текст {ti + 1}/{len(texts)} учтён')
    return F


def l2_rows(F, step=2048):
    for a in range(0, F.shape[0], step):
        blk = F[a:a + step]
        nrm = np.sqrt((blk.astype(np.float64) ** 2).sum(axis=1))
        nz = nrm > 0
        blk[nz] /= nrm[nz, None].astype(np.float32)
    return F


def predict(F, context, amp):
    G = F[context[0]].astype(np.float64)
    for i in range(1, len(context)):
        v = F[context[i]]
        G = (G * v) ** (1.0 / (amp * i + 1))
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokenizer', default=os.path.join(ROOT, 'data', 'tokenizer_bpe', 'tokenizer.json'))
    ap.add_argument('--train', default='', help='номера фрагментов для матрицы, напр. 10-19; пусто — 90 %% фрагмента 2')
    ap.add_argument('--chunks-dir', default=CHUNKS, help='папка с фрагментами chunk_NNNNNN.txt (обучение и тест)')
    ap.add_argument('--test', type=int, default=2, help='номер тестового фрагмента')
    ap.add_argument('--contexts', default='3,5,10,30,60,120')
    ap.add_argument('--positions', type=int, default=1000)
    ap.add_argument('--max-dist', type=int, default=1000)
    ap.add_argument('--z', type=float, default=5.0)
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'work', 'part05', 'bpe_g_baseline.json'))
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    vocab = tok.get_vocab_size(with_added_tokens=True)

    test_lines = read_lines(chunk_path(args.test, args.chunks_dir))
    if args.train:
        train_ids = parse_range(args.train)
        if args.test in train_ids:
            raise SystemExit('ОТКАЗ: тестовый фрагмент входит в обучение')
        train_texts = ['\n'.join(read_lines(chunk_path(i, args.chunks_dir))) for i in train_ids]
        test_text = '\n'.join(test_lines)
        setup = f'обучение: фрагменты {args.train}; тест: фрагмент {args.test} целиком'
    else:
        cut = int(len(test_lines) * 0.9)
        train_texts = ['\n'.join(test_lines[:cut])]
        test_text = '\n'.join(test_lines[cut:])
        setup = f'обучение: первые 90 % строк фрагмента {args.test}; тест: последние 10 %'
    print(f'=== {VERSION}\n{setup}')

    t0 = time.time()
    F = l2_rows(build_F(train_texts, tok, vocab, args.max_dist, args.z))
    nnz = int(np.count_nonzero(F))
    print(f'F: {F.shape[0]} x {F.shape[1]}, ненулевых {nnz:,} ({100 * nnz / F.size:.1f} %), {time.time() - t0:.0f} с')

    enc = tok.encode(test_text)
    ids, offs = enc.ids, enc.offsets

    def is_cont(j):
        a, b = offs[j]
        return a > 0 and b > a and test_text[a].isalpha() and test_text[a - 1].isalpha()

    results = {}
    for L in parse_range(args.contexts):
        n = min(args.positions, len(ids) - L)
        amp = amp_of(L) if L >= 3 else 1.0
        cnt = {'все': [0, 0, 0, 0], 'продолжение': [0, 0, 0, 0], 'остальные': [0, 0, 0, 0]}
        for i in range(L, L + n):
            G = predict(F, ids[i - L:i], amp)
            top = np.argpartition(-G, 100)[:100]
            top = top[np.argsort(-G[top])]
            tgt = ids[i]
            hit = (tgt == top[0], tgt in top[:10], tgt in top)
            for key in ('все', 'продолжение' if is_cont(i) else 'остальные'):
                c = cnt[key]
                c[0] += 1; c[1] += hit[0]; c[2] += hit[1]; c[3] += hit[2]
        results[str(L)] = {
            k: {'позиций': c[0],
                '@1': round(100 * c[1] / c[0], 2) if c[0] else None,
                '@10': round(100 * c[2] / c[0], 2) if c[0] else None,
                '@100': round(100 * c[3] / c[0], 2) if c[0] else None}
            for k, c in cnt.items()}
        r = results[str(L)]
        print(f'контекст {L:4d}: @1 {r["все"]["@1"]:6.2f}  @10 {r["все"]["@10"]:6.2f}  '
              f'| продолжение @1 {r["продолжение"]["@1"]} (n={r["продолжение"]["позиций"]})  '
              f'| остальные @1 {r["остальные"]["@1"]} (n={r["остальные"]["позиций"]})')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump({'скрипт': VERSION, 'когда': f'{datetime.now():%Y-%m-%d %H:%M}',
                   'установка': setup, 'z': args.z, 'max_dist': args.max_dist,
                   'F_nnz': nnz, 'результаты': results}, f, ensure_ascii=False, indent=2)
    print(f'записано: {os.path.relpath(args.out, ROOT)}')


if __name__ == '__main__':
    main()
