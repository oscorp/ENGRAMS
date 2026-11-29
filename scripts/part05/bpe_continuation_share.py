#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bpe_continuation_share.py — какая доля токенов BPE продолжает начатое слово.

Зачем (часть 5). Точность на BPE мерилась по токенам. Если заметная доля
токенов — продолжения внутри слова («прод·олж·ение»), то @1 по токенам
включает «дописать начатое слово», а это легче, чем угадать следующее слово.
Скрипт считает эту долю на фрагменте корпуса.

Определение. Токен — ПРОДОЛЖЕНИЕ, если его первый символ — буква и символ
текста прямо перед ним — тоже буква (пробела между ними нет). Остальные
токены — НАЧАЛА слов, знаки, числа, пробелы.

Запуск из корня репозитория:
    python scripts/part05/bpe_continuation_share.py
По умолчанию: токенизатор data/tokenizer_bpe/tokenizer.json,
текст data/corpus/chunks_584/chunk_000002.txt (оба лежат в репозитории).
"""
import argparse
import json
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokenizer', default=os.path.join(ROOT, 'data', 'tokenizer_bpe', 'tokenizer.json'))
    ap.add_argument('--text', default=os.path.join(ROOT, 'data', 'corpus', 'chunks_584', 'chunk_000002.txt'))
    ap.add_argument('--out', default=None, help='json с итогом (по умолчанию не пишется)')
    ap.add_argument('--batch-lines', type=int, default=2000)
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)

    всего = продолж = начала_слов = прочие = 0
    куски_на_слово = Counter()   # сколько токенов в буквенном слове
    with open(args.text, encoding='utf-8') as f:
        строки = [s.rstrip('\n') for s in f]
    строки = [s for s in строки if s.strip()]

    for i in range(0, len(строки), args.batch_lines):
        пачка = строки[i:i + args.batch_lines]
        for текст, enc in zip(пачка, tok.encode_batch(пачка)):
            текущее = 0
            for (a, b) in enc.offsets:
                if b <= a:
                    continue
                всего += 1
                # ByteLevel кладёт ведущий пробел в токен: смотрим первый не-пробел
                s = a
                while s < b and текст[s].isspace():
                    s += 1
                if s >= b or not текст[s].isalpha():
                    прочие += 1
                    if текущее:
                        куски_на_слово[текущее] += 1
                        текущее = 0
                    continue
                if s == a and a > 0 and текст[a - 1].isalpha():
                    продолж += 1
                    текущее += 1
                else:
                    начала_слов += 1
                    if текущее:
                        куски_на_слово[текущее] += 1
                    текущее = 1
            if текущее:
                куски_на_слово[текущее] += 1

    слов = sum(куски_на_слово.values())
    разбитых = sum(n for k, n in куски_на_слово.items() if k >= 2)
    итог = {
        'tokenizer': os.path.relpath(args.tokenizer, ROOT),
        'text': os.path.relpath(args.text, ROOT),
        'токенов': всего,
        'продолжений': продолж,
        'доля_продолжений_%': round(100 * продолж / всего, 2) if всего else None,
        'начал_буквенных_слов': начала_слов,
        'прочих_токенов': прочие,
        'буквенных_слов': слов,
        'слов_из_2+_токенов_%': round(100 * разбитых / слов, 2) if слов else None,
        'токенов_на_слово': round((начала_слов + продолж) / слов, 3) if слов else None,
        'распределение_кусков': {str(k): куски_на_слово[k] for k in sorted(куски_на_слово)[:10]},
    }
    print(json.dumps(итог, ensure_ascii=False, indent=2))
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(итог, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
