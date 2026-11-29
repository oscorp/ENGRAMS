#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_tokenizer.py — обучение слогового токенизатора (bootstrap + оракул) из CLI.

Лежит рядом с syllable_tokenizer.py в том же каталоге scripts/.
Запуск через !python — каталог скрипта сам попадает в путь, import работает.

Примеры:
  python scripts/part05/syllab/run_tokenizer.py --first 0 --last 1
  python scripts/part05/syllab/run_tokenizer.py --first 0 --last 583 --data data/work/part05/syllab
"""

import argparse
import os
import sys

# каталог скрипта -> в путь, чтобы найти соседний syllable_tokenizer.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from syllable_tokenizer import Config, RuleBasedRuOracle, run_pipeline  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(
        description="Обучение слогового токенизатора: bootstrap + разметка оракулом.")
    p.add_argument("--chunks", default=os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')), 'data', 'corpus', 'chunks_584'),
                   help="каталог с чанками chunk_000000.txt ...")
    p.add_argument("--data", default=os.path.join(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')), 'data', 'work', 'part05', 'syllab'),
                   help="каталог для артефактов обучения (tok.save)")
    p.add_argument("--first", type=int, default=2, help="первый чанк")
    p.add_argument("--last", type=int, default=2, help="последний чанк")
    p.add_argument("--oracle", default="rule", choices=["rule"],
                   help="источник разметки (пока только правило слогораздела)")
    p.add_argument("--word-re", default=r"[а-яёА-ЯЁ]+", help="regex слова")
    p.add_argument("--sample", nargs="+",
                   default=["молоко", "карта", "сестра", "программирование"],
                   help="слова для проверки tokenize после обучения")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config()
    cfg.word_re = args.word_re
    oracle = RuleBasedRuOracle()   # единственный вариант для неинтерактивного запуска

    tok = run_pipeline(args.chunks, args.data, oracle=oracle,
                       first=args.first, last=args.last, cfg=cfg)

    print("\nпроверка tokenize:")
    for w in args.sample:
        print(f"  {w:18s} -> {tok.tokenize(w)}")


if __name__ == "__main__":
    main()
