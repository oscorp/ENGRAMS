#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
probe_syllab_check_v1.py — цена дефекта «мягкий знак» и параметры слогов.

ENGRAMS / оценка слогового пути перед решением о смене единицы токенизации.

ДЕФЕКТ. В `oracle_split` (run_syllab.py) и в `RuleBasedRuOracle.split`
(syllable_tokenizer.py) код слогораздела ОДИН И ТОТ ЖЕ:

    elif cons[0] in SONOR and cons[1] not in SONOR: cut = a + 2
    else:                                          cut = a + 1

`ь` и `ъ` не гласные и не сонорные, поэтому разрез ставится ПЕРЕД ними:

    кульков   -> кул·ьков      должно быть  куль·ков
    вильгельм -> вил·ьгельм    должно быть  виль·гельм
    остались  -> о·ста·ли·сь   должно быть  о·ста·лись

⚠ В `syllable_tokenizer.py` это опаснее: оракул там УЧИТЕЛЬ. `train_with_oracle`
исправляет по нему предсказания, `apply_correction` подкрепляет разбиение.
Значит обученный токенизатор выучил неверный шов как правильный ответ.

ЧТО СЧИТАЕТ
  1. сколько слов разбивается по-разному до и после починки;
  2. сколько сегментов словаря — артефакты дефекта (начинаются с ь/ъ);
  3. размер словаря до и после, растяжение (сегментов на слово);
  4. ⚠ ГЛАВНОЕ: сходятся ли формы одного слова на слогах. Ради этого
     слоговый путь и рассматривается — чтобы имена собственные не требовали
     ячейки на каждую форму.

⚠ КРИТЕРИЙ ОБЪЯВЛЕН ДО СЧЁТА (правило 6). Слоговый путь решает задачу имён,
если у форм одного слова совпадает НЕ МЕНЕЕ 60% сегментов. Меньше — значит
формы не сходятся, и главный довод в пользу слогов отпадает.

ПРАВИЛО 0: EPS отсутствует; доли не считаются при нулевом знаменателе.
ПРАВИЛО 4: meta.json и самокопия рядом с отчётом.
"""

import os
import sys
import json
import shutil
import argparse
from collections import Counter
from datetime import datetime

VERSION = 'probe_syllab_check_v1 / 1.1 / 2026-11-29'

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def уникальные_слова(путь):
    """Уникальные русские слова текста в нижнем регистре, в порядке первого появления."""
    import re
    with open(путь, encoding='utf-8') as f:
        текст = f.read().lower()
    видели = {}
    for w in re.findall(r'[а-яё]+', текст):
        if w not in видели:
            видели[w] = None
    return list(видели)

VOWELS = set('аеёиоуыэюя')
SONOR = set('йлмнр')
МЯГКИЕ = set('ьъ')


def split_текущий(w):
    """Дословно как в oracle_split / RuleBasedRuOracle.split."""
    vpos = [k for k, c in enumerate(w) if c in VOWELS]
    if len(vpos) <= 1:
        return [w] if w else []
    bounds = []
    for a, b in zip(vpos, vpos[1:]):
        cons = w[a + 1:b]
        m = len(cons)
        if m <= 1:
            cut = a + 1
        elif cons[0] in SONOR and cons[1] not in SONOR:
            cut = a + 2
        else:
            cut = a + 1
        bounds.append(cut)
    parts, prev = [], 0
    for cut in bounds:
        parts.append(w[prev:cut])
        prev = cut
    parts.append(w[prev:])
    return [p for p in parts if p]


def split_починенный(w):
    """То же плюс ОДНО правило: ь и ъ остаются при своей согласной.

    ⚠ Правка минимальная намеренно: сравнивать надо один изменённый признак,
    иначе непонятно, что дало разницу (правило 5).
    """
    vpos = [k for k, c in enumerate(w) if c in VOWELS]
    if len(vpos) <= 1:
        return [w] if w else []
    bounds = []
    for a, b in zip(vpos, vpos[1:]):
        cons = w[a + 1:b]
        m = len(cons)
        if m <= 1:
            cut = a + 1
        elif cons[0] in SONOR and cons[1] not in SONOR:
            cut = a + 2
        else:
            cut = a + 1
        # ⚠ ПОЧИНКА: разрез не может отделить ь/ъ от предшествующей согласной
        while cut < len(w) and w[cut] in МЯГКИЕ:
            cut += 1
        bounds.append(cut)
    parts, prev = [], 0
    for cut in bounds:
        if cut > prev:
            parts.append(w[prev:cut])
            prev = cut
    parts.append(w[prev:])
    return [p for p in parts if p]


def доля(ч, ц):
    return None if not ц else ч / ц


def стр(ч, ц, зн=2):
    d = доля(ч, ц)
    return 'НЕ ОПРЕДЕЛЕНО' if d is None else f'{100 * d:.{зн}f}%'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--слова', default=None,
                    help='файл уникальных слов, по одному в строке; если не задан, '
                         'слова берутся из --текст')
    ap.add_argument('--текст', default=os.path.join(ROOT, 'data', 'corpus', 'chunks_584',
                                                    'chunk_000002.txt'),
                    help='текст, из которого собираются уникальные слова (по умолчанию фрагмент 2)')
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'work', 'part05', 'syllab'))
    ap.add_argument('--min-count', type=int, default=5)
    ap.add_argument('--порог-схождения', type=float, default=60.0,
                    help='%% общих сегментов у форм одного слова (правило 6)')
    ap.add_argument('--примеров', type=int, default=20)
    args = ap.parse_args()

    print(f'=== {VERSION}')
    if args.слова:
        if not os.path.exists(args.слова):
            sys.exit(f'ОТКАЗ: нет файла {args.слова}')
        with open(args.слова, encoding='utf-8') as f:
            слова = [w for w in f.read().split('\n') if w]
    else:
        слова = уникальные_слова(args.текст)
    print(f'слов в кэше: {len(слова):,}')
    print(f'критерий (объявлен ДО счёта): формы сходятся при '
          f'>= {args.порог_схождения}% общих сегментов\n')

    # ── 1. масштаб дефекта ────────────────────────────────────────────────
    словарь_т, словарь_п = Counter(), Counter()
    изменилось = 0
    сег_т = сег_п = 0
    примеры = []

    for w in слова:
        a, b = split_текущий(w), split_починенный(w)
        словарь_т.update(a)
        словарь_п.update(b)
        сег_т += len(a)
        сег_п += len(b)
        if a != b:
            изменилось += 1
            if len(примеры) < args.примеров:
                примеры.append([w, '·'.join(a), '·'.join(b)])

    артефакты = [s for s in словарь_т if s and s[0] in МЯГКИЕ]
    масса_арт = sum(словарь_т[s] for s in артефакты)

    print('─── ДЕФЕКТ «МЯГКИЙ ЗНАК» ───')
    print(f'  слов разбивается иначе : {изменилось:,}  ({стр(изменилось, len(слова))})')
    print(f'  сегментов, начинающихся с ь/ъ: {len(артефакты):,} '
          f'({стр(len(артефакты), len(словарь_т))} словаря)')
    print(f'  они встречаются в       : {масса_арт:,} слов')

    print('\n─── СЛОВАРЬ ───')
    print(f'{"":>18} {"всего":>12} {"ядро >= %d" % args.min_count:>14} '
          f'{"сег/слово":>11}')
    for имя, сл, сег in (('текущий', словарь_т, сег_т),
                         ('починенный', словарь_п, сег_п)):
        ядро = sum(1 for c in сл.values() if c >= args.min_count)
        ср = доля(сег, len(слова))
        print(f'{имя:>18} {len(сл):>12,} {ядро:>14,} '
              + (f'{ср:>11.2f}' if ср is not None else f'{"НЕ ОПР.":>11}'))

    # ── 2. схождение форм — главный вопрос ────────────────────────────────
    print('\n─── СХОЖДЕНИЕ ФОРМ ОДНОГО СЛОВА ───')
    print('⚠ Ради этого слоговый путь и рассматривается: чтобы имя собственное')
    print('  не требовало отдельной ячейки на каждую форму.')
    try:
        import pymorphy3
    except ImportError:
        print('  pymorphy3 не установлен — проверка пропущена')
        return
    morph = pymorphy3.MorphAnalyzer()

    # берём слова, у которых pymorphy знает лексему, и сравниваем формы
    проверено = 0
    сумма_доля_т = сумма_доля_п = 0.0
    примеры_форм = []
    for w in слова:
        if проверено >= 3000:
            break
        if len(w) < 5:
            continue
        р = morph.parse(w)
        if not р or not getattr(р[0], 'is_known', False):
            continue
        try:
            лекс = [f.word for f in р[0].lexeme][:8]
        except Exception:
            continue
        if len(лекс) < 3:
            continue
        for split, накоп in ((split_текущий, 't'), (split_починенный, 'p')):
            наборы = [set(split(f)) for f in лекс]
            общие = set.intersection(*наборы)
            средн = sum(len(s) for s in наборы) / len(наборы)
            d = доля(len(общие), средн)
            if d is None:
                continue
            if накоп == 't':
                сумма_доля_т += d
            else:
                сумма_доля_п += d
        проверено += 1
        if len(примеры_форм) < 8:
            примеры_форм.append(
                [лекс[0], [' '.join('·'.join(split_починенный(f)) for f in лекс[:4])]])

    if проверено == 0:
        print('  ⚠ НЕ ОПРЕДЕЛЕНО: не нашлось слов с известной лексемой')
        return

    ср_т = 100 * сумма_доля_т / проверено
    ср_п = 100 * сумма_доля_п / проверено
    print(f'  проверено лексем      : {проверено:,}')
    print(f'  общих сегментов, текущий  : {ср_т:.1f}%')
    print(f'  общих сегментов, починка  : {ср_п:.1f}%')

    print('\n  примеры (после починки):')
    for нф, стр_ф in примеры_форм:
        print(f'    {нф:16s} {стр_ф[0]}')

    print('\n═══ ВЫВОД ═══')
    лучший = max(ср_т, ср_п)
    if лучший >= args.порог_схождения:
        print(f'✅ Формы сходятся: {лучший:.1f}% >= {args.порог_схождения}%. '
              f'Слоговый путь решает задачу имён собственных.')
    else:
        print(f'❌ Формы НЕ сходятся: {лучший:.1f}% < {args.порог_схождения}%.')
        print('   Слоги снимают нужду в словаре для имён, но РОДСТВО ФОРМ через')
        print('   них не восстанавливается: окончание перестраивает слогораздел')
        print('   всего хвоста слова. Главный довод в пользу слогов отпадает.')

    # ── запись ────────────────────────────────────────────────────────────
    os.makedirs(args.out, exist_ok=True)
    итог = {
        'скрипт': VERSION, 'когда': f'{datetime.now():%Y-%m-%d %H:%M}',
        'слов': len(слова), 'изменилось_от_починки': изменилось,
        'артефактов_ь': len(артефакты), 'словарь_текущий': len(словарь_т),
        'словарь_починенный': len(словарь_п),
        'ядро_текущий': sum(1 for c in словарь_т.values() if c >= args.min_count),
        'ядро_починенный': sum(1 for c in словарь_п.values() if c >= args.min_count),
        'сег_на_слово_текущий': доля(сег_т, len(слова)),
        'сег_на_слово_починенный': доля(сег_п, len(слова)),
        'схождение_форм_текущий': ср_т, 'схождение_форм_починка': ср_п,
        'порог_схождения': args.порог_схождения,
        'сходятся': лучший >= args.порог_схождения,
        'примеры_дефекта': примеры,
    }
    with open(os.path.join(args.out, 'проверка_слогов.json'), 'w',
              encoding='utf-8') as f:
        json.dump(итог, f, ensure_ascii=False, indent=2)

    me = os.path.abspath(__file__)
    dst = os.path.join(args.out, os.path.basename(me))
    if not os.path.exists(dst):
        shutil.copy2(me, dst)
    print(f'\nзаписано: {os.path.join(args.out, "проверка_слогов.json")}')


if __name__ == '__main__':
    main()
