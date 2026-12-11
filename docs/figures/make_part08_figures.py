# -*- coding: utf-8 -*-
"""
make_part08_figures.py — рисунки части 8 («Веса Ципфа»).

Запуск из корня репозитория:
    python docs/figures/make_part08_figures.py [--out docs/figures] [--lang ru en]

Рис. 1 — расчёт по формуле: вес ранга d для (1/d)², (1/(d+1))³ и (1/(d+1))⁵, ранги 1–30, логарифмическая шкала.
Рис. 2 — три способа приложить вес: acc@1 по показателю z (data/part08/zipf_ways_chunk2.json и zipf_ways_train10-19.json,
         scripts/part08/zipf_ways.py) и сетка показателя части 6 в двух нумерациях
         (data/part06/boundary_rules_zgrid_chunk2.json).
Рис. 3 — сумма и произведение: вес как множитель и как показатель (тот же файл фрагмента 2)
         и архивная сетка веса рангов поверх рекурсии G чемпиона (числа из моего отчёта, вписаны ниже).
Рис. 4 — правило «Ципф там, где argmax; линейные веса там, где косинус»: три архивных сравнения (числа вписаны ниже).
Нужны numpy и matplotlib.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SURF = '#fcfcfb'; INK = '#0b0b0b'; INK2 = '#52514e'; MUTED = '#9a9893'
GRID = '#e6e5e1'; BLUE = '#2a78d6'; ORANGE = '#eb6834'; AQUA = '#1baf7a'; VIOLET = '#7a5bd6'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.facecolor': SURF, 'figure.facecolor': SURF,
    'savefig.facecolor': SURF, 'axes.spines.top': False, 'axes.spines.right': False,
})

# архив: сетка веса рангов поверх рекурсии G чемпиона (leak, фрагмент 1, 284 задачи)
ARCH_RANKZP = [(0, 41.55), (0.5, 40.85), (1, 36.62), (2, 26.06), (3, 23.24), (5, 20.77)]
# архив: где Ципф, где линейные веса (leak, фрагмент 1; пары 1–2 — 284 задачи, пара 3 — объединение облаков, 344 задачи, словарь v2)
ARCH_RULE = [(46.83, 10.92), (3.52, 52.82), (4.94, 26.16)]

T = {
 'ru': {
  'f1_title': 'Вес расстояния: насколько тише дальние слова',
  'f1_x': 'ранг d (1 — соседнее слово)', 'f1_y': 'вес ранга (логарифмическая шкала)',
  'f1_leg': ['(1/d)² — части 6–8', '(1/(d+1))³ — почти та же форма', '(1/(d+1))⁵ — чемпион'],
  'f1_note': 'ранг 30 при (1/(d+1))⁵:\n3,5·10⁻⁸ (ранг 1 — 0,031)',
  'f1_foot': 'Расчёт по формуле, не замер. Сдвиг нумерации d → d+1 — не смена показателя: (1/d)² и (1/(d+1))³ близки по форме\n'
             '(второй ранг весит 0,25 и 0,30 от первого), а (1/(d+1))⁵ круче (0,13).',
  'f2_title': 'Три способа приложить вес',
  'f2_tl': 'Способы 1 и 2 по показателю z', 'f2_tr': 'Способ 3: пик на глубине, z = 2',
  'f2_x': 'показатель z', 'f2_y': 'acc@1, %',
  'f2_leg': ['1: одна матрица, вес только в матрице', '1: одна матрица, вес и в запросе',
             '2: ранговые матрицы, сумма голосов', 'сетка части 6, нумерация d+1',
             '1: вес и в запросе — обучение 10–19', '2: сумма — обучение 10–19'],
  'f2_full': 'обучение 10–19:\n{v} (способ 2: {r})',
  'f2_xr': 'крутизна пика s', 'f2_ref': 'способ 2, z = 2',
  'f2_foot': 'Настоящие данные: сплошные линии и столбцы — фрагмент 2, задачи одной половины на матрицах другой; точечные линии и чёрная точка — обучение\n'
             'на фрагментах 10–19, тест на фрагменте 2. {n} задач, ранги 1–15, только L2. Пик: слово на расстоянии d голосует суммой рангов k с весом (1/(1+|k−d|))^s.',
  'f3_title': 'Сумма и произведение: вес — множитель или показатель',
  'f3_tl': 'Новый замер: строгое произведение строк', 'f3_tr': 'Архив: вес рангов поверх рекурсии G чемпиона',
  'f3_x': 'показатель z', 'f3_y': 'acc@1, %',
  'f3_leg': ['вес — показатель степени', 'вес — множитель перед строкой', 'сумма голосов (для сравнения)'],
  'f3_foot': 'Слева — фрагмент 2, {n} задач; произведение с добавкой 10⁻¹⁰⁰, почти строгое пересечение. Множитель в логарифмах даёт всем\n'
             'кандидатам одну добавку и ничего не меняет. Справа — мой отчёт июля 2026 (leak, фрагмент 1, 284 задачи): затухание уже задано рекурсией.',
  'f4_title': 'Ципф — где argmax, линейные веса — где косинус',
  'f4_groups': ['мешок продолжения\n(берётся argmax)', 'мешок отбора окон\n(косинус)', 'объединение облаков\n(косинус)'],
  'f4_leg': ['вес Ципфа', 'линейный / бинарный вес'],
  'f4_y': 'acc@1, %',
  'f4_foot': 'Архив, мои отчёты июля 2026, leak, фрагмент 1: первые две пары — 284 задачи; третья — 344 задачи, словарь v2, бинарный мешок\n'
             'против мешка (1/(pos+1))⁵. '
             'Крутой вес сжимает вектор до двух-трёх ближайших слов, и косинус теряет смысл.',
 },
 'en': {
  'f1_title': 'Distance weight: how much quieter far words are',
  'f1_x': 'rank d (1 = adjacent word)', 'f1_y': 'rank weight (log scale)',
  'f1_leg': ['(1/d)² — parts 6–8', '(1/(d+1))³ — almost the same shape', '(1/(d+1))⁵ — champion'],
  'f1_note': 'rank 30 at (1/(d+1))⁵:\n3.5·10⁻⁸ (rank 1: 0.031)',
  'f1_foot': 'Computed from the formula, not measured. Shifting the numbering d → d+1 is not a change of exponent: (1/d)² and (1/(d+1))³\n'
             'have nearly the same shape (rank 2 weighs 0.25 and 0.30 of rank 1), while (1/(d+1))⁵ is steeper (0.13).',
  'f2_title': 'Three ways to apply the weight',
  'f2_tl': 'Ways 1 and 2 by exponent z', 'f2_tr': 'Way 3: peak at depth, z = 2',
  'f2_x': 'exponent z', 'f2_y': 'acc@1, %',
  'f2_leg': ['1: one matrix, weight in the matrix only', '1: one matrix, weight in the query too',
             '2: rank matrices, sum of votes', 'part 6 grid, numbering d+1',
             '1: weight in the query too — training 10–19', '2: sum — training 10–19'],
  'f2_full': 'training 10–19:\n{v} (way 2: {r})',
  'f2_xr': 'peak steepness s', 'f2_ref': 'way 2, z = 2',
  'f2_foot': 'Real data: solid lines and bars — chunk 2, tasks of one half on matrices of the other; dotted lines and the black dot — training\n'
             'on chunks 10–19, test on chunk 2. {n} tasks, ranks 1–15, L2 only. Peak: the word at distance d votes with the sum of ranks k weighted (1/(1+|k−d|))^s.',
  'f3_title': 'Sum and product: the weight as a multiplier or an exponent',
  'f3_tl': 'New measurement: strict product of rows', 'f3_tr': 'Archive: rank weight on top of the champion G recursion',
  'f3_x': 'exponent z', 'f3_y': 'acc@1, %',
  'f3_leg': ['weight as an exponent', 'weight as a multiplier of the row', 'sum of votes (for comparison)'],
  'f3_foot': 'Left — chunk 2, {n} tasks; product with an additive 10⁻¹⁰⁰, almost a strict intersection. In logarithms a multiplier adds\n'
             'the same constant to every candidate and changes nothing. Right — my July 2026 report (leak, chunk 1, 284 tasks): decay already comes from the recursion.',
  'f4_title': 'Zipf where argmax is taken, linear weights where cosine is computed',
  'f4_groups': ['continuation bag\n(argmax)', 'window selection bag\n(cosine)', 'cloud union\n(cosine)'],
  'f4_leg': ['Zipf weight', 'linear / binary weight'],
  'f4_y': 'acc@1, %',
  'f4_foot': 'Archive, my July 2026 reports, leak, chunk 1: first two pairs — 284 tasks; third — 344 tasks, vocabulary v2, a binary bag\n'
             'against a (1/(pos+1))⁵ bag. '
             'A steep weight shrinks the vector to the two or three nearest words, and cosine loses its meaning.',
 },
}


def fmt(x, lang):
    s = f'{x:.2f}'
    return s.replace('.', ',') if lang == 'ru' else s


def load():
    w = json.load(open(ROOT / 'data/part08/zipf_ways_chunk2.json', encoding='utf-8'))
    g = json.load(open(ROOT / 'data/part06/boundary_rules_zgrid_chunk2.json', encoding='utf-8'))
    f = json.load(open(ROOT / 'data/part08/zipf_ways_train10-19.json', encoding='utf-8'))
    return w, g, f


def get(res, name):
    return res[name]['acc1']


def fig1(lang, out):
    t = T[lang]; d = np.arange(1, 31)
    fig, ax = plt.subplots(figsize=(11, 6)); fig.subplots_adjust(bottom=0.22, top=0.88)
    for y, c, lab in [((1 / d) ** 2, BLUE, t['f1_leg'][0]), ((1 / (d + 1)) ** 3, AQUA, t['f1_leg'][1]),
                      ((1 / (d + 1)) ** 5, ORANGE, t['f1_leg'][2])]:
        ax.semilogy(d, y, 'o-', color=c, ms=3.5, lw=1.8, label=lab)
    ax.annotate(t['f1_note'], xy=(30, (1 / 31) ** 5), xytext=(19, 3e-6), fontsize=10, color=INK2,
                arrowprops=dict(arrowstyle='->', color=MUTED))
    ax.set_xlabel(t['f1_x']); ax.set_ylabel(t['f1_y']); ax.grid(True, color=GRID, lw=0.6)
    ax.legend(frameon=False, loc='upper right')
    fig.suptitle(t['f1_title'], fontsize=15, fontweight='bold', x=0.03, ha='left')
    fig.text(0.03, 0.03, t['f1_foot'], fontsize=9, color=INK2)
    fig.savefig(out / 'p8_fig01_weights.png', dpi=150); plt.close(fig)


def fig2(lang, out, w, g, f):
    t = T[lang]; r = w['results']; n = w['meta']['tasks']
    zs = [0, 0.5, 1, 2, 3, 5]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6.4), gridspec_kw={'width_ratios': [1.6, 1]})
    fig.subplots_adjust(bottom=0.24, top=0.86, wspace=0.25)
    for key, c, lab in [('way1_matrix_only', MUTED, t['f2_leg'][0]), ('way1_matrix_query', VIOLET, t['f2_leg'][1]),
                        ('way2_sum', BLUE, t['f2_leg'][2])]:
        a1.plot(range(len(zs)), [get(r, f'{key} z={z:g}') for z in zs], 'o-', color=c, lw=2, label=lab)
    gz = {x['z']: x['acc1'] for x in g['results'] if x['rule'] == 'sent4' and x['offset'] == 1.0}
    a1.plot(range(len(zs)), [gz[float(z)] for z in zs], 's--', color=AQUA, lw=1.4, ms=5, label=t['f2_leg'][3])
    rf = f['results']
    a1.plot(range(len(zs)), [get(rf, f'way1_matrix_query z={z:g}') for z in zs], 'D:', color=VIOLET, lw=1.6, ms=4, label=t['f2_leg'][4])
    a1.plot(range(len(zs)), [get(rf, f'way2_sum z={z:g}') for z in zs], 'D:', color=BLUE, lw=1.6, ms=4, label=t['f2_leg'][5])
    a1.set_xticks(range(len(zs))); a1.set_xticklabels([fmt(z, lang).rstrip('0').rstrip(',.') if z % 1 else str(z) for z in zs])
    a1.set_xlabel(t['f2_x']); a1.set_ylabel(t['f2_y']); a1.set_title(t['f2_tl'], fontsize=12, loc='left')
    a1.grid(True, color=GRID, lw=0.6); a1.legend(frameon=False, fontsize=9, loc='lower left'); a1.set_ylim(0, 23)
    ss = [1, 2, 3, 5]
    vals = [get(r, f'way3_peak s={s} z=2') for s in ss]
    a2.bar(range(len(ss)), vals, color=ORANGE, width=0.6)
    for i, v in enumerate(vals):
        a2.text(i, v + 0.2, fmt(v, lang), ha='center', fontsize=9.5)
    ref = get(r, 'way2_sum z=2'); rf = f['results']
    a2.scatter([2.25], [get(rf, 'way3_peak s=3 z=2')], color=INK, zorder=5, s=30)
    a2.text(2.38, get(rf, 'way3_peak s=3 z=2') + 0.3, t['f2_full'].format(v=fmt(get(rf, 'way3_peak s=3 z=2'), lang), r=fmt(get(rf, 'way2_sum z=2'), lang)), fontsize=8.5, color=INK)
    a2.axhline(ref, color=BLUE, lw=1.6, ls='--'); a2.text(-0.3, ref + 1.1, t['f2_ref'], color=BLUE, fontsize=9.5, ha='left')
    a2.set_xticks(range(len(ss))); a2.set_xticklabels([str(s) for s in ss]); a2.set_ylim(0, 23)
    a2.set_xlabel(t['f2_xr']); a2.set_title(t['f2_tr'], fontsize=12, loc='left'); a2.grid(True, axis='y', color=GRID, lw=0.6)
    fig.suptitle(t['f2_title'], fontsize=15, fontweight='bold', x=0.03, ha='left')
    fig.text(0.03, 0.03, t['f2_foot'].format(n=n), fontsize=9, color=INK2)
    fig.savefig(out / 'p8_fig02_three_ways.png', dpi=150); plt.close(fig)


def fig3(lang, out, w):
    t = T[lang]; r = w['results']; n = w['meta']['tasks']
    zs = [0, 0.5, 1, 2, 3, 5]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6.4)); fig.subplots_adjust(bottom=0.24, top=0.86, wspace=0.22)
    a1.plot(zs, [get(r, f'way2_prod_strict z={z:g}') for z in zs], 'o-', color=ORANGE, lw=2, label=t['f3_leg'][0])
    sc = [(0, get(r, 'way2_prod_strict z=0'))] + [(z, get(r, f'way2_prod_scalar z={z}')) for z in (2, 5)]
    a1.plot([x for x, _ in sc], [y for _, y in sc], 's--', color=MUTED, lw=1.6, label=t['f3_leg'][1])
    a1.plot(zs, [get(r, f'way2_sum z={z:g}') for z in zs], 'o:', color=BLUE, lw=1.4, label=t['f3_leg'][2])
    a1.set_xlabel(t['f3_x']); a1.set_ylabel(t['f3_y']); a1.set_title(t['f3_tl'], fontsize=12, loc='left')
    a1.grid(True, color=GRID, lw=0.6); a1.legend(frameon=False, fontsize=9.5, loc='lower right'); a1.set_ylim(10, 21.5)
    a2.plot([x for x, _ in ARCH_RANKZP], [y for _, y in ARCH_RANKZP], 'o-', color=VIOLET, lw=2)
    for x, y in ARCH_RANKZP:
        a2.text(x + 0.08, y + 0.6, fmt(y, lang), fontsize=9.5, color=INK2)
    a2.set_xlabel(t['f3_x']); a2.set_title(t['f3_tr'], fontsize=12, loc='left'); a2.grid(True, color=GRID, lw=0.6)
    a2.set_ylim(15, 46)
    fig.suptitle(t['f3_title'], fontsize=15, fontweight='bold', x=0.03, ha='left')
    fig.text(0.03, 0.03, t['f3_foot'].format(n=n), fontsize=9, color=INK2)
    fig.savefig(out / 'p8_fig03_sum_product.png', dpi=150); plt.close(fig)


def fig4(lang, out):
    t = T[lang]
    fig, ax = plt.subplots(figsize=(11, 6)); fig.subplots_adjust(bottom=0.22, top=0.88)
    x = np.arange(3); bw = 0.36
    zipf = [p[0] for p in ARCH_RULE]; lin = [p[1] for p in ARCH_RULE]
    b1 = ax.bar(x - bw / 2, zipf, bw, color=ORANGE, label=t['f4_leg'][0])
    b2 = ax.bar(x + bw / 2, lin, bw, color=BLUE, label=t['f4_leg'][1])
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, fmt(b.get_height(), lang), ha='center', fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(t['f4_groups']); ax.set_ylabel(t['f4_y'])
    ax.grid(True, axis='y', color=GRID, lw=0.6); ax.legend(frameon=False); ax.set_ylim(0, 60)
    fig.suptitle(t['f4_title'], fontsize=15, fontweight='bold', x=0.03, ha='left')
    fig.text(0.03, 0.03, t['f4_foot'], fontsize=9, color=INK2)
    fig.savefig(out / 'p8_fig04_rule.png', dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'docs' / 'figures'))
    ap.add_argument('--lang', nargs='+', default=['ru', 'en'])
    a = ap.parse_args()
    w, g, f = load()
    for lang in a.lang:
        out = Path(a.out) / lang; out.mkdir(parents=True, exist_ok=True)
        fig1(lang, out); fig2(lang, out, w, g, f); fig3(lang, out, w); fig4(lang, out)
        print('готово:', out)


if __name__ == '__main__':
    main()
