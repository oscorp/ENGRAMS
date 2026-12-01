# -*- coding: utf-8 -*-
"""
make_part06_figures.py — рисунки части 6 («Отрезки и пары»).

Запуск из корня репозитория:
    python docs/figures/make_part06_figures.py [--out docs/figures] [--lang ru en]

Рис. 1 — какие пары на расстоянии 1–3 возникают при трёх правилах границ. Пары
         считает функция pair_positions из scripts/part06/segments.py; сами два
         предложения — пример (леммы записаны вручную).
Рис. 2 — длина отрезков и доля пар, доживающих до ранга R: настоящие данные
         фрагмента 2 (data/part06/count_pairs_chunk2.json, пересчитывается
         scripts/part06/count_pairs.py).
Рис. 3 — точность предсказания при разных правилах в зависимости от веса ранга:
         настоящие данные фрагмента 2 (data/part06/boundary_rules_zgrid_chunk2.json,
         пересчитывается scripts/part06/boundary_rules_quality.py).
Нужны numpy и matplotlib.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Arc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'part06'))
from segments import sep_cumsum, pair_positions  # noqa: E402

SURF = '#fcfcfb'; INK = '#0b0b0b'; INK2 = '#52514e'; MUTED = '#9a9893'
GRID = '#e6e5e1'; BLUE = '#2a78d6'; ORANGE = '#eb6834'; AQUA = '#1baf7a'
BLUE_L = '#cfe0f6'; ORANGE_L = '#fad6c6'; AQUA_L = '#c9eedf'; GREY_L = '#ecebe8'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.facecolor': SURF, 'figure.facecolor': SURF,
    'savefig.facecolor': SURF, 'axes.spines.top': False, 'axes.spines.right': False,
})

# пример: «Она шла по улице, а он стоял у окна. Был вечер.» — леммы
LEMMAS = {'ru': ['она', 'идти', 'по', 'улица', ',', 'а', 'он', 'стоять', 'у', 'окно', '.', 'быть', 'вечер', '.'],
          'en': ['она', 'идти', 'по', 'улица', ',', 'а', 'он', 'стоять', 'у', 'окно', '.', 'быть', 'вечер', '.']}
SEP_ALL = {',', '.'}
SEP_SENT = {'.'}

T = {
 'ru': {
  'f1_title': 'Какие пары попадают в счёт: расстояния 1–3',
  'f1_src': 'Она шла по улице, а он стоял у окна. Был вечер.',
  'f1_rows': ['сквозной поток\n(без границ)', 'граница — конец\nпредложения', 'граница — каждый\nзнак (шарнир)'],
  'f1_note': '{n} пар', 'f1_cross_s': 'пары через точку', 'f1_cross_c': 'пары через запятую', 'f1_ok': 'пары внутри отрезка',
  'f1_foot': 'Пары посчитаны функцией pair_positions (режим hinge) на этом примере; леммы записаны вручную.\n'
             'Шарнир: знак — последний токен одного отрезка и первый следующего, у него есть пары с обеих сторон,\n'
             'но пары «слово до знака — слово после знака» не возникает.',
  'f2_title_l': 'Длина отрезка', 'f2_title_r': 'Сколько пар доживает до ранга R',
  'f2_xl': 'длина отрезка, токенов', 'f2_yl': 'доля отрезков, %',
  'f2_xr': 'ранг R (расстояние между словами)', 'f2_yr': 'пар на ранге R, % от ранга 1',
  'f2_leg': ['граница — каждый знак (16)', 'граница — конец предложения (4)'],
  'f2_med': 'медиана {m:g}',
  'f2_foot': 'Настоящие данные: фрагмент 2 корпуса v3, {t} токенов, режим hinge, функция pair_positions.\n'
             'Ранги чемпиона — 1–15: при границе на каждом знаке на ранге 15 остаётся {a} % пар, при границе предложения — {b} %.',
  'f3_title': 'Предсказание при трёх правилах и разном весе ранга',
  'f3_panels': ['вес (1/d)^z', 'вес (1/(d+1))^z'],
  'f3_x': 'показатель z', 'f3_y': 'acc@1, %',
  'f3_leg': ['без границ', 'конец предложения', 'каждый знак (16)'],
  'f3_plateau': 'плато',
  'f3_foot': 'Настоящие данные: фрагмент 2, задачи одной половины на матрицах другой половины, {n} задач; ранги 1–15, rank_sum,\n'
             'режим hinge. При пологом весе границы помогают; при крутом решает первый ранг, а его пары одинаковы при любом правиле.',
 },
 'en': {
  'f1_title': 'Which pairs are counted: distances 1–3',
  'f1_src': 'Она шла по улице, а он стоял у окна. Был вечер.  ("She walked down the street, and he stood by the window. It was evening.")',
  'f1_rows': ['through-stream\n(no boundaries)', 'boundary = end\nof sentence', 'boundary = every\nmark (hinge)'],
  'f1_note': '{n} pairs', 'f1_cross_s': 'pairs across the full stop', 'f1_cross_c': 'pairs across the comma', 'f1_ok': 'pairs inside a segment',
  'f1_foot': 'Pairs computed by pair_positions (hinge mode) on this example; lemmas written by hand.\n'
             'Hinge: the mark is the last token of one segment and the first of the next, so it has pairs on both sides,\n'
             'but no "word before the mark — word after the mark" pair appears.',
  'f2_title_l': 'Segment length', 'f2_title_r': 'How many pairs survive to rank R',
  'f2_xl': 'segment length, tokens', 'f2_yl': 'share of segments, %',
  'f2_xr': 'rank R (distance between words)', 'f2_yr': 'pairs at rank R, % of rank 1',
  'f2_leg': ['boundary = every mark (16)', 'boundary = end of sentence (4)'],
  'f2_med': 'median {m:g}',
  'f2_foot': 'Real data: chunk 2 of the v3 corpus, {t} tokens, hinge mode, function pair_positions.\n'
             'The champion uses ranks 1–15: with a boundary at every mark {a}% of pairs remain at rank 15, with sentence boundaries {b}%.',
  'f3_title': 'Prediction under three rules and different rank weights',
  'f3_panels': ['weight (1/d)^z', 'weight (1/(d+1))^z'],
  'f3_x': 'exponent z', 'f3_y': 'acc@1, %',
  'f3_leg': ['no boundaries', 'end of sentence', 'every mark (16)'],
  'f3_plateau': 'plateau',
  'f3_foot': 'Real data: chunk 2, tasks of one half on matrices of the other half, {n} tasks; ranks 1–15, rank_sum, hinge mode.\n'
             'With a flat weight boundaries help; with a steep one rank 1 decides, and its pairs are the same under any rule.',
 },
}


def fmt(x, lang):
    s = f'{x:,.1f}' if isinstance(x, float) else f'{x:,}'
    return s.replace(',', ' ').replace('.', ',') if lang == 'ru' else s


def fig1(lang, out):
    t = T[lang]; lem = LEMMAS[lang]; n = len(lem)
    rules = [set(), SEP_SENT, SEP_ALL]
    fig, ax = plt.subplots(figsize=(13, 8.2))
    ax.set_xlim(-3.3, n + 0.2); ax.set_ylim(-0.6, 9.0); ax.axis('off')
    fig.suptitle(t['f1_title'], fontsize=15, fontweight='bold', x=0.03, ha='left', y=0.97)
    ax.text(-3.2, 8.6, t['f1_src'], fontsize=10.5, color=INK2, style='italic')
    ids = np.arange(n)
    comma = lem.index(','); stops = [i for i, w in enumerate(lem) if w == '.']
    for r, S in enumerate(rules):
        y0 = 6.4 - r * 3.0
        sep = {i for i, w in enumerate(lem) if w in S}
        cs, _ = sep_cumsum(ids, sep)
        npairs = 0
        for d in (1, 2, 3):
            for p in pair_positions(cs, d, 'hinge'):
                q = p + d; npairs += 1
                cross_s = any(p < s < q for s in stops); cross_c = p < comma < q
                col = ORANGE if cross_s else (BLUE if cross_c else AQUA)
                ax.add_patch(Arc(((p + q) / 2, y0 + 0.42), d, 0.55 * d, theta1=0, theta2=180,
                                 color=col, lw=1.3, alpha=0.9))
        for i, w in enumerate(lem):
            fc = GREY_L if w in (',', '.') else SURF
            ec = INK if i in sep else MUTED
            ax.add_patch(FancyBboxPatch((i - 0.42, y0 - 0.2), 0.84, 0.6, boxstyle='round,pad=0.02',
                                        fc=fc, ec=ec, lw=1.8 if i in sep else 0.8))
            ax.text(i, y0 + 0.1, w, ha='center', va='center', fontsize=9.5)
        ax.text(-3.2, y0 + 0.4, t['f1_rows'][r], fontsize=10, va='center', fontweight='bold')
        ax.text(-3.2, y0 - 0.45, t['f1_note'].format(n=npairs), fontsize=9, color=INK2)
    for col, lab, x in [(AQUA, t['f1_ok'], 0.0), (BLUE, t['f1_cross_c'], 4.4), (ORANGE, t['f1_cross_s'], 9.0)]:
        ax.plot([x, x + 0.5], [-0.35, -0.35], color=col, lw=3)
        ax.text(x + 0.65, -0.35, lab, va='center', fontsize=9.5, color=INK2)
    fig.text(0.03, 0.015, t['f1_foot'], fontsize=8.6, color=INK2, va='bottom')
    fig.subplots_adjust(left=0.02, right=0.99, top=0.92, bottom=0.12)
    fig.savefig(out / f'p6_fig01_pairs.png', dpi=150); plt.close(fig)


def fig2(lang, out):
    t = T[lang]
    d = json.load(open(ROOT / 'data/part06/count_pairs_chunk2.json', encoding='utf-8'))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4))
    cols = {'all16': BLUE, 'sent4': ORANGE}
    for k, lab in zip(['all16', 'sent4'], t['f2_leg']):
        r = d['rules'][k]
        h = np.array(r['len_hist_1_100_plus'][:60], float); h = 100 * h / sum(r['len_hist_1_100_plus'])
        a1.plot(np.arange(1, 61), h, color=cols[k], lw=2, label=lab)
        a1.axvline(r['len_median'], color=cols[k], ls=':', lw=1.2)
        a1.text(r['len_median'] + 0.8, h.max() * (0.95 if k == 'all16' else 0.45), t['f2_med'].format(m=r['len_median']),
                color=cols[k], fontsize=9.5)
        s = 100 * np.array(r['pairs']['hinge']['survival'])
        R = np.arange(1, len(s) + 1)
        a2.plot(R, s, color=cols[k], lw=2.2, marker='o', ms=3, label=lab)
        a2.annotate(f"{fmt(round(float(s[14]), 1), lang)} %", (15, s[14]), textcoords='offset points',
                    xytext=(8, 6), color=cols[k], fontsize=10, fontweight='bold')
    a2.axvspan(1, 15, color=GREY_L, alpha=0.6, lw=0)
    a1.set_xlabel(t['f2_xl']); a1.set_ylabel(t['f2_yl']); a1.set_title(t['f2_title_l'], loc='left', fontweight='bold')
    a2.set_xlabel(t['f2_xr']); a2.set_ylabel(t['f2_yr']); a2.set_title(t['f2_title_r'], loc='left', fontweight='bold')
    a1.legend(frameon=False, fontsize=9.5); a2.legend(frameon=False, fontsize=9.5)
    for a in (a1, a2):
        a.grid(color=GRID, lw=0.6)
    s16 = 100 * d['rules']['all16']['pairs']['hinge']['survival'][14]
    s4 = 100 * d['rules']['sent4']['pairs']['hinge']['survival'][14]
    fig.text(0.03, 0.015, t['f2_foot'].format(t=fmt(d['meta']['tokens'], lang), a=fmt(round(s16, 1), lang),
                                              b=fmt(round(s4, 1), lang)), fontsize=8.8, color=INK2, va='bottom')
    fig.subplots_adjust(left=0.06, right=0.98, top=0.9, bottom=0.2, wspace=0.22)
    fig.savefig(out / 'p6_fig02_lengths.png', dpi=150); plt.close(fig)


def fig3(lang, out):
    t = T[lang]
    d = json.load(open(ROOT / 'data/part06/boundary_rules_zgrid_chunk2.json', encoding='utf-8'))
    res = d['results']
    zs = sorted({r['z'] for r in res})
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    fig.suptitle(t['f3_title'], fontsize=15, fontweight='bold', x=0.03, ha='left')
    keys = [('none', BLUE, 'o'), ('sent4', ORANGE, 's'), ('all16', AQUA, '^')]
    for ax, off, title in zip(axs, (0.0, 1.0), t['f3_panels']):
        for (k, c, m), lab in zip(keys, t['f3_leg']):
            y = [next(r['acc1'] for r in res if r['rule'] == k and r['z'] == z and r['offset'] == off) for z in zs]
            ax.plot(range(len(zs)), y, color=c, marker=m, lw=2, label=lab)
        ax.set_xticks(range(len(zs))); ax.set_xticklabels([fmt(z, lang).rstrip('0').rstrip(',.') if z % 1 else str(int(z)) for z in zs])
        ax.set_title(title, loc='left', fontweight='bold'); ax.set_xlabel(t['f3_x']); ax.grid(color=GRID, lw=0.6)
        p0 = zs.index(2.0 if off == 0 else 3.0)
        ax.axvspan(p0 - 0.2, len(zs) - 0.8, color=GREY_L, alpha=0.6, lw=0)
        ax.text(p0, 10.6, t['f3_plateau'], color=INK2, fontsize=10)
    axs[0].set_ylabel(t['f3_y']); axs[0].legend(frameon=False, fontsize=10, loc='lower right')
    axs[0].set_ylim(10, 21.5)
    fig.text(0.03, 0.015, t['f3_foot'].format(n=fmt(d['meta']['tasks_used'], lang)), fontsize=8.8, color=INK2, va='bottom')
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.2, wspace=0.08)
    fig.savefig(out / 'p6_fig03_weights.png', dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'docs' / 'figures'))
    ap.add_argument('--lang', nargs='+', default=['ru', 'en'])
    a = ap.parse_args()
    for lang in a.lang:
        out = Path(a.out) / lang; out.mkdir(parents=True, exist_ok=True)
        fig1(lang, out); fig2(lang, out); fig3(lang, out)
        print('→', out)


if __name__ == '__main__':
    main()
