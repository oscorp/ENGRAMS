# -*- coding: utf-8 -*-
"""
make_part09_figures.py — рисунки части 9 («Нормировка и PMI»).

Запуск из корня репозитория:
    python docs/figures/make_part09_figures.py [--out docs/figures] [--lang ru en]

Рис. 1 — схема на числовом примере 3×3 (расчёт, не замер): счётчики → деление строк (TF) → деление столбцов → e^PMI.
Рис. 2 — произведение и сумма строк при разных нормировках, gen и leak (data/part09/norm_pmi_chunk2.json,
         norm_pmi_chunk2_leak.json; scripts/part09/norm_pmi.py). Если есть итоги полного масштаба
         (norm_pmi_train10-19.json, norm_pmi_train10-19_leak.json), они рисуются точками.
Рис. 3 — степень α у деления столбцов: α = 0 — без деления у кандидата, α = 1 — PMI (те же файлы).
Рис. 4 — доля пар с PMI > 0 по рангам (фрагмент 2) и доля задач с непустым пересечением строк до и после PPMI.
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

M = np.array([[3, 1, 0], [0, 2, 2], [1, 1, 4]], float)   # числовой пример 3×3
NORMS_BAR = ['raw', 'l2r', 'l1c', 'l1c_l2r', 'pmi', 'ppmi']

T = {
 'ru': {
  'f1_title': 'Два деления подряд дают e^PMI',
  'f1_panels': ['счётчики M', 'делим строки на их суммы R\n(доля, TF)', 'делим столбцы на суммы C и умножаем на N\n(линейный IDF) — это и есть e^PMI = M·N / (R·C)'],
  'f1_note': 'клетка (0,1): 1/4 = 0,25 → 0,25·14/4 = 0,875\nпара встречается реже, чем при независимости (PMI = −0,134)',
  'f1_foot': 'Расчёт, не замер. Сумма строк R = (4, 4, 6), сумма столбцов C = (4, 4, 6), всего N = 14. Нули остаются нулями: разреженность не меняется.\n'
             'Единица в итоге — «как при независимости», больше единицы — чаще, меньше — реже.',
  'f2_title': 'Деление у кандидата: узнавание растёт, обобщение падает',
  'f2_tl': 'Произведение строк', 'f2_tr': 'Сумма голосов',
  'f2_lab': {'raw': 'сырые', 'l2r': 'строки L2', 'l1c': 'столбцы L1', 'l1c_l2r': 'столбцы L1\n→ строки L2', 'pmi': 'e^PMI', 'ppmi': 'PPMI'},
  'f2_leg': ['gen (половины фрагмента 2)', 'leak (окно задачи в обучении)', 'обучение 10–19 (gen слева, leak справа)'],
  'f2_y': 'acc@1, %',
  'f2_foot': 'Настоящие данные: столбцы — фрагмент 2, ромбы — обучение на фрагментах 10–19; {n} задач, ранги 1–15, вес (1/d)², правило нарезки части 6. Gen — задачи одной половины на матрицах другой;\n'
             'leak — матрицы по всему фрагменту. В произведении деление строк сокращается: «сырые» и «строки L2» совпадают, «столбцы» и «e^PMI» — тоже.',
  'f3_title': 'Между строками и PMI: делим столбец на C^α',
  'f3_x': 'α (0 — без деления у кандидата, 1 — PMI)', 'f3_y': 'acc@1, %',
  'f3_leg': ['произведение, leak', 'произведение, gen', 'сумма, gen', 'точки: обучение 10–19'],
  'f3_foot': 'Настоящие данные: сплошные линии — фрагмент 2, точечные — обучение на фрагментах 10–19; {n} задач, z = 2.\nСтолбцы делятся на C^α, потом строки — на длину (L2).\n'
             'На фрагменте 2 на gen выигрыша нет ни при каком α; на полном масштабе α = 0,5 в произведении даёт\n18,72 % против 16,74 %, а полное деление (PMI) проигрывает.',
  'f4_title': 'Почему не отрезаем пары «реже случайного»',
  'f4_tl': 'Доля пар с PMI > 0 по рангам', 'f4_tr': 'Задачи, где у всех строк контекста есть общий кандидат',
  'f4_x': 'ранг d', 'f4_y': '%', 'f4_leg': ['фрагмент 2', 'весь корпус: R01, R02, R08, R15 (повтор в части 10)', 'прежние числа отчёта (ошибка, обнаружена в части 10)'],
  'f4_groups': ['gen', 'leak'], 'f4_bleg': ['все пары', 'только PMI > 0 (PPMI)'],
  'f4_foot': 'Слева: фрагмент 2 и четыре матрицы всего корпуса (настоящие данные; серым — прежние числа моего отчёта августа 2026, ошибку я обнаружил позже, в части 10).\n'
             'Справа: те же {n} задач, ранги 1–15. Отсечка убирает из каждой строки 7–23 % связей, а произведению нужен кандидат, общий для всех строк.',
 },
 'en': {
  'f1_title': 'Two divisions in a row give e^PMI',
  'f1_panels': ['counts M', 'divide rows by their sums R\n(share, TF)', 'divide columns by sums C and multiply by N\n(linear IDF) — this is e^PMI = M·N / (R·C)'],
  'f1_note': 'cell (0,1): 1/4 = 0.25 → 0.25·14/4 = 0.875\nthe pair occurs less often than under independence (PMI = −0.134)',
  'f1_foot': 'Computed, not measured. Row sums R = (4, 4, 6), column sums C = (4, 4, 6), total N = 14. Zeros stay zeros: sparsity does not change.\n'
             'One in the result means "as under independence", above one — more often, below — less often.',
  'f2_title': 'Dividing at the candidate: recall rises, generalisation falls',
  'f2_tl': 'Product of rows', 'f2_tr': 'Sum of votes',
  'f2_lab': {'raw': 'raw', 'l2r': 'rows L2', 'l1c': 'columns L1', 'l1c_l2r': 'columns L1\n→ rows L2', 'pmi': 'e^PMI', 'ppmi': 'PPMI'},
  'f2_leg': ['gen (halves of chunk 2)', 'leak (task window in training)', 'training 10–19 (gen left, leak right)'],
  'f2_y': 'acc@1, %',
  'f2_foot': 'Real data: bars — chunk 2, diamonds — training on chunks 10–19; {n} tasks, ranks 1–15, weight (1/d)², segmentation rule of part 6. Gen — tasks of one half on matrices of the other;\n'
             'leak — matrices over the whole chunk. In the product, row division cancels: "raw" equals "rows L2", and "columns" equals "e^PMI".',
  'f3_title': 'Between rows and PMI: divide a column by C^α',
  'f3_x': 'α (0 — no division at the candidate, 1 — PMI)', 'f3_y': 'acc@1, %',
  'f3_leg': ['product, leak', 'product, gen', 'sum, gen', 'dotted: training 10–19'],
  'f3_foot': 'Real data: solid lines — chunk 2, dotted — training on chunks 10–19; {n} tasks, z = 2.\nColumns divided by C^α, then rows by their length (L2).\n'
             'On chunk 2 no α wins on gen; at full scale α = 0.5 in the product gives\n18.72% against 16.74%, while full division (PMI) loses.',
  'f4_title': 'Why we do not cut pairs "rarer than chance"',
  'f4_tl': 'Share of pairs with PMI > 0 by rank', 'f4_tr': 'Tasks where all context rows share a candidate',
  'f4_x': 'rank d', 'f4_y': '%', 'f4_leg': ['chunk 2', 'whole corpus: R01, R02, R08, R15 (repeat in part 10)', 'earlier report numbers (error, found in part 10)'],
  'f4_groups': ['gen', 'leak'], 'f4_bleg': ['all pairs', 'only PMI > 0 (PPMI)'],
  'f4_foot': 'Left: chunk 2 and four whole-corpus matrices (real data; grey — earlier numbers of my August 2026 report, I found the error later, in part 10).\n'
             'Right: the same {n} tasks, ranks 1–15. The cut removes 7–23% of links from every row, and the product needs a candidate shared by all rows.',
 },
}


def fmt(x, lang, nd=2):
    s = f'{x:.{nd}f}'
    return s.replace('.', ',') if lang == 'ru' else s


def load(name):
    p = ROOT / 'data/part09' / name
    return json.load(open(p, encoding='utf-8')) if p.exists() else None


def acc(js, name):
    return js['results'][name]['acc1']


def fig1(lang, out):
    t = T[lang]
    R = M.sum(1); C = M.sum(0); N = M.sum()
    tf = M / R[:, None]; col = tf / C[None, :] * N
    mats = [M, tf, col]
    fig, axs = plt.subplots(1, 3, figsize=(13, 5.4)); fig.subplots_adjust(bottom=0.28, top=0.80, wspace=0.45)
    for k, (ax, X) in enumerate(zip(axs, mats)):
        ax.imshow(np.where(X > 0, 1, 0), cmap=matplotlib.colors.ListedColormap(['#ffffff', '#e9f1fb']), vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                v = X[i, j]
                s = '0' if v == 0 else (f'{v:.0f}' if k == 0 else fmt(v, lang, 3).rstrip('0').rstrip(',.'))
                hl = (i, j) == (0, 1)
                ax.text(j, i, s, ha='center', va='center', fontsize=13, color=ORANGE if hl else INK,
                        fontweight='bold' if hl else 'normal')
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(GRID)
        ax.set_title(t['f1_panels'][k], fontsize=11, loc='center')
        if k < 2:
            ax.annotate('', xy=(1.32, 0.5), xytext=(1.06, 0.5), xycoords='axes fraction',
                        arrowprops=dict(arrowstyle='->', color=MUTED, lw=1.5))
    fig.text(0.50, 0.15, t['f1_note'], fontsize=10.5, color=ORANGE)
    fig.suptitle(t['f1_title'], fontsize=15, fontweight='bold', x=0.03, ha='left')
    fig.text(0.03, 0.03, t['f1_foot'], fontsize=9, color=INK2)
    fig.savefig(out / 'p9_fig01_scheme.png', dpi=150); plt.close(fig)


def fig2(lang, out, g, l, fg, fl):
    t = T[lang]; n = g['meta']['tasks']
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.6)); fig.subplots_adjust(bottom=0.27, top=0.86, wspace=0.18)
    x = np.arange(len(NORMS_BAR)); bw = 0.38
    for ax, cons, title in ((axs[0], 'prod', t['f2_tl']), (axs[1], 'sum', t['f2_tr'])):
        vg = [acc(g, f'{nm} {cons} z=2') for nm in NORMS_BAR]
        vl = [acc(l, f'{nm} {cons} z=2') for nm in NORMS_BAR]
        b1 = ax.bar(x - bw / 2, vg, bw, color=BLUE, label=t['f2_leg'][0])
        b2 = ax.bar(x + bw / 2, vl, bw, color=ORANGE, label=t['f2_leg'][1])
        tops = {}
        for js, dx in ((fg, -bw / 2), (fl, bw / 2)):
            if js is not None:
                for i, nm in enumerate(NORMS_BAR):
                    tops[(i, dx)] = acc(js, f'{nm} {cons} z=2')
        for bars, dx in ((b1, -bw / 2), (b2, bw / 2)):
            for i, b in enumerate(bars):
                y = max(b.get_height(), tops.get((i, dx), 0))
                ax.text(b.get_x() + b.get_width() / 2, y + 1.2, fmt(b.get_height(), lang, 1), ha='center', fontsize=8.5)
        shown = False
        for js, dx in ((fg, -bw / 2), (fl, bw / 2)):
            if js is None:
                continue
            ax.scatter(x + dx, [acc(js, f'{nm} {cons} z=2') for nm in NORMS_BAR], marker='D', s=26, color=INK, zorder=5,
                       label=None if shown else t['f2_leg'][2])
            shown = True
        ax.set_xticks(x); ax.set_xticklabels([t['f2_lab'][nm] for nm in NORMS_BAR], fontsize=9.5)
        ax.set_title(title, fontsize=12, loc='left'); ax.grid(True, axis='y', color=GRID, lw=0.6); ax.set_ylim(0, 75)
    axs[0].set_ylabel(t['f2_y']); axs[1].legend(*axs[0].get_legend_handles_labels(), frameon=False, fontsize=9.5, loc='upper right')
    fig.suptitle(t['f2_title'], fontsize=15, fontweight='bold', x=0.03, ha='left')
    fig.text(0.03, 0.03, t['f2_foot'].format(n=n), fontsize=9, color=INK2)
    fig.savefig(out / 'p9_fig02_gen_leak.png', dpi=150); plt.close(fig)


def fig3(lang, out, g, l, fg, fl):
    t = T[lang]; n = g['meta']['tasks']
    al = [0, 0.25, 0.5, 0.75, 1]
    keys = ['raw', 'a0.25_l2r', 'a0.5_l2r', 'a0.75_l2r', 'l1c_l2r']
    keys_sum = ['l2r', 'a0.25_l2r', 'a0.5_l2r', 'a0.75_l2r', 'l1c_l2r']   # при α = 0 в сумме — строки L2
    fig, ax = plt.subplots(figsize=(13, 6.6)); fig.subplots_adjust(bottom=0.26, top=0.88, right=0.74)
    vpg = [acc(g, f'{k} prod z=2') for k in keys]; vsg = [acc(g, f'{k} sum z=2') for k in keys_sum]
    for js, cons, ks, c, lab in ((l, 'prod', keys, ORANGE, t['f3_leg'][0]), (g, 'prod', keys, BLUE, t['f3_leg'][1]),
                                 (g, 'sum', keys_sum, AQUA, t['f3_leg'][2])):
        v = [acc(js, f'{k} {cons} z=2') for k in ks]
        ax.plot(al, v, 'o-', color=c, lw=2, label=lab)
        for i, (a_, y) in enumerate(zip(al, v)):
            other = vsg[i] if (js is g and cons == 'prod') else (vpg[i] if js is g else -1e9)
            dy = 1.2 if y >= other else -3.4
            ax.text(a_, y + dy, fmt(y, lang), ha='center', fontsize=9, color=c)
    first = True
    for js, cons, ks, c in ((fl, 'prod', keys, ORANGE), (fg, 'prod', keys, BLUE), (fg, 'sum', keys_sum, AQUA)):
        if js is not None:
            ax.plot(al, [acc(js, f'{k} {cons} z=2') for k in ks], 'D:', color=c, lw=1.4, ms=4,
                    label=t['f3_leg'][3] if first else None)
            first = False
    ax.set_xticks(al); ax.set_xticklabels([fmt(a_, lang).rstrip('0').rstrip(',.') if a_ % 1 else str(a_) for a_ in al])
    ax.set_xlabel(t['f3_x']); ax.set_ylabel(t['f3_y']); ax.grid(True, color=GRID, lw=0.6)
    ax.legend(frameon=False, loc='center left', bbox_to_anchor=(1.02, 0.5)); ax.set_ylim(0, 75)
    fig.suptitle(t['f3_title'], fontsize=15, fontweight='bold', x=0.03, ha='left')
    fig.text(0.03, 0.03, t['f3_foot'].format(n=n), fontsize=9, color=INK2)
    fig.savefig(out / 'p9_fig03_alpha.png', dpi=150); plt.close(fig)


def fig4(lang, out, g, l):
    t = T[lang]; n = g['meta']['tasks']
    idt = g['identities_chunk2']; ds = sorted(int(k) for k in idt)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 6.2)); fig.subplots_adjust(bottom=0.24, top=0.86, wspace=0.22)
    a1.plot(ds, [idt[str(d)]['share_pmi_pos'] for d in ds], 'o-', color=BLUE, lw=2, label=t['f4_leg'][0])
    a1.scatter([1], [81.4], color=MUTED, marker='x', zorder=4, s=36, label=t['f4_leg'][2])
    a1.fill_between([2, 5], 88, 91, color=MUTED, alpha=0.2, lw=0)
    full = ROOT / 'data/part10/restore_full_corpus.json'
    if full.exists():
        fr = json.load(open(full, encoding='utf-8'))['raw']
        a1.plot([1, 2, 8, 15], [100 * fr[k]['share_pmi_pos'] for k in ('R01', 'R02', 'R08', 'R15')], 's--', color=ORANGE,
                zorder=5, label=t['f4_leg'][1])
    a1.set_xlabel(t['f4_x']); a1.set_ylabel(t['f4_y']); a1.set_ylim(70, 100); a1.grid(True, color=GRID, lw=0.6)
    a1.set_title(t['f4_tl'], fontsize=12, loc='left'); a1.legend(frameon=False, fontsize=9.5, loc='lower right')
    x = np.arange(2); bw = 0.36
    va = [g['intersection']['raw']['nonempty_intersection_pct'], l['intersection']['raw']['nonempty_intersection_pct']]
    vp = [g['intersection']['ppmi']['nonempty_intersection_pct'], l['intersection']['ppmi']['nonempty_intersection_pct']]
    for off, v, c, lab in ((-bw / 2, va, BLUE, t['f4_bleg'][0]), (bw / 2, vp, ORANGE, t['f4_bleg'][1])):
        bars = a2.bar(x + off, v, bw, color=c, label=lab)
        for b in bars:
            a2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, fmt(b.get_height(), lang, 1), ha='center', fontsize=10)
    a2.set_xticks(x); a2.set_xticklabels(t['f4_groups']); a2.set_ylim(0, 110); a2.grid(True, axis='y', color=GRID, lw=0.6)
    a2.set_title(t['f4_tr'], fontsize=12, loc='left'); a2.legend(frameon=False, fontsize=9.5, loc='upper left')
    fig.suptitle(t['f4_title'], fontsize=15, fontweight='bold', x=0.03, ha='left')
    fig.text(0.03, 0.03, t['f4_foot'].format(n=n), fontsize=9, color=INK2)
    fig.savefig(out / 'p9_fig04_ppmi.png', dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'docs' / 'figures'))
    ap.add_argument('--lang', nargs='+', default=['ru', 'en'])
    a = ap.parse_args()
    g = load('norm_pmi_chunk2.json'); l = load('norm_pmi_chunk2_leak.json')
    fg = load('norm_pmi_train10-19.json'); fl = load('norm_pmi_train10-19_leak.json')
    for lang in a.lang:
        out = Path(a.out) / lang; out.mkdir(parents=True, exist_ok=True)
        fig1(lang, out); fig2(lang, out, g, l, fg, fl); fig3(lang, out, g, l, fg, fl); fig4(lang, out, g, l)
        print('рисунки:', out)


if __name__ == '__main__':
    main()
