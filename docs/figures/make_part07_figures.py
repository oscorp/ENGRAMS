# -*- coding: utf-8 -*-
"""
make_part07_figures.py — рисунки части 7 («Ранговые матрицы и B = Fᵀ»).

Запуск из корня репозитория:
    python docs/figures/make_part07_figures.py [--out docs/figures] [--lang ru en]

Рис. 1 — схема: одно предложение, пары на расстояниях 1–3 раскладываются по трём
         матрицам ΔF₁, ΔF₂, ΔF₃. Пары считает функция pair_positions из
         scripts/part06/segments.py; леммы примера записаны вручную.
Рис. 2 — весь корпус: число пар и число различных пар по рангам 1–60
         (data/part07/rank_matrices_full_corpus.json — отчёт моей сборки, 584 фрагмента).
Рис. 3 — B = Fᵀ: строка и столбец служебных слов в ΔF₁ (тот же отчёт) и предсказание
         назад при двух порядках «транспонировать / нормировать»
         (data/part07/rank_depth_quality_chunk2.json, scripts/part07/rank_depth_quality.py).
Рис. 4 — сколько рангов нужно: acc@1 по глубине R (тот же файл фрагмента 2).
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
GRID = '#e6e5e1'; BLUE = '#2a78d6'; ORANGE = '#eb6834'; AQUA = '#1baf7a'; VIOLET = '#7a5bd6'
BLUE_L = '#cfe0f6'; ORANGE_L = '#fad6c6'; AQUA_L = '#c9eedf'; GREY_L = '#ecebe8'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.facecolor': SURF, 'figure.facecolor': SURF,
    'savefig.facecolor': SURF, 'axes.spines.top': False, 'axes.spines.right': False,
})

# пример: «Она шла по улице, а он стоял у окна.» — леммы
LEMMAS = ['она', 'идти', 'по', 'улица', ',', 'а', 'он', 'стоять', 'у', 'окно', '.']
DCOL = {1: BLUE, 2: ORANGE, 3: AQUA}

T = {
 'ru': {
  'f1_title': 'Обучение = подсчёт: каждая пара идёт в матрицу своего расстояния',
  'f1_src': 'Она шла по улице, а он стоял у окна.',
  'f1_box': 'ΔF{s}: расстояние {d}',
  'f1_more': '… всего {n} пар',
  'f1_foot': 'Схема. Пары посчитаны функцией pair_positions (граница — конец предложения, шарнир); леммы записаны вручную.\n'
             'Строка матрицы — слово, которое стоит раньше, столбец — слово, которое стоит позже. Транспонированная матрица\n'
             'отвечает на обратный вопрос: что стоит перед словом.',
  'f2_title': 'Ранговые матрицы на всём корпусе: 60 рангов',
  'f2_x': 'ранг R (расстояние между словами)',
  'f2_yl': 'пар на ранге, млрд', 'f2_yr': 'различных пар (ненулевых клеток), млн',
  'f2_leg': ['пар', 'различных пар'],
  'f2_peak': 'максимум различных пар:\nранг {r}, {v} млн',
  'f2_champ': 'ранги чемпиона 1–15',
  'f2_foot': 'Настоящие данные: отчёт моей сборки, 584 фрагмента, {p} млрд пар, {n} млрд ненулевых клеток; граница — конец предложения,\n'
             'шарнир. Пар становится меньше с каждым рангом, а различных пар сначала больше: соседние слова связаны жёстче, чем слова через три.',
  'f3_title': 'B = Fᵀ: одна матрица, две памяти',
  'f3_tl': 'Строка и столбец слова в ΔF₁', 'f3_tr': 'Предсказание назад: порядок важен',
  'f3_leg': ['строка: кто идёт после', 'столбец: кто стоит перед'],
  'f3_yl': 'различных соседей, тыс.',
  'f3_bars': ['вперёд: F', 'назад: транспонировать\nсчётчики, потом L2', 'назад: L2, потом\nтранспонировать'],
  'f3_xr': 'acc@1, %',
  'f3_foot': 'Слева — отчёт сборки по всему корпусу (ранг 1). Справа — фрагмент 2, задачи одной половины на матрицах другой, ранги 1–15,\n'
             'вес (1/d)²; вперёд {nf} задач, назад {nb}. Строка B — это столбец F, и его норма другая: нормировать нужно после транспонирования.',
  'f4_title': 'Сколько рангов нужно',
  'f4_tl': 'Все цели', 'f4_tr': 'Только слова (без знаков)',
  'f4_x': 'сколько рангов R в запросе', 'f4_y': 'acc@1, %',
  'f4_leg': ['вперёд, без веса', 'вперёд, вес (1/d)²', 'назад (B), вес (1/d)²', 'одна плоская матрица 1–15, вес (1/d)²'],
  'f4_foot': 'Настоящие данные: фрагмент 2, задачи одной половины на матрицах другой; вперёд {nf} задач, назад {nb}. Строки нормированы только по L2\n'
             '(двойная нормировка — в частях 9–10). С весом точность выходит на плато к третьему рангу; без веса дальние ранги голосуют за частые знаки.',
 },
 'en': {
  'f1_title': 'Training = counting: every pair goes into the matrix of its distance',
  'f1_src': 'Она шла по улице, а он стоял у окна.  ("She walked down the street, and he stood by the window.")',
  'f1_box': 'ΔF{s}: distance {d}',
  'f1_more': '… {n} pairs in total',
  'f1_foot': 'Diagram. Pairs computed by pair_positions (boundary = end of sentence, hinge); lemmas written by hand.\n'
             'A matrix row is the earlier word, a column is the later word. The transposed matrix answers the opposite\n'
             'question: what stands before a word.',
  'f2_title': 'Rank matrices on the whole corpus: 60 ranks',
  'f2_x': 'rank R (distance between words)',
  'f2_yl': 'pairs at rank, bn', 'f2_yr': 'distinct pairs (non-zero cells), M',
  'f2_leg': ['pairs', 'distinct pairs'],
  'f2_peak': 'most distinct pairs:\nrank {r}, {v} M',
  'f2_champ': 'champion ranks 1–15',
  'f2_foot': 'Real data: my build report, 584 chunks, {p} bn pairs, {n} bn non-zero cells; boundary = end of sentence, hinge.\n'
             'There are fewer pairs at every rank, but distinct pairs first grow: neighbours are bound more tightly than words three apart.',
  'f3_title': 'B = Fᵀ: one matrix, two memories',
  'f3_tl': 'Row and column of a word in ΔF₁', 'f3_tr': 'Predicting backwards: the order matters',
  'f3_leg': ['row: what follows', 'column: what stands before'],
  'f3_yl': 'distinct neighbours, thousands',
  'f3_bars': ['forwards: F', 'backwards: transpose\ncounts, then L2', 'backwards: L2, then\ntranspose'],
  'f3_xr': 'acc@1, %',
  'f3_foot': 'Left — build report for the whole corpus (rank 1). Right — chunk 2, tasks of one half on matrices of the other, ranks 1–15,\n'
             'weight (1/d)²; {nf} tasks forwards, {nb} backwards. A row of B is a column of F with a different norm: normalise after transposing.',
  'f4_title': 'How many ranks are needed',
  'f4_tl': 'All targets', 'f4_tr': 'Words only (no punctuation)',
  'f4_x': 'number of ranks R in the query', 'f4_y': 'acc@1, %',
  'f4_leg': ['forwards, no weight', 'forwards, weight (1/d)²', 'backwards (B), weight (1/d)²', 'one flat matrix 1–15, weight (1/d)²'],
  'f4_foot': 'Real data: chunk 2, tasks of one half on matrices of the other; {nf} tasks forwards, {nb} backwards. Rows normalised by L2 only\n'
             '(double normalisation — parts 9–10). With a weight accuracy reaches a plateau by rank 3; without it far ranks vote for frequent marks.',
 },
}


def fmt(x, lang, nd=1):
    s = f'{x:,.{nd}f}' if isinstance(x, float) else f'{x:,}'
    return s.replace(',', ' ').replace('.', ',') if lang == 'ru' else s


def fig1(lang, out):
    t = T[lang]; lem = LEMMAS; n = len(lem)
    sep = {i for i, w in enumerate(lem) if w == '.'}
    cs, _ = sep_cumsum(np.arange(n), sep)
    fig = plt.figure(figsize=(13, 8))
    ax = fig.add_axes([0.02, 0.52, 0.96, 0.34]); ax.axis('off')
    ax.set_xlim(-0.8, n - 0.2); ax.set_ylim(-0.4, 1.4)
    fig.suptitle(t['f1_title'], fontsize=15, fontweight='bold', x=0.03, ha='left', y=0.97)
    fig.text(0.03, 0.91, t['f1_src'], fontsize=10.5, color=INK2, style='italic')
    pairs = {}
    for d in (1, 2, 3):
        pairs[d] = [(int(p), int(p) + d) for p in pair_positions(cs, d, 'hinge')]
        for p, q in pairs[d]:
            ax.add_patch(Arc(((p + q) / 2, 0.42), d, 0.55 * d, theta1=0, theta2=180, color=DCOL[d], lw=1.4, alpha=0.9))
    for i, w in enumerate(lem):
        ax.add_patch(FancyBboxPatch((i - 0.42, -0.2), 0.84, 0.6, boxstyle='round,pad=0.02',
                                    fc=GREY_L if w in (',', '.') else SURF, ec=MUTED, lw=0.8))
        ax.text(i, 0.1, w, ha='center', va='center', fontsize=10)
    for k, d in enumerate((1, 2, 3)):
        bx = fig.add_axes([0.03 + k * 0.32, 0.13, 0.29, 0.33]); bx.axis('off')
        bx.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle='round,pad=0.01', fc=SURF, ec=DCOL[d], lw=1.6,
                                    transform=bx.transAxes))
        bx.text(0.05, 0.92, t['f1_box'].format(d=d, s='₀₁₂₃'[d]), color=DCOL[d], fontweight='bold', fontsize=12, va='top')
        shown = pairs[d][:7]
        for r, (p, q) in enumerate(shown):
            bx.text(0.08, 0.78 - r * 0.095, f'{lem[p]}  →  {lem[q]}', fontsize=10, va='top', color=INK)
            bx.text(0.9, 0.78 - r * 0.095, '+1', fontsize=10, va='top', ha='right', color=DCOL[d])
        bx.text(0.08, 0.1, t['f1_more'].format(n=len(pairs[d])), fontsize=9.5, color=INK2)
    fig.text(0.03, 0.015, t['f1_foot'], fontsize=8.8, color=INK2, va='bottom')
    fig.savefig(out / 'p7_fig01_counting.png', dpi=150); plt.close(fig)


def fig2(lang, out):
    t = T[lang]
    d = json.load(open(ROOT / 'data/part07/rank_matrices_full_corpus.json', encoding='utf-8'))
    R = np.arange(1, d['max_dist'] + 1)
    pairs = np.array([d['ranks'][f'R{r:02d}']['total_pairs'] for r in R]) / 1e9
    nnz = np.array([d['ranks'][f'R{r:02d}']['nnz'] for r in R]) / 1e6
    fig, a1 = plt.subplots(figsize=(13, 5.8))
    fig.suptitle(t['f2_title'], fontsize=15, fontweight='bold', x=0.03, ha='left')
    a1.axvspan(0.5, 15.5, color=GREY_L, alpha=0.7, lw=0)
    a1.text(8, pairs.max() * 0.04, t['f2_champ'], ha='center', color=INK2, fontsize=10)
    l1, = a1.plot(R, pairs, color=BLUE, lw=2.4, marker='o', ms=3)
    a1.set_ylabel(t['f2_yl'], color=BLUE); a1.set_xlabel(t['f2_x']); a1.set_ylim(0, pairs.max() * 1.1)
    a2 = a1.twinx(); a2.spines['right'].set_visible(True)
    l2, = a2.plot(R, nnz, color=ORANGE, lw=2.4, marker='s', ms=3)
    a2.set_ylabel(t['f2_yr'], color=ORANGE); a2.set_ylim(0, nnz.max() * 1.25)
    k = int(np.argmax(nnz))
    a2.annotate(t['f2_peak'].format(r=k + 1, v=fmt(round(float(nnz[k]), 1), lang)), (k + 1, nnz[k]),
                xytext=(k + 14, nnz[k] * 1.08), color=ORANGE, fontsize=10, arrowprops=dict(arrowstyle='->', color=ORANGE))
    for r in (15, 30, 60):
        s = 100 * pairs[r - 1] / pairs[0]
        a1.annotate(f'{fmt(round(float(s), 1), lang)} %', (r, pairs[r - 1]), xytext=(0, -18), textcoords='offset points',
                    ha='center', color=BLUE, fontsize=9.5)
    a1.legend([l1, l2], t['f2_leg'], frameon=False, loc='upper right')
    a1.grid(color=GRID, lw=0.6); a1.set_xlim(0.5, 60.5)
    if lang == 'ru':
        from matplotlib.ticker import FuncFormatter
        a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.1f}'.replace('.', ',')))
    fig.text(0.03, 0.015, t['f2_foot'].format(p=fmt(round(float(pairs.sum()), 2), lang, 2),
                                              n=fmt(round(d['total_nnz'] / 1e9, 2), lang, 2)), fontsize=8.8, color=INK2, va='bottom')
    fig.subplots_adjust(left=0.07, right=0.92, top=0.88, bottom=0.2)
    fig.savefig(out / 'p7_fig02_ranks_corpus.png', dpi=150); plt.close(fig)


def pick(res, var, z, R, key='acc1'):
    return next(r[key] for r in res[var] if r['z'] == z and r['R'] == R)


def fig3(lang, out):
    t = T[lang]
    d = json.load(open(ROOT / 'data/part07/rank_matrices_full_corpus.json', encoding='utf-8'))
    q = json.load(open(ROOT / 'data/part07/rank_depth_quality_chunk2.json', encoding='utf-8'))
    res = q['results']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={'width_ratios': [1.1, 1]})
    fig.suptitle(t['f3_title'], fontsize=15, fontweight='bold', x=0.03, ha='left')
    words = ['и', 'в', 'с', 'а', 'о', 'у']
    sw = d['service_word_checks']
    x = np.arange(len(words))
    rows = [sw[w]['row_nnz'] / 1e3 for w in words]; cols = [sw[w]['col_nnz'] / 1e3 for w in words]
    a1.bar(x - 0.2, rows, 0.4, color=BLUE, label=t['f3_leg'][0])
    a1.bar(x + 0.2, cols, 0.4, color=ORANGE, label=t['f3_leg'][1])
    a1.set_xticks(x); a1.set_xticklabels([f'«{w}»' for w in words], fontsize=12)
    a1.set_ylabel(t['f3_yl']); a1.set_title(t['f3_tl'], loc='left', fontweight='bold')
    a1.legend(frameon=False, fontsize=9.5); a1.grid(axis='y', color=GRID, lw=0.6)
    ia = words.index('а')
    a1.annotate(f"{fmt(sw['а']['row_nnz'], lang)} / {fmt(sw['а']['col_nnz'], lang)}", (ia, rows[ia]), xytext=(0, 8),
                textcoords='offset points', ha='center', fontsize=9.5, color=INK2)
    vals = [pick(res, 'forward_F', 2.0, 15), pick(res, 'backward_B', 2.0, 15), pick(res, 'backward_FnormT', 2.0, 15)]
    cl = [BLUE, AQUA, ORANGE]
    y = np.arange(3)[::-1]
    a2.barh(y, vals, color=cl, height=0.55)
    for yy, v in zip(y, vals):
        a2.text(v + 0.3, yy, f'{fmt(v, lang, 2)}', va='center', fontsize=11, fontweight='bold')
    a2.set_yticks(y); a2.set_yticklabels(t['f3_bars'], fontsize=10)
    a2.set_xlim(0, 24); a2.set_xlabel(t['f3_xr']); a2.set_title(t['f3_tr'], loc='left', fontweight='bold')
    a2.grid(axis='x', color=GRID, lw=0.6)
    fig.text(0.03, 0.015, t['f3_foot'].format(nf=fmt(q['meta']['forward_tasks'], lang), nb=fmt(q['meta']['backward_tasks'], lang)),
             fontsize=8.8, color=INK2, va='bottom')
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.2, wspace=0.42)
    fig.savefig(out / 'p7_fig03_transpose.png', dpi=150); plt.close(fig)


def fig4(lang, out):
    t = T[lang]
    q = json.load(open(ROOT / 'data/part07/rank_depth_quality_chunk2.json', encoding='utf-8'))
    res = q['results']
    cuts = sorted({r['R'] for r in res['forward_F']})
    lines = [('forward_F', 0.0, BLUE, '--', 'o'), ('forward_F', 2.0, BLUE, '-', 'o'),
             ('backward_B', 2.0, AQUA, '-', 's'), ('forward_flat', 2.0, ORANGE, ':', '^')]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.6), sharey=False)
    fig.suptitle(t['f4_title'], fontsize=15, fontweight='bold', x=0.03, ha='left')
    for ax, key, title in zip(axs, ('acc1', 'word_acc1'), (t['f4_tl'], t['f4_tr'])):
        for (var, z, c, ls, m), lab in zip(lines, t['f4_leg']):
            yv = [pick(res, var, z, R, key) for R in cuts]
            ax.plot(range(len(cuts)), yv, color=c, ls=ls, marker=m, lw=2, ms=5, label=lab)
        ax.set_xticks(range(len(cuts))); ax.set_xticklabels([str(c) for c in cuts])
        ax.axvline(cuts.index(15), color=MUTED, lw=1, ls=':')
        ax.set_title(title, loc='left', fontweight='bold'); ax.set_xlabel(t['f4_x']); ax.grid(color=GRID, lw=0.6)
        ax.set_ylim(0, 22)
        if lang == 'ru':
            from matplotlib.ticker import FuncFormatter
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ',')))
    axs[0].set_ylabel(t['f4_y']); axs[0].legend(frameon=False, fontsize=9, loc='lower right')
    fig.text(0.03, 0.015, t['f4_foot'].format(nf=fmt(q['meta']['forward_tasks'], lang), nb=fmt(q['meta']['backward_tasks'], lang)),
             fontsize=8.8, color=INK2, va='bottom')
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.2, wspace=0.15)
    fig.savefig(out / 'p7_fig04_depth.png', dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'docs' / 'figures'))
    ap.add_argument('--lang', nargs='+', default=['ru', 'en'])
    a = ap.parse_args()
    for lang in a.lang:
        out = Path(a.out) / lang; out.mkdir(parents=True, exist_ok=True)
        fig1(lang, out); fig2(lang, out); fig3(lang, out); fig4(lang, out)
        print('→', out)


if __name__ == '__main__':
    main()
