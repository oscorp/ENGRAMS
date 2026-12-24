# -*- coding: utf-8 -*-
"""
make_part14_figures.py — рисунки части 14 («Воспоминание облаками: степень β»).

Запуск из корня репозитория:
    python docs/figures/make_part14_figures.py [--out docs/figures] [--lang ru en] [--no-gif]

Рис. 1 — схема: что сверяет отбор и что сверяет замыкание.
Рис. 2 — как делятся голоса десяти окон при β = 1, 8, 32 (кадры анимации — β от 0 до 64).
Рис. 3 — точность по β на знакомом и незнакомом тексте.
Рис. 4 — испорченный запрос: n-грамма и облако.
Рис. 5 — сколько окон голосует и какая β.
Данные рис. 2–5: data/part14/ (замер scripts/part14/closure.py). Нужны numpy, matplotlib и pillow.
"""
import argparse, json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
SURF = '#fcfcfb'; INK = '#0b0b0b'; INK2 = '#52514e'; MUTED = '#9a9893'
GRID = '#e6e5e1'; BLUE = '#2a78d6'; ORANGE = '#eb6834'; AQUA = '#1baf7a'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.facecolor': SURF, 'figure.facecolor': SURF,
    'savefig.facecolor': SURF, 'axes.spines.top': False, 'axes.spines.right': False,
})
BETAS = ['0', '0.25', '0.5', '1', '2', '4', '8', '16', '32', '64', '128', 'inf']

T = {
 'ru': {
  'dec': ',', 'fam': 'знакомый текст', 'unf': 'незнакомый текст', 'acc': 'верный ответ на первом месте, %',
  'mat_full': 'матрицы по фрагментам 10–19, для знакомого текста ещё и 2', 'mat_c2': 'матрицы по фрагменту 2',
  'f1_title': 'Замыкание сверяет прошлое, а отбор — будущее',
  'f1_q': 'запрос', 'f1_w': 'окно памяти', 'f1_past': 'слова до места', 'f1_next': 'что ждут дальше', 'f1_ans': ['ответ?', 'что шло дальше'],
  'f1_a': 'замыкание: облака прошлого, C_B\ncb — их косинус', 'f1_b': 'отбор и ключ: облако будущего C_F, вектор G',
  'f1_foot': 'Вес голоса окна = (облако или ключ G) · cb^β. Голоса десяти лучших окон складываются, первое слово суммы — ответ.',
  'f2_title': 'Чем больше β, тем меньше голосов слышно', 'f2_y': 'доля голоса, %', 'f2_x': 'десять ближайших окон, по порядку', 'f2_n': 'голосует окон: {}',
  'f2_foot': 'Настоящие данные: 300 задач, медианы по задачам; {m}.\nЗнакомый текст: первое окно — то самое место.',
  'an_title': 'β = {}',
  'f3_title': 'Одна и та же степень помогает узнавать и мешает на незнакомом тексте', 'f3_x': 'степень β', 'f3_l': ['все цели', 'смысловые слова'], 'f3_ng': 'n-грамма, все цели',
  'f3_foot': 'Настоящие данные: 300 задач, из них 144 на смысловые слова; память — фрагмент 2; {m}.\n∞ — голосует одно ближайшее окно.',
  'f4_title': 'Облако узнаёт место и по испорченному запросу', 'f4_x': 'сколько слов запроса заменено случайными', 'f4_l': ['n-грамма', 'облако, β = 32', 'облако, β = 0'],
  'f4_foot': 'Настоящие данные: знакомый текст, 300 задач, среднее по трём наборам замен; {m}.\nВ запросе от 15 до 30 слов; последнее слово не тронуто.',
  'f5_title': 'Большая β делает неважным, сколько окон позвать', 'f5_x': 'сколько окон голосует',
  'f5_foot': 'Настоящие данные: 300 задач, облако; {m}.',
 },
 'en': {
  'dec': '.', 'fam': 'familiar text', 'unf': 'unfamiliar text', 'acc': 'right answer in first place, %',
  'mat_full': 'matrices from chunks 10–19, plus chunk 2 for familiar text', 'mat_c2': 'matrices from chunk 2',
  'f1_title': 'Closure compares the past, selection compares the future',
  'f1_q': 'query', 'f1_w': 'memory window', 'f1_past': 'words before the place', 'f1_next': 'what is expected next', 'f1_ans': ['answer?', 'what came next'],
  'f1_a': 'closure: clouds of the past, C_B\ncb is their cosine', 'f1_b': 'selection and key: cloud of the future C_F, vector G',
  'f1_foot': 'Weight of a window\'s vote = (cloud or key G) · cb^β. The votes of the ten best windows add up; the first word of the sum is the answer.',
  'f2_title': 'The larger β is, the fewer votes are heard', 'f2_y': 'share of the vote, %', 'f2_x': 'the ten nearest windows, in order', 'f2_n': 'windows voting: {}',
  'f2_foot': 'Real data: 300 tasks, medians over tasks; {m}.\nFamiliar text: the first window is the very same place.',
  'an_title': 'β = {}',
  'f3_title': 'The same power helps recognition and hurts on unfamiliar text', 'f3_x': 'power β', 'f3_l': ['all targets', 'content words'], 'f3_ng': 'n-gram, all targets',
  'f3_foot': 'Real data: 300 tasks, 144 of them on content words; the memory is chunk 2; {m}.\n∞: only the single nearest window votes.',
  'f4_title': 'The cloud recognises the place even from a damaged query', 'f4_x': 'number of query words replaced by random ones', 'f4_l': ['n-gram', 'cloud, β = 32', 'cloud, β = 0'],
  'f4_foot': 'Real data: familiar text, 300 tasks, mean over three sets of replacements; {m}.\nA query has 15 to 30 words; the last word is left intact.',
  'f5_title': 'With a large β it no longer matters how many windows are called', 'f5_x': 'how many windows vote',
  'f5_foot': 'Real data: 300 tasks, cloud; {m}.',
 },
}


def num(v, L, n=1):
    return f'{v:.{n}f}'.replace('.', L['dec'])


def finish(fig, axs, L, key, out, mat='', grid=True):
    for a in np.atleast_1d(axs).ravel():
        if grid:
            a.grid(axis='y', color=GRID); a.set_axisbelow(True)
    fig.suptitle(L[key + '_title'], x=0.05, y=0.97, ha='left', fontsize=14, color=INK)
    fig.text(0.01, 0.012, L[key + '_foot'].replace('{m}', mat), fontsize=8.5, color=INK2, va='bottom', ha='left')
    if out:
        fig.savefig(out, dpi=150); plt.close(fig)


def fig1(L, out):
    fig, ax = plt.subplots(figsize=(11, 5)); fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.08); ax.axis('off')
    ax.set_xlim(0, 11); ax.set_ylim(0, 5)
    for y, name, last in ((3.7, L['f1_q'], L['f1_ans'][0]), (0.6, L['f1_w'], L['f1_ans'][1])):
        ax.text(0.1, y + 0.35, name, fontsize=12, weight='bold', va='center')
        for x, w, t, c in ((1.9, 3.6, L['f1_past'], BLUE), (5.7, 2.8, L['f1_next'], AQUA), (8.7, 2.1, last, ORANGE)):
            ax.add_patch(FancyBboxPatch((x, y), w, 0.7, boxstyle='round,pad=0.02,rounding_size=0.08', fc='white', ec=c, lw=2))
            ax.text(x + w / 2, y + 0.35, t, ha='center', va='center', fontsize=11)
    for x, c, t in ((3.0, BLUE, L['f1_a']), (7.1, AQUA, L['f1_b'].replace(': ', ':\n'))):
        ax.annotate('', (x, 1.4), (x, 3.6), arrowprops=dict(arrowstyle='<->', color=c, lw=2.5))
        ax.text(x + 0.18, 2.5, t, color=c, va='center', fontsize=10.5)
    finish(fig, ax, L, 'f1', out, grid=False)


def fig2(L, out, D, mat):
    fig, axs = plt.subplots(2, 3, figsize=(11, 7), sharex=True, sharey=True); fig.subplots_adjust(bottom=0.15, top=0.86, left=0.08, right=0.98, hspace=0.3, wspace=0.06)
    for r, (mode, c) in enumerate((('leak', BLUE), ('gen', ORANGE))):
        for k, b in enumerate(('1', '8', '32')):
            v = D[mode]['voices'][b]; ax = axs[r, k]
            ax.bar(range(1, 11), 100 * np.array(v['доли десяти голосов, медианы']), 0.7, color=c)
            ax.set_title(f"{L['fam' if mode == 'leak' else 'unf']}, β = {b}", loc='left', fontsize=11, color=INK2)
            ax.text(10.4, 88, L['f2_n'].format(num(v['сколько окон голосует, медиана'], L)), ha='right', color=INK)
            ax.set_xticks(range(1, 11)); ax.set_ylim(0, 105)
        axs[r, 0].set_ylabel(L['f2_y'])
    axs[1, 1].set_xlabel(L['f2_x'])
    finish(fig, axs, L, 'f2', out, mat)


def anim(L, out, D, mat):
    """β плавно растёт от 0 до 64; голоса — медианные доли, между точками сетки — интерполяция."""
    grid = [0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]
    V = {m: np.array([D[m]['voices'][str(b)]['доли десяти голосов, медианы'] for b in grid]) for m in ('leak', 'gen')}
    pos = np.r_[[0] * 6, np.linspace(0, len(grid) - 1, 46), [len(grid) - 1] * 14]
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.4), sharey=True); fig.subplots_adjust(bottom=0.24, top=0.78, left=0.09, right=0.98, wspace=0.06)
    bars = []
    for ax, m, c in zip(axs, ('leak', 'gen'), (BLUE, ORANGE)):
        bars.append(ax.bar(range(1, 11), V[m][0] * 100, 0.7, color=c)); ax.set_ylim(0, 105); ax.set_xticks(range(1, 11))
        ax.set_title(L['fam' if m == 'leak' else 'unf'], loc='left', fontsize=11, color=INK2); ax.set_xlabel(L['f2_x'], fontsize=9.5)
    axs[0].set_ylabel(L['f2_y']); label = fig.text(0.98, 0.9, '', ha='right', fontsize=16, weight='bold')
    finish(fig, axs, L, 'f2', None, mat)

    def step(i):
        p = pos[i]; j = min(int(p), len(grid) - 2); f = p - j; b = grid[j] + f * (grid[j + 1] - grid[j])
        for q, m in zip(bars, ('leak', 'gen')):
            for r, h in zip(q, V[m][j] * (1 - f) + V[m][j + 1] * f):
                r.set_height(100 * h)
        label.set_text(L['an_title'].format(num(b, L, 1 if b < 4 else 0)))
    FuncAnimation(fig, step, frames=len(pos)).save(out, writer=PillowWriter(fps=9), dpi=100); plt.close(fig)


def fig3(L, out, D, mat):
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.6)); fig.subplots_adjust(bottom=0.2, top=0.83, left=0.07, right=0.98, wspace=0.14); x = np.arange(len(BETAS))
    for ax, mode, top in zip(axs, ('leak', 'gen'), (108, 40)):
        R = D[mode]['results']
        for key, c, t in (('acc1', BLUE, L['f3_l'][0]), ('content_acc1', ORANGE, L['f3_l'][1])):
            v = [R[f'облако β={b}'][key] for b in BETAS]; ax.plot(x, v, 'o-', color=c, lw=2.2, ms=5, label=t)
            up = key == ('content_acc1' if mode == 'leak' else 'acc1')
            for i in (0, BETAS.index('32')):
                ax.annotate(num(v[i], L), (i, v[i]), xytext=(0, 9 if up else -16), textcoords='offset points', ha='center', fontsize=9.5, color=c)
        ax.axhline(R['n-грамма']['acc1'], color=MUTED, ls='--', lw=1.4, label=L['f3_ng'])
        ax.set_xticks(x); ax.set_xticklabels(['∞' if b == 'inf' else b.replace('.', L['dec']) for b in BETAS]); ax.set_ylim(0, top); ax.set_xlabel(L['f3_x'])
        ax.set_title(L['fam' if mode == 'leak' else 'unf'], loc='left', fontsize=12, color=INK2)
    axs[0].set_ylabel(L['acc']); fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc='upper right', bbox_to_anchor=(0.99, 0.93), ncol=3, fontsize=10)
    finish(fig, axs, L, 'f3', out, mat)


def fig4(L, out, D, mat):
    N = D['leak']['noise']; x = [int(n) for n in N]
    fig, ax = plt.subplots(figsize=(10, 5.8)); fig.subplots_adjust(bottom=0.2, top=0.87, left=0.08, right=0.97)
    for h, c, t, dy in (('n-грамма', ORANGE, L['f4_l'][0], -17), ('облако β=32', BLUE, L['f4_l'][1], 9), ('облако β=0', MUTED, L['f4_l'][2], None)):
        v = [N[str(n)][h]['среднее'] for n in x]; ax.plot(x, v, 'o-', color=c, lw=2.4, label=t)
        for i, q in zip(x, v):
            if dy and (h != 'n-грамма' or i):
                near = h == 'n-грамма' and 0 < q - N[str(i)]['облако β=0']['среднее'] < 10   # подпись не должна лечь на серую линию
                ax.annotate(num(q, L), (i, q), xytext=(0, 9 if near and i < 11 else dy), textcoords='offset points', ha='center', fontsize=9.5, color=c)
    ax.set_xticks(x); ax.set_ylim(0, 108); ax.set_xlabel(L['f4_x']); ax.set_ylabel(L['acc']); ax.legend(frameon=False, loc='lower left')
    finish(fig, ax, L, 'f4', out, mat)


def fig5(L, out, D, mat):
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.4)); fig.subplots_adjust(bottom=0.18, top=0.83, left=0.08, right=0.98, wspace=0.14); K = [1, 3, 10, 25, 100]
    for ax, mode, top in zip(axs, ('leak', 'gen'), (108, 40)):
        for b, c in (('1', AQUA), ('8', MUTED), ('32', BLUE)):
            v = [D[mode]['results'][f'облако, окон {k}, β={b}']['acc1'] for k in K]; ax.plot(range(5), v, 'o-', color=c, lw=2.2, label=f'β = {b}')
            if b != '8':
                for i in range(5):
                    if mode == 'leak' and b == '1' and i == 0:
                        continue
                    ax.annotate(num(v[i], L), (i, v[i]), xytext=(0, 9 if (b == '32') == (mode == 'leak') and not (i == 4 and v[4] < D[mode]['results']['облако, окон 100, β=8']['acc1'] < v[4] + 4) else -16), textcoords='offset points', ha='center', fontsize=9, color=c)
        ax.set_xticks(range(5)); ax.set_xticklabels(K); ax.set_ylim(0, top); ax.set_xlabel(L['f5_x']); ax.set_title(L['fam' if mode == 'leak' else 'unf'], loc='left', fontsize=12, color=INK2)
    axs[0].set_ylabel(L['acc']); fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc='upper right', bbox_to_anchor=(0.99, 0.93), ncol=3)
    finish(fig, axs, L, 'f5', out, mat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'docs' / 'figures')); ap.add_argument('--lang', nargs='+', default=['ru', 'en'])
    ap.add_argument('--no-gif', action='store_true')
    a = ap.parse_args(); d = ROOT / 'data' / 'part14'
    full = (d / 'closure_train10-19_leak.json').exists(); tag = 'train10-19' if full else 'chunk2'
    D = {m: json.loads((d / f'closure_{tag}{s}.json').read_text(encoding='utf-8')) for m, s in (('gen', ''), ('leak', '_leak'))}
    for lg in a.lang:
        o = Path(a.out) / lg; o.mkdir(parents=True, exist_ok=True); L = T[lg]; mat = L['mat_full' if full else 'mat_c2']
        fig1(L, o / 'p14_fig01_closure.png'); fig2(L, o / 'p14_fig02_voices.png', D, mat); fig3(L, o / 'p14_fig03_beta.png', D, mat)
        fig4(L, o / 'p14_fig04_damaged.png', D, mat); fig5(L, o / 'p14_fig05_windows.png', D, mat)
        if not a.no_gif:
            anim(L, o / 'p14_anim_beta.gif', D, mat)
        print('→', o)


if __name__ == '__main__':
    main()
