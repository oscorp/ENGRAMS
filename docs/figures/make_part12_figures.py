# -*- coding: utf-8 -*-
"""
make_part12_figures.py — рисунки части 12 («Облака»).

Запуск из корня репозитория:
    python docs/figures/make_part12_figures.py [--out docs/figures] [--lang ru en]

Рис. 1 — схема: облако будущего и облако прошлого одного слова, вес без затухания (леммы записаны вручную).
Рис. 2 — поиск куска по смыслу: мешок слов и облака, с общими словами и без них, gen и leak.
Рис. 3 — сходство своего и чужих кусков при разных нормировках.
Рис. 4 — затухание и вес слова по редкости при двух нормировках.
Данные рис. 2–4: data/part12/clouds_train10-19[_leak].json. Нужны numpy и matplotlib.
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
GRID = '#e6e5e1'; BLUE = '#2a78d6'; ORANGE = '#eb6834'; AQUA = '#1baf7a'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.facecolor': SURF, 'figure.facecolor': SURF,
    'savefig.facecolor': SURF, 'axes.spines.top': False, 'axes.spines.right': False,
})
W = ', вес слова 1/частота^0.5'
L2, DN = 'облако F R=15 z=0 l2r', 'облако F R=15 z=0 l1c+l2r'
NO = ' | без общих слов'

T = {
 'ru': {
  'dec': ',',
  'f1_title': 'Облако слова: все слова предложения с одинаковым весом',
  'f1_words': ['северный', 'река', 'впадать', 'в', 'большой', 'озеро'], 'f1_c': 2,
  'f1_past': 'облако прошлого (из C_B)', 'f1_fut': 'облако будущего (из C_F)',
  'f1_y': 'вклад слова', 'f1_leg': ['облако: расстояние не важно', 'для сравнения: вес Ципфа (1/d)²'],
  'f1_foot': 'Схема, не замер; леммы записаны вручную. Одно предложение добавляет в облако слова «впадать» по единице на каждое слово справа (будущее)\n'
             'и слева (прошлое). По всему корпусу единицы складываются. Облако фразы — сумма облаков её слов.',
  'f2_title': 'Найти кусок о том же: облако работает и без общих слов',
  'f2_y': 'доля чужих кусков дальше верного, %\n(ось начинается от случайности, 50 %)', 'f2_x': ['мешок слов', 'мешок слов,\nвес по редкости', 'облако,\nстроки L2', 'облако,\nдвойная норм.\n+ вес', 'облако\nпрошлого,\nто же'],
  'f2_p': ['все слова', 'без общих слов'],
  'f2_foot': 'Настоящие данные: 2 000 запросов из фрагмента 2; таблицы по фрагментам 10–19 (gen), к ним добавлен фрагмент 2 (leak).\n'
             'Справа из каждого кандидата выброшены все слова запроса: у мешка слов сходство тогда равно нулю, поэтому 50 % — по построению, не замер.',
  'f3_title': 'Все облака похожи друг на друга',
  'f3_y': 'косинус с запросом (медиана)', 'f3_x': ['только\nстолбцы L1', 'только\nстроки L2', 'столбцы L1 →\nстроки L2', 'столбцы → строки\n+ вес по редкости'],
  'f3_leg': ['свой кусок', 'чужие куски'], 'f3_d': 'доля\n{v} %',
  'f3_foot': 'Настоящие данные: gen, фрагменты 10–19, 2 000 запросов. Над столбцами — доля чужих кусков, которые оказались дальше верного.\n'
             'Абсолютное сходство ни о чём не говорит: важен порядок. При одних столбцах чужие куски в медиане даже ближе своего.',
  'f4_title': 'Что помогает облаку, зависит от нормировки',
  'f4_y': 'доля чужих кусков дальше верного, %\n(ось начинается от случайности, 50 %)', 'f4_x': ['строки L2', 'столбцы L1 → строки L2'],
  'f4_leg': ['облако как есть', 'с затуханием, z = 5', 'с весом слова по редкости'],
  'f4_foot': 'Настоящие данные: gen, фрагменты 10–19, 2 000 запросов. При строках L2 вредят и затухание, и вес по редкости.\n'
             'При двойной нормировке вес по редкости помогает, а затухание меняет мало. Других мер важности слова я не проверял.',
 },
 'en': {
  'dec': '.',
  'f1_title': 'A word\'s cloud: every word of the sentence with equal weight',
  'f1_words': ['northern', 'river', 'flow', 'into', 'large', 'lake'], 'f1_c': 2,
  'f1_past': 'cloud of the past (from C_B)', 'f1_fut': 'cloud of the future (from C_F)',
  'f1_y': 'contribution of the word', 'f1_leg': ['cloud: distance does not matter', 'for comparison: Zipf weight (1/d)²'],
  'f1_foot': 'A diagram, not a measurement; lemmas written by hand. One sentence adds one unit to the cloud of «flow» for every word on the right (future)\n'
             'and on the left (past). Over the corpus the units add up. The cloud of a phrase is the sum of its words\' clouds.',
  'f2_title': 'Finding a piece on the same subject: the cloud works without shared words too',
  'f2_y': 'share of foreign pieces farther than the right one, %\n(the axis starts at chance, 50 %)', 'f2_x': ['bag of words', 'bag of words,\nrarity weight', 'cloud,\nL2 rows', 'cloud,\ndouble norm.\n+ weight', 'cloud of\nthe past,\nsame'],
  'f2_p': ['all words', 'no shared words'],
  'f2_foot': 'Real data: 2,000 queries from chunk 2; tables from chunks 10–19 (gen), with chunk 2 added (leak).\n'
             'On the right, every query word is removed from every candidate: the bag then has zero similarity, so its 50 % is by construction, not measured.',
  'f3_title': 'All clouds look alike',
  'f3_y': 'cosine with the query (median)', 'f3_x': ['L1 columns\nonly', 'L2 rows\nonly', 'L1 columns →\nL2 rows', 'columns → rows\n+ rarity weight'],
  'f3_leg': ['own piece', 'foreign pieces'], 'f3_d': 'share\n{v} %',
  'f3_foot': 'Real data: gen, chunks 10–19, 2,000 queries. Above the bars: the share of foreign pieces that ended up farther than the right one.\n'
             'The absolute similarity says nothing; the order matters. With columns only, foreign pieces are in the median even closer than the own one.',
  'f4_title': 'What helps the cloud depends on normalisation',
  'f4_y': 'share of foreign pieces farther than the right one, %\n(the axis starts at chance, 50 %)', 'f4_x': ['L2 rows', 'L1 columns → L2 rows'],
  'f4_leg': ['cloud as is', 'with decay, z = 5', 'with rarity weight of the word'],
  'f4_foot': 'Real data: gen, chunks 10–19, 2,000 queries. With L2 rows both the decay and the rarity weight hurt.\n'
             'With double normalisation the rarity weight helps and the decay changes little. I have not tested other measures of word importance.',
 },
}


def load():
    d = ROOT / 'data' / 'part12'
    return [json.loads((d / f'clouds_train10-19{x}.json').read_text(encoding='utf-8'))['results'] for x in ('', '_leak')]


def num(v, L, n=1):
    return f'{v:.{n}f}'.replace('.', L['dec'])


def finish(fig, ax, L, key, out):
    for a in np.atleast_1d(ax):
        a.grid(axis='y', color=GRID); a.set_axisbelow(True)
    fig.suptitle(L[key + '_title'], x=0.07, y=0.97, ha='left', fontsize=14, color=INK)
    fig.text(0.01, 0.01, L[key + '_foot'], fontsize=8.5, color=INK2, va='bottom', ha='left')
    fig.savefig(out, dpi=150); plt.close(fig)


def fig1(L, out):
    fig, ax = plt.subplots(figsize=(10, 5.8)); fig.subplots_adjust(bottom=0.24, top=0.76, left=0.08, right=0.97)
    w, c = L['f1_words'], L['f1_c']; x = np.arange(len(w)); d = np.abs(x - c)
    col = [AQUA if i < c else BLUE for i in x]; o = x != c
    ax.bar(x[o], np.ones(o.sum()), 0.55, color=[k for k, q in zip(col, o) if q])
    ax.plot(x[o], 1.0 / d[o] ** 2, 'D', color=ORANGE, ms=8, mec=SURF, label=L['f1_leg'][1])
    ax.bar([0], [0], color=MUTED, label=L['f1_leg'][0])
    ax.text(c, 0.5, w[c], ha='center', va='center', fontsize=15, weight='bold')
    ax.set_xticks(x); ax.set_xticklabels(w, fontsize=12); ax.set_ylim(0, 1.25); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(['0', num(0.5, L), '1'])
    ax.set_ylabel(L['f1_y'])
    ax.text((c - 1) / 2, 1.08, L['f1_past'], ha='center', color=AQUA, weight='bold')
    ax.text((c + len(w)) / 2, 1.08, L['f1_fut'], ha='center', color=BLUE, weight='bold')
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2)
    finish(fig, ax, L, 'f1', out)


def fig2(L, out, gen, leak):
    names = ['мешок слов', 'мешок слов' + W, L2, DN + W, DN.replace(' F ', ' B ') + W]
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.4), sharey=True); fig.subplots_adjust(bottom=0.26, top=0.83, left=0.08, right=0.98, wspace=0.05)
    x = np.arange(len(names))
    for ax, suf, title in zip(axs, ('', NO), L['f2_p']):
        for k, (r, col, lab) in enumerate([(gen, BLUE, 'gen'), (leak, ORANGE, 'leak')]):
            v = [r[n + suf]['percentile'] if n + suf in r else 50.0 for n in names]
            ax.bar(x + (k - 0.5) * 0.38, v, 0.36, color=col, label=lab)
            for i, q in enumerate(v):
                ax.text(i + (k - 0.5) * 0.38, q + 0.4, '50' if names[i] + suf not in r else num(q, L), ha='center', fontsize=9, color=INK2)
        ax.set_xticks(x); ax.set_xticklabels(L['f2_x'], fontsize=8.5)
        ax.set_ylim(50, 83); ax.set_title(title, loc='left', fontsize=12, color=INK2)
    axs[0].set_ylabel(L['f2_y']); axs[1].legend(frameon=False, loc='upper left', ncol=2)
    finish(fig, axs, L, 'f2', out)


def fig3(L, out, gen):
    names = [DN.replace('l1c+l2r', 'l1c'), L2, DN, DN + W]
    fig, ax = plt.subplots(figsize=(10, 6.2)); fig.subplots_adjust(bottom=0.25, top=0.88, left=0.09, right=0.97)
    for k, (key, col) in enumerate([('cos_own', BLUE), ('cos_other', MUTED)]):
        v = [gen[n][key] for n in names]
        ax.bar(np.arange(4) + (k - 0.5) * 0.38, v, 0.36, color=col, label=L['f3_leg'][k])
        for i, q in enumerate(v):
            ax.text(i + (k - 0.5) * 0.38, q + 0.012, num(q, L, 3), ha='center', fontsize=9, color=INK2)
    for i, n in enumerate(names):
        ax.text(i, max(gen[n]['cos_own'], gen[n]['cos_other']) + 0.07, L['f3_d'].format(v=num(gen[n]['percentile'], L)), ha='center', weight='bold')
    ax.set_xticks(range(4)); ax.set_xticklabels(L['f3_x']); ax.set_ylim(0, 1.25); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_yticklabels([num(q, L) for q in np.arange(0, 1.01, 0.2)]); ax.set_ylabel(L['f3_y']); ax.legend(frameon=False, loc='upper right')
    finish(fig, ax, L, 'f3', out)


def fig4(L, out, gen):
    fig, axs = plt.subplots(1, 2, figsize=(11, 6.2), sharey=True); fig.subplots_adjust(bottom=0.2, top=0.76, left=0.09, right=0.98, wspace=0.05)
    for ax, suf, title in zip(axs, ('', NO), L['f2_p']):
        for k, (f, col) in enumerate([(lambda n: n, BLUE), (lambda n: n.replace('z=0', 'z=5'), AQUA), (lambda n: n + W, ORANGE)]):
            v = [gen[f(n) + suf]['percentile'] for n in (L2, DN)]
            ax.bar(np.arange(2) + (k - 1) * 0.27, v, 0.25, color=col, label=L['f4_leg'][k])
            for i, q in enumerate(v):
                ax.text(i + (k - 1) * 0.27, q + 0.4, num(q, L), ha='center', fontsize=9, color=INK2)
        ax.set_xticks([0, 1]); ax.set_xticklabels(L['f4_x']); ax.set_ylim(50, 82)
        ax.set_title(title, loc='left', fontsize=12, color=INK2)
    axs[0].set_ylabel(L['f4_y'])
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc='upper left', bbox_to_anchor=(0.06, 0.93), ncol=3)
    finish(fig, axs, L, 'f4', out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'docs' / 'figures')); ap.add_argument('--lang', nargs='+', default=['ru', 'en'])
    a = ap.parse_args(); gen, leak = load()
    for lg in a.lang:
        o = Path(a.out) / lg; o.mkdir(parents=True, exist_ok=True); L = T[lg]
        fig1(L, o / 'p12_fig01_cloud.png'); fig2(L, o / 'p12_fig02_search.png', gen, leak)
        fig3(L, o / 'p12_fig03_cosines.png', gen); fig4(L, o / 'p12_fig04_decay_weight.png', gen)
        print('→', o)


if __name__ == '__main__':
    main()
