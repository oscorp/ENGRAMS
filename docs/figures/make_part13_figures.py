# -*- coding: utf-8 -*-
"""
make_part13_figures.py — рисунки части 13 («Память окон»).

Запуск из корня репозитория:
    python docs/figures/make_part13_figures.py [--out docs/figures] [--lang ru en]

Рис. 1 — что хранит окно: настоящее место фрагмента 2, веса слов слева и справа.
Рис. 2 — вес слова «хлеб» из того же окна по десятичным знакам: где вес, где число повторов, где позиция.
Рис. 3 — сколько окон остаётся на каждом шаге поиска.
Рис. 4 — точность голов на незнакомом и знакомом тексте.
Рис. 5 — веса мешка слева и мешка справа.
Рис. 6 — цена рассогласования запроса и памяти (мои отчёты, июль 2026).
Данные рис. 1–5: поток фрагмента 2 и data/part13/. Нужны numpy, scipy и matplotlib.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'part13'))
import build_memory as bm  # noqa

SURF = '#fcfcfb'; INK = '#0b0b0b'; INK2 = '#52514e'; MUTED = '#9a9893'
GRID = '#e6e5e1'; BLUE = '#2a78d6'; ORANGE = '#eb6834'; AQUA = '#1baf7a'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.facecolor': SURF, 'figure.facecolor': SURF,
    'savefig.facecolor': SURF, 'axes.spines.top': False, 'axes.spines.right': False,
})
X = 886130                      # место фрагмента 2 на рис. 1 и 2

T = {
 'ru': {
  'dec': ',', 'words': None,
  'f1_title': 'Окно: что было до места, что стоит на нём и что шло дальше',
  'f1_y': 'вес места в мешке', 'f1_l': 'мешок слева: линейные веса', 'f1_t': 'цель', 'f1_r': 'мешок справа: веса Ципфа',
  'f1_foot': 'Настоящие данные: место 886 130 фрагмента 2, леммы. Слева вес почти ровный: у самого дальнего слова он меньше на 19 %. Справа почти весь вес у цели.\n'
             'У слов справа, кроме цели, столбики почти не видны: 0,031 у первого, 0,004 у второго. «Хлеб» стоит в окне дважды, его веса складываются.',
  'f2_title': 'Один вес хранит три вещи: вес, число повторов и место',
  'f2_g': ['вес: 0,15 − 0,002·5  +  0,15 − 0,002·11', 'свободные\nразряды', 'сколько раз\nвстретилось: 2', 'ближайшее\nместо: 5'],
  'f2_t': ['Длина куска n = 15 известна из любого слова, которое встретилось один раз.',
           'Два вхождения без потерь весили бы 2 · 0,15 = 0,300. Не хватает 0,300 − 0,268 = 0,032 — это 16 шагов по 0,002.',
           'Сумма двух мест — 16. Ближайшее — 5, значит, второе — 16 − 5 = 11.'],
  'f2_foot': 'Настоящие данные: слово «хлеб» в окне с рисунка 1. Места считаются от цели влево, 0 — вплотную к цели.',
  'f3_title': 'Поиск сужает память шаг за шагом',
  'f3_x': ['все окна\nфрагмента 2', 'то же последнее\nслово', '100 ближайших\nпо облаку', '10 лучших —\nголосуют'],
  'f3_y': 'окон на одну задачу (шкала логарифмическая)',
  'f3_foot': 'Настоящие данные: gen, 300 задач; второй столбик — медиана.',
  'f4_title': 'Прочитанное память узнаёт; на незнакомом тексте ей не хватает статистики',
  'f4_y': 'верный ответ на первом месте, %',
  'f4_x': ['n-грамма', 'облако', 'облако ×\nзамыкание', 'ключ G', 'ключ G ×\nзамыкание', 'n-грамма при\nглубине ≥ 3,\nиначе G'],
  'f4_p': ['незнакомый текст (gen), матрицы по фрагментам 10–19', 'знакомый текст (leak), матрицы по фрагментам 10–19 и 2'],
  'f4_leg': ['все цели (300)', 'смысловые слова (144)'],
  'f4_foot': 'Настоящие данные: память — все места фрагмента 2. Замыкание — косинус облаков прошлого в степени 32, подробно в части 14.',
  'f5_title': 'Ровные веса — для сравнения, резкие — для ответа',
  'f5_y': 'верный ответ на первом месте, %', 'f5_p': ['мешок слева: по нему ищут', 'мешок справа: по нему отвечают'],
  'f5_x': [['линейные', 'бинарные', 'Ципф'], ['Ципф', 'линейные']],
  'f5_foot': 'Настоящие данные: leak, 300 задач, память — фрагмент 2, отбор по облаку без замыкания.\nМатрицы — фрагменты 10–19 и 2.',
  'f6_title': 'Если резать запрос и память по-разному, точность падает',
  'f6_y': '@1, %', 'f6_x': ['граница\nконтекста', 'предел ранга:\n60 и 15', 'минимум контекста\nтолько в памяти', 'окно по 30 лемм,\nматрицы внутри\nпредложений*'],
  'f6_leg': ['одинаково', 'по-разному'],
  'f6_foot': 'Мои отчёты, июль 2026: leak, 284 задачи. * — только смысловые слова.',
 },
 'en': {
  'dec': '.',
  'words': ['sell', 'large', 'batch', 'bread', 'lead', 'to', 'rise', 'price', 'on', 'bread', 'in', 'two', 'time', 'and', 'serve',
            'immediate', 'cause', 'to', 'beginning', 'uprising'],
  'f1_title': 'A window: what stood before a place, what stands on it and what followed',
  'f1_y': 'weight of the position in the bag', 'f1_l': 'left bag: linear weights', 'f1_t': 'target', 'f1_r': 'right bag: Zipf weights',
  'f1_foot': 'Real data: place 886,130 of chunk 2, lemmas translated. On the left the weight is almost flat: the farthest word weighs 19 % less. On the right the target takes almost all.\n'
             'The bars of the other words on the right are barely visible: 0.031 for the first, 0.004 for the second. «Bread» occurs twice in the window; its weights add up.',
  'f2_title': 'One weight stores three things: the weight, the number of repeats and the place',
  'f2_g': ['weight: 0.15 − 0.002·5  +  0.15 − 0.002·11', 'free\ndigits', 'number of\noccurrences: 2', 'nearest\nplace: 5'],
  'f2_t': ['The piece length n = 15 is known from any word that occurred once.',
           'Two occurrences without any loss would weigh 2 · 0.15 = 0.300. What is missing is 0.300 − 0.268 = 0.032, that is 16 steps of 0.002.',
           'The two places add up to 16. The nearest is 5, so the second is 16 − 5 = 11.'],
  'f2_foot': 'Real data: the word «bread» in the window of figure 1. Places are counted from the target to the left; 0 is right next to the target.',
  'f3_title': 'The search narrows the memory step by step',
  'f3_x': ['all windows\nof chunk 2', 'same last\nword', '100 nearest\nby cloud', '10 best\nvote'],
  'f3_y': 'windows per task (logarithmic scale)',
  'f3_foot': 'Real data: gen, 300 tasks; the second bar is the median.',
  'f4_title': 'Memory recognises what it has read; on unfamiliar text it lacks statistics',
  'f4_y': 'right answer in first place, %',
  'f4_x': ['n-gram', 'cloud', 'cloud ×\nclosure', 'key G', 'key G ×\nclosure', 'n-gram at\ndepth ≥ 3,\nelse G'],
  'f4_p': ['unfamiliar text (gen), matrices from chunks 10–19', 'familiar text (leak), matrices from chunks 10–19 and 2'],
  'f4_leg': ['all targets (300)', 'content words (144)'],
  'f4_foot': 'Real data: the memory is every place of chunk 2. Closure is the cosine of the clouds of the past to the power 32; details in part 14.',
  'f5_title': 'Flat weights for comparing, sharp weights for answering',
  'f5_y': 'right answer in first place, %', 'f5_p': ['left bag: used for search', 'right bag: used for the answer'],
  'f5_x': [['linear', 'binary', 'Zipf'], ['Zipf', 'linear']],
  'f5_foot': 'Real data: leak, 300 tasks, memory from chunk 2, selection by cloud without closure.\nMatrices from chunks 10–19 and 2.',
  'f6_title': 'If the query and the memory are cut differently, accuracy falls',
  'f6_y': '@1, %', 'f6_x': ['context\nboundary', 'rank limit:\n60 and 15', 'context minimum\nin memory only', '30-lemma window,\nmatrices inside\nsentences*'],
  'f6_leg': ['same cut', 'different cut'],
  'f6_foot': 'My reports, July 2026: leak, 284 tasks. * — content words only.',
 },
}


def num(v, L, n=1):
    return f'{v:.{n}f}'.replace('.', L['dec'])


def finish(fig, axs, L, key, out, grid=True):
    for a in np.atleast_1d(axs):
        if grid:
            a.grid(axis='y', color=GRID); a.set_axisbelow(True)
    fig.suptitle(L[key + '_title'], x=0.05, y=0.97, ha='left', fontsize=14, color=INK)
    fig.text(0.01, 0.01, L[key + '_foot'], fontsize=8.5, color=INK2, va='bottom', ha='left')
    fig.savefig(out, dpi=150); plt.close(fig)


def bars(ax, x, v, col, L, w=0.36, n=1, **kw):
    ax.bar(x, v, w, color=col, **kw)
    for i, q in zip(x, v):
        ax.text(i, q + ax.get_ylim()[1] * 0.012, num(q, L, n), ha='center', fontsize=9, color=INK2)


def window():
    l2i, V, SE = bm.load_vocab(); i2l = {v: k for k, v in l2i.items()}
    ids = bm.load_stream(bm.STREAMS, 2); P = bm.Pieces(ids, SE)
    left, right = P.left(X), P.right(X)
    m = bm.bag_left_coded(ids, P.left_start(np.array([X])), np.array([X]), V)
    return [i2l[int(t)] for t in left], [i2l[int(t)] for t in right], float(m[0, l2i['хлеб']])


def fig1(L, out, left, right):
    n, k = len(left), len(right); words = L['words'] or left + right
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.8), width_ratios=[n, k + 0.6]); fig.subplots_adjust(bottom=0.33, top=0.8, left=0.06, right=0.99, wspace=0.12)
    wl = 0.01 * n - 0.002 * np.arange(n)[::-1]; wr = 1 / np.arange(1, k + 1) ** 5.0
    rep = [i for i, w in enumerate(left) if left.count(w) > 1]
    a.bar(range(n), wl, 0.7, color=[AQUA if i in rep else BLUE for i in range(n)])
    b.bar(range(k), wr, 0.7, color=[ORANGE] + [BLUE] * (k - 1))
    for ax, ws in ((a, words[:n]), (b, words[n:])):
        ax.set_xticks(range(len(ws))); ax.set_xticklabels(ws, rotation=45, ha='right', fontsize=11)
    b.get_xticklabels()[0].set_color(ORANGE); b.get_xticklabels()[0].set_weight('bold')
    b.text(0.5, 0.93, L['f1_t'], color=ORANGE, weight='bold')
    a.set_ylim(0, 0.17); b.set_ylim(0, 1.1); a.set_ylabel(L['f1_y'])
    for ax, d in ((a, 2), (b, 1)):
        q = [0, 0.05, 0.10, 0.15] if ax is a else [0, 0.5, 1]; ax.set_yticks(q); ax.set_yticklabels([num(v, L, d) for v in q])
    a.set_title(L['f1_l'], loc='left', fontsize=12, color=INK2); b.set_title(L['f1_r'], loc='left', fontsize=12, color=INK2)
    finish(fig, [a, b], L, 'f1', out)


def fig2(L, out, w):
    s = f'{w:.12f}'; assert s == '0.268000000205', s
    fig, ax = plt.subplots(figsize=(11, 4.8)); fig.subplots_adjust(left=0.03, right=0.98, top=0.9, bottom=0.08); ax.axis('off')
    ax.set_xlim(-0.6, 14.4); ax.set_ylim(-3.6, 1.4)
    part = lambda i: 0 if i <= 4 else 1 if i <= 9 else 2 if i <= 11 else 3
    col = [BLUE, MUTED, AQUA, ORANGE]
    for i, ch in enumerate(s):
        ax.text(i, 0, L['dec'] if ch == '.' else ch, ha='center', va='center', fontsize=30, color=col[part(i)], family='DejaVu Sans Mono',
                weight='bold' if part(i) != 1 else 'normal')
    for p, (a, b) in enumerate([(0, 4), (5, 9), (10, 11), (12, 13)]):
        ax.plot([a - 0.4, b + 0.4], [-0.6, -0.6], color=col[p], lw=3)
        ax.text((a + b) / 2, 0.75 if p == 0 else -0.8, L['f2_g'][p], ha='center', va='bottom' if p == 0 else 'top', color=col[p] if p != 1 else INK2, fontsize=10.5)
    for i, t in enumerate(L['f2_t']):
        ax.text(-0.4, -2.05 - 0.55 * i, f'{i + 1}. {t}', fontsize=11, color=INK)
    finish(fig, ax, L, 'f2', out, grid=False)


def fig3(L, out, info, total):
    v = [total, info['окон с тем же последним словом, медиана'], 100, 10]
    fig, ax = plt.subplots(figsize=(10, 5.6)); fig.subplots_adjust(bottom=0.2, top=0.87, left=0.1, right=0.97)
    ax.set_yscale('log'); ax.bar(range(4), v, 0.55, color=[MUTED, BLUE, AQUA, ORANGE])
    for i, q in enumerate(v):
        ax.text(i, q * 1.2, f'{q:,}'.replace(',', ' ' if L['dec'] == ',' else ','), ha='center', weight='bold')
    ax.set_ylim(1, 1e7); ax.set_xticks(range(4)); ax.set_xticklabels(L['f3_x']); ax.set_ylabel(L['f3_y'])
    finish(fig, ax, L, 'f3', out)


HEADS = ['n-грамма', 'облако', 'облако · замыкание', 'G окна', 'G окна · замыкание', 'переключение: n-грамма при глубине ≥ 3']


def fig4(L, out, gen, leak):
    fig, axs = plt.subplots(2, 1, figsize=(11, 9)); fig.subplots_adjust(bottom=0.11, top=0.87, left=0.07, right=0.98, hspace=0.38)
    x = np.arange(len(HEADS))
    for ax, r, t, top in zip(axs, (gen, leak), L['f4_p'], (40, 112)):
        ax.set_ylim(0, top)
        for k, (key, c) in enumerate((('acc1', BLUE), ('content_acc1', ORANGE))):
            bars(ax, x + (k - 0.5) * 0.38, [r[h][key] for h in HEADS], c, L, label=L['f4_leg'][k])
        ax.set_xticks(x); ax.set_xticklabels(L['f4_x'], fontsize=9.5); ax.set_ylabel(L['f4_y'], fontsize=10); ax.set_title(t, loc='left', fontsize=12, color=INK2)
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc='upper right', bbox_to_anchor=(0.99, 0.95), ncol=2)
    finish(fig, axs, L, 'f4', out)


def fig5(L, out, leak):
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True, width_ratios=[3, 2]); fig.subplots_adjust(bottom=0.16, top=0.82, left=0.08, right=0.98, wspace=0.05)
    names = [['облако', 'облако, мешок слева бинарный', 'облако, мешок слева Ципф'], ['облако', 'облако, выдача линейными весами']]
    axs[0].set_ylim(0, 78)
    for ax, n, c, xl, t in zip(axs, names, ([BLUE, BLUE, MUTED], [BLUE, MUTED]), L['f5_x'], L['f5_p']):
        v = [leak[h]['acc1'] for h in n]; bars(ax, np.arange(len(n)), v, c, L, w=0.5)
        ax.set_xticks(range(len(n))); ax.set_xticklabels(xl); ax.set_title(t, loc='left', fontsize=12, color=INK2); ax.set_xlim(-0.6, len(n) - 0.4)
    axs[0].set_ylabel(L['f5_y'])
    finish(fig, axs, L, 'f5', out)


def fig6(L, out):
    ok, bad = [53.87, 53.52, 56.34, 73.40], [22.54, 41.55, 53.17, 60.64]
    fig, ax = plt.subplots(figsize=(10, 5.8)); fig.subplots_adjust(bottom=0.24, top=0.87, left=0.08, right=0.97); ax.set_ylim(0, 84)
    for k, (v, c) in enumerate(((ok, BLUE), (bad, ORANGE))):
        bars(ax, np.arange(4) + (k - 0.5) * 0.38, v, c, L, n=2, label=L['f6_leg'][k])
    ax.set_xticks(range(4)); ax.set_xticklabels(L['f6_x']); ax.set_ylabel(L['f6_y']); ax.legend(frameon=False, loc='upper left', ncol=2)
    finish(fig, ax, L, 'f6', out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'docs' / 'figures')); ap.add_argument('--lang', nargs='+', default=['ru', 'en'])
    a = ap.parse_args(); d = ROOT / 'data' / 'part13'
    rd = lambda n: json.loads((d / n).read_text(encoding='utf-8'))
    gen, leak = rd('window_memory_train10-19.json'), rd('window_memory_train10-19_leak.json')
    left, right, w = window(); total = len(bm.load_stream(bm.STREAMS, 2)) - 2 * bm.CTX + 1
    for lg in a.lang:
        o = Path(a.out) / lg; o.mkdir(parents=True, exist_ok=True); L = T[lg]
        fig1(L, o / 'p13_fig01_window.png', left, right); fig2(L, o / 'p13_fig02_digits.png', w)
        fig3(L, o / 'p13_fig03_search.png', gen['info'], total)
        fig4(L, o / 'p13_fig04_heads.png', gen['results'], leak['results'])
        fig5(L, o / 'p13_fig05_bags.png', leak['results']); fig6(L, o / 'p13_fig06_mismatch.png')
        print('→', o)


if __name__ == '__main__':
    main()
