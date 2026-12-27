# -*- coding: utf-8 -*-
"""
make_part16_figures.py — рисунки части 16 («Переключение: когда вспоминать дословно, а когда по смыслу»).

Запуск из корня репозитория:
    python docs/figures/make_part16_figures.py [--out docs/figures] [--lang ru en] [--no-gif]

Рис. 1 — схема правила. Рис. 2 — порог по одной глубине. Рис. 3 — согласие голосов облака и его точность.
Рис. 4 — восемь условий. Рис. 5 — доля знакомого текста. Рис. 6 — модель вспоминает 30 слов. Рис. 7 — копирование и петли.
Анимация — настоящая задача: слова запроса перемешаны, цепочка рвётся, отвечает облако.
Данные — ответы чемпиона: таблицы считает scripts/part16/switching.py, тексты — scripts/part16/writing.py.
Нужны numpy, matplotlib и pillow.
"""
import argparse, gzip, json, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
SURF = '#fcfcfb'; INK = '#0b0b0b'; INK2 = '#52514e'; MUTED = '#9a9893'
GRID = '#e6e5e1'; BLUE = '#2a78d6'; ORANGE = '#eb6834'; AQUA = '#1baf7a'; VIOLET = '#7d5bd0'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.facecolor': SURF, 'figure.facecolor': SURF,
    'savefig.facecolor': SURF, 'axes.spines.top': False, 'axes.spines.right': False,
})
EXAMPLE = 595          # «… группа военных и министров во главе с министром национальной → обороны»
QUERY = {'целый': 'группа военный и министр в глава с министр национальный', 'перемешаны': 'военный к министр арестовать деятельность обвинение глава афганистан национальный'}
VAR = ('целый', 'заменено 5', 'выпало 3', 'перемешаны')

T = {
 'ru': {
  'dec': ',', 'fam': 'знакомый текст', 'unf': 'незнакомый текст', 'acc': 'верный ответ на первом месте, %', 'ng': 'n-грамма', 'cl': 'облако, β = 32', 'sw': 'переключение',
  'f1_title': 'Два знака решают, кому отвечать',
  'f1_b': ['Запрос', 'Места памяти с тем же\nпоследним словом', 'n-грамма: сколько слов\nсовпало подряд?', 'Облако: какая доля голосов\nза первый ответ?', 'отвечает\nn-грамма', 'отвечает\nоблако', 'снова отвечает\nn-грамма'],
  'f1_e': ['5 и больше', 'меньше 5', 'половина\nи больше', 'меньше\nполовины'], 'f1_foot': 'Схема. Пороги 5 и 0,5 заданы до прогона чемпиона.',
  'f2_title': 'Один знак: выигрыш на знакомом тексте оплачен незнакомым', 'f2_x': 'n-грамма отвечает при глубине от …, иначе облако',
  'f2_foot': 'Настоящие данные: 2 820 задач, целый запрос; чемпион, память — фрагменты 2 и 3. Точность здесь — совпадение слова с текстом.',
  'f3_title': 'Чем дружнее голосует облако, тем чаще оно право', 'f3_x': 'доля голосов облака за первый ответ', 'f3_b': ['меньше 0,3', '0,3–0,5', '0,5–0,7', '0,7–0,9', '0,9 и больше'], 'f3_y': 'облако право, %', 'f3_t': 'порог 0,5',
  'f3_foot': 'Настоящие данные: 2 820 задач, целый запрос; чемпион, память — фрагменты 2 и 3. Рядом с точкой — точность и число задач.',
  'f4_title': 'Два знака держат испорченный запрос и не отстают от n-граммы на незнакомом тексте', 'f4_v': ['целый', 'заменено 5', 'выпало 3', 'перемешаны'],
  'f4_l': ['только n-грамма', 'слияние чемпиона', 'одна глубина, порог 4', 'два знака, 5 и 0,5'], 'f4_foot': 'Настоящие данные: чемпион, 1 410 отчётных задач. Пороги двух знаков заданы заранее, порог 4 подобран на других 1 410 задачах.',
  'f5_title': 'Чем больше знакомого текста, тем больше даёт переключение', 'f5_x': 'доля знакомого текста, %', 'f5_p': ['запрос всегда цел', 'все четыре вида запроса поровну'],
  'f5_foot': 'Настоящие данные: чемпион, 1 410 отчётных задач; пороги 5 и 0,5 одни на все доли.', 'two': 'два знака', 'fu': 'слияние чемпиона', 'real': 'настоящий текст',
  'f6_title': 'Начало испорчено, а отрывок всё равно восстановлен', 'f6_v': ['целое', 'заменено\n5 слов', 'выпало\n3 слова', 'слова\nперемешаны'], 'f6_y': 'начал, у которых все 30 слов на месте, %',
  'f6_foot': 'Настоящие данные: чемпион, 60 начал из фрагмента 2, он лежит в памяти. Модель пишет 30 слов подряд.',
  'f7_title': 'На незнакомом начале модель переписывает чужое место или ходит по кругу', 'f7_p': ['слов в кусках от 8 слов, взятых из памяти, %', 'текстов, попавших в петлю, %'],
  'f7_foot': 'Настоящие данные: чемпион, 68 начал из фрагмента 300; память — фрагменты 2 и 3. Петля: больше 30 % троек слов уже были.',
  'an_title': 'Слова перемешаны: цепочка рвётся, но смысл остаётся',
  'an_s': ['Запрос цел: совпало {d}', 'Слова перемешаны: цепочка рвётся, глубина {d}', 'Спрашиваем облако: порядок слов ему безразличен', 'Глубина меньше 5, согласие больше 0,5: отвечает облако'],
  'an_v': ['голоса n-граммы, %', 'голоса n-граммы, %', 'голоса облака, %', 'голоса облака, %'], 'an_o': 'остальные слова', 'an_q': 'запрос, последние слова', 'an_foot': 'Настоящий пример: знакомый текст, чемпион. Слова показаны начальными формами. Верный ответ — «оборона».',
 },
 'en': {
  'dec': '.', 'fam': 'familiar text', 'unf': 'unfamiliar text', 'acc': 'right answer in first place, %', 'ng': 'n-gram', 'cl': 'cloud, β = 32', 'sw': 'switching',
  'f1_title': 'Two signs decide who answers',
  'f1_b': ['Query', 'Places in memory with\nthe same last word', 'n-gram: how many words\nmatched in a row?', 'Cloud: what share of votes\ngoes to its first answer?', 'the n-gram\nanswers', 'the cloud\nanswers', 'back to\nthe n-gram'],
  'f1_e': ['5 or more', 'fewer than 5', 'half\nor more', 'less than\nhalf'], 'f1_foot': 'A diagram. The thresholds 5 and 0.5 were set before the champion run.',
  'f2_title': 'One sign: the gain on familiar text is paid for by unfamiliar text', 'f2_x': 'the n-gram answers from depth …, otherwise the cloud',
  'f2_foot': 'Real data: 2,820 tasks, whole query; the champion, memory is chunks 2 and 3. Accuracy here means the word matches the text.',
  'f3_title': 'The more the cloud agrees with itself, the more often it is right', 'f3_x': 'share of the cloud’s votes for its first answer', 'f3_b': ['below 0.3', '0.3–0.5', '0.5–0.7', '0.7–0.9', '0.9 and more'], 'f3_y': 'the cloud is right, %', 'f3_t': 'threshold 0.5',
  'f3_foot': 'Real data: 2,820 tasks, whole query; the champion, memory is chunks 2 and 3. Next to each point: accuracy and number of tasks.',
  'f4_title': 'Two signs hold up on a damaged query and keep up with the n-gram on unfamiliar text', 'f4_v': ['whole', '5 replaced', '3 dropped', 'shuffled'],
  'f4_l': ['n-gram only', 'champion’s fusion', 'depth only, threshold 4', 'two signs, 5 and 0.5'], 'f4_foot': 'Real data: the champion, 1,410 report tasks. The two-sign thresholds were set in advance; threshold 4 was tuned on the other 1,410.',
  'f5_title': 'The more familiar text there is, the more switching gives', 'f5_x': 'share of familiar text, %', 'f5_p': ['the query is always whole', 'all four kinds of query equally often'],
  'f5_foot': 'Real data: the champion, 1,410 report tasks; the thresholds 5 and 0.5 are the same for all shares.', 'two': 'two signs', 'fu': 'champion’s fusion', 'real': 'real text',
  'f6_title': 'The opening is damaged, yet the passage is recovered', 'f6_v': ['whole', '5 words\nreplaced', '3 words\ndropped', 'words\nshuffled'], 'f6_y': 'openings with all 30 words in place, %',
  'f6_foot': 'Real data: the champion, 60 openings from chunk 2, which is in memory. The model writes 30 words in a row.',
  'f7_title': 'After an unfamiliar opening the model copies another passage or goes in circles', 'f7_p': ['words in runs of 8+ words taken from memory, %', 'texts caught in a loop, %'],
  'f7_foot': 'Real data: the champion, 68 openings from chunk 300; memory is chunks 2 and 3. Loop: more than 30 % of word triples already occurred.',
  'an_title': 'The words are shuffled: the chain breaks, the meaning remains',
  'an_s': ['Whole query: {d} words matched', 'Words shuffled: the chain breaks, depth {d}', 'Ask the cloud: word order does not matter to it', 'Depth below 5, agreement above 0.5: the cloud answers'],
  'an_v': ['n-gram votes, %', 'n-gram votes, %', 'cloud votes, %', 'cloud votes, %'], 'an_o': 'all other words', 'an_q': 'query, last words', 'an_foot': 'Real example: familiar text, the champion. Words are shown as base forms, translated. The right answer is “defence”.',
 },
}
EN = {'в': 'in', 'год': 'year', 'группа': 'group', 'военный': 'military', 'и': 'and', 'министр': 'minister', 'глава': 'head', 'с': 'with', 'национальный': 'national',
      'оборона': 'defence', 'собрание': 'assembly', ',': ',', '.': '.', 'парк': 'park', 'ассамблея': 'council', 'конгресс': 'congress', 'к': 'to', 'арестовать': 'arrest', 'деятельность': 'activity',
      'обвинение': 'charge', 'афганистан': 'Afghanistan'}


def num(v, L, n=1):
    return f'{v:.{n}f}'.replace('.', L['dec'])


def finish(fig, axs, L, key, out, grid=True):
    for a in np.atleast_1d(axs).ravel():
        if grid:
            a.grid(axis='y', color=GRID); a.set_axisbelow(True)
    fig.suptitle(L[key + '_title'], x=0.05, y=0.97, ha='left', fontsize=13.5, color=INK)
    fig.text(0.01, 0.012, L[key + '_foot'], fontsize=8.5, color=INK2, va='bottom', ha='left')
    if out:
        fig.savefig(out, dpi=150); plt.close(fig)


def fig1(L, out):
    fig, ax = plt.subplots(figsize=(12, 5.4)); fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.08); ax.axis('off'); ax.set_xlim(0, 12); ax.set_ylim(0, 5)
    B = L['f1_b']

    def box(x, y, w, t, c, fill=False):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - .42), w, .84, boxstyle='round,pad=0.04,rounding_size=0.12', fc=c if fill else 'white', ec=c, lw=1.8)); ax.text(x, y, t, ha='center', va='center', fontsize=11, color='white' if fill else INK)

    def arrow(a, b, t='', at=None, ha='left'):
        ax.annotate('', b, a, arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.5, shrinkA=0, shrinkB=0))
        if t:
            ax.text(*at, t, fontsize=10.5, color=INK2, ha=ha, va='center')
    box(1.0, 3.9, 1.3, B[0], MUTED); box(3.7, 3.9, 2.6, B[1], MUTED); box(7.2, 3.9, 2.8, B[2], ORANGE); box(7.2, 2.05, 3.0, B[3], BLUE)
    box(10.8, 3.9, 1.7, B[4], ORANGE, True); box(10.8, 2.05, 1.7, B[5], BLUE, True); box(7.2, .5, 2.2, B[6], ORANGE, True)
    arrow((1.7, 3.9), (2.34, 3.9)); arrow((5.05, 3.9), (5.74, 3.9)); arrow((8.65, 3.9), (9.88, 3.9), L['f1_e'][0], (9.25, 4.15), 'center'); arrow((7.2, 3.42), (7.2, 2.53), L['f1_e'][1], (7.35, 2.98))
    arrow((8.75, 2.05), (9.88, 2.05), L['f1_e'][2], (9.3, 2.42), 'center'); arrow((7.2, 1.57), (7.2, .98), L['f1_e'][3], (7.35, 1.27))
    finish(fig, ax, L, 'f1', out, grid=False)


def fig2(L, out, S):
    D = S['раздел 2: одна глубина, целый запрос']; hs = ['1', '2', '3', '4', '5', '6']
    fig, ax = plt.subplots(figsize=(10, 5.4)); fig.subplots_adjust(bottom=0.18, top=0.86, left=0.08, right=0.97)
    for m, c, t in (('leak', BLUE, L['fam']), ('gen', ORANGE, L['unf'])):
        v = [D[int(h)][m][0] for h in hs]; ax.plot(range(6), v, 'o-', color=c, lw=2.4, label=t)
        for i, q in enumerate(v):
            ax.annotate(num(q, L), (i, q), xytext=(0, 9 if m == 'leak' else -17), textcoords='offset points', ha='center', fontsize=9.5, color=c)
    ax.set_xticks(range(6)); ax.set_xticklabels(hs); ax.set_ylim(0, 108); ax.set_xlabel(L['f2_x']); ax.set_ylabel(L['acc']); ax.legend(frameon=False, loc='center right')
    finish(fig, ax, L, 'f2', out)


def fig3(L, out, S):
    D = list(S['раздел 3: облако право, по доле голосов'].values()); fig, ax = plt.subplots(figsize=(10, 5.6)); fig.subplots_adjust(bottom=0.2, top=0.86, left=0.08, right=0.95)
    for m, c, t in (('leak', BLUE, L['fam']), ('gen', ORANGE, L['unf'])):
        v = [d[f'целый, {m}'] for d in D]; y = [q[1] for q in v]; ax.plot(range(5), y, 'o-', color=c, lw=2.4, label=t)
        for i, (n, q) in enumerate(v):
            up = (m == 'leak') == (i > 0); ax.annotate(f'{num(q, L)}  ({n})', (i, q), xytext=(-24 if m == 'leak' and i in (1, 2) else 0, 10 if up else -18) if (m, i) != ('gen', 0) else (-14, 12), textcoords='offset points', ha='center', fontsize=9.5, color=c)
    ax.axvline(1.5, color=MUTED, ls='--', lw=1.2); ax.text(1.53, 104, L['f3_t'], fontsize=10, color=INK2)
    ax.set_xticks(range(5)); ax.set_xticklabels(L['f3_b']); ax.set_ylim(-10, 112); ax.set_xlabel(L['f3_x']); ax.set_ylabel(L['f3_y']); ax.legend(frameon=False, loc='lower right')
    finish(fig, ax, L, 'f3', out)


def fig4(L, out, S):
    D = S['раздел 4: отчётная половина']; key = lambda s: next(k for k in D if k.startswith(s))
    rows = [D['n-грамма'], D['слияние чемпиона'], D[key('одна глубина')], D[key('два знака, 5 и 0,5')]]; cols = [ORANGE, MUTED, AQUA, BLUE]
    fig, axs = plt.subplots(2, 1, figsize=(12, 7)); fig.subplots_adjust(bottom=0.1, top=0.85, left=0.07, right=0.98, hspace=0.38)
    for ax, m, t, top in ((axs[0], 'leak', L['fam'], 112), (axs[1], 'gen', L['unf'], 38)):
        for j, (r, c, lab) in enumerate(zip(rows, cols, L['f4_l'])):
            v = [r[f'{q}, {m}'] for q in VAR]; x = np.arange(4) + (j - 1.5) * .2; ax.bar(x, v, .18, color=c, label=lab)
            for a, b in zip(x, v):
                ax.text(a, b + top * .012, num(b, L), ha='center', fontsize=8.8, color=INK2)
        ax.set_ylim(0, top); ax.set_xticks(range(4)); ax.set_xticklabels(L['f4_v']); ax.set_title(t, loc='left', fontsize=11.5, color=INK2); ax.set_ylabel('%')
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc='upper left', bbox_to_anchor=(0.05, 0.945), ncol=4, fontsize=10)
    finish(fig, axs, L, 'f4', out)


def fig5(L, out, S):
    D = S['раздел 5: доля знакомого текста']; fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.4), sharey=True); fig.subplots_adjust(bottom=0.18, top=0.83, left=0.07, right=0.97, wspace=0.08)
    for ax, k, t in zip(axs, ('целый запрос', 'все виды запроса'), L['f5_p']):
        x = [100 * float(w) for w in D[k]]
        for a, c, lab in (('n-грамма', ORANGE, L['ng']), ('слияние', MUTED, L['fu']), ('5 и 0,5', BLUE, L['two'])):
            v = [d[a] for d in D[k].values()]; ax.plot(x, v, 'o-', color=c, lw=2.2, label=lab)
            for i in (3, 5) if c != MUTED else ():
                ax.annotate(num(v[i], L), (x[i], v[i]), xytext=(7, -4) if i == 5 else (0, 9 if c == BLUE else -19), textcoords='offset points', ha='left' if i == 5 else 'center', fontsize=9.5, color=c)
        ax.set_xticks([0, 10, 25, 50, 100]); ax.set_ylim(10, 108); ax.set_xlim(-5, 112); ax.set_xlabel(L['f5_x']); ax.set_title(t, loc='left', fontsize=11.5, color=INK2)
    axs[0].set_ylabel(L['acc']); axs[0].legend(frameon=False, loc='upper left')
    finish(fig, axs, L, 'f5', out)


def fig6(L, out, W):
    fig, ax = plt.subplots(figsize=(11.5, 5.6)); fig.subplots_adjust(bottom=0.18, top=0.84, left=0.08, right=0.97)
    for j, (h, c, lab) in enumerate((('n-грамма', ORANGE, L['ng']), ('облако', AQUA, L['cl']), ('слияние', MUTED, L['fu']), ('переключение', BLUE, L['sw']))):
        v = [W[f'знакомое, {q}, {h}'][1] for q in ('целое', 'заменено 5', 'выпало 3', 'перемешаны')]; x = np.arange(4) + (j - 1.5) * .21; ax.bar(x, v, .19, color=c, label=lab)
        for a, b in zip(x, v):
            ax.text(a, b + 1.3, num(b, L), ha='center', fontsize=9.5, color=INK2)
    ax.set_ylim(0, 108); ax.set_xticks(range(4)); ax.set_xticklabels(L['f6_v']); ax.set_ylabel(L['f6_y']); fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc='upper left', bbox_to_anchor=(0.06, 0.93), ncol=4)
    finish(fig, ax, L, 'f6', out)


def fig7(L, out, W):
    hs = ('n-грамма', 'переключение', 'слияние', 'облако', 'настоящий'); cols = [ORANGE, BLUE, MUTED, AQUA, INK2]
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True); fig.subplots_adjust(bottom=0.13, top=0.82, left=0.15, right=0.97, wspace=0.08); y = np.arange(5)[::-1]
    for ax, k, t in zip(axs, (1, 2), L['f7_p']):
        v = [W[f'незнакомое, {h}'][k] for h in hs]; ax.barh(y, v, .62, color=cols)
        for a, b in zip(y, v):
            ax.text(b + 1.2, a, num(b, L), va='center', fontsize=10, color=INK2)
        ax.set_xlim(0, 108); ax.set_yticks(y); ax.set_yticklabels([L['ng'], L['sw'], L['fu'], L['cl'], L['real']]); ax.set_title(t, loc='left', fontsize=11, color=INK2); ax.grid(axis='x', color=GRID); ax.set_axisbelow(True)
    finish(fig, axs, L, 'f7', out, grid=False)


def example():
    B = json.load(gzip.open(ROOT / 'data/part16/champion_answers.json.gz', 'rt', encoding='utf-8'))['rows'][EXAMPLE]['leak']
    i2l = {v: k for k, v in json.loads((ROOT / 'data/tokenizer_v3/lemma2id.json').read_text(encoding='utf-8')).items()}; out = {}
    for k, q in QUERY.items():
        out[k] = {'words': q.split(), 'depth': B[k]['depth'], 'top': [(i2l[B[k]['n'][0]], 100 * B[k]['votes'])]}
    out['cloud'] = (i2l[B['перемешаны']['g'][0]], 100 * B['перемешаны']['share']); return out


def anim(L, lg, out, ex):
    tr = lambda w: EN.get(w, w) if lg == 'en' else w
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.8), gridspec_kw={'width_ratios': [1, 1.4]}); fig.subplots_adjust(bottom=0.2, top=0.76, left=0.05, right=0.96, wspace=0.42)
    frames = [i for i in range(4) for _ in range(12)] + [3] * 8; head = fig.text(0.05, 0.86, '', fontsize=12, color=BLUE)

    def step(f):
        i = frames[f]; q = ex['целый' if i == 0 else 'перемешаны']; d = q['depth']; n = len(q['words']); head.set_text(L['an_s'][i].format(d=d))
        for a in axs:
            a.clear()
        a = axs[0]; a.axis('off'); a.set_xlim(0, 1); a.set_ylim(0, 1); a.text(0.02, 1.02, L['an_q'], fontsize=9.5, color=INK2)
        for j, w in enumerate(q['words']):
            c = BLUE if i >= 2 else ORANGE if n - j <= d else MUTED; a.text(0.04, 0.92 - j * 0.095, tr(w), fontsize=12, color=c, weight='bold' if c != MUTED else 'normal')
        ans = '?' if i in (1, 2) else tr('оборона'); a.text(0.04, 0.92 - n * 0.095, '→ ' + ans, fontsize=13, color=INK, weight='bold')
        top = q['top'] if i < 2 else [ex['cloud']]; rest = 100 - sum(v for _, v in top); b = axs[1]; ww = [tr(w) for w, _ in top] + ([L['an_o']] if rest > .5 else []); vv = [v for _, v in top] + ([rest] if rest > .5 else [])
        b.barh(range(len(vv))[::-1], vv, .55, color=[ORANGE if i < 2 else BLUE] + [MUTED] * (len(vv) - 1)); b.set_yticks(range(len(vv))[::-1]); b.set_yticklabels(ww, fontsize=11)
        for y, v in zip(range(len(vv))[::-1], vv):
            b.text(v + 1.5, y, num(v, L, 0), va='center', fontsize=10, color=INK2)
        b.set_xlim(0, 112); b.set_ylim(-.6, 4.6 if len(vv) > 3 else 2.2); b.grid(axis='x', color=GRID); b.set_axisbelow(True); b.set_title(L['an_v'][i], loc='left', fontsize=10.5, color=INK2)
    finish(fig, axs, L, 'an', None, grid=False)
    FuncAnimation(fig, step, frames=len(frames)).save(out, writer=PillowWriter(fps=6), dpi=100); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=str(ROOT / 'docs' / 'figures')); ap.add_argument('--lang', nargs='+', default=['ru', 'en']); ap.add_argument('--no-gif', action='store_true')
    a = ap.parse_args(); sys.path.insert(0, str(ROOT / 'scripts' / 'part16'))
    import writing
    from switching import tables
    S = tables(); W = writing.tables(); ex = None if a.no_gif else example()
    for lg in a.lang:
        o = Path(a.out) / lg; o.mkdir(parents=True, exist_ok=True); L = T[lg]
        fig1(L, o / 'p16_fig01_scheme.png'); fig2(L, o / 'p16_fig02_one_sign.png', S); fig3(L, o / 'p16_fig03_agreement.png', S); fig4(L, o / 'p16_fig04_conditions.png', S)
        fig5(L, o / 'p16_fig05_share.png', S)
        fig6(L, o / 'p16_fig06_recall.png', W); fig7(L, o / 'p16_fig07_writing.png', W)
        if ex:
            anim(L, lg, o / 'p16_anim_switch.gif', ex)
        print('→', o)


if __name__ == '__main__':
    main()
