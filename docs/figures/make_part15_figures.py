# -*- coding: utf-8 -*-
"""
make_part15_figures.py — рисунки части 15 («Воспоминание n-граммами: глубина совпадения»).

Запуск из корня репозитория:
    python docs/figures/make_part15_figures.py [--out docs/figures] [--lang ru en] [--no-gif]

Рис. 1 — как сужается набор мест с ростом глубины: настоящий пример из фрагмента 2 (кадры анимации — те же шаги).
Рис. 2 — точность по глубине на знакомом и незнакомом тексте.
Рис. 3 — предел глубины.
Рис. 4 — четыре правила для [UNK].
Рис. 5 — испорченный запрос: замена, пропуск, перестановка слов.
Рис. 6 — память растёт от 1 до 584 фрагментов.
Данные: data/part15/ (замер scripts/part15/ngram.py), для облака при замене слов — data/part14/closure_chunk2_leak.json.
Рис. 1 считается прямо по потоку фрагмента 2. Нужны numpy, matplotlib и pillow.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'part15'))
SURF = '#fcfcfb'; INK = '#0b0b0b'; INK2 = '#52514e'; MUTED = '#9a9893'
GRID = '#e6e5e1'; BLUE = '#2a78d6'; ORANGE = '#eb6834'; AQUA = '#1baf7a'; VIOLET = '#7d5bd0'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.facecolor': SURF, 'figure.facecolor': SURF,
    'savefig.facecolor': SURF, 'axes.spines.top': False, 'axes.spines.right': False,
})
EXAMPLE = 132          # задача из первых 300: «… международный пакт об экономический , социальный и → культурный»
BINS = ['1-1', '2-2', '3-3', '4-4', '5-5', '6-7', '8-11', '12-12']

T = {
 'ru': {
  'dec': ',', 'fam': 'знакомый текст', 'unf': 'незнакомый текст', 'acc': 'верный ответ на первом месте, %',
  'f1_title': 'С каждым совпавшим словом мест всё меньше, а ответ всё определённее',
  'f1_y': 'сколько мест в памяти', 'f1_x': 'глубина: сколько последних слов совпало', 'f1_top': '«{w}»: {s} %',
  'f1_q': 'запрос (леммы): … ', 'f1_t': 'в тексте дальше: «культурный»',
  'f1_foot': 'Над столбцом — сколько мест и какое слово чаще всего шло дальше (доля голосов). Настоящий пример: незнакомый текст,\n память — фрагмент 2, места ближе 30 слов к задаче выброшены.',
  'an_title': 'С каждым совпавшим словом мест всё меньше, а ответ всё определённее',
  'an_foot': 'Справа — какие слова шли дальше и доля их голосов. Настоящий пример: незнакомый текст, память — фрагмент 2.',
  'f2_title': 'Глубина совпадения — мера доверия к ответу', 'f2_x': 'глубина совпадения',
  'f2_foot': 'Настоящие данные: 2 820 задач, память — фрагмент 2; полосы — 95 % интервал. Знакомый текст: глубина 0 не встречается.',
  'f3_title': 'Незнакомому тексту хватает трёх слов, знакомому нужны двенадцать', 'f3_x': 'предел глубины: дальше скольких слов не искать',
  'f3_foot': 'Настоящие данные: 2 820 задач, память — фрагмент 2.',
  'f4_title': 'Запрет на [UNK] стоит пяти пунктов на знакомом тексте и ничего не даёт на незнакомом',
  'f4_r': ['[UNK] не совпадает\nнигде', 'как в чемпионе:\nобрыв на [UNK]', '[UNK] совпадает\nс [UNK]', 'на месте [UNK]\nлюбое слово'],
  'f4_foot': 'Настоящие данные: 2 820 задач, память — фрагмент 2. [UNK] — слово вне словаря.',
  'f5_title': 'Замену слов n-грамма переживает, если простить ей чужие слова; пропуск и перестановку — нет',
  'f5_p': ['заменены случайными', 'выпали из запроса', 'перемешаны'], 'f5_x': 'сколько слов', 'f5_l': ['n-грамма', 'n-грамма, прощает 3 чужих слова', 'n-грамма, прощает 5', 'облако, β = 32'],
  'f5_s': ['n-грамма', 'прощает 3', 'прощает 5', 'облако'],
  'f5_foot': 'Настоящие данные: знакомый текст, 300 задач, три набора порчи; последнее слово цело. Облако — матрицы по фрагменту 2;\nпри замене слов — замер части 14. «Перемешаны» — все слова запроса, кроме последнего.',
  'f6_title': 'Больше памяти — глубже совпадение и точнее ответ', 'f6_x': 'память, фрагментов Википедии из 584',
  'f6_l': ['незнакомый, 2 820 задач', 'незнакомый, первые 300', 'знакомый, 2 820'], 'f6_y2': 'доля задач, %', 'f6_d': ['глубина 0–1', '2–3', '4–5', '6–11', '12'],
  'f6_t2': 'незнакомый текст: задачи по глубине',
  'f6_foot': 'Настоящие данные: к фрагменту 2 по одному добавлены остальные, порядок случайный. Незнакомый текст: из фрагмента 2\nвыброшены места ближе 30 слов к задаче, остальная Википедия не тронута.',
 },
 'en': {
  'dec': '.', 'fam': 'familiar text', 'unf': 'unfamiliar text', 'acc': 'right answer in first place, %',
  'f1_title': 'With every matched word there are fewer places and a surer answer',
  'f1_y': 'places in memory', 'f1_x': 'depth: how many last words matched', 'f1_top': '“{w}”: {s} %',
  'f1_q': 'query (lemmas): … ', 'f1_t': 'the text goes on: “cultural”',
  'f1_foot': 'Above each bar: how many places and which word most often came next (share of votes). Real example: unfamiliar text,\n the memory is chunk 2, places closer than 30 words to the task removed.',
  'an_title': 'With every matched word there are fewer places and a surer answer',
  'an_foot': 'Right: which words came next and their share of votes. Real example: unfamiliar text, the memory is chunk 2.',
  'f2_title': 'Match depth is a measure of trust in the answer', 'f2_x': 'match depth',
  'f2_foot': 'Real data: 2,820 tasks, the memory is chunk 2; bars are 95 % intervals. Familiar text: depth 0 does not occur.',
  'f3_title': 'Unfamiliar text needs three words, familiar text needs twelve', 'f3_x': 'depth limit: do not search beyond this many words',
  'f3_foot': 'Real data: 2,820 tasks, the memory is chunk 2.',
  'f4_title': 'Forbidding [UNK] costs five points on familiar text and gives nothing on unfamiliar text',
  'f4_r': ['[UNK] matches\nnothing', 'as in the champion:\nchain stops at [UNK]', '[UNK] matches\n[UNK]', 'any word fits\nin place of [UNK]'],
  'f4_foot': 'Real data: 2,820 tasks, the memory is chunk 2. [UNK] is an out-of-vocabulary word.',
  'f5_title': 'The n-gram survives replaced words if it forgives strangers; it does not survive missing or shuffled words',
  'f5_p': ['replaced by random words', 'dropped from the query', 'shuffled'], 'f5_x': 'how many words', 'f5_l': ['n-gram', 'n-gram forgiving 3 foreign words', 'n-gram forgiving 5', 'cloud, β = 32'],
  'f5_s': ['n-gram', 'forgives 3', 'forgives 5', 'cloud'],
  'f5_foot': 'Real data: familiar text, 300 tasks, three sets of damage; the last word is intact. Cloud: matrices from chunk 2;\nfor replaced words, the measurement of part 14. "Shuffled": all query words except the last.',
  'f6_title': 'More memory, deeper matches, more accurate answers', 'f6_x': 'memory, Wikipedia chunks out of 584',
  'f6_l': ['unfamiliar, 2,820 tasks', 'unfamiliar, first 300', 'familiar, 2,820'], 'f6_y2': 'share of tasks, %', 'f6_d': ['depth 0–1', '2–3', '4–5', '6–11', '12'],
  'f6_t2': 'unfamiliar text: tasks by depth',
  'f6_foot': 'Real data: the other chunks are added to chunk 2 one by one, in random order. Unfamiliar text: places closer than\n30 words to the task removed from chunk 2; the rest of Wikipedia is untouched.',
 },
}
WORDS_EN = {'культурный': 'cultural', 'экономический': 'economic', 'социальный': 'social', 'и': 'and', ',': ',', 'в': 'in', 'право': 'right',
            'российский': 'Russian', '«': '«', 'об': 'on', 'пакт': 'covenant', 'международный': 'international', 'политический': 'political'}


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


def example():
    import ngram as ng
    ids, Q, tgt, con, _ = ng.load_tasks(ng.STREAMS); mem = ng.Memory(ids)
    l2i = json.loads((ROOT / 'data/tokenizer_v3/lemma2id.json').read_text(encoding='utf-8')); i2l = {v: k for k, v in l2i.items()}
    x = int(Q[EXAMPLE]); ctx = ids[x - 30:x]; S = mem.chain(ctx, x); steps = []
    for d, w in enumerate(S, 1):
        u, n = ng.vote(ids, w); steps.append({'n': len(w), 'top': [(i2l[int(a)], int(b)) for a, b in zip(u[:5], n[:5])], 'total': int(n.sum())})
    return [i2l[int(t)] for t in ctx[-6:]], steps


def word(w, lg):
    return WORDS_EN.get(w, w) if lg == 'en' else w


def fig1(L, lg, out, ex):
    words, steps = ex; D = len(steps)
    fig, ax = plt.subplots(figsize=(11, 5.6)); fig.subplots_adjust(bottom=0.27, top=0.84, left=0.09, right=0.97)
    n = [s['n'] for s in steps]; ax.bar(range(1, D + 1), n, 0.6, color=[MUTED] * (D - 1) + [BLUE]); ax.set_yscale('log'); ax.set_ylim(1, 4e5)
    for d, s in enumerate(steps, 1):
        w, k = s['top'][0]; ax.text(d, s['n'] * 1.4, f"{s['n']:,}".replace(',', ' ') + '\n' + L['f1_top'].format(w=word(w, lg), s=num(100 * k / s['total'], L, 0)), ha='center', fontsize=10.5)
    ax.set_xticks(range(1, D + 1)); ax.set_xticklabels([' '.join(word(w, lg) for w in words[-d:]) for d in range(1, D + 1)], fontsize=9.5)
    ax.set_xlabel(L['f1_x']); ax.set_ylabel(L['f1_y'])
    fig.text(0.09, 0.16, L['f1_q'] + ' '.join(word(w, lg) for w in words) + '   →   ' + L['f1_t'], fontsize=10.5, color=INK)
    finish(fig, ax, L, 'f1', out)


def anim(L, lg, out, ex):
    words, steps = ex; D = len(steps)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={'width_ratios': [1, 1.3]}); fig.subplots_adjust(bottom=0.2, top=0.8, left=0.07, right=0.97, wspace=0.45)
    frames = [d for d in range(D) for _ in range(7)] + [D - 1] * 7

    def step(i):
        d = frames[i]; s = steps[d]
        for a in axs:
            a.clear()
        a = axs[0]; a.axis('off'); a.set_xlim(0, 1); a.set_ylim(0, 1)
        for j, w in enumerate(words):
            on = j >= len(words) - d - 1
            a.text(0.02, 0.9 - j * 0.13, word(w, lg), fontsize=13, color=BLUE if on else MUTED, weight='bold' if on else 'normal')
        a.text(0.02, 0.9 - len(words) * 0.13, '→ ?', fontsize=13, color=ORANGE)
        a.text(0.55, 0.5, f"{s['n']:,}".replace(',', ' '), fontsize=20, weight='bold', color=INK); a.text(0.55, 0.42, L['f1_y'], fontsize=9.5, color=INK2)
        b = axs[1]; ww = [word(w, lg) for w, _ in s['top']][::-1]; vv = [100 * k / s['total'] for _, k in s['top']][::-1]
        b.barh(ww, vv, color=[MUTED] * (len(vv) - 1) + [BLUE]); b.set_xlim(0, 105); b.set_xlabel('%'); b.grid(axis='x', color=GRID)
        b.set_title(L['f2_x'] + f': {d + 1}', loc='left', fontsize=11, color=INK2)
    finish(fig, axs, L, 'an', None, grid=False)
    FuncAnimation(fig, step, frames=len(frames)).save(out, writer=PillowWriter(fps=6), dpi=100); plt.close(fig)


def fig2(L, out, G, K):
    fig, ax = plt.subplots(figsize=(10, 5.6)); fig.subplots_adjust(bottom=0.2, top=0.86, left=0.08, right=0.97); x = np.arange(len(BINS))
    for D, c, t, off in ((K, BLUE, L['fam'], -0.08), (G, ORANGE, L['unf'], 0.08)):
        B = D['по глубине']; v = [B[b]['@1'] for b in BINS]; lo = [B[b]['интервал 95 %'][0] for b in BINS]; hi = [B[b]['интервал 95 %'][1] for b in BINS]
        ax.errorbar(x + off, v, yerr=[np.subtract(v, lo), np.subtract(hi, v)], fmt='o-', color=c, lw=2.2, capsize=3, label=t)
        for i, q in enumerate(v):
            ax.annotate(num(q, L), (i + off, q), xytext=(-8 if c == BLUE else 8, 0), textcoords='offset points', ha='right' if c == BLUE else 'left', va='bottom' if c == BLUE else 'top', fontsize=9, color=c)
    ax.set_xticks(x); ax.set_xticklabels([b.split('-')[0] if b.split('-')[0] == b.split('-')[1] else b.replace('-', '–') for b in BINS]); ax.set_ylim(0, 112)
    ax.set_xlabel(L['f2_x']); ax.set_ylabel(L['acc']); ax.legend(frameon=False, loc='lower right')
    finish(fig, ax, L, 'f2', out)


def fig3(L, out, G, K):
    caps = ['1', '2', '3', '4', '5', '6', '8', '12']; fig, ax = plt.subplots(figsize=(10, 5.4)); fig.subplots_adjust(bottom=0.18, top=0.86, left=0.08, right=0.97)
    for D, c, t in ((K, BLUE, L['fam']), (G, ORANGE, L['unf'])):
        v = [D['предел глубины'][k]['all'][0] for k in caps]; ax.plot(range(len(caps)), v, 'o-', color=c, lw=2.4, label=t)
        for i, q in enumerate(v):
            ax.annotate(num(q, L), (i, q), xytext=(0, 9 if c == BLUE else -16), textcoords='offset points', ha='center', fontsize=9, color=c)
    ax.set_xticks(range(len(caps))); ax.set_xticklabels(caps); ax.set_ylim(0, 108); ax.set_xlabel(L['f3_x']); ax.set_ylabel(L['acc']); ax.legend(frameon=False, loc='center right')
    finish(fig, ax, L, 'f3', out)


def fig4(L, out, G, K):
    rules = ['strict', 'champion', 'same', 'hole']; fig, axs = plt.subplots(1, 2, figsize=(12, 5.4)); fig.subplots_adjust(bottom=0.24, top=0.84, left=0.07, right=0.98, wspace=0.15)
    for ax, D, c, t, lo in ((axs[0], K, BLUE, L['fam'], 85), (axs[1], G, ORANGE, L['unf'], 25)):
        v = [D['[UNK]'][r]['all'][0] for r in rules]; ax.bar(range(4), v, 0.6, color=[MUTED, c, c, c], alpha=1)
        for i, q in enumerate(v):
            ax.text(i, q + (lo and 0.3), num(q, L, 2), ha='center', va='bottom', fontsize=10)
        ax.set_ylim(lo, lo + (17 if lo == 85 else 7)); ax.set_xticks(range(4)); ax.set_xticklabels(L['f4_r'], fontsize=9); ax.set_title(t, loc='left', fontsize=12, color=INK2)
    axs[0].set_ylabel(L['acc'])
    finish(fig, axs, L, 'f4', out)


def fig5(L, out, K, C14):
    I = K['испорченный запрос']; fig, axs = plt.subplots(1, 3, figsize=(13.5, 5.8), gridspec_kw={'width_ratios': [1.3, 1.1, 0.7]})
    fig.subplots_adjust(bottom=0.24, top=0.82, left=0.06, right=0.99, wspace=0.18)
    keys = [('n-грамма', ORANGE), ('прощается 3', AQUA), ('прощается 5', VIOLET), ('облако, β = 32', BLUE)]
    for ax, kind, Ns, title in ((axs[0], 'заменено', [0, 1, 2, 3, 5, 8, 11], L['f5_p'][0]), (axs[1], 'выпало', [0, 1, 2, 3, 5, 8], L['f5_p'][1])):
        for (k, c), lab in zip(keys, L['f5_l']):
            if k == 'облако, β = 32' and kind == 'заменено':
                v = [C14[str(n)]['облако β=32']['среднее'] for n in Ns]
            else:
                v = [I['целый' if n == 0 else f'{kind} {n}'][k]['среднее'] for n in Ns]
            ax.plot(Ns, v, 'o-', color=c, lw=2.2, label=lab)
            dy = {'прощается 3': 5, 'прощается 5': -5}.get(k, 0) if kind == 'выпало' else 0
            ax.annotate(num(v[-1], L), (Ns[-1], v[-1]), xytext=(6, dy), textcoords='offset points', va='center', fontsize=9, color=c)
        ax.set_ylim(0, 106); ax.set_xticks(Ns); ax.set_xlabel(L['f5_x']); ax.set_title(title, loc='left', fontsize=12, color=INK2)
    axs[0].set_ylabel(L['acc'])
    sh = I['перемешаны все, кроме последнего']; v = [sh[k]['среднее'] for k, _ in keys]
    axs[2].bar(range(4), v, 0.6, color=[c for _, c in keys])
    for i, q in enumerate(v):
        axs[2].text(i, q + 1.5, num(q, L), ha='center', fontsize=9.5)
    axs[2].set_ylim(0, 106); axs[2].set_xticks(range(4)); axs[2].set_xticklabels(L['f5_s'], rotation=30, fontsize=9); axs[2].set_title(L['f5_p'][2], loc='left', fontsize=12, color=INK2)
    fig.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc='upper left', bbox_to_anchor=(0.05, 0.92), ncol=4, fontsize=9.5)
    finish(fig, axs, L, 'f5', out)


def fig6(L, out, M):
    pts = [k for k in M['gen']]; x = np.arange(len(pts))
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.6)); fig.subplots_adjust(bottom=0.22, top=0.84, left=0.06, right=0.98, wspace=0.17)
    ax = axs[0]
    for mode, key, c, t, ls in (('gen', 'all', ORANGE, L['f6_l'][0], '-'), ('gen', '300', MUTED, L['f6_l'][1], '--'), ('leak', 'all', BLUE, L['f6_l'][2], '-')):
        v = [M[mode][k][key][0] for k in pts]; ax.plot(x, v, 'o' + ls, color=c, lw=2.2, label=t)
        if key == 'all':
            for i in (0, len(v) - 1):
                ax.annotate(num(v[i], L, 2), (x[i], v[i]), xytext=(0, 9 if mode == 'leak' else -17), textcoords='offset points', ha='center', fontsize=9.5, color=c)
    ax.set_xticks(x); ax.set_xticklabels(pts); ax.set_ylim(0, 105); ax.set_xlabel(L['f6_x']); ax.set_ylabel(L['acc']); ax.legend(frameon=False, loc='center right', fontsize=9.5)
    groups = [['0-0', '1-1'], ['2-2', '3-3'], ['4-4', '5-5'], ['6-7', '8-11'], ['12-12']]; cols = ['#d9d7d1', MUTED, AQUA, BLUE, ORANGE]
    b = axs[1]; bottom = np.zeros(len(pts))
    for g, c, t in zip(groups, cols, L['f6_d']):
        v = np.array([100 * sum(M['gen'][k]['по глубине'].get(z, [0])[0] for z in g) / M['meta']['tasks'] for k in pts])
        b.bar(range(len(pts)), v, 0.7, bottom=bottom, color=c, label=t); bottom += v
    b.set_xticks(range(len(pts))); b.set_xticklabels(pts); b.set_ylim(0, 100); b.set_xlabel(L['f6_x']); b.set_ylabel(L['f6_y2']); b.set_title(L['f6_t2'], loc='left', fontsize=11, color=INK2)
    b.legend(frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0), fontsize=9); fig.subplots_adjust(right=0.9)
    finish(fig, axs, L, 'f6', out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'docs' / 'figures')); ap.add_argument('--lang', nargs='+', default=['ru', 'en'])
    ap.add_argument('--no-gif', action='store_true')
    a = ap.parse_args(); d = ROOT / 'data' / 'part15'
    G = json.loads((d / 'ngram_chunk2.json').read_text(encoding='utf-8')); K = json.loads((d / 'ngram_chunk2_leak.json').read_text(encoding='utf-8'))
    M = json.loads((d / 'ngram_memory_0-583.json').read_text(encoding='utf-8'))
    C14 = json.loads((ROOT / 'data/part14/closure_chunk2_leak.json').read_text(encoding='utf-8'))['noise']
    ex = example()
    for lg in a.lang:
        o = Path(a.out) / lg; o.mkdir(parents=True, exist_ok=True); L = T[lg]
        fig1(L, lg, o / 'p15_fig01_chain.png', ex); fig2(L, o / 'p15_fig02_depth.png', G, K); fig3(L, o / 'p15_fig03_cap.png', G, K)
        fig4(L, o / 'p15_fig04_unk.png', G, K); fig5(L, o / 'p15_fig05_damaged.png', K, C14); fig6(L, o / 'p15_fig06_memory.png', M)
        if not a.no_gif:
            anim(L, lg, o / 'p15_anim_chain.gif', ex)
        print('→', o)


if __name__ == '__main__':
    main()
