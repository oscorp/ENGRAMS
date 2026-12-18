# -*- coding: utf-8 -*-
"""
make_part11_figures.py — рисунки части 11 («Вектор G»).

Запуск из корня репозитория:
    python docs/figures/make_part11_figures.py [--out docs/figures] [--lang ru en]

Рис. 1 — веса слов в раскрытой формуле G по расстоянию (n = 5, 15, 30, 60) рядом с весами Ципфа z = 1, 2 (расчёт, не замер).
Рис. 2 — «И» и память: доля задач, где верное слово прошло проверку, и точность G в этих задачах, по числу слов в «И».
Рис. 3 — точность по числу слов в «И»: G и опорная строка «биграмма», leak и gen.
Рис. 4 — масштаб показателя c·a(n), постоянный показатель α и веса Ципфа на том же пересечении.
Данные: data/part11/g_vector_train10-19[_leak].json (полный масштаб), если их нет — data/part11/g_vector_chunk2[_leak].json.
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
BKEYS = ['(1, 3)', '(4, 7)', '(8, 11)', '(12, 15)']
BLAB = ['1–3', '4–7', '8–11', '12–15']

T = {
 'ru': {
  'f1_title': 'Раскрытая формула G: кто сколько весит',
  'f1_x': 'расстояние слова до пропуска d', 'f1_y': 'доля веса (сумма = 1)',
  'f1_leg': 'G, n = {n}', 'f1_z': 'Ципф z = {z}',
  'f1_foot': 'Расчёт, не замер. log G = Σ w_d · log v_d; w — произведение делителей 1/p после слова. Слов в «И» — min(n, 15), n — длина левого контекста.\n'
             'При n = 15 ближайшее слово весит в 5–6 раз больше второго, третье — почти ничего; при n = 60 — вдвое больше второго.\n'
             'Дальние слова почти не влияют на порядок, но всё ещё решают, кто вообще допущен: ноль в их строке выбрасывает кандидата.',
  'f2_title': '«И» проверяет по памяти: верное слово должно пройти проверку',
  'f2_l': 'верное слово прошло проверку, % задач', 'f2_r': 'G угадал, % задач, где прошло',
  'f2_x': 'слов в «И»', 'f2_leg': ['gen, {g}', 'leak'],
  'f2_foot': 'Настоящие данные: {n} задач фрагмента 2, ранги 1–15, строки L2. Слева: чем больше слов в проверке, тем реже незнакомое сочетание\n'
             'встречалось в памяти, и верное слово выбывает. Справа: если верное слово прошло проверку, G угадывает тем чаще, чем больше слов проверило.\n'
             'На знакомом тексте (leak) верное слово проходит всегда.',
  'f3_title': 'Точность по числу слов в «И»',
  'f3_y': 'acc@1, %', 'f3_x': 'слов в «И» (группы задач)',
  'f3_leg': ['G, leak', 'G, gen', 'биграмма (опора), leak', 'биграмма (опора), gen'],
  'f3_foot': 'Настоящие данные: {src}. Столбцы — разные группы задач по длине контекста до начала предложения.\n'
             'Биграмма — опорная строка: всегда одно последнее слово, без проверки другими; её точность меняется только потому, что задачи в группах разные.\n'
             'Разница между G и опорой на тех же задачах — вклад проверки другими словами.',
  'f4_title': 'Подбор показателя — второстепенная ручка',
  'f4_x': 'масштаб показателя c (c = 1 — чемпион)', 'f4_y': 'acc@1, %',
  'f4_leg': ['G, leak', 'G, gen'], 'f4_pts': ['α = 0,9', 'Ципф z = 2'],
  'f4_foot': 'Настоящие данные: {src}. c = 0 — нет затухания (все делители 1): заметно хуже. От 0,5 до 8 — почти плато.\n'
             'Точки справа — те же задачи с постоянным показателем α и с весами Ципфа части 8 на том же пересечении.',
  'src_full': 'обучение 10–19 (gen) и 2 + 10–19 (leak), 2 820 задач фрагмента 2',
  'src_c2': 'фрагмент 2: половины (gen) и весь (leak), 2 820 задач',
  'g_half': 'половина фрагмента 2', 'g_full': 'фрагменты 10–19',
 },
 'en': {
  'f1_title': 'G unrolled: who weighs how much',
  'f1_x': 'distance d from word to the gap', 'f1_y': 'share of weight (sum = 1)',
  'f1_leg': 'G, n = {n}', 'f1_z': 'Zipf z = {z}',
  'f1_foot': 'Computed, not measured. log G = Σ w_d · log v_d; w is the product of divisors 1/p after the word. Words in «AND»: min(n, 15), n is the left context length.\n'
             'At n = 15 the nearest word weighs 5–6 times the second one, the third almost nothing; at n = 60 twice the second.\n'
             'Far words barely affect the order, but they still decide who is admitted at all: a zero in their row drops the candidate.',
  'f2_title': '«AND» checks against memory: the right word must pass',
  'f2_l': 'right word passed the check, % of tasks', 'f2_r': 'G correct, % of tasks where it passed',
  'f2_x': 'words in «AND»', 'f2_leg': ['gen, {g}', 'leak'],
  'f2_foot': 'Real data: {n} tasks of chunk 2, ranks 1–15, L2 rows. Left: the more words in the check, the less often an unseen combination\n'
             'occurred in memory, and the right word drops out. Right: when the right word passed, G is correct more often the more words checked it.\n'
             'On familiar text (leak) the right word always passes.',
  'f3_title': 'Accuracy by number of words in «AND»',
  'f3_y': 'acc@1, %', 'f3_x': 'words in «AND» (task groups)',
  'f3_leg': ['G, leak', 'G, gen', 'bigram (reference), leak', 'bigram (reference), gen'],
  'f3_foot': 'Real data: {src}. Columns are different task groups by context length to the sentence start.\n'
             'The bigram is a reference line: always one last word, no check by others; its accuracy changes only because the tasks differ.\n'
             'The gap between G and the reference on the same tasks is what the check by other words adds.',
  'f4_title': 'Tuning the exponent is a secondary knob',
  'f4_x': 'exponent scale c (c = 1 — champion)', 'f4_y': 'acc@1, %',
  'f4_leg': ['G, leak', 'G, gen'], 'f4_pts': ['α = 0.9', 'Zipf z = 2'],
  'f4_foot': 'Real data: {src}. c = 0 means no decay (all divisors 1): clearly worse. From 0.5 to 8 — nearly flat.\n'
             'Points on the right: the same tasks with a constant exponent α and with part-8 Zipf weights on the same intersection.',
  'src_full': 'training on chunks 10–19 (gen) and 2 + 10–19 (leak), 2,820 tasks of chunk 2',
  'src_c2': 'chunk 2: halves (gen) and whole (leak), 2,820 tasks',
  'g_half': 'half of chunk 2', 'g_full': 'chunks 10–19',
 },
}


def amp_of(n):
    return 1.0 if n < 3 else 3.895 / (n - 2.633) ** 0.941


def closed(n, m=15):
    ps = [amp_of(n) * k + 1.0 for k in range(m)]
    return np.array([np.prod([1.0 / ps[j] for j in range(max(k, 1), m)]) for k in range(m)])


def load():
    d = ROOT / 'data' / 'part11'
    full = (d / 'g_vector_train10-19.json').exists() and (d / 'g_vector_train10-19_leak.json').exists()
    tag = 'g_vector_train10-19' if full else 'g_vector_chunk2'
    gen = json.loads((d / f'{tag}.json').read_text(encoding='utf-8'))
    leak = json.loads((d / f'{tag}_leak.json').read_text(encoding='utf-8'))
    return gen, leak, full


def foot(fig, text):
    fig.text(0.01, 0.01, text, fontsize=8.5, color=INK2, va='bottom', ha='left')


def fig1(L, out):
    fig, ax = plt.subplots(figsize=(10, 6.2)); fig.subplots_adjust(bottom=0.27, top=0.9)
    d = np.arange(1, 16)
    for n, col in [(5, VIOLET), (15, BLUE), (30, AQUA), (60, ORANGE)]:
        w = closed(n, min(n, 15))[::-1]; w = w / w.sum()      # от ближнего (d = 1) к дальнему
        ax.plot(d[:len(w)], w, '-o', color=col, ms=4, lw=2, label=L['f1_leg'].format(n=n))
    for z, ls in [(1, ':'), (2, '--')]:
        w = (1.0 / d) ** z; w = w / w.sum()
        ax.plot(d, w, ls, color=MUTED, lw=1.6, label=L['f1_z'].format(z=z))
    ax.set_xlabel(L['f1_x']); ax.set_ylabel(L['f1_y']); ax.set_xticks(d)
    ax.grid(axis='y', color=GRID); ax.legend(frameon=False)
    ax.set_title(L['f1_title'], loc='left', fontsize=14, color=INK)
    foot(fig, L['f1_foot']); fig.savefig(out, dpi=150); plt.close(fig)


def fig2(L, out, gen, leak, full):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.8)); fig.subplots_adjust(bottom=0.25, top=0.85, wspace=0.25)
    x = np.arange(4)
    bg = gen['stats']['by_rows_strict']; bl = leak['stats']['by_rows_strict']
    g = L['g_full'] if full else L['g_half']
    for ax, key, title in [(a1, 'target_in_support', L['f2_l']), (a2, 'acc1_when_in_support', L['f2_r'])]:
        vg = [bg[k][key] for k in BKEYS]; vl = [bl[k][key] for k in BKEYS]
        ax.bar(x - 0.2, vg, 0.38, color=BLUE, label=L['f2_leg'][0].format(g=g))
        ax.bar(x + 0.2, vl, 0.38, color=ORANGE, label=L['f2_leg'][1])
        for i in range(4):
            ax.text(x[i] - 0.2, vg[i] + 1, f'{vg[i]:.0f}', ha='center', fontsize=9, color=INK2)
            ax.text(x[i] + 0.2, vl[i] + 1, f'{vl[i]:.0f}', ha='center', fontsize=9, color=INK2)
        ax.set_xticks(x); ax.set_xticklabels(BLAB); ax.set_xlabel(L['f2_x']); ax.set_ylim(0, 125)
        ax.set_title(title, loc='left', fontsize=11, color=INK2); ax.grid(axis='y', color=GRID)
    a1.legend(frameon=False, loc='upper center', ncol=2, fontsize=9.5)
    fig.suptitle(L['f2_title'], x=0.01, ha='left', fontsize=14, color=INK)
    n = gen['stats']['tasks_with_rows']
    foot(fig, L['f2_foot'].format(n=f'{n:,}'.replace(',', ' '))); fig.savefig(out, dpi=150); plt.close(fig)


def fig3(L, out, gen, leak, src):
    fig, ax = plt.subplots(figsize=(10, 6.2)); fig.subplots_adjust(bottom=0.25, top=0.9)
    x = np.arange(4)
    def br(js, name): return [js['results'][name]['by_rows'][k][1] for k in BKEYS]
    ax.plot(x, br(leak, 'G strict c=1'), '-o', color=ORANGE, lw=2.4, label=L['f3_leg'][0])
    ax.plot(x, br(gen, 'G strict c=1'), '-o', color=BLUE, lw=2.4, label=L['f3_leg'][1])
    ax.plot(x, br(leak, 'биграмма (d=1)'), '--', color=ORANGE, lw=1.4, alpha=0.7, label=L['f3_leg'][2])
    ax.plot(x, br(gen, 'биграмма (d=1)'), '--', color=BLUE, lw=1.4, alpha=0.7, label=L['f3_leg'][3])
    ax.set_xticks(x); ax.set_xticklabels(BLAB); ax.set_xlabel(L['f3_x']); ax.set_ylabel(L['f3_y'])
    ax.grid(axis='y', color=GRID); ax.legend(frameon=False); ax.set_ylim(0, None)
    ax.set_title(L['f3_title'], loc='left', fontsize=14, color=INK)
    foot(fig, L['f3_foot'].format(src=src)); fig.savefig(out, dpi=150); plt.close(fig)


def fig4(L, out, gen, leak, src):
    fig, ax = plt.subplots(figsize=(10, 6.2)); fig.subplots_adjust(bottom=0.22, top=0.9)
    cs = [0, 0.5, 1, 2, 4, 8]; x = np.arange(len(cs))
    for js, col, lab in [(leak, ORANGE, L['f4_leg'][0]), (gen, BLUE, L['f4_leg'][1])]:
        y = [js['results'][f'G strict c={c:g}']['acc1'] for c in cs]
        ax.plot(x, y, '-o', color=col, lw=2.4, label=lab)
        pa = js['results']['G alpha=0.9']['acc1']; pz = js['results']['Ципф strict z=2']['acc1']
        ax.plot([len(cs) + 0.3], [pa], 'D', color=col, ms=7); ax.plot([len(cs) + 1.1], [pz], 's', color=col, ms=7)
    ax.set_xticks(list(x) + [len(cs) + 0.3, len(cs) + 1.1])
    ax.set_xticklabels([f'{c:g}' for c in cs] + L['f4_pts'])
    ax.set_xlabel(L['f4_x']); ax.set_ylabel(L['f4_y']); ax.grid(axis='y', color=GRID); ax.legend(frameon=False, loc='center right')
    ax.set_ylim(0, None)
    ax.set_title(L['f4_title'], loc='left', fontsize=14, color=INK)
    foot(fig, L['f4_foot'].format(src=src)); fig.savefig(out, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'docs' / 'figures'))
    ap.add_argument('--lang', nargs='+', default=['ru', 'en'])
    a = ap.parse_args()
    gen, leak, full = load()
    for lang in a.lang:
        L = T[lang]; o = Path(a.out) / lang; o.mkdir(parents=True, exist_ok=True)
        src = L['src_full'] if full else L['src_c2']
        fig1(L, o / 'p11_fig01_weights.png')
        fig2(L, o / 'p11_fig02_and_memory.png', gen, leak, full)
        fig3(L, o / 'p11_fig03_by_words.png', gen, leak, src)
        fig4(L, o / 'p11_fig04_exponent.png', gen, leak, src)
        print(lang, '→', o)


if __name__ == '__main__':
    main()
