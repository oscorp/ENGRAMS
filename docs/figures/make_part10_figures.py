# -*- coding: utf-8 -*-
"""
make_part10_figures.py — рисунки части 10 («PMI без счётчиков»).

Запуск из корня репозитория:
    python docs/figures/make_part10_figures.py [--out docs/figures] [--lang ru en]

Рис. 1 — схема на числовом примере 3×3 (расчёт, не замер): две формы B и Y → log(B/Y) = b_c − a_t → e^PMI с одной постоянной.
Рис. 2 — восстановленный по двум формам PMI против точного, d = 1, выборка пар фрагмента 2 (data/part10/pmi_restore_chunk2.json).
Рис. 3 — сумма значений PMI: точный, восстановленный, одна форма без поправки; сдвиг нуля s и строгое произведение
         (data/part10/pmi_restore_chunk2.json, pmi_restore_train10-19.json; произведение — data/part09/).
Рис. 4 — разброс строчной поправки log(R_t·V/N): почему опора 1/V не годится как общая граница (pmi_restore_chunk2.json).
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
SH = [0, 1, 2, 3, 5, 10]

T = {
 'ru': {
  'f1_title': 'Две формы вместо счётчиков: остаётся одна постоянная, и её дают сами формы',
  'f1_panels': ['B: столбцы → строки (L1)\n= e^PMI / сумма строки', 'Y: строки → столбцы (L1)\n= e^PMI / сумма столбца',
                'ln(B/Y) = b_c − a_t\n(решаем центровкой)', 'B · e^(a_t) · λ = e^PMI\n(здесь λ = {lam})'],
  'f1_foot': 'Расчёт, не замер: счётчики M = [[3,1,0],[0,2,2],[1,1,4]], N = 14. Счётчики в B и Y уже не хранятся.\n'
             'Отношение двух форм зависит только от строки и столбца; решив его, получаем все поправки строк сразу. Остаётся одно число λ на всю таблицу.\n'
             'Его дают те же две формы: решаем Xᵀ·p̂ = 1 для X = B · e^(a_t), сумма p̂ равна λ. Уточнено 25.12.2026.',
  'f2_title': 'Восстановленный PMI совпадает с точным',
  'f2_x': 'точный PMI (по счётчикам)', 'f2_y': 'восстановленный по двум формам',
  'f2_leg': ['крупнейшая компонента носителя', 'малые компоненты: с постоянной крупнейшей — мимо (нужен свой якорь)'],
  'f2_foot': 'Настоящие данные: фрагмент 2, ранг d = 1, {k} случайных пар из {nnz} ненулевых. Постоянная — по известному N.\n'
             'На 15 ранговых матрицах фрагмента 2 отклонение от постоянной ≤ {dev}, нарушений порядка 0 из {pairs} сравнений.\n'
             'На полном корпусе (R01, R02, R08, R15, 256 млн ненулевых) — тоже 0 нарушений.',
  'f3_title': 'Где постоянная меняет ответ: сумма значений PMI',
  'f3_tl': 'Сумма PMI, z = 2', 'f3_tr': 'Сдвиг нуля: сумма (PMI + s), z = 0',
  'f3_lab': ['точный\nPMI', 'восстановлен\nпо двум формам', 'одна форма\nбез поправки', 'порог по доле\n«90 % выше»'],
  'f3_leg': ['gen (половины фрагмента 2)', 'leak'], 'f3_x': 'сдвиг s', 'f3_y': 'acc@1, %',
  'f3_rleg': ['leak, фрагмент 2', 'gen, фрагмент 2', 'gen, обучение 10–19', 'строгое произведение (s ≈ 230)'],
  'f3_foot': 'Настоящие данные: {n} задач, ранги 1–15. Нет пары — значение 0, то есть «как случайно». Восстановленный PMI даёт ровно те же числа, что точный;\n'
             'без поправки строки все значения отрицательны, и выигрывает кандидат, который есть в меньшем числе строк. Справа: чем больше сдвиг, тем важнее,\n'
             'у скольких слов контекста кандидат вообще есть; при s = 10 сумма уже равна строгому произведению части 8 (обучение 10–19: {f10} и {fp}).',
  'f4_title': 'Почему опора 1/V не годится как общая граница',
  'f4_x': 'поправка строки ln(R_t · V / N), нат', 'f4_y': 'доля пар',
  'f4_foot': 'Настоящие данные: фрагмент 2, d = 1, выборка пар. V·A (элемент, делённый на среднее по столбцу) = e^PMI · R_t·V/N: это PMI в предположении,\n'
             'что все слова контекста одинаково часты. Поправка разлетается от {p10} до {p90} (10-й и 90-й процентили):\n'
             'по закону Ципфа массы слов различаются на порядки.\n'
             'Граница V·A > 1 признаёт «выше среднего» {above} пар и совпадает со знаком PMI в {agree} — не лучше ответа «всегда да» (PMI > 0 у {pos}).',
 },
 'en': {
  'f1_title': 'Two forms instead of counts: one constant is left, and the forms themselves give it',
  'f1_panels': ['B: columns → rows (L1)\n= e^PMI / row sum', 'Y: rows → columns (L1)\n= e^PMI / column sum',
                'ln(B/Y) = b_c − a_t\n(solved by centring)', 'B · e^(a_t) · λ = e^PMI\n(here λ = {lam})'],
  'f1_foot': 'Computed, not measured: counts M = [[3,1,0],[0,2,2],[1,1,4]], N = 14. B and Y no longer hold the counts.\n'
             'The ratio of the two forms depends only on the row and the column; solving it gives all row corrections at once. One number λ remains for the whole table.\n'
             'The same two forms give it: solve Xᵀ·p̂ = 1 for X = B · e^(a_t); the sum of p̂ is λ. Refined 25.12.2026.',
  'f2_title': 'Restored PMI matches the exact one',
  'f2_x': 'exact PMI (from counts)', 'f2_y': 'restored from two forms',
  'f2_leg': ['largest component of the support', 'small components: with the largest one\'s constant — off (need their own anchor)'],
  'f2_foot': 'Real data: chunk 2, rank d = 1, {k} random pairs of {nnz} non-zeros. The constant comes from the known N.\n'
             'On 15 rank matrices of chunk 2 the deviation from a constant is ≤ {dev}, order violations 0 of {pairs} comparisons.\n'
             'On the whole corpus (R01, R02, R08, R15, 256 M non-zeros) — also 0 violations.',
  'f3_title': 'Where the constant changes the answer: sum of PMI values',
  'f3_tl': 'Sum of PMI, z = 2', 'f3_tr': 'Shifting zero: sum of (PMI + s), z = 0',
  'f3_lab': ['exact\nPMI', 'restored\nfrom two forms', 'one form\nno correction', 'threshold from\n"90% above"'],
  'f3_leg': ['gen (halves of chunk 2)', 'leak'], 'f3_x': 'shift s', 'f3_y': 'acc@1, %',
  'f3_rleg': ['leak, chunk 2', 'gen, chunk 2', 'gen, training 10–19', 'strict product (s ≈ 230)'],
  'f3_foot': 'Real data: {n} tasks, ranks 1–15. A missing pair counts as 0, i.e. "as by chance". Restored PMI gives exactly the same numbers as the exact one;\n'
             'without the row correction all values are negative, and the candidate present in fewer rows wins. Right: the larger the shift, the more it matters\n'
             'how many context words have the candidate at all; at s = 10 the sum already equals the strict product of part 8 (training 10–19: {f10} and {fp}).',
  'f4_title': 'Why the 1/V anchor fails as a global boundary',
  'f4_x': 'row correction ln(R_t · V / N), nats', 'f4_y': 'share of pairs',
  'f4_foot': 'Real data: chunk 2, d = 1, a sample of pairs. V·A (an element divided by its column mean) = e^PMI · R_t·V/N: PMI under the assumption\n'
             'that all context words are equally frequent. The correction spreads from {p10} to {p90} (10th and 90th percentiles):\n'
             'by Zipf\'s law word masses differ by orders of magnitude.\n'
             'The boundary V·A > 1 calls {above} of pairs "above average" and agrees with the sign of PMI in {agree} — no better than always answering "yes" (PMI > 0 for {pos}).',
 },
}


def fmt(x, lang, nd=2):
    s = f'{x:.{nd}f}'
    return s.replace('.', ',') if lang == 'ru' else s


def pct(x, lang, nd=1):
    return fmt(100 * x, lang, nd) + (' %' if lang == 'ru' else '%')


def sci(x, lang):
    m, e = f'{x:.1e}'.split('e')
    return (m.replace('.', ',') if lang == 'ru' else m) + '·10' + ''.join('⁰¹²³⁴⁵⁶⁷⁸⁹'[int(c)] if c.isdigit() else '⁻' for c in str(int(e)))


def load(name, part='part10'):
    p = ROOT / 'data' / part / name
    return json.load(open(p, encoding='utf-8')) if p.exists() else None


def example():
    R = M.sum(1); C = M.sum(0); N = M.sum(); nz = M > 0
    E = np.where(nz, M * N / np.outer(R, C), 0)
    B = np.where(nz, E / E.sum(1, keepdims=True), 0); Y = np.where(nz, E / E.sum(0, keepdims=True), 0)
    L = np.where(nz, np.log(np.where(nz, B, 1) / np.where(nz, Y, 1)), 0)
    r, c = np.nonzero(nz); a = np.zeros(3); b = np.zeros(3)
    for _ in range(500):
        a -= np.bincount(r, L[r, c] - b[c] + a[r], minlength=3) / np.bincount(r, minlength=3)
        b += np.bincount(c, L[r, c] - b[c] + a[r], minlength=3) / np.bincount(c, minlength=3)
    a -= a.mean()
    Ea = np.where(nz, B * np.exp(a)[:, None], 0)
    lam = (E[nz] / Ea[nz]).mean()
    return B, Y, L, Ea * lam, lam, a, b


def grid(ax, X, nz, lang, nd=3, hl=(0, 1)):
    ax.imshow(np.where(nz, 1, 0), cmap=matplotlib.colors.ListedColormap(['#ffffff', '#e9f1fb']), vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            s = '·' if not nz[i, j] else fmt(X[i, j], lang, nd).replace('-', '−')
            h = (i, j) == hl
            ax.text(j, i, s, ha='center', va='center', fontsize=12, color=ORANGE if h else INK, fontweight='bold' if h else 'normal')
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(GRID)


def fig1(lang, out):
    t = T[lang]; B, Y, L, E, lam, a, b = example(); nz = M > 0
    fig, axs = plt.subplots(1, 4, figsize=(15.5, 5.4)); fig.subplots_adjust(bottom=0.27, top=0.78, wspace=0.42)
    for k, (ax, X) in enumerate(zip(axs, (B, Y, L, E))):
        grid(ax, X, nz, lang)
        ttl = t['f1_panels'][k].replace('{lam}', fmt(lam, lang, 3))
        ax.set_title(ttl, fontsize=10.5)
        if k < 3:
            ax.annotate('', xy=(1.30, 0.5), xytext=(1.05, 0.5), xycoords='axes fraction', arrowprops=dict(arrowstyle='->', color=MUTED, lw=1.5))
    axs[2].text(1.0, 1.04 + 0 * a[0], '', transform=axs[2].transAxes)
    fig.suptitle(t['f1_title'], fontsize=15, fontweight='bold', x=0.03, ha='left')
    fig.text(0.03, 0.03, t['f1_foot'], fontsize=9, color=INK2)
    fig.savefig(out / 'p10_fig01_two_forms.png', dpi=150); plt.close(fig)


def fig2(lang, out, c2):
    t = T[lang]; s = c2['scatter_d1']; x = np.array(s['pmi']); y = np.array(s['restored']); m = np.array(s['in_largest'])
    rs = c2['restore_chunk2']
    fig, ax = plt.subplots(figsize=(8.6, 7.6)); fig.subplots_adjust(bottom=0.22, top=0.90, left=0.12)
    ax.scatter(x[m], y[m], s=4, color=BLUE, alpha=0.35, label=t['f2_leg'][0], rasterized=True)
    if (~m).any():
        ax.scatter(x[~m], y[~m], s=14, color=ORANGE, label=t['f2_leg'][1])
    lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls='--')
    ax.set_xlabel(t['f2_x']); ax.set_ylabel(t['f2_y']); ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, loc='upper left', markerscale=3)
    fig.suptitle(t['f2_title'], fontsize=15, fontweight='bold', x=0.03, ha='left')
    dev = max(e['max_dev_from_const'] for e in rs.values()); pairs = sum(e['order_pairs'] for e in rs.values())
    sep = ' ' if lang == 'ru' else ','
    fig.text(0.03, 0.03, t['f2_foot'].format(k=f'{len(x):,}'.replace(',', sep), nnz=f"{rs['1']['nnz']:,}".replace(',', sep),
                                             dev=sci(dev, lang), pairs=f'{pairs:,}'.replace(',', sep)), fontsize=8.6, color=INK2)
    fig.savefig(out / 'p10_fig02_restored.png', dpi=150); plt.close(fig)


def fig3(lang, out, c2, f, p9g, p9l, p9f):
    t = T[lang]; sg = c2['sum_pmi']['gen']; sl = c2['sum_pmi']['leak']
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.6)); fig.subplots_adjust(bottom=0.27, top=0.86, wspace=0.2)
    keys = ['pmi', 'restored', 'one_order', 'share90']; xx = np.arange(4); bw = 0.38
    ax = axs[0]
    vg = [sg[f'{k} z=2']['acc1'] for k in keys]; vl = [sl[f'{k} z=2']['acc1'] for k in keys]
    ax.bar(xx - bw / 2, vg, bw, color=BLUE, label=t['f3_leg'][0]); ax.bar(xx + bw / 2, vl, bw, color=ORANGE, label=t['f3_leg'][1])
    for i in range(4):
        ax.text(xx[i] - bw / 2, vg[i] + 0.15, fmt(vg[i], lang), ha='center', fontsize=9)
        ax.text(xx[i] + bw / 2, vl[i] + 0.15, fmt(vl[i], lang), ha='center', fontsize=9)
    ax.set_xticks(xx); ax.set_xticklabels(t['f3_lab'], fontsize=9.5); ax.set_ylabel(t['f3_y'])
    ax.set_title(t['f3_tl'], loc='left', fontsize=12); ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(0.0, 0.92)); ax.grid(axis='y', color=GRID, lw=0.6)
    ax = axs[1]; xs = np.arange(len(SH))
    def key(s): return 'pmi z=0' if s == 0 else f'pmi+{s} z=0'
    ax.plot(xs, [sl[key(s)]['acc1'] for s in SH], '-o', color=ORANGE, label=t['f3_rleg'][0])
    ax.plot(xs, [sg[key(s)]['acc1'] for s in SH], '-o', color=BLUE, label=t['f3_rleg'][1])
    if f:
        fg = f['sum_pmi']['gen']
        ax.plot(xs, [fg[key(s)]['acc1'] for s in SH], ':D', color=BLUE, label=t['f3_rleg'][2])
    xp = len(SH) + 0.4
    ax.scatter([xp], [p9l['results']['pmi prod z=0']['acc1']], marker='*', s=160, color=ORANGE, zorder=5)
    ax.scatter([xp], [p9g['results']['pmi prod z=0']['acc1']], marker='*', s=160, color=BLUE, zorder=5, label=t['f3_rleg'][3])
    if p9f:
        ax.scatter([xp], [p9f['results']['pmi prod z=0']['acc1']], marker='*', s=160, facecolor='none', edgecolor=BLUE, zorder=5)
    ax.set_xticks(list(xs) + [xp]); ax.set_xticklabels([str(s) for s in SH] + ['≈230'])
    ax.set_xlabel(t['f3_x']); ax.set_ylabel(t['f3_y']); ax.set_title(t['f3_tr'], loc='left', fontsize=12)
    ax.legend(frameon=False, fontsize=9.5); ax.grid(color=GRID, lw=0.6)
    fig.suptitle(t['f3_title'], fontsize=15, fontweight='bold', x=0.03, ha='left')
    f10 = fmt(f['sum_pmi']['gen']['pmi+10 z=0']['acc1'], lang) if f else '—'
    fp = fmt(p9f['results']['pmi prod z=0']['acc1'], lang) if p9f else '—'
    fig.text(0.03, 0.03, t['f3_foot'].format(n=sg['pmi z=0']['n'], f10=f10, fp=fp), fontsize=8.8, color=INK2)
    fig.savefig(out / 'p10_fig03_sum_shift.png', dpi=150); plt.close(fig)


def fig4(lang, out, c2):
    t = T[lang]; rs = np.array(c2['scatter_d1']['rowshift']); e = c2['restore_chunk2']['1']
    fig, ax = plt.subplots(figsize=(11, 6.6)); fig.subplots_adjust(bottom=0.30, top=0.88)
    ax.hist(rs, bins=60, color=VIOLET, alpha=0.8, weights=np.ones(len(rs)) / len(rs))
    ax.axvline(0, color=INK, lw=1)
    p10, p50, p90 = e['anchor_1V_rowshift_p10_p50_p90']
    for v in (p10, p90):
        ax.axvline(v, color=MUTED, lw=1, ls='--')
    ax.set_xlabel(t['f4_x']); ax.set_ylabel(t['f4_y']); ax.grid(axis='y', color=GRID, lw=0.6)
    fig.suptitle(t['f4_title'], fontsize=15, fontweight='bold', x=0.03, ha='left')
    fig.text(0.03, 0.03, t['f4_foot'].format(p10=fmt(p10, lang, 1).replace('-', '−'), p90=fmt(p90, lang, 1), above=pct(e['anchor_1V_share_above'], lang),
                                             agree=pct(e['anchor_1V_sign_agree_with_pmi'], lang), pos=pct(e['share_pmi_pos'], lang)),
             fontsize=8.8, color=INK2)
    fig.savefig(out / 'p10_fig04_anchor.png', dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'docs' / 'figures'))
    ap.add_argument('--lang', nargs='+', default=['ru', 'en'])
    a = ap.parse_args()
    c2 = load('pmi_restore_chunk2.json'); f = load('pmi_restore_train10-19.json')
    p9g = load('norm_pmi_chunk2.json', 'part09'); p9l = load('norm_pmi_chunk2_leak.json', 'part09'); p9f = load('norm_pmi_train10-19.json', 'part09')
    for lang in a.lang:
        out = Path(a.out) / lang; out.mkdir(parents=True, exist_ok=True)
        fig1(lang, out); fig2(lang, out, c2); fig3(lang, out, c2, f, p9g, p9l, p9f); fig4(lang, out, c2)
        print('рисунки:', out)


if __name__ == '__main__':
    main()
