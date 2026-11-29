# -*- coding: utf-8 -*-
"""
make_part05_figures.py — рисунки части 5 («Почему леммы, а не BPE и не слоги»).

Запуск из корня репозитория:
    python docs/figures/make_part05_figures.py [--out docs/figures] [--lang ru en]

Рис. 1 — одно предложение тремя способами. Всё считается программой при сборке
         рисунка: куски BPE — data/tokenizer_bpe/tokenizer.json, слоги — правило
         из scripts/part05/probe_syllab_check_v1.py (после починки «ь»), леммы —
         spaCy ru_core_news_lg. Само предложение — пример.
Рис. 2 — сколько кусков BPE приходится на слово: настоящие данные фрагмента 2
         (data/part05/continuation_share_chunk2.json, пересчитывается
         scripts/part05/bpe_continuation_share.py) и схема «продолжение слова».
Рис. 3 — слоги: формы одного слова по слогам (формы — pymorphy3, слоги — правило
         пробы) и итог проверки: 56,75 % общих сегментов при пороге 60 %.
Нужны numpy, matplotlib, tokenizers, spacy (+ ru_core_news_lg), pymorphy3.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'part05'))
from probe_syllab_check_v1 import split_починенный  # noqa: E402

SURF = '#fcfcfb'; INK = '#0b0b0b'; INK2 = '#52514e'; MUTED = '#9a9893'
GRID = '#e6e5e1'; BLUE = '#2a78d6'; ORANGE = '#eb6834'; AQUA = '#1baf7a'
BLUE_L = '#cfe0f6'; ORANGE_L = '#fad6c6'; AQUA_L = '#c9eedf'; GREY_L = '#ecebe8'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.facecolor': SURF, 'figure.facecolor': SURF,
    'savefig.facecolor': SURF, 'axes.spines.top': False, 'axes.spines.right': False,
})

SENTENCE = 'Жители Тобольска гордились тобольскими соборами.'
LEXEME = 'тобольск'
CONTRAST = 'характеристика'
SYLLAB = {'share': 56.75, 'threshold': 60.0, 'words': 1_573_705}   # исходный прогон пробы, 18.08.2026

T = {
 'ru': {
  'f1_title': 'Одно предложение — три единицы',
  'f1_rows': ['BPE\n(32 041 токен)', 'слоги', 'леммы\n(словарь v3)'],
  'f1_note': ['{n} кусков; цвет — куски одного слова', '{n} слогов', '{n} объектов'],
  'f1_foot': 'Куски BPE, слоги и леммы посчитаны программой при сборке рисунка; предложение — пример.\n'
             'BPE режет внутри слова и по-разному режет «Тобольска» и «тобольскими»; леммы склеивают формы в один объект.',
  'f2_title': 'Сколько кусков BPE приходится на одно слово',
  'f2_x': 'кусков в слове', 'f2_y': 'доля слов, %',
  'f2_box': '{c} % токенов продолжают\nуже начатое слово\n{s} % слов разрезаны\nна 2 и более куска',
  'f2_scheme': 'пример: «Тобольска»',
  'f2_tok': ['Тоб', 'оль', 'ска'], 'f2_lab': ['начало\nслова', 'продолжение', 'продолжение'],
  'f2_foot': 'Настоящие данные: фрагмент 2 корпуса v3, {t} токенов, {w} слов, токенизатор BPE на 32 041 токен.\n'
             'Предсказать «оль» после «Тоб» легче, чем следующее слово: по токенам такой ответ засчитывается так же.',
  'f3_title': 'Слоги: формы одного слова не сходятся',
  'f3_common': 'общий сегмент', 'f3_share': 'общих сегментов у форм: {p} %',
  'f3_bar_t': 'Проверка на {w} словах', 'f3_bar': 'среднее по 3 000 лексем', 'f3_thr': 'порог 60 %,\nобъявленный до счёта',
  'f3_foot': 'Формы — pymorphy3, слоги — правило пробы после починки «ь». Окончание перестраивает слогораздел хвоста слова,\n'
             'поэтому у «Тобольск» с формами общий только первый слог. Итог исходного прогона: 56,75 % < 60 %, слоговый путь отклонён.',
 },
 'en': {
  'f1_title': 'One sentence, three units',
  'f1_rows': ['BPE\n(32,041 tokens)', 'syllables', 'lemmas\n(v3 vocabulary)'],
  'f1_note': ['{n} pieces; colour = pieces of one word', '{n} syllables', '{n} objects'],
  'f1_foot': 'BPE pieces, syllables and lemmas are computed by the program when the figure is built; the sentence is an example.\n'
             'BPE cuts inside words and cuts "Tobolska" and "tobolskimi" differently; lemmas merge the forms into one object.',
  'f2_title': 'How many BPE pieces one word takes',
  'f2_x': 'pieces per word', 'f2_y': 'share of words, %',
  'f2_box': '{c}% of tokens continue\na word already started\n{s}% of words are cut\ninto 2 or more pieces',
  'f2_scheme': 'example: "Tobolska" (of Tobolsk)',
  'f2_tok': ['Тоб', 'оль', 'ска'], 'f2_lab': ['word\nstart', 'continuation', 'continuation'],
  'f2_foot': 'Real data: chunk 2 of the v3 corpus, {t} tokens, {w} words, BPE tokenizer with 32,041 tokens.\n'
             'Predicting "оль" after "Тоб" is easier than predicting the next word, yet per-token scoring counts it the same.',
  'f3_title': 'Syllables: forms of one word do not converge',
  'f3_common': 'shared segment', 'f3_share': 'segments shared by all forms: {p}%',
  'f3_bar_t': 'Check on {w} words', 'f3_bar': 'mean over 3,000 lexemes', 'f3_thr': '60% threshold,\ndeclared before counting',
  'f3_foot': 'Forms from pymorphy3, syllables from the probe rule after the soft-sign fix. The ending rebuilds the syllable split of the\n'
             'word tail, so "Tobolsk" shares only its first syllable with its forms. Original run: 56.75% < 60%, syllables rejected.',
 },
}


def num(x, t, d=1):
    s = f'{x:,.{d}f}'
    return s.replace(',', ' ').replace('.', ',') if t is T['ru'] else s


def inum(x, t):
    s = f'{x:,}'
    return s.replace(',', ' ') if t is T['ru'] else s


def box(ax, x, y, w, h, text, fc, ec, fs=10, color=INK, weight='normal'):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.02,rounding_size=0.06',
                                fc=fc, ec=ec, lw=1))
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, color=color, weight=weight)


def units():
    from tokenizers import Tokenizer
    import spacy
    tok = Tokenizer.from_file(str(ROOT / 'data/tokenizer_bpe/tokenizer.json'))
    enc = tok.encode(SENTENCE)
    words, pos = [], 0
    for w in SENTENCE.replace('.', ' .').split():
        a = SENTENCE.index(w, pos); words.append((a, a + len(w))); pos = a + len(w)
    bpe = []
    for a, b in enc.offsets:
        piece = SENTENCE[a:b].strip()
        s = a + (len(SENTENCE[a:b]) - len(SENTENCE[a:b].lstrip()))
        wi = next(i for i, (x, y) in enumerate(words) if x <= s < y)
        bpe.append((piece, wi))
    syl = []
    for wi, (a, b) in enumerate(words):
        w = SENTENCE[a:b]
        parts = split_починенный(w.lower()) if w.isalpha() else [w]
        syl += [(p, wi) for p in parts]
    nlp = spacy.load('ru_core_news_lg')
    lem = []
    for t in nlp(SENTENCE):
        wi = next(i for i, (x, y) in enumerate(words) if x <= t.idx < y)
        lem.append((t.lemma_.lower() if t.is_alpha else t.text, wi))
    return bpe, syl, lem, len(words)


def fig1(t, data, out):
    bpe, syl, lem, nw = data
    pal = [BLUE_L, ORANGE_L, AQUA_L, '#e8dcf5', '#f6e7b8', GREY_L]
    fig, ax = plt.subplots(figsize=(12.5, 4.9))
    ax.axis('off'); ax.set_xlim(-0.3, 12.3); ax.set_ylim(-0.95, 3.55)
    rows = [bpe, syl, lem]
    ys = [2.75, 1.6, 0.45]
    for y, row, lab, note in zip(ys, rows, t['f1_rows'], t['f1_note']):
        ax.text(-0.2, y, lab, ha='left', va='center', fontsize=10, color=INK2)
        x = 1.75
        for piece, wi in row:
            wd = max(0.42, 0.115 * len(piece) + 0.22)
            box(ax, x + wd / 2, y, wd, 0.58, piece, pal[wi % len(pal)], GRID, fs=10)
            x += wd + 0.06
            if row is not lem:
                pass
        ax.text(12.25, y - 0.42, note.format(n=len(row)), ha='right', va='center', fontsize=8.5, color=MUTED)
    ax.set_title(t['f1_title'], loc='left', fontsize=13, weight='bold', color=INK)
    fig.text(0.012, 0.03, t['f1_foot'], fontsize=8.5, color=INK2, ha='left')
    fig.savefig(out / 'p5_fig01_three_units.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def fig2(t, share, out):
    dist = share['распределение_кусков']
    words = share['буквенных_слов']
    ks = [1, 2, 3, 4, 5]
    vals = [100 * dist.get(str(k), 0) / words for k in ks]
    rest = 100 * sum(v for k, v in dist.items() if int(k) >= 6) / words
    labels = [str(k) for k in ks] + ['6+']
    vals.append(rest)
    fig = plt.figure(figsize=(12.0, 5.0))
    ax = fig.add_axes([0.07, 0.2, 0.5, 0.66])
    bars = ax.bar(labels, vals, color=[BLUE] + [ORANGE] * 5, width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, num(v, t), ha='center', fontsize=9, color=INK2)
    ax.set_xlabel(t['f2_x']); ax.set_ylabel(t['f2_y']); ax.set_ylim(0, max(vals) * 1.18)
    ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title(t['f2_title'], loc='left', fontsize=13, weight='bold')
    ax.text(5.4, max(vals) * 0.95, t['f2_box'].format(c=num(share['доля_продолжений_%'], t), s=num(share['слов_из_2+_токенов_%'], t)),
            ha='right', va='top', fontsize=10, color=INK,
            bbox=dict(boxstyle='round,pad=0.5', fc=SURF, ec=GRID))
    sx = fig.add_axes([0.62, 0.2, 0.36, 0.66]); sx.axis('off'); sx.set_xlim(0, 3.6); sx.set_ylim(0, 3)
    sx.text(0.05, 2.75, t['f2_scheme'], fontsize=10, color=INK2)
    for i, (p, lab) in enumerate(zip(t['f2_tok'], t['f2_lab'])):
        fc = BLUE_L if i == 0 else ORANGE_L
        box(sx, 0.6 + i * 1.15, 1.75, 0.95, 0.6, p, fc, GRID, fs=12)
        sx.text(0.6 + i * 1.15, 1.05, lab, ha='center', va='center', fontsize=9, color=INK2)
    fig.text(0.012, 0.03, t['f2_foot'].format(t=inum(share['токенов'], t), w=inum(words, t)),
             fontsize=8.5, color=INK2, ha='left')
    fig.savefig(out / 'p5_fig02_bpe_pieces.png', dpi=150)
    plt.close(fig)


def lexeme_rows(word, n=5):
    import pymorphy3
    m = pymorphy3.MorphAnalyzer()
    forms = []
    for f in m.parse(word)[0].lexeme:
        if f.word not in forms:
            forms.append(f.word)
        if len(forms) == n:
            break
    segs = [split_починенный(f) for f in forms]
    common = set.intersection(*[set(s) for s in segs])
    share = 100 * len(common) / (sum(len(s) for s in segs) / len(segs))
    return forms, segs, common, share


def fig3(t, out):
    fig = plt.figure(figsize=(12.0, 5.4))
    ax = fig.add_axes([0.02, 0.17, 0.62, 0.72]); ax.axis('off')
    ax.set_xlim(0, 9); ax.set_ylim(-0.2, 6.4)
    y = 6.0
    for word in (LEXEME, CONTRAST):
        forms, segs, common, share = lexeme_rows(word)
        for f, s in zip(forms, segs):
            x = 0.2
            for seg in s:
                wd = 0.17 * len(seg) + 0.3
                box(ax, x + wd / 2, y, wd, 0.42, seg, AQUA_L if seg in common else GREY_L, GRID, fs=10)
                x += wd + 0.05
            y -= 0.5
        ax.text(0.2, y + 0.08, t['f3_share'].format(p=num(share, t)), fontsize=9.5, color=INK2)
        y -= 0.55
    box(ax, 7.6, 6.0, 0.5, 0.36, '', AQUA_L, GRID); ax.text(7.95, 6.0, t['f3_common'], va='center', fontsize=9, color=INK2)
    ax.set_title(t['f3_title'], loc='left', fontsize=13, weight='bold')
    bx = fig.add_axes([0.7, 0.3, 0.27, 0.5])
    bx.barh([0], [SYLLAB['share']], color=ORANGE, height=0.5)
    bx.axvline(SYLLAB['threshold'], color=INK, lw=1.2, ls='--')
    bx.set_xlim(0, 100); bx.set_yticks([]); bx.set_ylim(-0.8, 1.0)
    bx.text(SYLLAB['share'] / 2, 0, f"{SYLLAB['share']:.2f} %".replace('.', ',') if t is T['ru'] else f"{SYLLAB['share']:.2f}%",
            ha='center', va='center', color='white', fontsize=11, weight='bold')
    bx.text(SYLLAB['threshold'] - 1.5, 0.62, t['f3_thr'], fontsize=8.5, color=INK2, ha='right')
    bx.text(0, -0.62, t['f3_bar'], fontsize=8.5, color=INK2)
    bx.set_title(t['f3_bar_t'].format(w=inum(SYLLAB['words'], t)), loc='left', fontsize=10, color=INK2)
    bx.grid(axis='x', color=GRID, lw=0.8); bx.set_axisbelow(True)
    fig.text(0.012, 0.03, t['f3_foot'], fontsize=8.5, color=INK2, ha='left')
    fig.savefig(out / 'p5_fig03_syllables.png', dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'docs/figures'))
    ap.add_argument('--lang', nargs='+', default=['ru', 'en'])
    args, _ = ap.parse_known_args()
    share = json.load(open(ROOT / 'data/part05/continuation_share_chunk2.json', encoding='utf-8'))
    data = units()
    for lang in args.lang:
        out = Path(args.out) / lang
        out.mkdir(parents=True, exist_ok=True)
        t = T[lang]
        fig1(t, data, out); fig2(t, share, out); fig3(t, out)
        print('готово / done:', out)


if __name__ == '__main__':
    main()
