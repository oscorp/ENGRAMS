# -*- coding: utf-8 -*-
"""
switching.py — таблицы части 16: переключение между n-граммой и облаком чемпиона по двум знакам.

Ответы получены чемпионом (часть 17): память — фрагменты 2 и 3, матрицы — вся русская Википедия, 584 фрагмента.
Матрицы весят гигабайты, поэтому в репозитории лежат готовые ответы: data/part16/champion_answers.json.gz.
Там для каждой из 2 820 задач, двух режимов и четырёх видов запроса — первые десять слов каждой ветки и знаки.

Знак 1 — глубина совпадения n-граммы. Знак 2 — согласие: доля голосов облака за его первый ответ.
Правило: глубина не меньше 5 — n-грамма; иначе согласие не меньше 0,5 — облако; иначе n-грамма. Пороги заданы до прогона
чемпиона. Подобранные пороги считаются отдельно: выбор на чётных задачах, отчёт на нечётных (1 410), один порог на оба режима.

Запуск из корня репозитория:  python scripts/part16/switching.py      (несколько секунд; нужен numpy)
"""
import gzip, json, math, os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
READY = os.path.join(ROOT, 'data/part16/champion_answers.json.gz'); WORK = os.path.join(ROOT, 'data/work/part16')
KINDS = ('целый', 'заменено 5', 'выпало 3', 'перемешаны'); MODES = ('leak', 'gen'); ALL = [(m, v) for v in KINDS for m in MODES]
HEADS = {'n-грамма': 'n', 'облако': 'g', 'облако без G': 'c', 'слияние чемпиона': 'f'}; H0, T0 = 5, .5


def mcnemar(a, b):
    """[выиграно, проиграно, p] — точный двусторонний знаковый критерий."""
    w, l = int((a & ~b).sum()), int((b & ~a).sum()); n, k = w + l, min(w, l)
    return [w, l, min(1., 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.]


def auc(a, b):
    z = np.r_[a, b]; _, inv = np.unique(z, return_inverse=True); c = np.bincount(inv); r = (np.cumsum(c) - (c - 1) / 2)[inv]
    return round(float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / len(a) / len(b)), 3)


def load():
    B = json.load(gzip.open(READY, 'rt', encoding='utf-8'))['rows']; y = np.array([r['y'] for r in B]); H, S = {}, {}
    for m, v in ALL:
        R = [r[m][v] for r in B]; H[m, v] = {h: np.array([(r[k] or [-1])[0] for r in R]) == y for h, k in HEADS.items()}
        S[m, v] = {k: np.array([r[k] for r in R], float) for k in ('depth', 'share', 'cshare', 'votes', 'cos', 'gap')}
    return H, S, y


def two(H, S, k, h=H0, t=T0, arm='облако', sign='share'):
    return np.where((S[k]['depth'] >= h) | (S[k][sign] < t), H[k]['n-грамма'], H[k][arm])


def tables():
    H, S, y = load(); n = len(y); A, Z, E = np.arange(0, n, 2), np.arange(1, n, 2), np.arange(n); T = lambda k, *g, **kw: two(H, S, k, *g, **kw)
    pc = lambda x, ix=E: round(100 * float(x[ix].mean()), 2) if len(x[ix]) else None; name = lambda k: f'{k[1]}, {k[0]}'
    row = lambda f, ix=Z: {name(k): pc(f(k), ix) for k in ALL} | {'среднее': round(float(np.mean([100 * f(k)[ix].mean() for k in ALL])), 2)}
    SH = np.round(np.linspace(0, 1, 51), 2); grid = lambda s: SH if 'share' in s else np.unique(np.quantile(np.concatenate([S[k][s] for k in ALL]), np.linspace(0, 1, 201)))

    def fit(ix, ks=ALL, w=.5, one=False, **kw):         # лучший порог на половине ix; w — доля знакомого текста
        G = [(h, t) for h in range(1, 14) for t in ([0.] if one else grid(kw.get('sign', 'share')))]
        return max(G, key=lambda g: sum((w if k[0] == 'leak' else 1 - w) * T(k, *g, **kw)[ix].mean() for k in ks))
    W = {m: (m, 'целый') for m in MODES}; out = {'задач': n, 'отчётных': len(Z), 'способы, все задачи': {h: row(lambda k: H[k][h], E) for h in HEADS} | {'два знака 5 и 0,5': row(T, E)}}
    out['раздел 2: одна глубина, целый запрос'] = {h: {m: [pc(T(k, h, 0.))] + mcnemar(T(k, h, 0.), H[k]['n-грамма']) for m, k in W.items()} for h in range(1, 7)}
    out['раздел 2: по глубине, целый запрос'] = {m: {f'{a}–{b}': [int(i.sum()), pc(H[k]['n-грамма'], i), pc(H[k]['облако'], i)] for a, b in ((0, 0), (1, 1), (2, 2), (3, 3), (4, 5), (6, 11), (12, 12)) for i in [(S[k]['depth'] >= a) & (S[k]['depth'] <= b)] if i.any()} for m, k in W.items()}
    sg = {'depth': 'глубина', 'votes': 'доля голосов n-граммы', 'cos': 'косинус облаков прошлого', 'gap': 'отрыв лучшего места', 'share': 'согласие облака'}
    out['раздел 3: знакомый против незнакомого, глубина 1–2, AUC'] = {nm: {v: auc(*[S[m, v][s][(S[m, v]['depth'] >= 1) & (S[m, v]['depth'] <= 2)] for m in MODES]) for v in KINDS} for s, nm in sg.items()}
    out['раздел 3: второй знак, подбор'] = {sg[s]: {'порог': [int(g[0]), round(float(g[1]), 4)], 'среднее': row(lambda k: T(k, *g, sign=s))['среднее']} for s in ('share', 'gap', 'cos') for g in [fit(A, sign=s)]}
    out['раздел 3: облако право, по доле голосов'] = {f'{a}–{min(b, 1)}': {name(k): [int(i.sum()), pc(H[k]['облако'], i)] for k in ALL for i in [(S[k]['share'] >= a) & (S[k]['share'] < b)]} for a, b in ((0, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01))}
    g, g1, gc = fit(A), fit(A, one=True), fit(A, arm='облако без G', sign='cshare'); tab = {h: row(lambda k: H[k][h]) for h in HEADS}
    tab[f'одна глубина, порог {g1[0]} (подбор)'] = row(lambda k: T(k, *g1)); tab['два знака, 5 и 0,5 (до прогона)'] = row(T); tab[f'два знака, {g[0]} и {g[1]} (подбор)'] = row(lambda k: T(k, *g))
    tab[f'два знака, облако без G, {gc[0]} и {gc[1]} (подбор)'] = row(lambda k: T(k, *gc, arm='облако без G', sign='cshare')); tab['предел: прав хотя бы один'] = row(lambda k: H[k]['n-грамма'] | H[k]['облако'])
    out['раздел 4: отчётная половина'] = tab
    out['раздел 4: выиграно, проиграно, p'] = {nm: {b: {name(k): mcnemar(T(k, *q)[Z], H[k][b][Z]) for k in ALL} for b in ('n-грамма', 'слияние чемпиона')} for nm, q in (('5 и 0,5', (H0, T0)), (f'{g[0]} и {g[1]}', g))}
    g2 = fit(Z); out['раздел 4: половины наоборот'] = {'порог': [int(g2[0]), float(g2[1])], 'два знака, подбор': row(lambda k: T(k, *g2), A), 'два знака, 5 и 0,5': row(T, A), 'n-грамма': row(lambda k: H[k]['n-грамма'], A)}
    mix = lambda f, ks, w: round(float(sum((w if k[0] == 'leak' else 1 - w) * 100 * f(k)[Z].mean() for k in ks) / (len(ks) / 2)), 2)
    out['раздел 5: доля знакомого текста'] = {nm: {str(w): {'n-грамма': mix(lambda k: H[k]['n-грамма'], ks, w), 'слияние': mix(lambda k: H[k]['слияние чемпиона'], ks, w), '5 и 0,5': mix(T, ks, w), 'подбор': mix(lambda k: T(k, *q), ks, w), 'порог': [int(q[0]), float(q[1])]} for w in (0, .05, .1, .25, .5, 1) for q in [fit(A, ks, w)]} for nm, ks in (('целый запрос', list(W.values())), ('все виды запроса', ALL))}
    out['раздел 6: облако считать, % задач'] = {name(k): pc(S[k]['depth'] < H0) for k in ALL}; out['раздел 6: ответило облако, % задач'] = {name(k): pc((S[k]['depth'] < H0) & (S[k]['share'] >= T0)) for k in ALL}
    k = W['leak']; e = ~H[k]['облако']; pt = {w: i for w, i in json.load(open(os.path.join(ROOT, 'data/tokenizer_v3/lemma2id.json'), encoding='utf-8')).items() if w in '.!?…'}
    out['раздел 11: ошибки облака, целый знакомый'] = {'всего': int(e.sum()), 'верный ответ — точка': int((e & (y == pt['.'])).sum()), 'задач с точкой': int((y == pt['.']).sum()), 'облако ответило точкой верно': int((H[k]['облако'] & (y == pt['.'])).sum())}
    return out


if __name__ == '__main__':
    R = tables(); os.makedirs(WORK, exist_ok=True); f = os.path.join(WORK, 'switching_summary.json'); json.dump(R, open(f, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    for a, v in R['раздел 4: отчётная половина'].items():
        print(f'{a:<52}', *(f'{x:6.2f}' for x in v.values()))
    print('→', os.path.relpath(f, ROOT))
