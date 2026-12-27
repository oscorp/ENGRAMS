# -*- coding: utf-8 -*-
"""
writing.py — таблицы раздела 7 части 16: чемпион пишет сам, по 30 слов подряд.

Тексты написал чемпион (часть 17): память — фрагменты 2 и 3, матрицы — вся русская Википедия, 584 фрагмента.
Они лежат в data/part16/champion_texts.json.gz: начала, настоящие продолжения и тексты четырёх способов. Каждое слово
текста — [лемма, словоформа из памяти, глубина, кто выбрал (n — n-грамма, о — облако, с — только слияние), доля голосов облака].

Копирование: слово стоит в куске от 8 слов подряд, который есть в памяти. Петля: больше 30 % троек слов уже встречались.
Если потоки лемм фрагментов 2 и 3 на месте, копирование считается заново, иначе берутся готовые отметки из файла.
Фрагмент 2 уже в репозитории; фрагмент 3:  python scripts/fetch_data.py --what streams --chunks 3

Запуск из корня репозитория:  python scripts/part16/writing.py      (несколько секунд; нужен numpy)
"""
import gzip, json, math, os
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
READY = os.path.join(ROOT, 'data/part16/champion_texts.json.gz'); WORK = os.path.join(ROOT, 'data/work/part16')
STREAM = os.path.join(ROOT, 'data/streams_v3/lemmas_npy_v3/chunk_%06d.npy'); STEPS = 30
WAYS = ('n-грамма', 'облако', 'слияние', 'переключение'); KINDS = ('целое', 'заменено 5', 'выпало 3', 'перемешаны')
words = lambda s: [z[0] for z in s]


def mcnemar(a, b):
    """[выиграно, проиграно, p] — точный двусторонний знаковый критерий."""
    w, l = int((a & ~b).sum()), int((b & ~a).sum()); n, k = w + l, min(w, l)
    return [w, l, min(1., 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.]


def loop(s):
    t = list(zip(s, s[1:], s[2:])); return len(t) > 0 and 1 - len(set(t)) / len(t) > .3


class Memory:
    """Память чемпиона как один поток лемм: какие слова текста скопированы и весь ли он — один кусок."""
    def __init__(self):
        self.t = np.concatenate([np.load(STREAM % c) for c in (2, 3)]).astype(np.int64)
        self.order = np.argsort(self.t, kind='stable'); self.s = self.t[self.order]

    def has(self, s):
        w = self.order[np.searchsorted(self.s, s[0]):np.searchsorted(self.s, s[0], 'right')]; w = w[w + len(s) <= len(self.t)]
        for j in range(1, len(s)): w = w[self.t[w + j] == s[j]]
        return len(w) > 0

    def marks(self, s):
        m = np.zeros(len(s), bool)
        for j in range(len(s) - 7):
            if self.has(s[j:j + 8]): m[j:j + 8] = True
        return [int(m.sum()), int(len(s) > 0 and self.has(s))]


def load():
    return json.load(gzip.open(READY, 'rt', encoding='utf-8'))


def tables(fresh=False):
    D = load(); R, N = D['знакомые'], D['незнакомые']; pc = lambda x: round(100 * float(np.mean(x)), 1); out = {}
    M = Memory() if fresh and all(os.path.exists(STREAM % c) for c in (2, 3)) else None; diff = 0
    for v in KINDS:
        pre = {h: np.array([next((j for j, (g, t) in enumerate(zip(words(r['тексты'][v][h]) + [-1] * STEPS, r['дальше'])) if g != t), STEPS) for r in R]) for h in WAYS}
        for h in WAYS: out[f'знакомое, {v}, {h}'] = [len(R), pc(pre[h] == STEPS), round(float(pre[h].mean()), 1)]
        out[f'знакомое, {v}: переключение, выиграно, проиграно, p'] = {h: mcnemar(pre['переключение'] == STEPS, pre[h] == STEPS) for h in WAYS[:3]}
        c = [[j for j, z in enumerate(r['тексты'][v]['переключение'], 1) if z[3] != 'n'] for r in R]
        out[f'знакомое, {v}: слов от облака, среднее; место последнего, медиана'] = [round(float(np.mean([len(x) for x in c])), 1), float(np.median([x[-1] if x else 0 for x in c]))]
    for h in WAYS + ('настоящий',):
        S = [r['дальше'] if h == 'настоящий' else words(r['тексты'][h]) for r in N]; m = [r['копии'][h] for r in N]; n = sum(map(len, S))
        if M: new = [M.marks(s) for s in S]; diff += sum(a != b for a, b in zip(new, m)); m = new
        who = [z[3] != 'n' for r in N for z in r['тексты'][h]] if h != 'настоящий' else [0]
        out[f'незнакомое, {h}'] = [round(n / len(S), 1), round(100 * sum(x[0] for x in m) / n, 1), pc([loop(s) for s in S]), pc([x[1] for x in m]), pc(who)]
        out[f'незнакомое, {h}: оборвано'] = sum(len(s) < STEPS for s in S)
    out['незнакомое: переключение начинает с текста n-граммы'] = sum(words(r['тексты']['переключение'])[:len(r['тексты']['n-грамма'])] == words(r['тексты']['n-грамма']) for r in N)
    out['незнакомое: в тексте переключения нет слов облака'] = sum(all(z[3] == 'n' for z in r['тексты']['переключение']) for r in N)
    p = D['точка']; out['знакомое: отрывков с точкой'] = sum(p in r['дальше'] for r in R)
    if fresh: print('копирование посчитано заново, расхождений с готовыми отметками: ' + str(diff) if M else 'потока фрагмента 3 нет, копирование — из готовых отметок')
    return out


if __name__ == '__main__':
    T = tables(fresh=True); os.makedirs(WORK, exist_ok=True)
    print('\nЗНАКОМОЕ НАЧАЛО, 60: все 30 слов на месте, % / сколько слов подряд верно, в среднем\n' + ' ' * 12 + ''.join(f'{h:>16}' for h in WAYS))
    for v in KINDS: print(f'{v:<12}' + ''.join(f'{T[f"знакомое, {v}, {h}"][1]:>9.1f} /{T[f"знакомое, {v}, {h}"][2]:>5.1f}' for h in WAYS))
    print('\nНЕЗНАКОМОЕ НАЧАЛО, 68\n' + f'{"":<14}{"слов":>7}{"скопировано, %":>16}{"петли, %":>10}{"один кусок, %":>15}{"от облака, %":>14}')
    for h in WAYS + ('настоящий',): r = T[f'незнакомое, {h}']; print(f'{h:<14}{r[0]:>7}{r[1]:>16}{r[2]:>10}{r[3]:>15}{r[4]:>14}')
    print(); [print(f'{k}: {v}') for k, v in T.items() if k.count(',') != 2 and not (k.startswith('незнакомое, ') and ':' not in k)]
    f = os.path.join(WORK, 'writing_summary.json'); json.dump(T, open(f, 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print('→', os.path.relpath(f, ROOT))
