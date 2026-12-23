# -*- coding: utf-8 -*-
"""
build_memory.py — сборщик памяти окон (часть 13).

Окно = место x в потоке лемм (x — цель). Для каждого места пишутся три строки:
  g_left.npz     вектор G левого куска: ранги 1..15, строгое «И», top_m наибольших координат, L2;
  bag_left.npz   мешок слева: линейные веса + код (число повторов, ближайшая позиция) в младших разрядах, float64;
  bag_right.npz  мешок справа: веса Ципфа 1/(pos+1)^5, pos 0 — сама цель;
и указатель edge_index.npz: последнее слово левого куска → номера окон. Рядом кладутся meta.json и копия скрипта.

Строка i любой таблицы — это место x = 30 + i фрагмента --chunk.

Левый кусок: от начала предложения до x, не меньше 15 лемм (добор влево за границу предложения), не больше 60.
Правый кусок: от x до конца предложения (знак конца не входит), не дальше 60 лемм от цели.

Правила — те же, что в моём сборщике памяти чемпиона (август 2026, строгий режим). Отличия: поток читается прямо
из .npy, матрицы считаются здесь же, «И» идёт от самой короткой строки (результат тот же, быстрее).

Запуск из корня репозитория:
  python scripts/part13/build_memory.py                                  # память и матрицы — фрагмент 2 (leak)
  python scripts/part13/build_memory.py --train-chunks 10-19             # матрицы — фрагменты 10–19 (gen)
  python scripts/part13/build_memory.py --train-chunks 10-19 --leak      # матрицы — 10–19 и 2 (leak)
  python scripts/part13/build_memory.py --max-windows 20000              # короткая проба
"""
import argparse, json, os, shutil, sys, time
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags, save_npz, load_npz

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'part06'))
from segments import sep_cumsum, pair_positions, SENTENCE_END_CHARS  # noqa

STREAMS = os.path.join(ROOT, 'data/streams_v3/lemmas_npy_v3')
CTX, MIN_CTX, MAX_SEG, MAX_RANK, ZP = 30, 15, 60, 15, 5
LIN_P, LIN_MAX = 0.002, 0.01        # линейный вес: 0,01·n − 0,002·pos


# ───────────── поток и матрицы ─────────────
def load_vocab():
    l2i = json.load(open(os.path.join(ROOT, 'data/tokenizer_v3/lemma2id.json'), encoding='utf-8'))
    return l2i, max(l2i.values()) + 1, {l2i[c] for c in SENTENCE_END_CHARS}


def load_stream(streams_dir, i):
    f = os.path.join(streams_dir, f'chunk_{i:06d}.npy')
    if not os.path.exists(f):
        sys.exit(f'нет {f}\nскачать: python scripts/fetch_data.py --what streams --chunks {i}')
    return np.load(f).astype(np.int64)


def train_list(train_chunks, leak, chunk):
    if not train_chunks:
        return [chunk]
    lo, hi = (int(z) for z in (train_chunks.split('-') * 2)[:2])
    tr = [i for i in range(lo, hi + 1) if i != chunk]
    return tr + ([chunk] if leak else [])


def _inv(s):
    s = np.asarray(s, float).ravel(); o = np.zeros_like(s); nz = s > 0; o[nz] = 1 / s[nz]; return o


def double_norm(m):
    """Двойная нормировка (часть 9): столбцы L1, затем строки L2."""
    m = (m @ diags(_inv(m.sum(0)))).tocsr()
    m = (diags(_inv(np.sqrt(np.asarray(m.multiply(m).sum(1))))) @ m).tocsr()
    m.sort_indices()
    return m


def matrices(streams_dir, chunks, V, SE):
    """→ R[d] (ранги 1..15), C_F (облако будущего), C_B (облако прошлого); все с двойной нормировкой."""
    raw = {}
    streams = [(x, sep_cumsum(x, SE)[0]) for x in (load_stream(streams_dir, i) for i in chunks)]
    for d in range(1, MAX_RANK + 1):
        m = None
        for x, cs in streams:
            p = pair_positions(cs, d, 'hinge')
            mm = coo_matrix((np.ones(len(p)), (x[p], x[p + d])), shape=(V, V)).tocsr()
            m = mm if m is None else m + mm
        m.sum_duplicates(); raw[d] = m
    total = sum(raw.values()).tocsr()
    return {d: double_norm(m) for d, m in raw.items()}, double_norm(total), double_norm(total.T.tocsr())


# ───────────── границы куска ─────────────
class Pieces:
    """Левый и правый кусок любого места потока. Одни и те же правила для памяти и для замера."""

    def __init__(self, ids, SE):
        self.ids, self.N = ids, len(ids)
        self.sep = np.where(np.isin(ids, list(SE)))[0]

    def left_start(self, x):
        x = np.asarray(x)
        li = np.searchsorted(self.sep, x, side='left') - 1
        l0 = np.where(li >= 0, self.sep[np.maximum(li, 0)] + 1, 0)
        l0 = np.maximum(l0, x - MAX_SEG)
        return np.where(x - l0 < MIN_CTX, np.maximum(0, x - MIN_CTX), l0)

    def right_end(self, x):
        x = np.asarray(x)
        ri = np.searchsorted(self.sep, x, side='left')
        r1 = np.where(ri < len(self.sep), self.sep[np.minimum(ri, len(self.sep) - 1)], self.N)
        return np.minimum(r1, x + 1 + MAX_SEG)

    def left(self, x):
        return self.ids[int(self.left_start(x)):x]

    def right(self, x):
        return self.ids[x:int(self.right_end(x))]


# ───────────── вектор G, строгое «И» (часть 11) ─────────────
def amp(n):
    return 1.0 if n < 3 else 3.895 / (n - 2.633) ** 0.941


class GVector:
    def __init__(self, R):
        self.R = {d: (m.indptr, m.indices, np.log(m.data)) for d, m in R.items()}

    def __call__(self, seq):
        """seq — левый кусок, последний элемент стоит перед целью. → (координаты, значения) без нормировки или None."""
        n = len(seq); a = amp(n); rows = []
        for i in range(max(0, n - MAX_RANK), n):            # от дальнего слова к ближнему
            ptr, ind, lg = self.R[n - i]
            s, e = ptr[seq[i]], ptr[seq[i] + 1]
            if e > s:
                rows.append((ind[s:e], lg[s:e]))
        if not rows:
            return None
        # носитель = пересечение строк; начинаем с самой короткой
        cand = min((r[0] for r in rows), key=len)
        for ind, _ in sorted(rows, key=lambda r: len(r[0])):
            j = np.searchsorted(ind, cand); j[j == len(ind)] = 0
            cand = cand[ind[j] == cand]
            if len(cand) == 0:
                return None
        # G_k = (G_{k-1} · строка_k)^(1 / (a·k + 1)); строка 0 входит без степени
        acc = np.zeros(len(cand))
        for k, (ind, lg) in enumerate(rows):
            acc += lg[np.searchsorted(ind, cand)]
            if k:
                acc /= a * k + 1.0
        return cand, np.exp(acc - acc.max())


def top_l2(g, top_m):
    """top_m наибольших координат и L2. top_m = 0 — все."""
    if g is None:
        return None
    idx, v = g
    if top_m and len(v) > top_m:
        k = np.sort(np.argsort(-v, kind='stable')[:top_m]); idx, v = idx[k], v[k]
    return idx, v / np.linalg.norm(v)


# ───────────── мешки ─────────────
def flat_pieces(ids, start, end, nearest_last):
    """Куски [start, end) одним списком: номер куска, лемма, позиция (0 — ближайшая к цели), длина куска."""
    n = end - start; row = np.repeat(np.arange(len(n)), n)
    off = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    tok = ids[np.repeat(start, n) + off]
    ln = np.repeat(n, n)
    return row, tok, (ln - 1 - off if nearest_last else off), ln


def bag(ids, start, end, V, kind, nearest_last):
    """Мешки кусков. kind: linear | binary | zipf. Повторы складываются (в binary — нет)."""
    row, tok, pos, ln = flat_pieces(ids, start, end, nearest_last)
    w = {'linear': LIN_MAX * ln - LIN_P * pos, 'zipf': 1.0 / (pos + 1.0) ** ZP, 'binary': np.ones(len(pos))}[kind]
    m = coo_matrix((w, (row, tok)), shape=(len(start), V)).tocsr(); m.sum_duplicates()
    if kind == 'binary':
        m.data[:] = 1.0
    return m


def bag_left_coded(ids, start, end, V):
    """Линейный мешок слева. К весу прибавлен код (k·100 + min_pos)·1e-12:
    k — сколько раз слово встретилось, min_pos — его ближайшая к цели позиция."""
    row, tok, pos, ln = flat_pieces(ids, start, end, True)
    m = bag(ids, start, end, V, 'linear', True); m.sort_indices()
    o = np.lexsort((pos, tok, row)); r, t, p = row[o], tok[o], pos[o]
    first = np.flatnonzero(np.r_[True, (r[1:] != r[:-1]) | (t[1:] != t[:-1])])
    k = np.diff(np.r_[first, len(r)])
    m.data += (np.minimum(k, 99) * 100 + np.minimum(p[first], 99)) * 1e-12
    return m


def decode(w):
    """Вес из мешка слева → (k, min_pos)."""
    c = np.mod(np.rint(np.asarray(w) * 1e12).astype(np.int64), 10000)
    return c // 100, c % 100


def keep_top(m, top_m):
    """Оставить в каждой строке top_m наибольших весов."""
    n = np.diff(m.indptr); row = np.repeat(np.arange(m.shape[0]), n)
    o = np.lexsort((-m.data, row))
    rank = np.arange(len(o)) - np.repeat(m.indptr[:-1], n)
    keep = np.sort(o[rank < top_m])
    ptr = np.r_[0, np.cumsum(np.bincount(row[keep], minlength=m.shape[0]))]
    return csr_matrix((m.data[keep], m.indices[keep], ptr), shape=m.shape)


def edge_index(bag_left):
    """Последнее слово левого куска → окна. Читается из самих весов: последнее слово — то, у которого min_pos = 0."""
    row = np.repeat(np.arange(bag_left.shape[0]), np.diff(bag_left.indptr))
    e = decode(bag_left.data)[1] == 0
    assert (np.bincount(row[e], minlength=bag_left.shape[0]) == 1).all(), 'у окна должно быть ровно одно последнее слово'
    tok, win = bag_left.indices[e], row[e]
    o = np.argsort(tok, kind='stable'); tok, win = tok[o], win[o]
    words, first = np.unique(tok, return_index=True)
    return {'words': words, 'starts': np.r_[first, len(tok)], 'windows': win.astype(np.int32)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--chunk', type=int, default=2, help='фрагмент, по которому строится память')
    ap.add_argument('--train-chunks', default='', help='фрагменты матриц, например 10-19; пусто — сам --chunk')
    ap.add_argument('--leak', action='store_true', help='добавить --chunk в матрицы')
    ap.add_argument('--top-m', type=int, default=25)
    ap.add_argument('--max-windows', type=int, default=0)
    ap.add_argument('--batch', type=int, default=20000)
    ap.add_argument('--streams-dir', default=STREAMS)
    ap.add_argument('--out', default='')
    a = ap.parse_args(); t0 = time.time()
    _, V, SE = load_vocab()
    train = train_list(a.train_chunks, a.leak, a.chunk)
    ids = load_stream(a.streams_dir, a.chunk); P = Pieces(ids, SE)
    R, _, _ = matrices(a.streams_dir, train, V, SE); G = GVector(R); del R
    print(f'матрицы по фрагментам {train}: {time.time() - t0:.0f} с', flush=True)

    xs = np.arange(CTX, len(ids) - CTX + 1)
    if a.max_windows:
        xs = xs[:a.max_windows]
    out = a.out or os.path.join(ROOT, 'data/work/part13', f'memory_chunk{a.chunk}' + (f'_train{a.train_chunks}' if a.train_chunks else '')
                                + ('_leak' if a.leak else '') + (f'_{a.max_windows}' if a.max_windows else ''))
    os.makedirs(out, exist_ok=True)

    # мешки — сразу пачками
    L, Rt = [], []
    for s in range(0, len(xs), 200000):
        b = xs[s:s + 200000]; l0 = P.left_start(b)
        L.append(keep_top(bag_left_coded(ids, l0, b, V), a.top_m))
        Rt.append(keep_top(bag(ids, b, P.right_end(b), V, 'zipf', False), a.top_m).astype(np.float32))
    stack = lambda ms: csr_matrix((np.concatenate([m.data for m in ms]), np.concatenate([m.indices for m in ms]).astype(np.int32),
                                   np.r_[0, np.cumsum(np.concatenate([np.diff(m.indptr) for m in ms]))]), shape=(len(xs), V))
    left, right = stack(L), stack(Rt); del L, Rt
    save_npz(os.path.join(out, 'bag_left.npz'), left); save_npz(os.path.join(out, 'bag_right.npz'), right)
    np.savez_compressed(os.path.join(out, 'edge_index.npz'), **edge_index(left))
    print(f'мешки и указатель последнего слова: {time.time() - t0:.0f} с', flush=True)

    idx, val, cnt = [], [], np.zeros(len(xs), np.int64); l0 = P.left_start(xs); t1 = time.time()
    for i, x in enumerate(xs):
        g = top_l2(G(ids[l0[i]:x]), a.top_m)
        if g is not None:
            idx.append(g[0].astype(np.int32)); val.append(g[1].astype(np.float32)); cnt[i] = len(g[0])
        if (i + 1) % 100000 == 0:
            print(f'  G: {i + 1:,} из {len(xs):,}, {(time.time() - t1) / (i + 1) * 1e6:.0f} мкс на окно', flush=True)
    gl = csr_matrix((np.concatenate(val), np.concatenate(idx), np.r_[0, np.cumsum(cnt)]), shape=(len(xs), V))
    save_npz(os.path.join(out, 'g_left.npz'), gl)

    size = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out) if f.endswith('.npz'))
    meta = {'chunk': a.chunk, 'train_chunks': train, 'windows': len(xs), 'first_x': CTX, 'min_ctx': MIN_CTX, 'max_seg': MAX_SEG,
            'max_rank': MAX_RANK, 'zipf': ZP, 'top_m': a.top_m, 'g_mode': 'strict', 'empty_g_%': round(100 * float((cnt == 0).mean()), 2),
            'nnz': {'g_left': int(gl.nnz), 'bag_left': int(left.nnz), 'bag_right': int(right.nnz)},
            'MB_on_disk': round(size / 1e6), 'seconds': round(time.time() - t0)}
    json.dump(meta, open(os.path.join(out, 'meta.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    shutil.copy2(os.path.abspath(__file__), out)
    print(json.dumps(meta, ensure_ascii=False)); print('→', out)


if __name__ == '__main__':
    main()
