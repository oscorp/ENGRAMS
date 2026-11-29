# -*- coding: utf-8 -*-
"""
DeepPavlov.py — ByteLevel BPE с примитивами (СЛОВОФОРМЫ ТОЛЬКО).

НОВЫЙ ПОДХОД:
- PRIM токены (<PRIM:...>) НЕ добавляются в токенизатор.
- Обучаем токенизатор ТОЛЬКО на корпусе + словоформах примитивов.
- Словоформы добавляются как AddedToken (single_word=True), чтобы не дробились.
- Создаём ТОЧНЫЙ index2token.txt напрямую из get_vocab() ПОСЛЕ обучения.

Что делает:
- загружает примитивы из primitives.txt (рядом со скриптом);
- генерирует все словоформы с помощью pymorphy;
- добавляет словоформы как AddedToken (single_word=True, normalized=False);
- добавляет токены пунктуации/математики/физики;
- пишет:
    • tokenizer.json (UTF-8),
    • vocab.json, merges.txt (базовая BPE-модель),
    • index2token.txt — ТОЧНЫЙ маппинг ID -> токен (без дырок!),
    • index2token_human.txt — группы словоформ (человекочитаемо),
    • token_groups.json — классификация токенов.

Запуск из корня репозитория (так обучен токенизатор data/tokenizer_bpe, 03.11.2025):
    python scripts/part05/bpe/DeepPavlov.py --vocab-size 32000 --min-freq 2
По умолчанию тексты — data/corpus/chunks_584 (python scripts/fetch_data.py --what corpus),
подвыборка — те же 119 фрагментов, что и в исходном прогоне (data/tokenizer_bpe/train_subset_119.txt),
итог — data/work/part05/bpe_tokenizer. Относительные пути считаются от корня репозитория.
Файл примитивов нужен только при --prims on.

Структура:
- ЧАСТЬ A: функционал (всё в памяти, ничего не пишет);
- ЧАСТЬ B: persist/IO (сохраняет всё на диск и освобождает память);
- ЧАСТЬ C: __main__ (standalone, вызывает A→B).
"""

from __future__ import annotations
import os, re, gc, json, unicodedata, hashlib, argparse, multiprocessing as mp
from pathlib import Path
from glob import glob
from typing import Dict, List, Set, Tuple, Optional
from dataclasses import dataclass
from collections import Counter

# окружение
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

from tokenizers import Tokenizer, AddedToken
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

BASE_DIR = Path(__file__).resolve().parents[3]   # корень репозитория
PRIMITIVES_DEFAULT_PATH = BASE_DIR / "data" / "tokenizer_bpe" / "primitives.txt"
SUBSET_DEFAULT_PATH = BASE_DIR / "data" / "tokenizer_bpe" / "train_subset_119.txt"
_ALLOWED_SIMPLE = re.compile(r"^[A-Za-z\u0400-\u04FF][A-Za-z\u0400-\u04FF''\-]*$")

# ==========================
# Общие утилиты
# ==========================

def resolve_path(p: Optional[str]) -> str:
    if not p:
        return str(BASE_DIR)
    q = Path(p)
    return str(q if q.is_absolute() else (BASE_DIR / q).resolve())

def get_all_text_files(text_folder: str) -> List[str]:
    return sorted(glob(str(Path(text_folder) / "*.txt")))

def select_subset_by_hash(paths: List[str], k: int = 5) -> List[str]:
    # В исходном прогоне хешировался полный путь файла на моём диске; здесь — только имя файла,
    # чтобы подвыборка не зависела от машины. Точный исходный набор задаёт --subset-file.
    k = max(1, k)
    out = []
    for p in paths:
        h = int(hashlib.md5(os.path.basename(p).encode("utf-8")).hexdigest(), 16)
        if (h % k) == 0:
            out.append(p)
    if not out and paths:
        n = max(1, len(paths) // k)
        out = paths[:n] if n > 0 else [paths[0]]
    return out

def is_clean_token(s: str) -> bool:
    if not s:
        return False
    s = unicodedata.normalize("NFKC", s).strip()
    return bool(_ALLOWED_SIMPLE.match(s))

def load_primitives(path: str, encoding: str = "utf-8", autodetect: bool = False) -> List[str]:
    raw = Path(path).read_bytes()
    text = None
    def _try(enc: str) -> bool:
        nonlocal text
        try:
            text = raw.decode(enc); return True
        except Exception:
            return False
    if not autodetect:
        if not _try(encoding):
            for enc in ("utf-8","utf-8-sig","koi8-r","cp1251"):
                if _try(enc): break
    else:
        try:
            from charset_normalizer import from_bytes
            best = from_bytes(raw).best()
            if best is not None: text = str(best)
        except Exception:
            pass
        if text is None:
            for enc in ("utf-8","utf-8-sig","koi8-r","cp1251"):
                if _try(enc): break
    if text is None:
        raise RuntimeError("Не удалось декодировать primitives-файл")
    items: List[str] = []
    for piece in re.split(r"[,\n\r]+", text):
        s = piece.strip()
        if s and not s.startswith("#"):
            items.append(s)
    return items

# ==========================
# Морфология: словоформы
# ==========================

def generate_wordforms(primitives: List[str], use_morph: bool = True) -> Dict[str, Set[str]]:
    forms: Dict[str, Set[str]] = {}
    if not primitives: return forms
    morph = None
    if use_morph:
        try:
            import pymorphy3 as _pm
            morph = _pm.MorphAnalyzer(lang="ru")
        except Exception:
            try:
                import inspect as _inspect
                if not hasattr(_inspect, "getargspec"):
                    from inspect import getfullargspec as _getfullargspec
                    from collections import namedtuple as _namedtuple
                    _ArgSpec = _namedtuple("ArgSpec", "args varargs keywords defaults")
                    def _getargspec(func):
                        fs = _getfullargspec(func)
                        return _ArgSpec(fs.args, fs.varargs, fs.varkw, fs.defaults)
                    _inspect.getargspec = _getargspec
                import pymorphy2 as _pm
                morph = _pm.MorphAnalyzer()
            except Exception as e:
                raise RuntimeError(
                    "Нет pymorphy3/pymorphy2. Установи pymorphy3 + pymorphy3-dicts-ru или запускай с --no-morph."
                ) from e
    for lemma in primitives:
        lemma_l = lemma.strip().lower()
        bucket: Set[str] = set()
        if morph is not None:
            parses = morph.parse(lemma_l)
            if not parses:
                bucket.add(lemma_l)
            else:
                for f in parses[0].lexeme:
                    w = (getattr(f, "word", None) or str(f)).strip().lower()
                    if w: bucket.add(w)
        else:
            if lemma_l: bucket.add(lemma_l)
        forms[lemma_l] = bucket
    return forms

def yo_variants(s: str) -> Set[str]:
    out = {s}; repl = {("е","ё"),("ё","е"),("Е","Ё"),("Ё","Е")}
    for a,b in repl:
        if a in s: out.add(s.replace(a,b))
    return out

def case_variants(s: str) -> Set[str]:
    return {s, s.lower(), s.title(), s.upper()}

def expand_forms(forms: Dict[str, Set[str]], add_yo: bool, add_case: bool) -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {}
    for lemma, bucket in forms.items():
        dst: Set[str] = set()
        for w in bucket:
            variants = {w}
            if add_yo:
                tmp=set()
                for x in variants: tmp |= yo_variants(x)
                variants = tmp
            if add_case:
                tmp=set()
                for x in variants: tmp |= case_variants(x)
                variants = tmp
            dst.update(variants)
        out[lemma] = dst
    return out

# ==========================
# Знаки и классификация
# ==========================

END_PUNCT  = {".","!","?","…"}
INNER_PUNCT = {",",";",";",":","—","–","-","(",")","[","]","{","}","«","»","\"","'","'","'","‚",""",""","„","/","\\","…"}
MATH_TOKENS = {"+","−","-","×","÷","=","≈","≠","≤","≥","±","∓","∑","∏","∫","√","∞","∂","∇","∈","∉","⊂","⊃","⊆","⊇","∪","∩","∧","∨","¬","→","←","↔","⇒","⇔","%","°","‰","·","⋅","^"}
PHYS_TOKENS = {"Ω","µ","μ","Å","Å","℃","℉","ħ","ℏ"}

def _bytes_to_unicode():
    bs = list(range(33,127)) + list(range(161,173)) + list(range(174,256))
    cs = bs[:]; n=0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256+n); n+=1
    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))
_B2U = _bytes_to_unicode()
_U2BCHAR = {v:k for k,v in _B2U.items()}  # для декодера

def _decode_bpe_token(tok: str) -> str:
    """GPT-2 byte-level строка → Unicode (best-effort)."""
    try:
        b = bytearray()
        for ch in tok:
            if ch in _U2BCHAR: b.append(_U2BCHAR[ch])
            else: return tok
        return b.decode("utf-8", errors="replace")
    except Exception:
        return tok

def _is_unicode_punct_only(s: str) -> bool:
    s = s.strip()
    return bool(s) and all(unicodedata.category(ch).startswith("P") for ch in s)

def classify_token_group(decoded: str) -> str:
    s = decoded.lstrip()
    if any(ch in PHYS_TOKENS for ch in s): return "<P_PHYS>"
    if any(ch in MATH_TOKENS for ch in s): return "<P_MATH>"
    if _is_unicode_punct_only(s):
        return "<P_END>" if set(s) <= END_PUNCT else "<P_INNER>"
    return "<OTHER>"

# ==========================
# ЧАСТЬ A — ФУНКЦИОНАЛ
# ==========================

@dataclass
class FunctionalState:
    tokenizer: Tokenizer
    tokenizer_json: dict
    vocab: Dict[str,int]                 # token -> id (без дырок, но может быть несплошной)
    lemma_forms_expanded: Dict[str, Set[str]]
    added_tokens_list: List[dict]        # копия added_tokens

def build_tokenizer(vocab_size: int, min_freq: int, special_tokens: List[str]) -> Tuple[Tokenizer,BpeTrainer]:
    tok = Tokenizer(BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=True)
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(vocab_size=vocab_size, min_frequency=min_freq, show_progress=True, special_tokens=special_tokens)
    return tok, trainer

def add_symbol_tokens(tok: Tokenizer) -> int:
    all_syms = set().union(END_PUNCT, INNER_PUNCT, MATH_TOKENS, PHYS_TOKENS)
    to_add = [AddedToken(s, single_word=False, normalized=False, lstrip=False, rstrip=False) for s in sorted(all_syms)]
    n = tok.add_tokens(to_add) if to_add else 0
    if n: print(f"✚ Добавлено токенов знаков (пунктуация/математика/физика): {n}")
    return n

def add_primitive_tokens(tok: Tokenizer, forms: Dict[str,Set[str]]) -> int:
    to_add: List[AddedToken] = []
    for bucket in forms.values():
        for text in sorted(bucket):
            if not text or not is_clean_token(text): continue
            to_add.append(AddedToken(text, single_word=True, normalized=False))
    n = tok.add_tokens(to_add) if to_add else 0
    if n: print(f"📌 Добавленных токенов (AddedToken - словоформы): {n}")
    return n

def train_functional(
    text_files: List[str],
    primitives: Optional[List[str]] = None,
    *,
    vocab_size: int = 45000,  # <-- Увеличено по умолчанию
    min_freq: int = 2,
    use_morph: bool = True,
    add_yo: bool = False,
    add_case: bool = True,
    prims_enabled: bool = True # <-- Новый аргумент
) -> FunctionalState:
    if not text_files: raise RuntimeError("Нет входных файлов для обучения токенизатора.")
    base_specials = ["[UNK]","[CLS]","[SEP]","[PAD]","[MASK]"]
    tok, trainer = build_tokenizer(vocab_size, min_freq, base_specials)

    # формы примитивов
    lemma_forms: Dict[str,Set[str]] = {}
    if primitives and prims_enabled: # <-- Условие добавлено
        lemmas = [x.strip().lower() for x in primitives if x.strip()]
        if lemmas:
            wf = generate_wordforms(lemmas, use_morph=use_morph)
            wf = expand_forms(wf, add_yo=add_yo, add_case=add_case)
            clean: Dict[str,Set[str]] = {}
            for L, bucket in wf.items():
                cb = {w for w in bucket if is_clean_token(w)}
                if cb: clean[L] = cb
            lemma_forms = clean

    if lemma_forms: # <-- Условие осталось, чтобы не добавлять пустой список
        add_primitive_tokens(tok, lemma_forms)
    add_symbol_tokens(tok)

    print("🧠 Обучаем BPE на корпусе...")
    tok.train(files=text_files, trainer=trainer)

    # in-memory JSON
    tj = json.loads(tok.to_str())
    vocab_map: Dict[str,int] = tok.get_vocab()
    added = tj.get("added_tokens", [])

    return FunctionalState(
        tokenizer=tok,
        tokenizer_json=tj,
        vocab=vocab_map,
        lemma_forms_expanded=lemma_forms,
        added_tokens_list=added
    )

# ==========================
# ЧАСТЬ B — PERSIST/IO
# ==========================

def save_tokenizer_files(state: FunctionalState, out_dir: str) -> None:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    state.tokenizer.model.save(str(out))
    with open(out / "tokenizer.json", "w", encoding="utf-8") as f:
        json.dump(state.tokenizer_json, f, ensure_ascii=False, indent=2)

def export_index2token_txt(state: FunctionalState, out_dir: str) -> None:
    """
    НОВЫЙ ПОДХОД: Создаём ТОЧНЫЙ index2token.txt.
    - Загружаем токенизатор из state и получаем ПОЛНЫЙ словарь.
    - Находим максимальный ID.
    - Для каждого ID от 0 до max_id записываем соответствующий токен.
    - Это гарантирует, что index2token[i] == токен с ID i.
    """
    # Загружаем токенизатор из состояния для получения ТОЧНОГО словаря
    temp_path = Path(out_dir) / "temp_tokenizer_for_vocab.json"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(state.tokenizer_json, f, ensure_ascii=False)
    
    tokenizer = Tokenizer.from_file(str(temp_path))
    vocab_map = tokenizer.get_vocab()  # token -> id
    temp_path.unlink()  # Удаляем временный файл

    if not vocab_map:
        with open(Path(out_dir) / "index2token.txt", "w", encoding="utf-8") as f:
            pass
        return

    # Создаём обратный маппинг: id -> token
    max_id = max(vocab_map.values())
    id_to_token = [""] * (max_id + 1)
    for token, idx in vocab_map.items():
        id_to_token[idx] = token

    # Записываем в файл
    with open(Path(out_dir) / "index2token.txt", "w", encoding="utf-8") as f:
        for token in id_to_token:
            f.write(token + "\n")

def export_token_groups_json(state: FunctionalState, out_dir: str) -> None:
    """token_groups.json: сырой токен -> группа."""
    # Используем тот же подход, что и в export_index2token_txt
    temp_path = Path(out_dir) / "temp_tokenizer_for_vocab.json"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(state.tokenizer_json, f, ensure_ascii=False)
    
    tokenizer = Tokenizer.from_file(str(temp_path))
    vocab_map = tokenizer.get_vocab()
    temp_path.unlink()

    if not vocab_map:
        with open(Path(out_dir)/"token_groups.json", "w", encoding="utf-8") as f:
            json.dump({}, f, ensure_ascii=False, indent=2)
        return

    max_id = max(vocab_map.values())
    id_to_token = [""] * (max_id + 1)
    for token, idx in vocab_map.items():
        id_to_token[idx] = token

    groups: Dict[str,str] = {}
    for token in id_to_token:
        if token: # Пропускаем пустые строки
            decoded = _decode_bpe_token(token)
            groups[token] = classify_token_group(decoded)

    with open(Path(out_dir)/"token_groups.json", "w", encoding="utf-8") as f:
        json.dump(groups, f, ensure_ascii=False, indent=2)

def export_index2token_human(state: FunctionalState, out_dir: str) -> None:
    """index2token_human.txt: группы словоформ (читаемо) + «ГРУППЫ ЗНАКОВ»."""
    path = Path(out_dir)/"index2token_human.txt"
    
    # --- Группы словоформ ---
    with open(path, "w", encoding="utf-8") as w:
        w.write("# ==== ГРУППЫ СЛОВОФОРМ ПРИМИТИВОВ ====\n\n")
        if state.lemma_forms_expanded:
            # Получаем ТОЧНЫЙ маппинг из загруженного токенизатора
            temp_path = Path(out_dir) / "temp_tokenizer_for_vocab.json"
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(state.tokenizer_json, f, ensure_ascii=False)
            tokenizer = Tokenizer.from_file(str(temp_path))
            token_to_id = tokenizer.get_vocab()
            temp_path.unlink()

            for lemma, forms in sorted(state.lemma_forms_expanded.items()):
                ids = []
                clean_forms = []
                for form in sorted(forms):
                    if form in token_to_id:
                        ids.append(token_to_id[form])
                        clean_forms.append(form)
                if ids:
                    id_str = ", ".join(map(str, sorted(ids)))
                    forms_str = ", ".join(clean_forms)
                    w.write(f"Примитив '{lemma}':\n")
                    w.write(f"  Словоформы: {forms_str}\n")
                    w.write(f"  ID: [{id_str}]\n\n")
                else:
                    w.write(f"Примитив '{lemma}': (нет сохранённых словоформ)\n\n")
        else:
            w.write("Словоформы примитивов не добавлялись.\n\n") # <-- Изменено сообщение

    # --- Группы знаков ---
    buckets = {"<P_END>": [], "<P_INNER>": [], "<P_MATH>": [], "<P_PHYS>": [], "<OTHER>": []}
    if state.vocab:
        temp_path = Path(out_dir) / "temp_tokenizer_for_vocab.json"
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(state.tokenizer_json, f, ensure_ascii=False)
        tokenizer = Tokenizer.from_file(str(temp_path))
        token_to_id = tokenizer.get_vocab()
        temp_path.unlink()

        for token, _ in sorted(token_to_id.items(), key=lambda x: x[1]):
            decoded = _decode_bpe_token(token)
            g = classify_token_group(decoded)
            buckets[g].append(repr(decoded))
    
    with open(path, "a", encoding="utf-8") as w:
        w.write("\n# ==== ГРУППЫ ЗНАКОВ (по словарю) ====\n\n")
        for g in ["<P_END>","<P_INNER>","<P_MATH>","<P_PHYS>","<OTHER>"]:
            items = " ".join(buckets[g])
            w.write(f"{g} ({len(buckets[g])}): {items}\n\n")

def export_prim2wordforms_mapping(state: FunctionalState, out_dir: str, primitives: List[str], prims_enabled: bool) -> None: # <-- Новый аргумент
    """
    Создаёт маппинг: ID примитива -> список ID словоформ.
    Формат: {<prim_id>: [<wordform_id1>, <wordform_id2>, ...], ...}
    Сохраняется как prim2wordforms.json
    """
    path = Path(out_dir) / "prim2wordforms.json"
    
    if not prims_enabled: # <-- Новый блок
        print(f"📋 Пропуск создания маппинга примитивов (--prims off).")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({}, f, ensure_ascii=False, indent=2)
        return

    # Загружаем токенизатор для получения точного маппинга
    temp_path = Path(out_dir) / "temp_tokenizer_for_vocab.json"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(state.tokenizer_json, f, ensure_ascii=False)
    tokenizer = Tokenizer.from_file(str(temp_path))
    token_to_id = tokenizer.get_vocab()
    temp_path.unlink()
    
    if not token_to_id:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({}, f, ensure_ascii=False, indent=2)
        return
    
    # Словарь для результата (числовые ключи)
    prim_mapping = {}
    
    # Получаем базовый размер словаря (без PRIM токенов)
    base_vocab_size = max(token_to_id.values()) + 1
    
    # Для каждого примитива
    for prim_idx, lemma in enumerate(primitives):
        lemma_lower = lemma.strip().lower()
        
        # ID примитива = base_vocab_size + порядковый номер
        prim_id = base_vocab_size + prim_idx
        
        # Получаем словоформы для этого примитива
        wordforms_ids = []
        if lemma_lower in state.lemma_forms_expanded:
            for wordform in sorted(state.lemma_forms_expanded[lemma_lower]):
                if wordform in token_to_id:
                    wordforms_ids.append(token_to_id[wordform])
        
        # Сортируем ID словоформ для единообразия
        if wordforms_ids:
            prim_mapping[int(prim_id)] = sorted(wordforms_ids)  # <-- int(prim_id)
    
    # Сохраняем в JSON
    with open(path, "w", encoding="utf-8") as f:
        json.dump(prim_mapping, f, ensure_ascii=False, indent=2)
    
    print(f"📋 Создан маппинг примитивов: {len(prim_mapping)} записей → {path}")

def persist_and_release(state: FunctionalState, out_dir: str, primitives: List[str], prims_enabled: bool) -> None: # <-- Новый аргумент
    save_tokenizer_files(state, out_dir)
    export_index2token_txt(state, out_dir)
    export_token_groups_json(state, out_dir)
    export_index2token_human(state, out_dir)
    export_prim2wordforms_mapping(state, out_dir, primitives, prims_enabled) # <-- Передаём флаг
    # освобождение памяти
    del state.tokenizer, state.tokenizer_json, state.vocab, state.lemma_forms_expanded, state.added_tokens_list
    gc.collect()

# ==========================
# Подсчёт токенов по корпусу (после сохранения)
# ==========================

_TOK = None

def _worker_init(tokenizer_path: str):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    global _TOK
    tok_json = os.path.join(tokenizer_path, "tokenizer.json")
    _TOK = Tokenizer.from_file(tok_json)

def process_file_for_token_count(path: str):
    global _TOK
    counter = Counter(); total = 0; lines = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s: continue
            enc = _TOK.encode(s)
            counter.update(enc.tokens)
            total += len(enc.tokens); lines += 1
    return counter, total, lines

def count_tokens_parallel(tokenizer_path, files, num_workers=4):
    if not files:
        return Counter(), 0, 0
    ctx = mp.get_context("spawn")
    chunksize = max(1, len(files) // (num_workers * 8))
    final_counter = Counter(); total_tokens = 0; total_lines = 0
    with ctx.Pool(num_workers, initializer=_worker_init, initargs=(tokenizer_path,)) as pool:
        for counter, tok, lines in pool.imap_unordered(process_file_for_token_count, files, chunksize=chunksize):
            final_counter.update(counter)
            total_tokens += tok; total_lines += lines
    return final_counter, total_tokens, total_lines

# ==========================
# ЧАСТЬ C — MAIN (standalone)
# ==========================

def parse_args():
    p = argparse.ArgumentParser(description=(
        "Обучение ByteLevel BPE с AddedToken-примитивами (СЛОВОФОРМЫ ТОЛЬКО). "
        "Относительные пути — относительно каталога скрипта."
    ))
    p.add_argument("--text-folder", type=str, default="data/corpus/chunks_584")
    p.add_argument("--output-dir", type=str, default="data/work/part05/bpe_tokenizer")
    p.add_argument("--vocab-size", type=int, default=32000)  # исходный прогон 03.11.2025
    p.add_argument("--min-freq", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=mp.cpu_count())
    p.add_argument("--subset-k", type=int, default=5)
    p.add_argument("--subset-file", type=str, default=str(SUBSET_DEFAULT_PATH),
                   help="список имён фрагментов для обучения; пусто — подвыборка по хешу имени (--subset-k)")

    # Теперь файл примитивов по умолчанию берётся рядом со скриптом
    p.add_argument("--primitives-file", type=str, default=str(PRIMITIVES_DEFAULT_PATH))
    p.add_argument("--primitives-encoding", type=str, default="utf-8")
    p.add_argument("--primitives-autodetect", action="store_true")

    # CLI параметр --prims
    p.add_argument("--prims", choices=["on", "off"], default="off", # <-- Новый аргумент
                   help="Включить/отключить добавление словоформ примитивов как AddedToken и создание маппинга. По умолчанию: off")

    p.add_argument("--no-morph", action="store_true")
    p.add_argument("--add-yo-variants", action="store_true")
    p.add_argument("--no-case-variants", action="store_true")

    # Убраны флаги, связанные с PRIM токенами
    p.add_argument("--run-primitive-test", action="store_true")
    p.add_argument("--fail-on-test-errors", action="store_true")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()

    text_folder = resolve_path(args.text_folder)
    output_dir  = resolve_path(args.output_dir or "bpe_tokenizer")

    if not os.path.exists(text_folder):
        print(f"❌ Папка с текстами не найдена: {text_folder}")
        raise SystemExit(1)

    print(f"📁 BASE_DIR: {BASE_DIR}")
    print(f"📂 Тексты:   {text_folder}")
    print(f"💾 Вывод:    {output_dir}")
    print(f"📄 Примитивы: {args.primitives_file}")
    
    # Печатаем статус --prims
    prims_enabled = args.prims == "on"
    print(f"⚙️  Режим PRIMS: {'включён' if prims_enabled else 'выключен'} (используйте --prims on для включения)")

    files_all = get_all_text_files(text_folder)
    if not files_all:
        print("❌ Нет .txt файлов в указанной папке.")
        raise SystemExit(1)
    print(f"📦 Найдено файлов: {len(files_all)}")

    subset_file = resolve_path(args.subset_file) if args.subset_file else ""
    if subset_file and os.path.exists(subset_file):
        wanted = {x.strip() for x in open(subset_file, encoding="utf-8") if x.strip()}
        files = [f for f in files_all if os.path.basename(f) in wanted]
        print(f"📋 Подвыборка из {os.path.relpath(subset_file, BASE_DIR)}: найдено {len(files)} из {len(wanted)}")
    else:
        files = select_subset_by_hash(files_all, k=max(1, args.subset_k))
    print(f"🎯 Подвыборка: {len(files)} из {len(files_all)} (~{round(100.0/max(1,args.subset_k),1)}%)")

    # Загружаем примитивы
    prims_path = resolve_path(args.primitives_file)
    if prims_enabled and not Path(prims_path).exists():
        print(f"❌ Файл примитивов не найден: {prims_path}")
        raise SystemExit(1)
    prims = load_primitives(prims_path, args.primitives_encoding, args.primitives_autodetect) if Path(prims_path).exists() else []

    state = train_functional(
        files, prims,
        vocab_size=args.vocab_size,
        min_freq=args.min_freq,
        use_morph=(not args.no_morph),
        add_yo=args.add_yo_variants,
        add_case=(not args.no_case_variants),
        prims_enabled=prims_enabled, # <-- Передаём флаг
    )

    persist_and_release(state, output_dir, prims, prims_enabled) # <-- Передаём флаг
    print(f"✅ Сохранено в: {output_dir}")
    print(f"🧾 tokenizer.json: {os.path.join(output_dir,'tokenizer.json')}")
    print(f"🧾 index2token.txt / index2token_human.txt / token_groups.json записаны.")

    print("📊Подсчитываем токены по корпусу (быстро)...")
    token_counts, total_tokens, total_lines = count_tokens_parallel(output_dir, files, args.num_workers)
    print("\n📈 Статистика токенов:")
    print(f"🔢 Всего токенов: {total_tokens}")
    print(f"📌 Уникальных токенов: {len(token_counts)}")
    print(f"📄 Строк: {total_lines}")

    if args.run_primitive_test and prims and prims_enabled: # <-- Добавлено условие prims_enabled
        print("\n🧪 Тест AddedToken для словоформ примитивов...")
        wf = expand_forms(generate_wordforms([p.lower() for p in prims], use_morph=(not args.no_morph)),
                          add_yo=args.add_yo_variants, add_case=(not args.no_case_variants))
        tok_json = os.path.join(output_dir, "tokenizer.json")
        tok = Tokenizer.from_file(tok_json)
        failures = []; examples = {}
        for lemma, bucket in wf.items():
            for w in bucket:
                if not is_clean_token(w): continue
                t1 = tok.encode(w).tokens
                ok1 = (len(t1) == 1 and t1[0] == w)
                t2 = tok.encode(f" {w} ").tokens
                ok2 = (w in t2)
                t3 = tok.encode(f"ну, {w}, да").tokens
                ok3 = (w in t3)
                if not (ok1 and ok2 and ok3):
                    failures.append((lemma, w))
                    examples[w] = {"solo": t1, "spaced": t2, "context": t3}
        if not failures:
            print("✅ Все словоформы кодируются одним токеном (включая контекст).")
        else:
            print(f"❌ Найдены проблемы у {len(failures)} словоформ.")
            shown = 0
            for _, w in failures:
                ex = examples.get(w)
                if not ex: continue
                print("— Пример:")
                print(f"  слово: {w}")
                print(f"  solo:    {ex['solo']}")
                print(f"  spaced:  {ex['spaced']}")
                print(f"  context: {ex['context']}")
                shown += 1
                if shown >= 10: break
            if args.fail_on_test_errors:
                raise SystemExit(2)

    try:
        tok = Tokenizer.from_file(os.path.join(output_dir, "tokenizer.json"))
        sample = "Ну что, алгоритм — работает? 2×2=4... Да!"
        enc = tok.encode(sample)
        print("\n=== Пример токенизации ===")
        print("Текст:", sample)
        print("Токены:", enc.tokens)
    except Exception as e:
        print("⚠️ Не удалось выполнить пример токенизации:", e)