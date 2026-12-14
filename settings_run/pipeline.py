
import json
import os
import re
from settings_run import config
from scripts.property_candidates import candidate_properties
from scripts import property_index

from scripts import (
    choice_llm_entities,
    entity_linker,
    sparql_executor,
    sparql_generator,
    subgraph,
)
from scripts.few_shot_selector import load_training_file
from scripts.llm_client import call_llm
from scripts.mention_cleaning import clean_mentions

_TRAINING_EXAMPLES = load_training_file(config.TRAINING_DATA_PATH, language="en")


HINT_MIN_SCORE = 0.85

MAX_SPARQL_REPAIRS = 2

USE_PROPERTY_INDEX = os.getenv("USE_PROPERTY_INDEX", "1") == "1"
USE_SOFT_HINT = os.getenv("USE_SOFT_HINT", "1") == "1"
USE_EMPTY_REPAIR = os.getenv("USE_EMPTY_REPAIR", "1") == "1"   # [empty_repair]
EMPTY_REPAIR_MAX_ENTITIES = 2
EMPTY_REPAIR_OUT_PROPS = 60
EMPTY_REPAIR_IN_PROPS = 25



MENTION_EXTRACTION_SYSTEM_PROMPT = """You extract entity mentions and relation
mentions from a natural language question, for later linking to Wikidata.

CRITICAL RULE: only extract text that appears LITERALLY in the question itself.
NEVER extract the answer to the question, even if you happen to know it.
Entities are the "given" things the question is about; relations describe what
is being asked. If you are not 100% sure something is written in the question,
do not include it.
 
Respond ONLY with a JSON object like:
{"entities": ["..."], "relations": ["..."]}
No explanation, no markdown, no extra text.

- "relations" must be listed IN THE ORDER they are followed, starting from the
  entity and moving towards the answer. A question with one relation has one
  item; "the director of X's spouse" has two.
- Generic nouns describing the TYPE of the answer ("country", "city") are
  relations, not entities.
"""

def _parse_mentions_json(raw: str) -> dict:

    cleaned = re.sub(r"```json|```", "", raw).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    
    start = raw.find("{")
    if start != -1:
        try:
            obj, _ = json.JSONDecoder().raw_decode(raw, start)
            return obj
        except json.JSONDecodeError:
            pass

    print(f"[pipeline] ΠΡΟΣΟΧΗ: απέτυχε το parsing των mentions. Raw response του LLM:\n{raw!r}")
    return {"entities": [], "relations": []}


_FUNCTION_WORDS = {"of", "the", "a", "an", "in", "on", "at", "to", "for", "by", "with", "is", "are", "was",
                   "were", "from", "and", "or", "as"}


def _singular_phrase(text: str) -> str:
    words = text.lower().split()
    if not words:
        return text.lower()
    w = words[-1]
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        w = w[:-1]
    return " ".join(words[:-1] + [w])


def _span_in_question(question: str, mention: str):
    
    m = re.search(re.escape(mention.strip()), question, flags=re.IGNORECASE)
    return (question[m.start():m.end()], m.start()) if m else (None, -1)


def _refine_mentions(question: str, mentions: dict, is_label=None) -> dict:
   
    entities = list(dict.fromkeys(mentions.get("entities", [])))
    relations = list(dict.fromkeys(mentions.get("relations", [])))

    relations = [r for r in relations
                 if any(w not in _FUNCTION_WORDS for w in re.findall(r"\w+", r.lower()))]

    new_entities, moved_to_rel = [], []
    for e in entities:
        span, _ = _span_in_question(question, e)
        if (is_label and span and span == span.lower()
                and (is_label(span.lower()) or is_label(_singular_phrase(span)))):
            moved_to_rel.append(e)
        else:
            new_entities.append(e)

    keep_rel = []
    for r in relations:
        span, pos = _span_in_question(question, r)
        tokens = re.findall(r"[A-Za-z0-9][\w'.-]*", span) if span else []
        content = [t for t in tokens if t.lower() not in _FUNCTION_WORDS]
        if (span and pos > 0 and content and all(t[0].isupper() or t[0].isdigit() for t in content)
                and not (is_label and is_label(span.lower()))):
            new_entities.append(span)
        else:
            keep_rel.append(r)

    
    final_rel = keep_rel if keep_rel else moved_to_rel
    return {"entities": list(dict.fromkeys(new_entities)),
            "relations": list(dict.fromkeys(final_rel))}


def extract_mentions(question: str) -> dict:
    
    raw = call_llm(question,system=MENTION_EXTRACTION_SYSTEM_PROMPT,max_tokens=200,)

    data = clean_mentions(_parse_mentions_json(raw))
    original = {"entities": data.get("entities", []), "relations": data.get("relations", [])}
    refined = _refine_mentions(question, original, is_label=property_index.is_label)
    if refined != original:
        refined["refined_from"] = original
    return refined



def _answer_type_candidates(mentions: dict) -> list:
   
    original = (mentions.get("refined_from") or {}).get("entities", [])
    dropped = [e for e in original if e not in mentions.get("entities", []) and e not in mentions.get("relations", [])]
    out = []
    for noun in dropped[:2]:
        term = _singular_phrase(noun)
        try:
            links = entity_linker.link_entities([term])
        except Exception:
            continue
        for c in _with_aliases(term, links.get(term) or []):
            if c.get("id") in sparql_generator.COMMON_CLASSES:
                out.append({"noun": noun, "id": c["id"], "label": c.get("label")})
                break
    return out


_TYPE_STOP = {"is", "are", "was", "were", "did", "do", "does", "has", "have", "had", "can", "could", "will", "would",
              "in", "on", "at", "of", "by", "with", "from", "to", "for", "that", "who", "whom", "whose", "which",
              "what", "and", "or", "the", "a", "an", "not", "also", "ever", "currently", "been", "be"}
_WH_START = re.compile(r"^\s*(?:how\s+many|which|what)\s+(.+)$", re.IGNORECASE)


_WH_START_7D = re.compile(r"^\s*(?:in\s+)?(?:how\s+many|which|what)\s+(.+)$", re.IGNORECASE)
_WH_IS_7D = re.compile(r"^\s*(?:what|who)(?:'s|\s+is|\s+are|\s+was|\s+were)\s+the\s+(.+)$", re.IGNORECASE)
_SUPERLATIVE_7D = re.compile(r"^(?:(?:\w+est|first|last|nearest|closest|most|least)\s+)+(?=\w)", re.IGNORECASE)


def _term_variants(span: str) -> list:
   
    words = span.lower().split()
    if not words:
        return [span.lower()]
    w, out = words[-1], [span.lower()]
    if w.endswith("ies") and len(w) > 4:
        out += [" ".join(words[:-1] + [w[:-1]]), " ".join(words[:-1] + [w[:-3] + "y"])]
    elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        out.append(" ".join(words[:-1] + [w[:-1]]))
    return list(dict.fromkeys(out))


def _with_aliases(term: str, cands: list) -> list:
    try:
        extra = entity_linker._alias_candidates(term)
    except Exception:
        extra = []
    have = {c.get("id") for c in cands}
    return list(cands) + [c for c in extra if c.get("id") not in have]


def _class_usage(qid: str):
   
    best = None
    for prop in ("P31", "P106"):
        try:
            rows = sparql_executor.run_sparql(
                "PREFIX wd: <http://www.wikidata.org/entity/>\n"
                "PREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
                f"SELECT (COUNT(*) AS ?n) WHERE {{ SELECT ?s WHERE {{ ?s wdt:{prop} wd:{qid} }} LIMIT 1000 }}")
            n = int(float(rows[0]["n"])) if rows else 0
        except Exception:
            n = 0
        if n >= 3 and (best is None or n > best[1]):
            best = (prop, n)
    return best


def _question_type_candidates(question: str, mentions: dict) -> list:
    
    q = (question or "").strip()
    rest, via_superlative = None, False
    m2 = _WH_IS_7D.match(q)            
    if m2 and _SUPERLATIVE_7D.match(m2.group(1)):
        rest, via_superlative = _SUPERLATIVE_7D.sub("", m2.group(1), count=1), True
    if rest is None:
        m = _WH_START_7D.match(q)      
        rest = m.group(1) if m else None
    if rest is None:
        return []
    words, cut = [], None
    for w in re.findall(r"[A-Za-z0-9][\w'.-]*", rest):
        if w.lower() in _TYPE_STOP:
            cut = w.lower()
            break
        words.append(w)
        if len(words) >= 3:
            break
    if not words or (via_superlative and len(words) == 1 and cut == "of"):   
        return []
    entity_texts = [e.lower() for e in mentions.get("entities", [])]
    n = len(words)
    spans = [(i, i + k) for k in range(n, 0, -1) for i in range(0, n - k + 1)]
    best = None
    for i, j in spans[:6]:
        span = " ".join(words[i:j])
        
        for term in _term_variants(span):
            try:
                links = entity_linker.link_entities([term])
            except Exception:
                continue
            cands = (links.get(term) or [])[:5]
            for c in _with_aliases(term, links.get(term) or []):
                if c.get("id") in sparql_generator.COMMON_CLASSES:
                    return [{"noun": span, "id": c["id"], "label": c.get("label"), "prop": "P31"}]
            for c in cands:
                if (c.get("label") or "").lower() == term and not c.get("alias"):
                    use = _class_usage(c["id"])
                    if use and (best is None or use[1] > best[0]):
                        best = (use[1], {"noun": span, "id": c["id"], "label": c.get("label"), "prop": use[0]})
    return [best[1]] if best else []



USE_NGRAM_ENTITIES = os.getenv("USE_NGRAM_ENTITIES", "1") == "1"
NGRAM_TOP_K = 1
NGRAM_MAX_ENTITIES = 8
_NG_STOP = set(_TYPE_STOP) | {"when", "where", "why", "how", "than", "as", "its", "it", "there", "this", "these", "those",
                              "their", "his", "her", "many", "much", "more", "most", "any", "all", "one", "me", "us", "s",
                              "if", "after", "before", "about", "into", "over", "under",
                              "found", "focus", "made", "named", "born", "known", "based", "called", "located", "used",
                              "given", "won", "win", "wrote", "written", "directed", "appear", "appeared", "star", "starred",
                              "play", "played", "work", "worked"}
_NG_CACHE: dict = {}

# [ngram_fallback]
import os as _ng_os

NGRAM_FALLBACK_MODE = _ng_os.getenv("NGRAM_FALLBACK", "off").lower()
NGRAM_FALLBACK = NGRAM_FALLBACK_MODE in ("on", "1", "true", "select")  # [ngram_select]
NGRAM_FALLBACK_MODEL = _ng_os.getenv("NGRAM_FALLBACK_MODEL", "")
NGRAM_WIDE_MAX = int(_ng_os.getenv("NGRAM_WIDE_MAX", "20") or 20)
_NG_WIDE = False


def _ng_cap() -> int:
    return NGRAM_WIDE_MAX if _NG_WIDE else NGRAM_MAX_ENTITIES


def _norm_label(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", (s or "").lower().replace("-", " ")).strip()


def _ngram_lookup(term: str) -> list:
    """Ακριβές label (και alias) στο τοπικό index. Προτεραιότητα στις γνωστές κλάσεις των training queries. Top-NGRAM_TOP_K."""
    if term in _NG_CACHE:
        return _NG_CACHE[term]
    found = []
    try:
        for c in entity_linker.search_wikidata(term, "item", 20):
            if _norm_label(c.get("label")) == _norm_label(term) and c["id"] not in [f["id"] for f in found]:
                found.append({"id": c["id"], "label": c.get("label"), "description": c.get("description")})
    except Exception:
        pass
    try:
        for c in entity_linker._alias_candidates(term):
            if c.get("id") not in [f["id"] for f in found]:
                found.append({"id": c["id"], "label": c.get("label"), "description": c.get("description")})
    except Exception:
        pass
    common = [f for f in found if f["id"] in sparql_generator.COMMON_CLASSES]
    out = (common or found)[:NGRAM_TOP_K]
    _NG_CACHE[term] = out
    return out


# [demonym]
import os as _dm_os, json as _dm_json
from pathlib import Path as _DmPath

DEMONYM_LOOKUP = _dm_os.getenv("DEMONYM_LOOKUP", "off").lower() in ("on", "1", "true")
DEMONYM_MAX = int(_dm_os.getenv("DEMONYM_MAX", "3") or 3)
DEMONYM_FILE = _dm_os.getenv("DEMONYM_FILE", "indexes/demonyms_en.json")
_DEMONYM_TAB = None
_DM_STOP = set("a an the of in on at to for by with from and or is are was were be been who whom whose which what when where how "
               "do does did has have had that this these those it its as into than then there their they them he she his her not no".split())


def _demonym_table() -> dict:
    global _DEMONYM_TAB
    if _DEMONYM_TAB is None:
        _DEMONYM_TAB = {}
        p = _DmPath(DEMONYM_FILE)
        if not p.is_absolute():
            p = _DmPath(__file__).resolve().parent.parent / DEMONYM_FILE
        try:
            _DEMONYM_TAB = _dm_json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[demonym] ΔΕΝ φορτώθηκε ο πίνακας {p}: {e} (τρέξε build_demonym_table.py)")
    return _DEMONYM_TAB


def _demonym_candidates(question, seen) -> list:
    
    if not DEMONYM_LOOKUP:
        return []
    tab = _demonym_table()
    if not tab:
        return []
    toks = re.findall(r"[A-Za-z][\w'.-]*", question or "")
    out, got = [], set(seen or ())
    done = []
    for n in (3, 2, 1):
        for i in range(len(toks) - n + 1):
            seg = toks[i:i + n]
            ph = " ".join(seg)
            pl = ph.lower()
            if len(pl) < 3 or seg[0].lower() in _DM_STOP or seg[-1].lower() in _DM_STOP:
                continue
            if any(f" {pl} " in f" {d} " for d in done):
                continue
            hit = tab.get(pl) or (tab.get(pl[:-1]) if pl.endswith("s") else None)
            if not hit:
                continue
            done.append(pl)
            for c in hit[:DEMONYM_MAX]:
                if c["id"] not in got:
                    got.add(c["id"])
                    out.append({"phrase": ph, "id": c["id"], "label": c.get("label", ""), "description": ""})
    return out


def _ngram_candidates(question: str, entity_links: dict, mentions: dict, answer_type: list = None) -> list:
    
    _regular = bool(USE_NGRAM_ENTITIES or _NG_WIDE)   # [demonym]
    if not (_regular or DEMONYM_LOOKUP):
        return []
    seen = {c.get("id") for cands in (entity_links or {}).values() for c in (cands or [])[:3]}
    seen |= {t.get("id") for t in (answer_type or [])}
    _dem = _demonym_candidates(question, seen)   # [demonym]
    seen |= {c['id'] for c in _dem}
    if not _regular:
        out = _dem[:_ng_cap()]
        try:
            out = entity_linker.add_descriptions(out) or out
        except Exception:
            pass
        return out
    ent_texts = [e.lower() for e in (mentions or {}).get("entities", [])]   
    toks = re.findall(r"[A-Za-z0-9][\w'.-]*", question or "")
    phrases = []
    for n in (3, 2, 1):
        for i in range(0, len(toks) - n + 1):
            seg = toks[i:i + n]
            if seg[0].lower() in _NG_STOP or seg[-1].lower() in _NG_STOP:
                continue
            phrase = " ".join(seg)
            pl = phrase.lower()
            if (not _NG_WIDE) and any(pl != e and f" {pl} " in f" {e} " for e in ent_texts):  
                continue
            phrases.append(phrase)
    out, matched = list(_dem), []   # [demonym] τα δημώνυμα μπαίνουν πρώτα
    for ph in phrases:                                   
        pl = ph.lower()
        if (not _NG_WIDE) and any(f" {pl} " in f" {m} " for m in matched):  
            continue
        variants = _term_variants(ph)
        for term in variants[1:] + variants[:1]:        
            raw = _ngram_lookup(term)
            if not raw:
                continue
            matched.append(pl)
            for c in raw:
                if c["id"] not in seen:
                    seen.add(c["id"])
                    out.append({"phrase": ph, **c})
            break
        if len(out) >= _ng_cap():
            break
    out = out[:_ng_cap()]
    try:
        out = entity_linker.add_descriptions(out) or out
    except Exception:
        pass
    return out


_QID_IN_QUERY = re.compile(r"\bwd:(Q\d+)\b")
_DIRECT_NS = "http://www.wikidata.org/prop/direct/"
_PMENU_CACHE = {}


def _property_menu(qid):
   
    if qid in _PMENU_CACHE:
        return _PMENU_CACHE[qid]
    menu = []
    try:
        property_index.load()
        meta = property_index._meta["props"]
        ent = f"<http://www.wikidata.org/entity/{qid}>"
        q_out = (f'SELECT ?p (COUNT(*) AS ?n) WHERE {{ {ent} ?p ?o . FILTER(STRSTARTS(STR(?p), "{_DIRECT_NS}")) }} '
                 f'GROUP BY ?p ORDER BY DESC(?n)')
        q_in = (f'SELECT ?p (COUNT(*) AS ?n) WHERE {{ {{ SELECT ?p WHERE {{ ?s ?p {ent} . '
                f'FILTER(STRSTARTS(STR(?p), "{_DIRECT_NS}")) }} LIMIT 3000 }} }} GROUP BY ?p ORDER BY DESC(?n)')
        for direction, q, cap in (("out", q_out, EMPTY_REPAIR_OUT_PROPS), ("in", q_in, EMPTY_REPAIR_IN_PROPS)):
            try:
                rows = sparql_executor.run_sparql(q)
            except Exception:
                rows = []
            kept = 0
            for r in rows:
                pid = (r.get("p") or "").rsplit("/", 1)[-1]
                m = meta.get(pid)
                if not m or "ExternalId" in (m.get("type") or ""):
                    continue
                menu.append((pid, m.get("label", ""), direction))
                kept += 1
                if kept >= cap:
                    break
    except Exception:
        menu = []
    _PMENU_CACHE[qid] = menu
    return menu


# [prop_ngrams]
import os as _png_os

PROP_NGRAMS = _png_os.getenv("PROP_NGRAMS", "off").lower()
PROP_NGRAM_K = int(_png_os.getenv("PROP_NGRAM_K", "2") or 2)
PROP_NGRAM_MIN = float(_png_os.getenv("PROP_NGRAM_MIN", "0.5") or 0.5)
PROP_NGRAM_MAX = int(_png_os.getenv("PROP_NGRAM_MAX", "8") or 8)
_PNG_STOP = set("a an the of in on at to for by with from and or is are was were be been who whom whose which what when where how "
                "do does did has have had that this these those it its as into than then there their they them he she his her not no".split())
_PNG_KEY = "[other phrases of the question]"


def _png_pid(c):
    if isinstance(c, dict):
        return c.get("id") or c.get("property_id") or c.get("pid") or c.get("property")
    if isinstance(c, (list, tuple)) and c:
        return c[0]
    return None


def _prop_ngram_active() -> bool:
    if PROP_NGRAMS in ("on", "1", "true"):
        return True
    return PROP_NGRAMS == "fallback" and bool(globals().get("_NG_WIDE"))


def _prop_ngram_candidates(question, relation_links, property_cands, hint) -> list:
    seen = set()
    for cands in (relation_links or {}).values():
        for c in (cands or []):
            seen.add(_png_pid(c))
    for c in (property_cands or []):
        seen.add(_png_pid(c))
    try:
        for h in ((hint or {}).get("hops") or []):
            seen.add(h.get("property_id"))
        for pid in ((hint or {}).get("path") or []):
            seen.add(pid)
    except Exception:
        pass
    toks = re.findall(r"[A-Za-z0-9][\w'.-]*", question or "")
    phrases = []
    for n in (3, 2, 1):
        for i in range(len(toks) - n + 1):
            seg = toks[i:i + n]
            if seg[0].lower() in _PNG_STOP or seg[-1].lower() in _PNG_STOP:
                continue
            phrases.append(" ".join(seg))
    best = {}
    for ph in phrases:
        try:
            res = property_index.search(ph, k=PROP_NGRAM_K) or []
        except Exception:
            res = []
        for c in res:
            pid = c.get("id")
            sc = float(c.get("score", 0) or 0)
            if pid and pid not in seen and sc >= PROP_NGRAM_MIN and sc > best.get(pid, (0, None))[0]:
                best[pid] = (sc, c.get("label"))
    ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:PROP_NGRAM_MAX]
    return [{"id": pid, "label": lb, "score": round(sc, 3)} for pid, (sc, lb) in ranked]


# [qid_label_rule]
import os as _qlr_os

QID_LABEL_RULE = _qlr_os.getenv("QID_LABEL_RULE", "off").lower() in ("on", "1", "true")
_QLR_CACHE = {}


def _qlr_norm(s):
    return " " + re.sub(r"[^a-z0-9 ]+", " ", str(s).lower()).strip() + " "


def _qlr_variants(s):
    n = _qlr_norm(s).strip()
    return {" " + n + " ", " " + n + "s ", " " + (n[:-1] if n.endswith("s") else n) + " "}


def _qlr_lit(v):
    
    v = str(v or "").strip()
    if v.startswith('"'):
        e = v.rfind('"')
        if e > 0:
            v = v[1:e]
    return v


def _qlr_labels(qids):
    need = [q for q in qids if q not in _QLR_CACHE]
    if need:
        vals = " ".join(f"<http://www.wikidata.org/entity/{q}>" for q in need)
        q = ("SELECT ?e ?l WHERE { VALUES ?e { %s } { ?e <http://www.w3.org/2000/01/rdf-schema#label> ?l } UNION "
             "{ ?e <http://www.w3.org/2004/02/skos/core#altLabel> ?l } FILTER(LANG(?l) = \"en\") }" % vals)
        got = {x: set() for x in need}
        try:
            for r in sparql_executor.run_sparql(q) or []:
                e = str(r.get("e") or "").rsplit("/", 1)[-1]
                if e in got:
                    got[e].add(_qlr_lit(r.get("l")))
        except Exception as ex:
            print(f"[qid_label_rule] αποτυχία labels: {ex}")
            return {x: set() for x in qids}
        _QLR_CACHE.update(got)
    return {x: _QLR_CACHE.get(x, set()) for x in qids}


def _qid_label_rule_ok(question, query, allowed):
    
    if not QID_LABEL_RULE:
        return []
    try:
        foreign = sparql_generator.foreign_qids(query, allowed) or []
    except Exception:
        return []
    if not foreign:
        return []
    nt = _qlr_norm(question)
    labs = _qlr_labels(list(dict.fromkeys(foreign)))
    inv = {}
    try:
        if "_demonym_table" in globals():
            for k, lst in _demonym_table().items():
                for c in lst:
                    inv.setdefault(c["id"], set()).add(k)
    except Exception:
        inv = {}
    kept = []
    for f in dict.fromkeys(foreign):
        why = None
        for lb in labs.get(f, ()):
            if len(lb.strip()) >= 3 and any(v in nt for v in _qlr_variants(lb)):
                why = f"label:{lb}"
                break
        if not why:
            for dk in inv.get(f, ()):
                if any(v in nt for v in _qlr_variants(dk)):
                    why = f"demonym:{dk}"
                    break
        if why:
            kept.append((f, why))
    return kept


# [soft_pool]
import os as _sp_os

SOFT_HINT_QUESTION = _sp_os.getenv("SOFT_HINT_QUESTION", "off").lower() in ("on", "1", "true")
SOFT_POOL = _sp_os.getenv("SOFT_POOL", "off").lower() in ("on", "1", "true")
SOFT_POOL_MAX = int(_sp_os.getenv("SOFT_POOL_MAX", "6") or 6)
SOFT_POOL_MIN = float(_sp_os.getenv("SOFT_POOL_MIN", "0.3") or 0.3)
SOFT_POOL_NEIGHBORS = int(_sp_os.getenv("SOFT_POOL_NEIGHBORS", "300") or 300)
_SP_ENTITIES = 3          # πόσες οντότητες (η πρώτη υποψήφια κάθε mention) εξερευνώνται
_SP_PER_GROUP = 3         # max patterns ανά (οντότητα, είδος, πρώτο property) 
# [cost_counters]
_POOL_COST = {"queries": 0, "seconds": 0.0, "saved": 0}


class _PoolCache(dict):
    """Όπως ένα dict, αλλά θυμάται πόσα ερωτήματα κόστισε κάθε εγγραφή, ώστε να μετράμε και όσα γλιτώσαμε από τη cache."""
    def __init__(self):
        super().__init__()
        self._cost, self._mark = {}, {}

    def __contains__(self, key):
        hit = dict.__contains__(self, key)
        if not hit:
            self._mark[key] = _POOL_COST["queries"]
        return hit

    def __getitem__(self, key):
        _POOL_COST["saved"] += self._cost.get(key, 0)
        return dict.__getitem__(self, key)

    def __setitem__(self, key, value):
        self._cost[key] = _POOL_COST["queries"] - self._mark.get(key, _POOL_COST["queries"])
        dict.__setitem__(self, key, value)


_SP_CACHE = _PoolCache()
_SP_STRUCT = {"P31", "P279"}
_SP_PROP = "http://www.wikidata.org/prop/P"
_SP_DIR = "http://www.wikidata.org/prop/direct/P"
_SP_QUAL = "http://www.wikidata.org/prop/qualifier/P"
_SP_STAT = "http://www.wikidata.org/prop/statement/P"
_SP_ENT = "http://www.wikidata.org/entity/Q"
SOFT_POOL3 = _sp_os.getenv("SOFT_POOL3", "off").lower() in ("on", "1", "true", "yes")   # [pool_hop3]
SOFT_POOL3_SEEDS = int(_sp_os.getenv("SOFT_POOL3_SEEDS", "6") or 6)
SOFT_POOL3_MIN = float(_sp_os.getenv("SOFT_POOL3_MIN", "0.5") or 0.5)
SOFT_POOL3_MAX = int(_sp_os.getenv("SOFT_POOL3_MAX", "3") or 3)
SOFT_POOL3_RESERVE = _sp_os.getenv("SOFT_POOL3_RESERVE", "off").lower() in ("on", "1", "true", "yes")   # [pool3_reserve]
SOFT_POOL3_SCOPE = _sp_os.getenv("SOFT_POOL3_SCOPE", "third").lower()   # "third": μόνο στην τρίτη προσπάθεια (n-gram fallback), "all": παντού
POOL_DEPTH = (_sp_os.getenv("POOL_DEPTH", "") or "").strip()   # [pool_depth]
POOL_DEPTH_MODE = (_sp_os.getenv("POOL_DEPTH_MODE", "fixed") or "fixed").strip().lower()
POOL_DEPTH_MAP = (_sp_os.getenv("POOL_DEPTH_MAP", "1:2,2-3:3,4+:4") or "1:2,2-3:3,4+:4").strip()
POOL_CLASS_FILE = (_sp_os.getenv("POOL_CLASS_FILE", "") or "").strip()
SOFT_POOL4_MAX = int(_sp_os.getenv("SOFT_POOL4_MAX", "2") or 2)
POOL_NO_INVERSE = _sp_os.getenv("POOL_NO_INVERSE", "off").lower() in ("on", "1", "true", "yes")   # [no_inverse]
POOL_CHAIN_DEDUP = _sp_os.getenv("POOL_CHAIN_DEDUP", "off").lower() in ("on", "1", "true", "yes")   # [chain_dedup]


def _sp_meta():
    try:
        property_index.load()
        return property_index._meta["props"]
    except Exception as e:
        print("[soft_pool] το property_index δεν φορτώθηκε: %s" % e)
        return {}


def _sp_rows(query):
    import time as _pc_time   # [cost_counters]
    _t = _pc_time.time()
    _POOL_COST["queries"] += 1
    try:
        return sparql_executor.run_sparql(query, timeout=25, max_retries=1) or []
    except Exception:
        return []
    finally:
        _POOL_COST["seconds"] += _pc_time.time() - _t


def _sp_id(uri):
    return str(uri or "").rsplit("/", 1)[-1]


def _sp_int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def _sp_ok(pid, meta):
    m = meta.get(pid)
    return bool(m) and "ExternalId" not in (m.get("type") or "")


def _sp_qualifiers(qid):

    key = ("q", qid)
    if key in _SP_CACHE:
        return _SP_CACHE[key]
    ent = "<http://www.wikidata.org/entity/%s>" % qid
    q_out = ('SELECT ?p ?pq (COUNT(*) AS ?n) WHERE { { SELECT ?p ?st WHERE { ' + ent + ' ?p ?st . '
             'FILTER(STRSTARTS(STR(?p), "' + _SP_PROP + '")) } LIMIT 3000 } '
             '?st ?pq ?v . FILTER(STRSTARTS(STR(?pq), "' + _SP_QUAL + '")) } GROUP BY ?p ?pq')
    q_in = ('SELECT ?p ?pq (COUNT(*) AS ?n) WHERE { { SELECT ?p ?st WHERE { ?st ?p ' + ent + ' . '
            'FILTER(STRSTARTS(STR(?p), "' + _SP_STAT + '")) } LIMIT 3000 } '
            '?st ?pq ?v . FILTER(STRSTARTS(STR(?pq), "' + _SP_QUAL + '")) } GROUP BY ?p ?pq')
    out = []
    for kind, q in (("qual_out", q_out), ("qual_in", q_in)):
        for r in _sp_rows(q):
            out.append({"kind": kind, "main": _sp_id(r.get("p")), "pid": _sp_id(r.get("pq")), "n": _sp_int(r.get("n"))})
    _SP_CACHE[key] = out
    return out


def _sp_hop2(qid):
    """Διαδρομές δύο βημάτων: [{"dir","p1","p2","n"}], dir out: E -p1-> n -p2-> x, dir in: n -p1-> E, n -p2-> x. Δείγμα SOFT_POOL_NEIGHBORS γειτόνων."""
    key = ("h", qid)
    if key in _SP_CACHE:
        return _SP_CACHE[key]
    ent = "<http://www.wikidata.org/entity/%s>" % qid
    flt = ('FILTER(STRSTARTS(STR(?p1), "' + _SP_DIR + '")) FILTER(STRSTARTS(STR(?s), "' + _SP_ENT + '"))')
    first = {"out": ent + " ?p1 ?s . " + flt, "in": "?s ?p1 " + ent + " . " + flt}
    out = []
    for d, pat in first.items():
        q = ('SELECT ?p1 ?p2 (COUNT(*) AS ?n) WHERE { { SELECT ?p1 ?s WHERE { ' + pat + ' } LIMIT ' + str(SOFT_POOL_NEIGHBORS) + ' } '
             '?s ?p2 ?o . FILTER(STRSTARTS(STR(?p2), "' + _SP_DIR + '")) } GROUP BY ?p1 ?p2')
        for r in _sp_rows(q):
            out.append({"dir": d, "p1": _sp_id(r.get("p1")), "p2": _sp_id(r.get("p2")), "n": _sp_int(r.get("n"))})
    _SP_CACHE[key] = out
    return out


# [pool_hop3]
def _sp_hop3(qid, d, p1, p2):
    """Τρίτο βήμα: properties των items στα οποία καταλήγει το hop2 pattern. [{"p3","n"}]. Δείγμα 300 items, μόνο entities."""
    key = ("h3", qid, d, p1, p2)
    if key in _SP_CACHE:
        return _SP_CACHE[key]
    ent = "<http://www.wikidata.org/entity/%s>" % qid
    if d == "out":
        first = ent + " <" + _SP_DIR + p1[1:] + "> ?nb ."
    else:
        first = "?nb <" + _SP_DIR + p1[1:] + "> " + ent + " ."
    q = ('SELECT ?p3 (COUNT(*) AS ?n3) WHERE { { SELECT ?m WHERE { ' + first + ' ?nb <' + _SP_DIR + p2[1:] + '> ?m . '
         'FILTER(STRSTARTS(STR(?m), "' + _SP_ENT + '")) } LIMIT 300 } '
         '?m ?p3 ?o . FILTER(STRSTARTS(STR(?p3), "' + _SP_DIR + '")) } GROUP BY ?p3')
    rows = _sp_rows(q)
    out = [{"p3": _sp_id(r.get("p3")), "n": _sp_int(r.get("n3"))} for r in rows]
    if rows:   # αποτυχία/κενό δεν μπαίνει στο cache
        _SP_CACHE[key] = out
    return out


# [chain_dedup]
def _sp_chain_dedup(lst):
    """Κρατά την πρώτη (καλύτερη, η λίστα είναι ήδη ταξινομημένη) παραλλαγή ανά αλυσίδα από το 2ο βήμα και πέρα."""
    if not POOL_CHAIN_DEDUP:
        return lst
    out, seen = [], set()
    for i in lst:
        ids = re.findall(r"wdt:(P\d+)", i.get("pattern", ""))
        key = tuple(ids[1:]) or i.get("pattern")
        if key in seen:
            continue
        seen.add(key)
        out.append(i)
    return out


# [no_inverse]
_SP_INV = {}


def _sp_is_inverse(a, b):
    """True αν τα properties a, b είναι δηλωμένα αντίστροφα (P1696), προς οποιαδήποτε κατεύθυνση. Φορτώνει τα ζευγάρια μία φορά."""
    if not POOL_NO_INVERSE:
        return False
    if "pairs" not in _SP_INV:
        q = ('SELECT ?a ?b WHERE { ?a <' + _SP_DIR[:-1] + 'P1696> ?b . '
             'FILTER(STRSTARTS(STR(?a), "http://www.wikidata.org/entity/P")) FILTER(STRSTARTS(STR(?b), "http://www.wikidata.org/entity/P")) }')
        rows = _sp_rows(q)
        pairs = set()
        for r in rows:
            x, y = _sp_id(r.get("a")), _sp_id(r.get("b"))
            if x and y:
                pairs.add((x, y)); pairs.add((y, x))
        if rows:   # κενό/αποτυχία δεν μπαίνει στο cache
            _SP_INV["pairs"] = pairs
        else:
            return False
    return (a, b) in _SP_INV["pairs"]


# [pool_depth]
def _sp_class_map():
    """Φορτώνει (μία φορά) το JSON {ερώτηση: κλάση}. Λείπει/αποτυχία => κενό."""
    if "m" not in _SP_CLASS_CACHE:
        m = {}
        if POOL_CLASS_FILE:
            try:
                import json as _json
                with open(POOL_CLASS_FILE, encoding="utf-8") as f:
                    m = _json.load(f)
            except Exception as e:
                print("[pool_depth] δεν διαβάστηκε το POOL_CLASS_FILE: %s" % e)
        _SP_CLASS_CACHE["m"] = m
    return _SP_CLASS_CACHE["m"]


_SP_CLASS_CACHE = {}


def _sp_depth_for(question):
    """Βάθος του pool για αυτή την ερώτηση (2..4). Καταγράφεται στο _POOL_COST["depth"]."""
    base = int(POOL_DEPTH) if POOL_DEPTH.isdigit() else (3 if SOFT_POOL3 else 2)
    depth = base
    if POOL_DEPTH_MODE in ("adaptive", "oracle"):
        mp = {}
        for part in POOL_DEPTH_MAP.split(","):
            if ":" in part:
                k, v = part.rsplit(":", 1)
                if v.strip().isdigit():
                    mp[k.strip()] = int(v)
        depth = mp.get(_sp_class_map().get(question), 2)
    depth = max(2, min(4, depth))
    _POOL_COST["depth"] = depth
    return depth


def _sp_hop4(qid, d, p1, p2, p3):
    """Τέταρτο βήμα: properties των items στα οποία καταλήγει το hop3 pattern. Δείγμα 300 items, μόνο entities."""
    key = ("h4", qid, d, p1, p2, p3)
    if key in _SP_CACHE:
        return _SP_CACHE[key]
    ent = "<http://www.wikidata.org/entity/%s>" % qid
    if d == "out":
        first = ent + " <" + _SP_DIR + p1[1:] + "> ?nb ."
    else:
        first = "?nb <" + _SP_DIR + p1[1:] + "> " + ent + " ."
    q = ('SELECT ?p4 (COUNT(*) AS ?n4) WHERE { { SELECT ?m2 WHERE { ' + first + ' ?nb <' + _SP_DIR + p2[1:] + '> ?m . '
         '?m <' + _SP_DIR + p3[1:] + '> ?m2 . FILTER(STRSTARTS(STR(?m2), "' + _SP_ENT + '")) } LIMIT 300 } '
         '?m2 ?p4 ?o . FILTER(STRSTARTS(STR(?p4), "' + _SP_DIR + '")) } GROUP BY ?p4')
    rows = _sp_rows(q)
    out = [{"p4": _sp_id(r.get("p4")), "n": _sp_int(r.get("n4"))} for r in rows]
    if rows:
        _SP_CACHE[key] = out
    return out


def _sp_pool4(top3, meta, question, relation_chain):
    """Επεκτείνει τα επιλεγμένα hop3 items κατά ένα βήμα (kind hop4)."""
    cand = []
    for s in top3[:SOFT_POOL3_SEEDS]:
        if not s.get("chain"):
            continue
        d, p1, p2, p3 = s["chain"]
        rows = _sp_hop4(s["qid"], d, p1, p2, p3)
        mx = max([r["n"] for r in rows] or [0])
        for r in rows:
            p4 = r["p4"]
            if p4 in _SP_STRUCT or p4 in (p1, p2, p3) or not _sp_ok(p4, meta) or _sp_is_inverse(p3, p4):   # [no_inverse]
                continue
            if r["n"] < 2 and mx >= 2:
                continue
            cand.append((s, p4, r["n"]))
    if not cand:
        return []
    labels = list(dict.fromkeys(meta[c[1]]["label"] for c in cand))
    pseudo = [{"property_id": l, "property_label": l, "direction": "out"} for l in labels]
    best = {}
    for rel in [r for r in dict.fromkeys(relation_chain or []) if r] + [question]:
        for x in subgraph.rank_properties(rel, pseudo, top_k=len(pseudo)):
            best[x["property_id"]] = max(best.get(x["property_id"], 0.0), float(x["score"]))
    new, seen = [], set()
    for s, p4, n4 in cand:
        s4 = best.get(meta[p4]["label"], 0.0)
        if s4 < SOFT_POOL3_MIN:
            continue
        d, p1, p2, p3 = s["chain"]
        qid = s["qid"]
        if d == "out":
            pat = "wd:%s wdt:%s ?n . ?n wdt:%s ?m . ?m wdt:%s ?m2 . ?m2 wdt:%s ?x" % (qid, p1, p2, p3, p4)
        else:
            pat = "?n wdt:%s wd:%s . ?n wdt:%s ?m . ?m wdt:%s ?m2 . ?m2 wdt:%s ?x" % (p1, qid, p2, p3, p4)
        if pat in seen:
            continue
        seen.add(pat)
        new.append({"qid": qid, "el": s["el"], "kind": "hop4", "group": (qid, "hop4", d, p1, p2, p3), "pid": p4,
                    "rank_label": meta[p4]["label"], "n": n4, "pattern": pat, "score": (s["s2"] + s["s3"] + s4) / 3.0,
                    "display": "%s of the %s of the %s of related items, via '%s'" % (
                        meta[p4]["label"], meta[p3]["label"], meta[p2]["label"], meta[p1]["label"])})
    new.sort(key=lambda i: (-i["score"], -i["n"]))
    return _sp_chain_dedup(new)[:SOFT_POOL4_MAX]   # [chain_dedup]


def _sp_pool3(items, meta, question, relation_chain):
    """Επιστρέφει νέα items (kind hop3) που επεκτείνουν τα καλύτερα hop2 items κατά ένα βήμα."""
    seeds = sorted((i for i in items if i.get("kind") == "hop2" and i.get("hop") and i["score"] >= SOFT_POOL_MIN),
                   key=lambda i: (-i["score"], -i["n"]))[:SOFT_POOL3_SEEDS]
    cand = []
    for s in seeds:
        d, p1, p2 = s["hop"]
        rows = _sp_hop3(s["qid"], d, p1, p2)
        mx = max([r["n"] for r in rows] or [0])
        for r in rows:
            p3 = r["p3"]
            if p3 in _SP_STRUCT or p3 in (p1, p2) or not _sp_ok(p3, meta) or _sp_is_inverse(p2, p3):   # [no_inverse]
                continue
            if r["n"] < 2 and mx >= 2:
                continue
            cand.append((s, p3, r["n"]))
    if not cand:
        return []
    labels = list(dict.fromkeys(meta[c[1]]["label"] for c in cand))
    pseudo = [{"property_id": l, "property_label": l, "direction": "out"} for l in labels]
    best = {}
    for rel in [r for r in dict.fromkeys(relation_chain or []) if r] + [question]:
        for x in subgraph.rank_properties(rel, pseudo, top_k=len(pseudo)):
            best[x["property_id"]] = max(best.get(x["property_id"], 0.0), float(x["score"]))
    new, seen = [], set()
    for s, p3, n3 in cand:
        s3 = best.get(meta[p3]["label"], 0.0)
        if s3 < SOFT_POOL3_MIN:
            continue
        d, p1, p2 = s["hop"]
        qid = s["qid"]
        if d == "out":
            pat = "wd:%s wdt:%s ?n . ?n wdt:%s ?m . ?m wdt:%s ?x" % (qid, p1, p2, p3)
        else:
            pat = "?n wdt:%s wd:%s . ?n wdt:%s ?m . ?m wdt:%s ?x" % (p1, qid, p2, p3)
        if pat in seen:
            continue
        seen.add(pat)
        new.append({"qid": qid, "el": s["el"], "kind": "hop3", "group": (qid, "hop3", d, p1, p2), "pid": p3,
                    "chain": (d, p1, p2, p3), "s2": s["score"], "s3": s3,   # [pool_depth]
                    "rank_label": meta[p3]["label"], "n": n3, "pattern": pat, "score": (s["score"] + s3) / 2.0,
                    "display": "%s of the %s of related items, via '%s'" % (meta[p3]["label"], meta[p2]["label"], meta[p1]["label"])})
    new.sort(key=lambda i: (-i["score"], -i["n"]))
    top3 = _sp_chain_dedup(new)[:SOFT_POOL3_MAX]   # [chain_dedup]
    if (_POOL_COST.get("depth") or 3) >= 4:   # [pool_depth]
        try:
            top3 = top3 + _sp_pool4(top3, meta, question, relation_chain)
        except Exception as e:
            print("[pool_depth] hop4 αποτυχία: %s" % e)
    return top3


def _soft_pool_candidates(question, entity_links, relation_chain):
    """Επιπλέον υποψήφια του soft hint: qualifiers + hop2, με έτοιμο pattern. Κατάταξη με relation mentions + ολόκληρη την ερώτηση."""
    meta = _sp_meta()
    if not meta:
        return []
    ents = []
    for mention, cands in (entity_links or {}).items():
        c = (cands or [None])[0]
        if c and c.get("id") and c["id"] not in [e[0] for e in ents]:
            ents.append((c["id"], c.get("label") or mention))
    items = []
    for qid, el in ents[:_SP_ENTITIES]:
        for r in _sp_qualifiers(qid):
            if not (_sp_ok(r["pid"], meta) and _sp_ok(r["main"], meta)):
                continue
            if r["kind"] == "qual_out":
                pat = "wd:%s p:%s ?st . ?st ps:%s ?v . ?st pq:%s ?x" % (qid, r["main"], r["main"], r["pid"])
            else:
                pat = "?s p:%s ?st . ?st ps:%s wd:%s . ?st pq:%s ?x" % (r["main"], r["main"], qid, r["pid"])
            items.append({"qid": qid, "el": el, "kind": r["kind"], "group": (qid, r["kind"], r["main"]), "pid": r["pid"],
                          "rank_label": meta[r["pid"]]["label"], "n": r["n"], "pattern": pat,
                          "display": "%s (qualifier of '%s')" % (meta[r["pid"]]["label"], meta[r["main"]]["label"])})
        h2 = _sp_hop2(qid)
        maxn = {}
        for r in h2:
            k = (r["dir"], r["p1"])
            maxn[k] = max(maxn.get(k, 0), r["n"])
        for r in h2:
            p1, p2, d = r["p1"], r["p2"], r["dir"]
            if p2 in _SP_STRUCT or (p1 in _SP_STRUCT and d != "in") or p1 == p2:
                continue
            if not (_sp_ok(p1, meta) and _sp_ok(p2, meta)):
                continue
            if r["n"] < 2 and maxn[(d, p1)] >= 2:
                continue
            if d == "out":
                pat = "wd:%s wdt:%s ?n . ?n wdt:%s ?x" % (qid, p1, p2)
            else:
                pat = "?n wdt:%s wd:%s . ?n wdt:%s ?x" % (p1, qid, p2)
            items.append({"qid": qid, "el": el, "kind": "hop2", "group": (qid, "hop2", d, p1), "pid": p2,
                          "hop": (d, p1, p2),   # [pool_hop3]
                          "rank_label": meta[p2]["label"], "n": r["n"], "pattern": pat,
                          "display": "%s of related items, via '%s'" % (meta[p2]["label"], meta[p1]["label"])})
    if not items:
        return []
    labels = list(dict.fromkeys(i["rank_label"] for i in items))
    pseudo = [{"property_id": l, "property_label": l, "direction": "out"} for l in labels]
    best = {}
    for rel in [r for r in dict.fromkeys(relation_chain or []) if r] + [question]:
        for x in subgraph.rank_properties(rel, pseudo, top_k=len(pseudo)):
            best[x["property_id"]] = max(best.get(x["property_id"], 0.0), float(x["score"]))
    for i in items:
        i["score"] = best.get(i["rank_label"], 0.0)
    _h3_reserved = []   # [pool3_reserve]
    _pdepth = _sp_depth_for(question)   # [pool_depth]
    if _pdepth >= 3 and (SOFT_POOL3_SCOPE == "all" or globals().get("_NG_WIDE")):   # [pool_hop3]
        try:
            _h3 = _sp_pool3(items, meta, question, relation_chain)
            if SOFT_POOL3_RESERVE:   # [pool3_reserve]
                _h3_reserved = _h3
            else:
                items = items + _h3
        except Exception as e:
            print("[pool_hop3] αποτυχία: %s" % e)
    items = sorted((i for i in items if i["score"] >= SOFT_POOL_MIN), key=lambda i: (-i["score"], -i["n"]))
    out, per, seen = [], {}, set()
    for i in items:
        if i["pattern"] in seen or per.get(i["group"], 0) >= _SP_PER_GROUP:
            continue
        seen.add(i["pattern"])
        per[i["group"]] = per.get(i["group"], 0) + 1
        out.append({"qid": i["qid"], "entity_label": i["el"], "relation": "(question)", "property_id": i["pid"],
                    "property_label": i["display"], "direction": "q" if i["kind"].startswith("qual") else "2",
                    "score": round(i["score"], 3), "pattern": i["pattern"]})
        if len(out) >= SOFT_POOL_MAX:
            break
    for i in _h3_reserved:   # [pool3_reserve]
        if i["pattern"] in seen:
            continue
        seen.add(i["pattern"])
        out.append({"qid": i["qid"], "entity_label": i["el"], "relation": "(question)", "property_id": i["pid"],
                    "property_label": i["display"], "direction": "2",
                    "score": round(i["score"], 3), "pattern": i["pattern"]})
    try:   # [pool_log]
        _POOL_EXEC_LOG.append([dict(_o) for _o in out])   # [pool_exec]
        _POOL_EXEC_RELS.extend(list(relation_chain or []))   # [pool_exec_rels]
        _lst = _POOL_COST.setdefault("items", [])
        for _o in out:
            _p = _o.get("pattern", "")
            _lst.append({"hops": _p.count("wdt:") if "pq:" not in _p else None, "kind": "qual" if "pq:" in _p else "hop",
                         "score": _o.get("score"), "pattern": _p})
    except Exception:
        pass
    return out


def _soft_candidates(question, entity_links, relation_chain):
    
    rels = list(relation_chain or [])
    if SOFT_HINT_QUESTION and question and question not in rels:
        rels.append(question)
    out = list(candidate_properties(entity_links, rels)) if rels else []
    if SOFT_POOL:
        try:
            out += _soft_pool_candidates(question, entity_links, relation_chain)
        except Exception as e:
            print("[soft_pool] αποτυχία: %s" % e)
    return out


def _empty_repair_context(sparql_query, entity_links):
    
    cc = getattr(sparql_generator, "COMMON_CLASSES", set())
    cc = cc() if callable(cc) else cc
    used = []
    for q in _QID_IN_QUERY.findall(sparql_query or ""):
        if q not in used:
            used.append(q)
    info = {}                                   # qid -> (mention, candidate)
    for mention, cands in (entity_links or {}).items():
        for c in cands or []:
            info.setdefault(c.get("id"), (mention, c))
    blocks = []
    for qid in [q for q in used if q in info and q not in cc][:EMPTY_REPAIR_MAX_ENTITIES]:
        mention, c = info[qid]
        menu = _property_menu(qid)
        if not menu:
            continue
        outs = [f"{p} {l}" for p, l, d in menu if d == "out"]
        ins = [f"{p} {l}" for p, l, d in menu if d == "in"]
        title = f"wd:{qid} ({c.get('label', mention)})"
        if outs:
            blocks.append(f"Properties that {title} has as SUBJECT (wd:{qid} wdt:P ?x):\n  " + "; ".join(outs))
        if ins:
            blocks.append(f"Properties that have {title} as OBJECT (?x wdt:P wd:{qid}):\n  " + "; ".join(ins))
    alts = []
    for mention, cands in (entity_links or {}).items():
        ids = [c.get("id") for c in (cands or [])[:3]]
        if not any(i in used for i in ids):
            continue
        others = [c for c in (cands or [])[:3] if c.get("id") not in used]
        if others:
            alts.append(f'  "{mention}": ' + "; ".join(
                f"wd:{c['id']} ({c.get('label', '')}{': ' + c['description'] if c.get('description') else ''})" for c in others))
    if alts:
        blocks.append("Other candidates for the same mentions (use one only if the entity in the query seems to be a "
                      "different sense than the question means):\n" + "\n".join(alts))
    return "\n\n".join(blocks)


def answer_question(question: str,few_shot: bool = True,verbose: bool = True,use_subgraph: bool = True,resolve_labels: bool = False,) -> dict:
    import time as _t
    from scripts import llm_client as _lc
    _t0, _c0, _s0 = _t.perf_counter(), _lc.STATS["calls"], _lc.STATS["seconds"]
   
    mentions = extract_mentions(question)
    if verbose:
        print(f"[1/4] Mentions: {mentions}")

  
    entity_links = entity_linker.link_entities(mentions["entities"])
    entity_links = choice_llm_entities.disambiguate_entities(question, entity_links, relations=mentions["relations"], verbose=verbose)
   
    if verbose:
        print(f"[2/4] Entity links: {entity_links}")

  
    relation_chain = list(dict.fromkeys(mentions["relations"]))
    
    path_match = None
    if use_subgraph and relation_chain:
        path_match = subgraph.find_best_path(entity_links, relation_chain)
        if verbose:
            if path_match:
                print(f"[3/4] Subgraph match found: {path_match}")
            else:
                print(f"[3/4] Subgraph: ΔΕΝ βρέθηκε μονοπάτι (relations={relation_chain})")
    elif verbose:
        print(f"[3/4] Subgraph παραλείφθηκε (use_subgraph={use_subgraph}, relations={relation_chain})")

    hint = path_match
    if path_match and path_match["score"] < HINT_MIN_SCORE:
        if verbose:
            print(f"[3/4] Το hint απορρίφθηκε (score {path_match['score']:.2f} < {HINT_MIN_SCORE})")
        hint = None

   
    property_cands = None
    if USE_SOFT_HINT and use_subgraph and (relation_chain or SOFT_HINT_QUESTION or SOFT_POOL) and not hint:   # [soft_pool]
        property_cands = _soft_candidates(question, entity_links, relation_chain)
        if verbose:
            print("[3/4] Soft hint (properties του entity):")
            for c in property_cands:
                print(f"       {c['relation']!r} -> {c['property_id']} {c['property_label']} "
                      f"({c['direction']}, score {c['score']:.2f})")

    relation_links = {}
    if not hint and USE_PROPERTY_INDEX:
        
        try:
            relation_links = property_index.link_relations(mentions["relations"])
            if verbose:
                print("[3/4] Property index:")
                for m, cs in relation_links.items():
                    print(f"       {m!r} -> " + ", ".join(f"{c['id']} {c['label']} ({c['score']})" for c in cs))
        except Exception as e:
            print(f"[property_index] αποτυχία ({e}), πέφτω στο API")
            relation_links = {}
    if not hint and not relation_links and not property_cands:
        relation_links = entity_linker.link_relations(mentions["relations"])

    
    answer_type = _answer_type_candidates(mentions)
    if not answer_type:
        try:
            answer_type = _question_type_candidates(question, mentions)
        except Exception as e:
            print(f"[answer_type] αποτυχία: {e}")
    if verbose and answer_type:
        print(f"[3/4] Answer type: {answer_type}")
    other_entities = []
    try:
        other_entities = _ngram_candidates(question, entity_links, mentions, answer_type)   # (8a)
    except Exception as e:
        print(f"[ngram_entities] αποτυχία: {e}")
    if verbose and other_entities:
        print(f"[3/4] Other entities (n-grams): {[(o['phrase'], o['id']) for o in other_entities]}")
    # [prop_ngrams]
    if _prop_ngram_active():
        try:
            _extra_props = _prop_ngram_candidates(question, relation_links, property_cands, hint)
            if _extra_props:
                relation_links = dict(relation_links or {})
                relation_links[_PNG_KEY] = _extra_props
                if verbose:
                    print(f"[3/4] Property n-grams: {[(c['id'], c['label']) for c in _extra_props]}")
        except Exception as e:
            print(f"[prop_ngrams] failed: {e}")
    sparql_query = sparql_generator.generate_sparql(
        question=question,
        entity_links=entity_links,
        relation_links=relation_links,
        subgraph_hint=hint,
        few_shot=few_shot,
        property_candidates=property_cands,
        answer_type=answer_type,
        other_entities=other_entities,
    )
    method = "llm_subgraph_hybrid" if hint else ("llm_soft_hint" if property_cands else "llm")
    if "# age_template" in (sparql_query or ""):
        method = "age_template"
    elif "# alive_template" in (sparql_query or ""):
        method = "alive_template"
    allowed_qids = sparql_generator.allowed_qids(entity_links, hint, answer_type, extra=other_entities)
    _qlr_kept = _qid_label_rule_ok(question, sparql_query, allowed_qids)   # [qid_label_rule]
    if _qlr_kept:
        allowed_qids = set(allowed_qids) | {q for q, _ in _qlr_kept}
        if verbose:
            print(f"[qid_label_rule] δεκτά ξένα QIDs: {_qlr_kept}")
    sparql_query, qid_info = sparql_generator.enforce_known_qids(
        question, sparql_query, allowed_qids, entity_links, verbose=verbose)
    if _qlr_kept:   # [qid_label_rule]
        qid_info = dict(qid_info or {})
        qid_info["label_rule_kept"] = [[q, w] for q, w in _qlr_kept]

    if verbose:
        print(f"[3/4] SPARQL ({method}):\n{sparql_query}")

    
    results, syntax_error = sparql_executor.run_sparql_checked(sparql_query)
    repair_attempts = 0
    while syntax_error and repair_attempts < MAX_SPARQL_REPAIRS:
        repair_attempts += 1
        if verbose:
            print(f"[3.2/4] Διόρθωση query ({repair_attempts}/{MAX_SPARQL_REPAIRS}), σφάλμα: {syntax_error}")
        sparql_query = sparql_generator.repair_sparql(question, sparql_query, syntax_error)
        sparql_query, _ = sparql_generator.enforce_known_qids(
            question, sparql_query, allowed_qids, entity_links, verbose=verbose)
        if verbose:
            print(f"[3.2/4] Διορθωμένο SPARQL:\n{sparql_query}")
        results, syntax_error = sparql_executor.run_sparql_checked(sparql_query)

   
    if not results:
        plain_query = sparql_generator.denormalize_quantities(sparql_query)
        if plain_query != sparql_query:
            plain_results = sparql_executor.run_sparql(plain_query)
            if plain_results:
                if verbose:
                    print(f"[3.4/4] Επανάληψη χωρίς normalization:\n{plain_query}")
                sparql_query, results = plain_query, plain_results

   
    if not results and method != "subgraph":
        reversed_query = sparql_generator.try_reverse_direction(sparql_query)
        if reversed_query:
            if verbose:
                print(f"[3.5/4] Δοκιμή αντίστροφης φοράς:\n{reversed_query}")
            reversed_results = sparql_executor.run_sparql(reversed_query)
            if reversed_results:
                sparql_query = reversed_query
                results = reversed_results

    if (not results and hint and f"wd:{hint['qid']}" in (sparql_query or "")
            and "pq:" not in (sparql_query or "")):
        try:
            hint_query = subgraph.build_path_query(hint["qid"], hint["hops"][:1])
            hint_results = sparql_executor.run_sparql(hint_query)
        except Exception as e:
            hint_results = []
            if verbose:
                print(f"[3.6/4] Αποτυχία fallback hint: {e}")
        if hint_results:
            if verbose:
                print(f"[3.6/4] Fallback στο query του hint:\n{hint_query}")
            sparql_query, results, method = hint_query, hint_results, "subgraph_fallback"

    
    fallback_used = None
    if not results and sparql_query:
        for kind, alt_query in sparql_generator.alternative_queries(
                sparql_query, entity_links, None, relation_links):
            try:
                alt_results = sparql_executor.run_sparql(alt_query)
            except Exception:
                alt_results = []
            if alt_results:
                if verbose:
                    print(f"[3.7/4] Fallback ({kind}):\n{alt_query}")
                sparql_query, results, fallback_used = alt_query, alt_results, kind
                method = f"{method}+fb_{kind}"
                break

    empty_info = {"reason": "not_empty" if results else ("off" if not USE_EMPTY_REPAIR else "skipped")}   # (9b)
    if (USE_EMPTY_REPAIR and not results and sparql_query     # [empty_repair]
            and not re.search(r"\bASK\b", sparql_query, re.I)
            and "_template" not in sparql_query):
        try:
            ctx = _empty_repair_context(sparql_query, entity_links)
            empty_info = {"reason": "no_context", "ctx_chars": len(ctx or ""), "ctx": (ctx or "")[:400]}   # (9b)
            if ctx:
                new_q = sparql_generator.repair_empty(question, sparql_query, ctx)
                new_q, _ = sparql_generator.enforce_known_qids(
                    question, new_q, allowed_qids, entity_links, verbose=verbose)
                empty_info["new_query"] = (new_q or "")[:500]   
                empty_info["reason"] = "same_query"
                if new_q and new_q.strip() != sparql_query.strip():
                    empty_info["reason"] = "still_empty"
                    new_res, _err = sparql_executor.run_sparql_checked(new_q)
                    if new_res:
                        empty_info["reason"] = "recovered"
                        if verbose:
                            print(f"[3.8/4] Repair σε άδειο αποτέλεσμα:\n{new_q}")
                        sparql_query, results, fallback_used = new_q, new_res, "empty_repair"
                        method = f"{method}+empty_repair"
        except Exception as e:
            empty_info["reason"] = "error"   # (9b)
            empty_info["error"] = str(e)[:200]
            if verbose:
                print(f"[3.8/4] Αποτυχία empty repair: {e}")

    results = sparql_generator.keep_answer_column(results)

    
    labels_by_uri = {}
    if resolve_labels:
        all_values = [v for row in results for v in row.values() if v]
        try:
            labels_by_uri = entity_linker.get_labels_for_uris(all_values)
        except Exception as e:
            if verbose:
                print(f"[pipeline] Η αναζήτηση labels απέτυχε ({e}). Συνεχίζω με τις raw τιμές.")

    labeled_results = []
    for row in results:
        labeled_row = {}
        for var, value in row.items():
            labeled_row[var] = labels_by_uri.get(value, value)
        labeled_results.append(labeled_row)
    
    if verbose:
        print("\n" + "="*50)
        print(" ΤΕΛΙΚΑ ΑΠΟΤΕΛΕΣΜΑΤΑ:")
        print(f" Raw Results: {results}")
        print(f" Labeled Results: {labeled_results}")
        print("="*50 + "\n")


    return {
        "question": question,
        "mentions": mentions,
        "entity_links": entity_links,
        "relation_links": relation_links,
        "method": method,
        "subgraph_match": path_match,
        "property_candidates": property_cands,
        "repair_attempts": repair_attempts,
        "timing": {"total": round(_t.perf_counter() - _t0, 1), "llm_calls": _lc.STATS["calls"] - _c0,
                   "llm_s": round(_lc.STATS["seconds"] - _s0, 1)},
        "qid_check": qid_info,
        "answer_type": answer_type,
        "other_entities": other_entities,
        "fallback": fallback_used,
        "empty_repair": empty_info,   # (9b)
        "sparql": sparql_query,
        "results": results,
        "labeled_results": labeled_results,
    }


def diagnostics(result: dict) -> dict:
   
    def top(cands, n=3):
        return [[c.get("id"), c.get("label")] for c in (cands or [])[:n]]

    hint = result.get("subgraph_match") or {}
    soft = result.get("property_candidates") or []
    return {
        "mentions": result.get("mentions"),
        "entities": {m: top(c) for m, c in (result.get("entity_links") or {}).items()},
        "relations": {m: top(c, 4) for m, c in (result.get("relation_links") or {}).items()},
        "hint": ({"qid": hint.get("qid"), "path": [h.get("property_id") for h in hint.get("hops", [])],
                  "score": round(hint.get("score", 0), 2)} if hint else None),
        "soft_hint": [[c["property_id"], c["direction"], round(c["score"], 2)] + ([c["pattern"]] if c.get("pattern") else [])
                      for c in soft[:(14 if (SOFT_HINT_QUESTION or SOFT_POOL) else 6)]],   # [soft_pool]
        "repair_attempts": result.get("repair_attempts"),
        "timing": result.get("timing"),
        "qid_check": result.get("qid_check"),
        "answer_type": result.get("answer_type"),
        "other_entities": [[o.get("id"), o.get("label"), o.get("phrase")] for o in (result.get("other_entities") or [])],
        "fallback": result.get("fallback"),
        "empty_repair": result.get("empty_repair"),   # (9b)
    }


# [llm_fallback]
import os as _fb_os

USE_LLM_FALLBACK = _fb_os.getenv("LLM_FALLBACK", "on").lower() in ("on", "1", "true")

_core_answer_question = answer_question
_core_diagnostics = diagnostics


def _is_empty_result(result: dict) -> bool:
    try:
        from evaluation.evaluate import flatten_results
        return not flatten_results(result.get("results"))
    except Exception:
        return not result.get("results")


def answer_question(question: str, *args, **kwargs) -> dict:
   
    result = _core_answer_question(question, *args, **kwargs)
    from settings_run import config as _cfg
    model = getattr(_cfg, "FALLBACK_LLM_MODEL", "")
    if not (USE_LLM_FALLBACK and model and _is_empty_result(result)):
        return result
    from scripts import llm_client as _lc
    info = {"model": model, "first_method": result.get("method")}
    if kwargs.get("verbose", True):
        print(f"[fallback] κενό αποτέλεσμα -> δεύτερη προσπάθεια με {model}")
    try:
        with _lc.use_llm(model, getattr(_cfg, "FALLBACK_LLM_BASE_URL", None), getattr(_cfg, "FALLBACK_LLM_API_KEY", None)):
            second = _core_answer_question(question, *args, **kwargs)
    except Exception as e:
        result["llm_fallback"] = {**info, "status": "error", "error": str(e)[:200]}
        return result
    if _is_empty_result(second):
        result["llm_fallback"] = {**info, "status": "also_empty"}
        return result
    second["llm_fallback"] = {**info, "status": "used"}
    second["method"] = f"fallback:{second.get('method')}"
    return second


def diagnostics(result: dict) -> dict:
    d = _core_diagnostics(result)
    if result.get("llm_fallback"):
        d["llm_fallback"] = result["llm_fallback"]
    return d

# [ngram_fallback] τρίτο βήμα: ευρεία αναζήτηση n-grams όταν το αποτέλεσμα είναι ακόμα κενό
_ng_extract_orig = extract_mentions

_NG_SELECT_SYSTEM = "You extract mentions from a question about a knowledge graph. Reply with JSON only."


_NG_SEL_LAST: dict = {}  # [ngram_select_log]


def _ng_sel_fallback(question: str, reason: str) -> dict:
    _NG_SEL_LAST["result"] = "fallback_to_original"
    _NG_SEL_LAST["reason"] = reason
    print("[ngram_select] -> αρχικά mentions (%s)" % reason)
    return _ng_extract_orig(question)


def _ng_select_extract(question: str) -> dict:
   
    _NG_SEL_LAST.clear()
    try:
        cands = _ngram_candidates(question, {}, {}, None) or []
    except Exception as e:
        return _ng_sel_fallback(question, "ngram_error: %s" % str(e)[:120])
    seen, lines, phrases = set(), [], []
    for c in cands:
        ph = (c.get("phrase") or "").strip()
        if not ph or ph.lower() in seen:
            continue
        seen.add(ph.lower())
        phrases.append(ph)
        lines.append('- "%s" -> %s' % (ph, c.get("label") or ""))
    _NG_SEL_LAST["candidates"] = phrases
    print("[ngram_select] candidates: %s" % phrases)
    if not phrases:
        return _ng_sel_fallback(question, "no_candidates")
    prompt = (
        "Question: " + question + "\n\n"
        "Phrases of the question that match entries of the knowledge base (phrase -> label):\n"
        + "\n".join(lines) + "\n\n"
        "Return a JSON object with two lists:\n"
        '- "entities": the phrases from the list above that name the things, classes or concepts the question is about. '
        "Choose only phrases that appear in the list, exactly as written, and skip the ones that are function words or only describe the relation.\n"
        '- "relations": short phrases (copied from the question) describing the relationship being asked.\n'
        "Do not answer the question. JSON only."
    )
    try:
        from scripts import llm_client as _lc_sel  # [ngram_select_fix]
        raw = _lc_sel.call_llm(prompt, system=_NG_SELECT_SYSTEM, max_tokens=600)
    except Exception as e:
        return _ng_sel_fallback(question, "llm_error: %s" % str(e)[:120])
    raw = raw if isinstance(raw, str) else str(raw)
    _NG_SEL_LAST["raw"] = raw[:400]
    print("[ngram_select] LLM raw: %s" % raw[:300].replace("\n", " "))
    try:
        data = _parse_mentions_json(raw)
    except Exception as e:
        return _ng_sel_fallback(question, "parse_error: %s" % str(e)[:120])
    allowed = {p.lower(): p for p in phrases}  # [ngram_select_match]
    for _c in cands:
        _ph = (_c.get('phrase') or '').strip()
        _lb = (_c.get('label') or '').strip().lower()
        if _ph and _lb and _lb not in allowed:
            allowed[_lb] = _ph
    for _p in list(phrases):
        _pl = _p.lower()
        allowed.setdefault(_pl[:-1] if _pl.endswith('s') else _pl + 's', _p)
    ql = (question or "").lower()
    ents = []
    for e in (data.get("entities") or []):
        p = allowed.get(str(e).strip().lower())
        if p and p not in ents:
            ents.append(p)
    rels = []
    for r in (data.get("relations") or []):
        r = str(r).strip()
        if r and r.lower() in ql and r not in rels and r.lower().strip(' ?.') != ql.strip(' ?.'):
            rels.append(r)
    if not ents:
        return _ng_sel_fallback(question, "no_valid_entities_chosen")
    out = {"entities": ents, "relations": rels}
    try:
        from scripts.mention_cleaning import clean_mentions as _cm
        out = _cm(out) or out
    except Exception:
        pass
    _NG_SEL_LAST["result"] = "selected"
    _NG_SEL_LAST["chosen"] = out
    print("[ngram_select] chosen: %s" % out)
    return out


_ng_prev_answer_question = answer_question
_ng_prev_diagnostics = diagnostics


def answer_question(question: str, *args, **kwargs) -> dict:
    result = _ng_prev_answer_question(question, *args, **kwargs)
    if not (NGRAM_FALLBACK and _is_empty_result(result)):
        return result
    global _NG_WIDE, extract_mentions
    _em_orig = extract_mentions
    info = {"model": NGRAM_FALLBACK_MODEL or "main", "first_method": result.get("method")}
    if kwargs.get("verbose", True):
        print("[ngram_fallback] κενό αποτέλεσμα -> τρίτη προσπάθεια με ευρεία αναζήτηση n-grams")
    _NG_WIDE = True
    if NGRAM_FALLBACK_MODE == "select":
        extract_mentions = _ng_select_extract
    try:
        if NGRAM_FALLBACK_MODEL:
            from settings_run import config as _cfg3
            from scripts import llm_client as _lc3
            with _lc3.use_llm(NGRAM_FALLBACK_MODEL, getattr(_cfg3, "FALLBACK_LLM_BASE_URL", None),
                              getattr(_cfg3, "FALLBACK_LLM_API_KEY", None)):
                third = _core_answer_question(question, *args, **kwargs)
        else:
            third = _core_answer_question(question, *args, **kwargs)
    except Exception as e:
        result["ngram_fallback"] = {**info, "status": "error", "error": str(e)[:200], "select": dict(_NG_SEL_LAST)}
        return result
    finally:
        _NG_WIDE = False
        extract_mentions = _em_orig
    if _is_empty_result(third):
        result["ngram_fallback"] = {**info, "status": "also_empty", "select": dict(_NG_SEL_LAST)}
        return result
    third["ngram_fallback"] = {**info, "status": "used", "select": dict(_NG_SEL_LAST)}
    third["method"] = f"{third.get('method')}+" + ("ngram_sel" if NGRAM_FALLBACK_MODE == "select" else "ngram_fb")
    if result.get("llm_fallback"):
        third["llm_fallback"] = result["llm_fallback"]
    return third


def diagnostics(result: dict) -> dict:
    d = _ng_prev_diagnostics(result)
    if result.get("ngram_fallback"):
        d["ngram_fallback"] = result["ngram_fallback"]
    return d


# [relax_empty]
import os as _rx_os
import re as _rx

USE_RELAX = _rx_os.getenv("RELAX_EMPTY", "off").lower() in ("on", "1", "true")
USE_UNBOUND_FIX = _rx_os.getenv("UNBOUND_FIX", "off").lower() in ("on", "1", "true")
RELAX_MAX_TRIES = int(_rx_os.getenv("RELAX_MAX_TRIES", "8"))

_VAR = _rx.compile(r"\?[A-Za-z_][A-Za-z0-9_]*")
_IRI = _rx.compile(r"<[^<>\s\"{}|^`\\]*>")


def _sq_strip_comments(q: str) -> str:
   
    out, i, n, quote = [], 0, len(q), None
    while i < n:
        c = q[i]
        if quote:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(q[i + 1]); i += 2; continue
            if c == quote:
                quote = None
        elif c in "\"'":
            quote = c; out.append(c)
        elif c == "<":
            m = _IRI.match(q, i)
            if m:
                out.append(m.group(0)); i = m.end(); continue
            out.append(c)
        elif c == "#":
            while i < n and q[i] != "\n":
                i += 1
            continue
        else:
            out.append(c)
        i += 1
    return "".join(out)


def _sq_scan(q: str, start: int, stop_at_close: bool):
    
    depth_b, depth_p, i, n, quote, dots = 0, 0, start, len(q), None, []
    while i < n:
        c = q[i]
        if quote:
            if c == "\\":
                i += 2; continue
            if c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c == "<":
            m = _IRI.match(q, i)
            if m:
                i = m.end(); continue
        elif c == "(":
            depth_p += 1
        elif c == ")":
            depth_p -= 1
        elif c == "{":
            depth_b += 1
        elif c == "}":
            if depth_b == 0 and stop_at_close:
                return i, dots
            depth_b -= 1
        elif c == "." and depth_b == 0 and depth_p == 0:
            nxt = q[i + 1] if i + 1 < n else " "
            if nxt.isspace() or nxt == "}":
                dots.append(i)
        i += 1
    return -1, dots


_SQ_KW = _rx.compile(r"(?i)(FILTER|MINUS|OPTIONAL|BIND|GRAPH)\b")


def _sq_balanced(b: str, i: int) -> int:
    
    depth, n, quote = 0, len(b), None
    while i < n:
        c = b[i]
        if quote:
            if c == "\\":
                i += 2; continue
            if c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c == "<":
            m = _IRI.match(b, i)
            if m:
                i = m.end(); continue
        elif c in "({":
            depth += 1
        elif c in ")}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def _sq_split_body(b: str):
    
    i, n, out = 0, len(b), []
    while True:
        while i < n and (b[i].isspace() or b[i] == "."):
            i += 1
        if i >= n:
            return out
        if b[i] == "{":
            return None
        m = _SQ_KW.match(b, i)
        if m:
            j = m.end()
            while j < n and b[j] not in "({":
                j += 1
            if j >= n:
                out.append(b[i:].strip()); return out
            j = _sq_balanced(b, j)
            out.append(b[i:j].strip()); i = j
            continue
        j, quote = i, None
        while j < n:
            c = b[j]
            if quote:
                if c == "\\":
                    j += 2; continue
                if c == quote:
                    quote = None
            elif c in "\"'":
                quote = c
            elif c == "<":
                mm = _IRI.match(b, j)
                if mm:
                    j = mm.end(); continue
            elif c in "({":
                j = _sq_balanced(b, j); continue
            elif c == ";":
                return None
            elif c == "." and (j + 1 >= n or b[j + 1].isspace()):
                break
            elif c.isspace() and _SQ_KW.match(b, j + 1) and j + 1 < n:
                break
            j += 1
        out.append(b[i:j].strip()); i = j


def _sq_parse(query: str):
    
    q = _sq_strip_comments(query or "").strip()
    if not _rx.search(r"^\s*(?:PREFIX[^\n]*\n\s*)*SELECT\b", q, _rx.I):
        return None
    m = _rx.search(r"\bWHERE\s*\{|\{", q, _rx.I)
    if not m:
        return None
    body_start = m.end()
    close, dots = _sq_scan(q, body_start, True)
    if close < 0:
        return None
    body = q[body_start:close]
    if _rx.search(r"\b(UNION|SERVICE|VALUES|SELECT)\b", body, _rx.I):
        return None
    stmts = _sq_split_body(body)
    if stmts is None:
        return None
    return q[:m.start()], stmts, q[close + 1:]


def _sq_kind(stmt: str) -> str:
    s = stmt.strip()
    if _rx.match(r"(?i)filter\b", s):
        return "filter"
    if _rx.match(r"(?i)minus\b", s):
        return "minus"
    if _rx.match(r"(?i)(optional|bind|graph)\b", s) or s.startswith("{"):
        return "other"
    if _rx.search(r"wdt:P31\b|wdt:P279\b|\bwdt:P31\*|\ba\s+wikibase:", s):
        return "class"
    return "triple"


def _sq_pattern_vars(stmts) -> set:
    out = set()
    for s in stmts:
        k = _sq_kind(s)
        if k in ("triple", "class", "other"):
            out |= set(_VAR.findall(s))
    return out


def _sq_head_vars(head: str):
    
    m = _rx.search(r"SELECT\s+(?:DISTINCT\s+|REDUCED\s+)?(.*)$", head, _rx.I | _rx.S)
    sel = m.group(1) if m else ""
    aliases = set(_rx.findall(r"(?i)\bAS\s+(\?[A-Za-z_][A-Za-z0-9_]*)", sel))
    need, plain_done = set(), False
    for part in _rx.finditer(r"\((?:[^()]|\([^()]*\))*\)|\?[A-Za-z_][A-Za-z0-9_]*", sel):
        t = part.group(0)
        if t.startswith("("):
            need |= set(_VAR.findall(_rx.sub(r"(?i)\bAS\s+\?\w+", "", t)))
        elif not plain_done:
            need.add(t); plain_done = True
    return need, aliases


def _sq_unbound_vars(query: str) -> list:
    
    p = _sq_parse(query)
    if not p:
        return []
    head, stmts, tail = p
    need, aliases = _sq_head_vars(head)
    bound = _sq_pattern_vars(stmts)
    bound |= set(_rx.findall(r"(?i)\bAS\s+(\?[A-Za-z_][A-Za-z0-9_]*)", " ".join(stmts)))
    used = set(need)
    for s in stmts:
        if _sq_kind(s) == "filter" and not _rx.search(r"(?i)\bEXISTS\b", s):
            used |= set(_VAR.findall(s))
    used |= set(_VAR.findall(tail))
    return sorted(v for v in used if v not in bound and v not in aliases)


def _sq_relaxations(query: str) -> list:
   
    p = _sq_parse(query)
    if not p:
        return []
    head, stmts, tail = p
    need, aliases = _sq_head_vars(head)
    need_tail = {v for v in _VAR.findall(tail) if v not in aliases}
    out = []
    for i, s in enumerate(stmts):
        k = _sq_kind(s)
        if k not in ("triple", "filter", "minus"):
            continue
        rest = stmts[:i] + stmts[i + 1:]
        if not any(_sq_kind(r) == "triple" for r in rest):
            continue                          
        if k == "triple" and not (need | need_tail) <= _sq_pattern_vars(rest) | aliases:
            continue
        h = head
        keep = _sq_pattern_vars(rest)
        for v in _VAR.findall(head.split("SELECT", 1)[-1] if "SELECT" in head else ""):
            if v not in keep and v not in need and v not in aliases:
                h = _rx.sub(_rx.escape(v) + r"(?![A-Za-z0-9_])", "", h, count=1)
        t = tail if _rx.search(r"(?i)\bLIMIT\b", tail) or _rx.search(r"(?i)\bCOUNT\s*\(", head) else tail.rstrip() + "\nLIMIT 100"
        out.append((s, h + "WHERE {\n  " + " .\n  ".join(rest) + " .\n}" + t))
    return out


def _rx_run(sparql: str):
    try:
        rows = sparql_executor.run_sparql(sparql)
    except Exception:
        return []
    try:
        return sparql_generator.keep_answer_column(rows) or []
    except Exception:
        return rows or []


def _rx_empty(result) -> bool:
    try:
        from evaluation.evaluate import flatten_results
        return not flatten_results(result.get("results"))
    except Exception:
        return not result.get("results")


_prev_answer_question = answer_question
_prev_diagnostics = diagnostics


def answer_question(question: str, *args, **kwargs) -> dict:
    
    result = _prev_answer_question(question, *args, **kwargs)
    query = result.get("sparql") or ""
    if not ((USE_RELAX or USE_UNBOUND_FIX) and query and _rx_empty(result)):
        return result
    verbose = kwargs.get("verbose", True)
    info = {}
    if USE_UNBOUND_FIX:
        unbound = _sq_unbound_vars(query)
        if unbound:
            info["unbound"] = unbound
            try:
                fixed = sparql_generator.repair_sparql(
                    question, query,
                    "Variables " + ", ".join(unbound) + " are used but never bound in the WHERE clause. "
                    "Use only variables that appear in a triple pattern, or define them.")
            except Exception:
                fixed = ""
            if fixed and fixed.strip() != query.strip():
                rows = _rx_run(fixed)
                if rows:
                    result.update({"results": rows, "sparql": fixed, "method": "varfix:" + str(result.get("method")),
                                   "relaxation": {**info, "status": "unbound_fixed", "rows": len(rows)}})
                    if verbose:
                        print(f"[unbound_fix] {unbound} -> {len(rows)} γραμμές")
                    return result
    if USE_RELAX:
        cands = _sq_relaxations(query)[:RELAX_MAX_TRIES]
        best = None
        for dropped, q2 in cands:
            rows = _rx_run(q2)
            if rows and (best is None or len(rows) < len(best[2])):
                best = (dropped, q2, rows)
        info["tried"] = len(cands)
        if best:
            result.update({"results": best[2], "sparql": best[1], "method": "relax:" + str(result.get("method")),
                           "relaxation": {**info, "status": "relaxed", "dropped": best[0][:120], "rows": len(best[2])}})
            if verbose:
                print(f"[relax] αφαιρέθηκε «{best[0][:60]}» -> {len(best[2])} γραμμές")
            return result
    if info:
        result["relaxation"] = {**info, "status": "no_gain"}
    return result


def diagnostics(result: dict) -> dict:
    d = _prev_diagnostics(result)
    if result.get("relaxation"):
        d["relaxation"] = result["relaxation"]
    return d



_cz_prev_answer_question = answer_question
_cz_prev_diagnostics = diagnostics


def _cz_is_empty(result) -> bool:
    try:
        from evaluation.evaluate import flatten_results
        return not flatten_results(result.get("results"))
    except Exception:
        return not result.get("results")


def _cz_zero_final(result) -> bool:
    rows = result.get("results") or []
    return sparql_executor._count_zero(result.get("sparql") or "", rows)


def answer_question(question: str, *args, **kwargs) -> dict:
    sparql_executor._COUNT_ZERO_LOG.clear()
    result = _cz_prev_answer_question(question, *args, **kwargs)
    log = list(sparql_executor._COUNT_ZERO_LOG)
    if not log:
        return result
    if _cz_is_empty(result) or _cz_zero_final(result):
        q, rows = log[0]
        result.update({"results": rows, "sparql": q, "method": f"{result.get('method')}+count0_kept",
                       "count_zero": {"status": "kept_zero", "zero_queries": len(log)}})
    else:
        result["method"] = f"{result.get('method')}+count0"
        result["count_zero"] = {"status": "retried_found", "zero_queries": len(log)}
    return result


def diagnostics(result: dict) -> dict:
    d = _cz_prev_diagnostics(result)
    if result.get("count_zero"):
        d["count_zero"] = result["count_zero"]
    return d


# [pool_exec] Εκτέλεση pool patterns χωρίς LLM όταν όλα τα άλλα δίνουν κενό (βλ. apply_38_pool_exec.py)
import os as _pe_os
import re as _pe_re

POOL_EXEC = _pe_os.getenv("POOL_EXEC", "off").lower() in ("on", "1", "true", "yes")
POOL_EXEC_MAX = int(_pe_os.getenv("POOL_EXEC_MAX", "4") or 4)
POOL_EXEC_MIN_COVER = float(_pe_os.getenv("POOL_EXEC_MIN_COVER", "0.5") or 0.5)
POOL_EXEC_DEPTH = int(_pe_os.getenv("POOL_EXEC_DEPTH", "") or 0)   # [pool_exec_depth] 0 = off
_POOL_EXEC_LOG = []
_POOL_EXEC_RELS = []   # [pool_exec_rels]
_PE_PREFIX = "PREFIX wd: <http://www.wikidata.org/entity/>\nPREFIX wdt: <http://www.wikidata.org/prop/direct/>\n\n"


def _pe_cover(cands, rels):
    """Κάλυψη κάθε pattern: μέσος όρος, ανά relation mention, του καλύτερου σκορ μεταξύ mention και των properties του pattern."""
    meta = _sp_meta()
    rels = [r for r in dict.fromkeys(rels or []) if r]
    if not rels or not meta:
        return {c["pattern"]: c.get("score", 0.0) for c in cands}
    pids = lambda pat: [p for p in _pe_re.findall(r"wdt:(P\d+)", pat) if p in meta]
    labels = list(dict.fromkeys(meta[p]["label"] for c in cands for p in pids(c["pattern"])))
    pseudo = [{"property_id": l, "property_label": l, "direction": "out"} for l in labels]
    per_rel = {}
    for r in rels:
        per_rel[r] = {x["property_id"]: float(x["score"]) for x in subgraph.rank_properties(r, pseudo, top_k=len(pseudo))}
    out = {}
    for c in cands:
        ls = [meta[p]["label"] for p in pids(c["pattern"])]
        vals = [max([per_rel[r].get(l, 0.0) for l in ls] or [0.0]) for r in rels]
        out[c["pattern"]] = sum(vals) / len(vals)
    return out


def _pe_type_filter(answer_type):
    for t in (answer_type or [])[:1]:
        if t.get("id"):
            prop = t.get("prop") or "P31"
            if prop == "P31":
                return " ?x wdt:P31/wdt:P279* wd:%s ." % t["id"]
            return " ?x wdt:%s wd:%s ." % (prop, t["id"])
    return ""


def _pe_deep_candidates(question, result, rels):   # [pool_exec_depth]
    """Τρέχει το pool με βάθος POOL_EXEC_DEPTH (προσωρινά) ώστε τα βαθιά patterns να μπουν στο _POOL_EXEC_LOG. Επαναφέρει τις ρυθμίσεις."""
    global POOL_DEPTH, POOL_DEPTH_MODE, SOFT_POOL3_SCOPE, SOFT_POOL3_RESERVE
    saved = (POOL_DEPTH, POOL_DEPTH_MODE, SOFT_POOL3_SCOPE, SOFT_POOL3_RESERVE, _POOL_COST.get("depth"))
    try:
        POOL_DEPTH, POOL_DEPTH_MODE, SOFT_POOL3_SCOPE, SOFT_POOL3_RESERVE = str(POOL_EXEC_DEPTH), "fixed", "all", True
        return _soft_pool_candidates(question, result.get("entity_links") or {}, rels)
    finally:
        POOL_DEPTH, POOL_DEPTH_MODE, SOFT_POOL3_SCOPE, SOFT_POOL3_RESERVE = saved[:4]
        _POOL_COST["depth"] = saved[4]


_pe_prev_answer_question = answer_question
_pe_prev_diagnostics = diagnostics


def answer_question(question: str, *args, **kwargs) -> dict:
    _POOL_EXEC_LOG.clear()
    _POOL_EXEC_RELS.clear()   # [pool_exec_rels]
    result = _pe_prev_answer_question(question, *args, **kwargs)
    if not POOL_EXEC:
        return result
    try:
        if not (_cz_is_empty(result) or _cz_zero_final(result)):
            return result
        qtxt = (question or "").strip().lower()
        if qtxt.startswith("how many") or _pe_re.search(r"\bASK\b", result.get("sparql") or ""):
            result["pool_exec"] = {"status": "skipped"}
            return result
        if POOL_EXEC_DEPTH:   # [pool_exec_depth]
            try:
                _pe_deep_candidates(question, result, list(dict.fromkeys(list(_POOL_EXEC_RELS) + list(((result.get("mentions") or {}).get("relations")) or []))))
            except Exception as _e:
                print("[pool_exec_depth] αποτυχία: %s" % _e)
        best = {}
        for lst in _POOL_EXEC_LOG:
            for c in lst:
                pat = c.get("pattern") or ""
                if c.get("direction") != "2" or "?x" not in pat:
                    continue
                if pat not in best or c.get("score", 0) > best[pat].get("score", 0):
                    best[pat] = c
        cands = list(best.values())
        if not cands:
            result["pool_exec"] = {"status": "no_gain", "tried": []}
            return result
        rels = list(dict.fromkeys(list(_POOL_EXEC_RELS) + list(((result.get("mentions") or {}).get("relations")) or [])))   # [pool_exec_rels]
        cover = _pe_cover(cands, rels)
        order = sorted(cands, key=lambda c: (-round(cover[c["pattern"]], 2), c["pattern"].count("wdt:"), -c.get("score", 0.0)))   # [pool_exec_tb]
        order = [c for c in order if cover[c["pattern"]] >= POOL_EXEC_MIN_COVER][:POOL_EXEC_MAX]
        flt = _pe_type_filter(result.get("answer_type"))
        tried = []
        for c in order:
            q = _PE_PREFIX + "SELECT DISTINCT ?x WHERE { " + c["pattern"] + " ." + flt + " } LIMIT 500"
            rows = _rx_run(q)
            tried.append({"pattern": c["pattern"], "cover": round(cover[c["pattern"]], 3), "rows": len(rows)})
            if rows:
                result.update({"results": rows, "labeled_results": rows, "sparql": q,
                               "method": f"{result.get('method')}+pool_exec"})
                result["pool_exec"] = {"status": "used", "tried": tried, "rels": rels, "deep": POOL_EXEC_DEPTH}   # [pool_exec_depth]
                return result
        result["pool_exec"] = {"status": "no_gain", "tried": tried}
    except Exception as e:
        result["pool_exec"] = {"status": "error", "error": str(e)[:200]}
    return result


def diagnostics(result: dict) -> dict:
    d = _pe_prev_diagnostics(result)
    if result.get("pool_exec"):
        d["pool_exec"] = result["pool_exec"]
    return d


# [cost_counters] Μετρητές κόστους ανά ερώτηση (βλ. apply_34_cost_counters.py). Δεν αλλάζουν καμία απάντηση.
import time as _cc_time2

_cc_prev_answer_question = answer_question
_cc_prev_diagnostics = diagnostics


def answer_question(question: str, *args, **kwargs) -> dict:
    sparql_executor.COST["queries"] = 0
    sparql_executor.COST["seconds"] = 0.0
    _POOL_COST.update({"queries": 0, "seconds": 0.0, "saved": 0, "depth": None, "items": []})
    _t0 = _cc_time2.time()
    result = _cc_prev_answer_question(question, *args, **kwargs)
    try:
        result["cost"] = {
            "endpoint_queries": sparql_executor.COST["queries"],
            "endpoint_seconds": round(sparql_executor.COST["seconds"], 2),
            "pool_queries": _POOL_COST["queries"],
            "pool_seconds": round(_POOL_COST["seconds"], 2),
            "pool_saved_by_cache": _POOL_COST["saved"],
            "pool_logical_queries": _POOL_COST["queries"] + _POOL_COST["saved"],
            "pool_depth": _POOL_COST.get("depth"),   # [pool_depth]
            "pool_items": _POOL_COST.get("items"),   # [pool_log]
            "wall_seconds": round(_cc_time2.time() - _t0, 1),
        }
    except Exception:
        pass
    return result


def diagnostics(result: dict) -> dict:
    d = _cc_prev_diagnostics(result)
    if result.get("cost"):
        d["cost"] = result["cost"]
    return d
