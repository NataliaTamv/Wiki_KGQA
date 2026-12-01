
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


def _ngram_candidates(question: str, entity_links: dict, mentions: dict, answer_type: list = None) -> list:
    """Λίστα {"phrase","id","label","description"} για φράσεις της ερώτησης που δεν καλύπτονται από τα mentions (αλλαγή 8a)."""
    if not USE_NGRAM_ENTITIES:
        return []
    seen = {c.get("id") for cands in (entity_links or {}).values() for c in (cands or [])[:3]}
    seen |= {t.get("id") for t in (answer_type or [])}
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
            if any(pl != e and f" {pl} " in f" {e} " for e in ent_texts):  
                continue
            phrases.append(phrase)
    out, matched = [], []
    for ph in phrases:                                   
        pl = ph.lower()
        if any(f" {pl} " in f" {m} " for m in matched):  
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
        if len(out) >= NGRAM_MAX_ENTITIES:
            break
    out = out[:NGRAM_MAX_ENTITIES]
    try:
        out = entity_linker.add_descriptions(out) or out
    except Exception:
        pass
    return out


_QID_IN_QUERY = re.compile(r"\bwd:(Q\d+)\b")
_DIRECT_NS = "http://www.wikidata.org/prop/direct/"
_PMENU_CACHE = {}


def _property_menu(qid):
    """Properties που έχει πραγματικά η οντότητα: [(pid, label, "out"|"in")]. Χωρίς external ids."""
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
    if USE_SOFT_HINT and use_subgraph and relation_chain and not hint:
        property_cands = candidate_properties(entity_links, relation_chain)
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
    sparql_query, qid_info = sparql_generator.enforce_known_qids(
        question, sparql_query, allowed_qids, entity_links, verbose=verbose)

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
        "soft_hint": [[c["property_id"], c["direction"], round(c["score"], 2)] for c in soft[:6]],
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
    """Όπως πριν. Αν το αποτέλεσμα είναι κενό και υπάρχει FALLBACK_LLM_MODEL, ξανατρέχει το pipeline με το δεύτερο μοντέλο."""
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

# [relax_empty]
import os as _rx_os
import re as _rx

USE_RELAX = _rx_os.getenv("RELAX_EMPTY", "off").lower() in ("on", "1", "true")
USE_UNBOUND_FIX = _rx_os.getenv("UNBOUND_FIX", "off").lower() in ("on", "1", "true")
RELAX_MAX_TRIES = int(_rx_os.getenv("RELAX_MAX_TRIES", "8"))

_VAR = _rx.compile(r"\?[A-Za-z_][A-Za-z0-9_]*")
_IRI = _rx.compile(r"<[^<>\s\"{}|^`\\]*>")


def _sq_strip_comments(q: str) -> str:
    """Αφαιρεί τα σχόλια # (όχι τα # μέσα σε IRIs ή strings)."""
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
    """Σαρώνει από το start. Επιστρέφει (θέση του } που κλείνει το επίπεδο 0, λίστα θέσεων τελείας-διαχωριστή στο επίπεδο 0)."""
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
    """Από μια ( ή { στη θέση i επιστρέφει τη θέση μετά το αντίστοιχο κλείσιμο."""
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
    """Σπάει το σώμα του WHERE σε statements (τριπλέτες, FILTER, MINUS, OPTIONAL, BIND). None αν βρεθεί εμφωλευμένο group."""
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
