

import os
import sys
from dotenv import load_dotenv

load_dotenv()

RUN_SETTINGS = {
    # general settings 
    "LLM_MODEL": "qwen2.5-coder:14b",   # `ollama list`: qwen2.5-coder:14b | qwen3.5:35b-a3b | llama3.1:8b-instruct-q8_0|qwen2.5:14b-instruct
    "LLM_BASE_URL": "http://localhost:11434/v1",   
    "LLM_API_KEY": "ollama",
    "LLM_THINK": "off",         #when mode, "on": think step (LLM_THINK_MAX_TOKENS must be set), "off": no think step           
    "LLM_THINK_MAX_TOKENS": None,       
    "FEW_SHOT_K": "8",#3
    "USE_AGG_PATTERNS": "1", #change the prompt to use aggregated patterns (1: wheen questions has "how many / the most / at least / more than one / fewest…" then use aggregated patterns, 0: use normal patterns)
    "LOO": "on", #when use train set leave out thw question from few-shot examples 
    "MUL_LABEL_LOOKUP": "on",   # use @mul labels from endpoint 
    "ALIAS_EXTEND": "mul+always",   # extend aliases with @mul labels 
    "DEMONYM_LOOKUP": "on",         # "on": demonyms (P1549) -> countries/continents as candidate entities
    "DEMONYM_MAX": "3",
    "QID_LABEL_RULE": "on",         # choose candidate entities with QID label look like the question 
    "SOFT_HINT_QUESTION": "on",    #  order candidate properties by questionn
    "SOFT_POOL": "on",            #2-hop patterns 
    "SOFT_POOL_MIN": "0.3",
    
    "SOFT_POOL3": "on",           # 3-hop patterns (requires SOFT_POOL on)
    "SOFT_POOL3_SEEDS": "6",
    "SOFT_POOL3_MIN": "0.5",
    "SOFT_POOL3_MAX": "3",
    "SOFT_POOL3_SCOPE": "all",   
    "SOFT_POOL3_RESERVE": "on",  
    "POOL_DEPTH": "2",              # "" (από SOFT_POOL3) | 2 | 3 | 4
    "POOL_DEPTH_MODE": "fixed",    # fixed | adaptive | oracle (adaptive/oracle διαβάζουν POOL_CLASS_FILE)
    "POOL_DEPTH_MAP": "1:2,2-3:3,4+:4",   # not use when POOL_DEPTH_MODE=fixed
    "POOL_CLASS_FILE": "",         
    "SOFT_POOL4_MAX": "2",
    "POOL_NO_INVERSE": "on",      # no consecutive steps with inverse properties (P1696) in hop3/hop4
    "POOL_CHAIN_DEDUP": "on",      # remove duplicate patterns in the same chain (hop3/hop4)
    "STRIP_LABEL_SERVICE": "on",   # remove SERVICE wikibase:label from patterns (hop3/hop4)
    
    # Fallback1 LLM when the main LLM fails (e.g., timeout, error, or empty response)
    "LLM_FALLBACK": "on", 
    "FALLBACK_LLM_MODEL": "qwen3.5:35b-a3b",  
    "FALLBACK_LLM_BASE_URL": None,
    "FALLBACK_LLM_API_KEY": None,
    
    #Falback2 use n-gram patterns 
    "NGRAM_FALLBACK": "select", #lLLm choose mentions from n-grams
    "NGRAM_FALLBACK_MODEL": "",         # "" = main modell,or e.g. "qwen3.5:35b-a3b"
    "NGRAM_WIDE_MAX": "20",             # max number of n-grams 
    "PROP_NGRAMS": "fallback",          # enhance the candidate properties with n-grams 
    "PROP_NGRAM_K": "2",
    "PROP_NGRAM_MIN": "0.5",
    "PROP_NGRAM_MAX": "8",


    #final when all else fails 
    "COUNT_ZERO_RETRY": "on", 
    "POOL_EXEC": "on",             
    "POOL_EXEC_MIN_COVER": "0.5",
    "POOL_EXEC_DEPTH": "4",        
 

    "RELAX_EMPTY": "off",
    "UNBOUND_FIX": "off",
    "FREQ_PROPS": "off",
    "ANSWER_TYPE_HOP": "off",   
    
}
for _k, _v in RUN_SETTINGS.items():
    if _v is None:
        continue
    if _v == "":
        os.environ.pop(_k, None)
    else:
        os.environ[_k] = str(_v)


TRAINING_DATA_PATH = os.getenv("TRAINING_DATA_PATH", "data/en_no_mentions_train.json")
FEW_SHOT_K   = int(os.environ["FEW_SHOT_K"])
LLM_BASE_URL = os.environ["LLM_BASE_URL"]
LLM_API_KEY  = os.environ["LLM_API_KEY"]
LLM_MODEL    = os.environ["LLM_MODEL"]

ENDPOINTS = {"endp1": "https://backend.wikikgqa.skynet.coypu.org", 
    "endp2": "http://155.207.113.40:7001",
}
DEFAULT_ENDPOINT_NAME = "endp2"



def resolve_endpoint(name_or_url: str) -> tuple[str, str]:
    """('endp2' | 'http://...') -> (όνομα, url)."""
    value = (name_or_url or "").strip()
    if value in ENDPOINTS:
        return value, ENDPOINTS[value]
    if value.startswith(("http://", "https://")):
        return "custom", value
    raise ValueError(f"Άγνωστο endpoint '{value}'. Διαθέσιμα: {', '.join(ENDPOINTS)} ή πλήρες URL.")


def set_endpoint(name_or_url: str) -> str:
    global ENDPOINT_NAME, WIKIKGQA_ENDPOINT, WIKIDATA_SPARQL_ENDPOINT
    ENDPOINT_NAME, WIKIKGQA_ENDPOINT = resolve_endpoint(name_or_url)
    WIKIDATA_SPARQL_ENDPOINT = WIKIKGQA_ENDPOINT
    return WIKIKGQA_ENDPOINT


def apply_cli_endpoint(argv=None) -> None:
  
    argv = sys.argv if argv is None else argv
    for i, arg in enumerate(list(argv)):
        if arg == "--endpoint" and i + 1 < len(argv):
            value = argv[i + 1]
            del argv[i:i + 2]
            break
        if arg.startswith("--endpoint="):
            value = arg.split("=", 1)[1]
            del argv[i]
            break
    else:
        return
    set_endpoint(value)
    print(f"[config] endpoint: {ENDPOINT_NAME} -> {WIKIKGQA_ENDPOINT}")



ENDPOINT_NAME, WIKIKGQA_ENDPOINT = resolve_endpoint(
    os.getenv("KGQA_ENDPOINT") or os.getenv("WIKIKGQA_ENDPOINT") or DEFAULT_ENDPOINT_NAME
)

WIKIDATA_SPARQL_ENDPOINT = WIKIKGQA_ENDPOINT


USER_AGENT = "KGQA-Thesis-Baseline/0.1 (student research project)"

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMBEDDINGS_DIR = os.getenv("EMBEDDINGS_DIR", os.path.join(_ROOT, "indexes", "out_dir"))
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", os.path.join(_ROOT, "indexes", "index.faiss"))
SQLITE_PATH = os.getenv("SQLITE_PATH", os.path.join(_ROOT, "indexes", "entities.sqlite"))


FALLBACK_LLM_MODEL = os.getenv("FALLBACK_LLM_MODEL", "")
FALLBACK_LLM_BASE_URL = os.getenv("FALLBACK_LLM_BASE_URL", LLM_BASE_URL)
FALLBACK_LLM_API_KEY = os.getenv("FALLBACK_LLM_API_KEY", LLM_API_KEY)
