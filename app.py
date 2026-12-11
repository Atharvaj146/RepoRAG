"""RepoGraph Streamlit app: paste a GitHub URL, index it, chat with cited, graph-grounded answers."""

from __future__ import annotations

import os
import re

import streamlit as st

from repograph import llm
from repograph.answer import answer, build_context
from repograph.cli import load_dotenv
from repograph.ingest import MAX_FILES, parse_github_url
from repograph.repo import load_or_index
from repograph.retrieve import Retriever
from repograph.viz import subgraph_html

st.set_page_config(page_title="RepoGraph", page_icon="🕸️", layout="wide")

# Secrets: Streamlit Cloud secrets, else local .env
load_dotenv()
try:
    for _k in ("OPENROUTER_API_KEY", "GROQ_API_KEY", "REPOGRAPH_MODELS"):
        if _k in st.secrets:
            os.environ.setdefault(_k, str(st.secrets[_k]))
except Exception:  # no secrets file
    pass

MAX_QUESTIONS = int(os.environ.get("REPOGRAPH_MAX_QUESTIONS", "15"))  # per session: free tier is ~50 req/day
EXAMPLES = ["https://github.com/psf/requests", "https://github.com/pallets/click",
            "https://github.com/encode/httpx"]
MODE_LABELS = {"D": "D · graph + router (default)", "C": "C · hybrid + graph expansion",
               "B": "B · hybrid (vector + BM25)", "A": "A · vector only"}
STRATEGY_HELP = {"lookup": "definition lookup", "callers": "reverse call-graph traversal",
                 "impact": "transitive callers + subclasses/overrides", "flow": "call path between symbols",
                 "explain": "hybrid search + 1-hop graph expansion", "overview": "README + central modules",
                 "vector": "vector search", "hybrid": "vector + BM25 (RRF)"}


@st.cache_resource(show_spinner=False)
def _repo_store() -> dict:
    """Process-wide cache of loaded repos (shared by all sessions)."""
    return {}


def get_repo(url: str, progress):
    # Not decorated: progress updates UI elements, which st.cache_resource would try to replay.
    store = _repo_store()
    if url not in store:
        repo = load_or_index(url, progress)
        while len(store) >= 3:  # bound memory on the free host
            store.pop(next(iter(store)))
        store[url] = (repo, Retriever(repo))
    return store[url]


def linkify(text: str, cites) -> str:
    urls = {c.n: c.url for c in cites}
    return re.sub(r"\[(\d+)\]", lambda m: f"[[{m.group(1)}]]({urls[int(m.group(1))]})"
                  if int(m.group(1)) in urls else m.group(0), text)


def suggestions(G) -> list[str]:
    calls_in = {}
    for _, v, k in G.edges(keys=True):
        if k == "CALLS" and G.nodes[v]["kind"] in ("function", "method") and not G.nodes[v]["name"].startswith("_"):
            calls_in[v] = calls_in.get(v, 0) + 1
    top = sorted(calls_in, key=lambda n: -calls_in[n])

    def short(n):
        d = G.nodes[n]
        return ".".join(d["qname"].split(".")[-2:]) if d["kind"] == "method" else d["name"]
    out = ["Give me an overview of this repo"]
    if top:
        out.append(f"Who calls `{short(top[0])}`?")
    if len(top) > 1:
        out.append(f"What breaks if I change `{short(top[1])}`?")
    return out


def render_answer(item, repo):
    a, r = item.get("answer"), item["retrieved"]
    cites = item["citations"]
    if a is not None:
        st.markdown(linkify(a.text, cites))
        st.caption(f"Strategy: **{r.strategy}** ({STRATEGY_HELP.get(r.strategy, '')}) · mode {r.mode} · "
                   f"{a.model} · {a.seconds}s")
    else:
        st.warning(f"LLM unavailable, showing retrieval only.\n\n{item.get('error', '')}")
        st.caption(f"Strategy: **{r.strategy}** ({STRATEGY_HELP.get(r.strategy, '')}) · mode {r.mode}")
    tab_src, tab_graph, tab_facts = st.tabs(["Sources", "Subgraph", "Graph facts"])
    with tab_src:
        cited = set(a.cited) if a is not None else {c.n for c in cites}
        for c in cites:
            mark = "**" if c.n in cited else ""
            reason = re.sub(r"[\[\]()<>*_`]", "", c.reason)
            st.markdown(f"{mark}[{c.n}]{mark} [`{c.qname}`]({c.url}) · `{c.path}:{c.start}-{c.end}` · "
                        f":gray[{reason}]")
    with tab_graph:
        nodes = [c.node for c in cites]
        named = [g[0] for g in r.mentions] or r.targets  # best match per mention, not every candidate
        st.iframe(subgraph_html(repo.G, nodes, r.edges, named, {c.node: c.n for c in cites}), height=480)
        st.caption("Red border = symbol named in the question · solid arrow = CALLS · dashed blue = guessed "
                   "call (dynamic dispatch) · orange = INHERITS · grey dashed = CONTAINS. Hover for details.")
    with tab_facts:
        if r.facts:
            for f in r.facts:
                st.text(f[:3000])
        else:
            st.caption("No graph facts for this strategy.")


# ---------------- sidebar ----------------
with st.sidebar:
    st.title("🕸️ RepoGraph")
    st.caption("GraphRAG over a Python GitHub repo: static-analysis code graph + hybrid search.")
    url = st.text_input("Public GitHub repo URL", value=st.session_state.get("url", EXAMPLES[0]))
    st.caption("Examples: " + " · ".join(f"`{e.split('github.com/')[1]}`" for e in EXAMPLES))
    go = st.button("Index repo", type="primary", width="stretch")
    mode = st.selectbox("Retrieval mode", list(MODE_LABELS), format_func=MODE_LABELS.get)
    st.divider()
    st.caption(f"Indexes up to {MAX_FILES} non-test `.py` files with zero LLM calls. "
               "Answers use free OpenRouter models (cached).")
    if not llm.available():
        st.warning("No LLM key configured: answers fall back to retrieval only.")

if go:
    try:
        parse_github_url(url)
        st.session_state["url"] = url.strip()
    except ValueError as e:
        st.sidebar.error(str(e))

active = st.session_state.get("url")
if not active:
    st.markdown("### Ask questions about any small public Python repo")
    st.markdown("Paste a GitHub URL in the sidebar and click **Index repo**. RepoGraph builds a code graph "
                "(files, classes, functions; CONTAINS / IMPORTS / CALLS / INHERITS edges), embeds every symbol, "
                "and answers with citations to the exact line, plus the subgraph it used.\n\n"
                "Good questions: *who calls X?*, *what breaks if I change Y?*, *how does a request flow from A "
                "to B?*, *where is Z defined?*")
    st.stop()

try:
    with st.status(f"Loading {active}", expanded=False) as status:
        bar = st.progress(0.0)

        def progress(msg: str, frac: float):
            status.update(label=msg)
            bar.progress(min(max(frac, 0.0), 1.0))
        repo, retriever = get_repo(active, progress)
        status.update(label=f"Ready: {repo.key}", state="complete")
except Exception as e:  # bad URL, private repo, no .py files, network
    st.error(f"Could not index {active}: {e}")
    st.stop()

s = repo.stats["stats"]
st.markdown(f"#### [{repo.url.split('github.com/')[1]}]({repo.url}) @ `{repo.sha[:7]}`")
st.caption(f"{repo.stats['n_files']} files · {s['nodes'].get('class', 0)} classes · "
           f"{s['nodes'].get('function', 0) + s['nodes'].get('method', 0)} functions/methods · "
           f"{s['edges'].get('CALLS', 0)} CALLS · {s['edges'].get('INHERITS', 0)} INHERITS · "
           f"{s['edges'].get('IMPORTS', 0)} IMPORTS edges")

history = st.session_state.setdefault("history", {}).setdefault(repo.key, [])
for item in history:
    with st.chat_message("user"):
        st.markdown(item["question"])
    with st.chat_message("assistant"):
        render_answer(item, repo)

question = st.chat_input("Ask about this repo, e.g. who calls X? what breaks if I change Y?")
if not history and not question:
    slot = st.empty()
    cols = slot.columns(3)
    for col, q in zip(cols, suggestions(repo.G), strict=False):
        if col.button(q, width="stretch"):
            question = q
    if question:
        slot.empty()
if question:
    asked = st.session_state.get("asked", 0)
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        item = {"question": question}
        if asked >= MAX_QUESTIONS:
            item["error"] = f"Session limit of {MAX_QUESTIONS} LLM questions reached (free tier)."
        elif llm.available():
            with st.spinner("Retrieving and asking the LLM..."):
                try:
                    a = answer(repo, retriever, question, mode=mode)
                    item.update(answer=a, retrieved=a.retrieved, citations=a.citations)
                    st.session_state["asked"] = asked + 1
                except llm.LLMError as e:
                    item["error"] = str(e)
        if "retrieved" not in item:
            r = retriever.retrieve(question, mode=mode)
            item.update(retrieved=r, citations=build_context(repo, r)[1])
        render_answer(item, repo)
    history.append(item)
