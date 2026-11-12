"""The three routes of Adaptive-RAG (Jeong et al., 2024), on the simplest base: BM25 on the bare chunk index.

    none    the LLM answers from memory, no search
    single  one BM25 search (top 5) -> answer
    multi   IRCoT (Trivedi et al., 2023): search with the question, then write one sentence of reasoning and search
            with that sentence; repeat until the reasoning says "So the answer is", at most MAX_SEARCHES searches.
            The answer step then reads every passage the loop collected.

single and multi answer with Fusion #3's answer prompt v2 (the one f6a used: cricket reading rules, [n] citations,
the exact "I don't know" line; v3 adds three rules in Phase 7), each passage under its article › section, match label.
Each route returns the harness's PipelineOutput; USAGE holds the last question's number of searches, the loop's
notes (one per search) and the chunk ids each search added to the pool, for route_eval.py and loop_knobs.py.

Phase 3 adds a second way to take notes between searches, the reader of the week-1 Adaptive sprint
(rag_sprints/week1/05_adaptive_rag/multistep.py): it writes what it FOUND, what is MISSING and the next search, as
JSON, and stops when nothing is missing or the next search repeats an earlier one. Same searches, same answer step.

Phase 6 adds a second search under single and multi: f6a's (Fusion #3's f5a: 4 keyword rewrites + the query, each
searched dense, BM25 and SPLADE on the notes index, RRF k=1, LLM rerank of the top 20). Its rewrite and rerank calls
keep their own caches and report tokens and cached time in Contextual's hyde.USAGE, which the routes add in.
"""

import json

import bridge  # noqa: F401
import hyde
from fusion_answer import PROMPTS
from ingest import BM25
from ladder import labelled
from retrieve import PLAIN, Hit, sparse_search

from eval_harness import PipelineOutput
from llm_cache import CACHED_MS, chat

TOP_K = 5  # passages per search
MAX_SEARCHES = 3  # the loop's brake (Phase 3 varies it)
NO_ANSWER = "I don't know based on the provided documents."
# v3 (Phase 7): v2 plus three reading rules. The first is new: chain-02 and chain-07 had both steps in the loop's
# pool and still answered about the wrong ground or refused. The other two were parked in Fusion #3 (twin-04,
# twin-08, multi-06).
V3_RULES = """- When the question names a match, ground or player only indirectly ("the ground that hosted ...", "the player
  of the match in ..."), first find in the excerpts which one it is, then answer from excerpts about that one only.
  The answer may need facts from two different excerpts.
- A run out names every fielder involved: "run out (Roy/Buttler)" means Roy and Buttler.
- A batter's score in an innings is where their innings ended, not a score they passed on the way (at stumps, at
  lunch, a fifty or a hundred).
If the excerpts do not answer the question"""
ANSWERS = {"v2": PROMPTS["v2"],
           "v3": PROMPTS["v2"].replace("If the excerpts do not answer the question", V3_RULES, 1)}
# v2n (Phase 7): v2, plus the loop's own notes, as in IRCoT, where the answer comes out of the reasoning chain. The
# notes say which match, ground or player the question means; the facts must still come from the excerpts.
ANSWERS["v2n"] = PROMPTS["v2"].replace("Question: {question}", """Notes from the search steps (they say which match, \
ground or player the question means; take every fact from the excerpts):
{notes}

Question: {question}""")
assert ANSWERS["v3"] != ANSWERS["v2"] != ANSWERS["v2n"]
USAGE = {"searches": 0, "thoughts": [], "added": []}

MEMORY = """Answer this cricket question from your own knowledge, in one or two sentences, with the names and numbers
it asks for. If you do not know or are not sure, reply exactly: "I don't know."

Question: {question}"""

# IRCoT's reasoning step. The worked example is about a match outside this corpus (it starts in 2007).
REASON = """You answer a cricket question step by step, using the Wikipedia excerpts below. Write ONLY the next
sentence of reasoning: one new fact from the excerpts that moves toward the answer, naming the exact match, ground,
player or team (the next search uses your sentence). When the facts so far answer the question, write instead:
"So the answer is: <answer>."

Example
Question: In which city was the captain of the team that won the 1999 World Cup born?
Reasoning so far: Australia won the 1999 World Cup, captained by Steve Waugh.
Next sentence: Steve Waugh was born in Sydney.
Next sentence: So the answer is: Sydney.

Excerpts:
{context}

Question: {question}
Reasoning so far: {thoughts}
Next sentence:"""

# The sprint's reader, its hospital wording swapped for cricket. It never answers: it only judges the pool and
# names the next search.
READ = """You are gathering facts from cricket Wikipedia excerpts to answer a question.
Check the excerpts below against every part of the question, then reply as JSON:
{{"found": "<the facts in the excerpts that answer the question, briefly>",
  "missing": "<the part of the question the excerpts do not answer yet, or empty if nothing is missing>",
  "next_query": "<a short search for the missing part, or empty if nothing is missing>"}}
Only count a fact as found if an excerpt states it about the thing the question asks about. When the question names \
something indirectly ("the ground that hosted ...", "the player of the match in ..."), an excerpt must first say \
which one it is; until then, that is what is missing.
The next query must name the exact match, ground, player or team that appears in the excerpts, because the search \
engine matches exact words. Search for the missing part only, and do not repeat an earlier search.

Earlier searches: {searches}

Question: {question}

Excerpts:
{context}"""


def bm25(query: str, k: int = TOP_K) -> list[Hit]:
    return sparse_search(query, k, BM25, PLAIN)


def f6a(query: str, k: int = TOP_K) -> list[Hit]:
    import fusion_ladder  # registers f5a in Contextual's RUNGS; loaded only when this search is used
    return fusion_ladder.RUNGS["f5a"][1](query, k)


SEARCHES = {"bm25": bm25, "f6a": f6a}


def _start():
    """Reset the per-question counters: cached LLM time, and the f6a search's own LLM tokens and time."""
    CACHED_MS["ms"] = 0.0
    hyde.USAGE.update(tokens_in=0, tokens_out=0, llm_ms=0.0)


def numbered(hits: list[Hit]) -> tuple[list[str], str]:
    texts = [labelled(h) for h in hits]
    return texts, "\n\n".join(f"[{i}] {t}" for i, t in enumerate(texts, start=1))


def _output(answer: str, hits: list[Hit], texts: list[str], replies) -> PipelineOutput:
    CACHED_MS["ms"] += hyde.USAGE["llm_ms"]  # the search's cached LLM time (0 for BM25)
    return PipelineOutput(answer=answer, contexts=texts, context_ids=[h.doc_id for h in hits],
                          tokens_in=sum(r.tokens_in for r in replies) + hyde.USAGE["tokens_in"],
                          tokens_out=sum(r.tokens_out for r in replies) + hyde.USAGE["tokens_out"])


def answer_from(question: str, hits: list[Hit], replies: list, answer: str = "v2", notes: str = "") -> PipelineOutput:
    texts, context = numbered(hits)
    reply = chat(ANSWERS[answer].format(no_answer=NO_ANSWER, context=context, question=question, notes=notes))
    return _output(reply.text, hits, texts, replies + [reply])


def no_search(question: str) -> PipelineOutput:
    _start()
    USAGE.update(searches=0, thoughts=[], added=[])
    reply = chat(MEMORY.format(question=question))
    return PipelineOutput(answer=reply.text, contexts=[], context_ids=[], tokens_in=reply.tokens_in,
                          tokens_out=reply.tokens_out)


def one_search(question: str, search: str = "bm25", answer: str = "v2") -> PipelineOutput:
    _start()
    hits = SEARCHES[search](question)
    USAGE.update(searches=1, thoughts=[], added=[[h.chunk_id for h in hits]])
    return answer_from(question, hits, [], answer)


def ircot_step(question: str, context: str, thoughts: list[str], searches: list[str]) -> tuple[object, str | None]:
    """IRCoT: the next reasoning sentence is the next search, until it says "So the answer is"."""
    reply = chat(REASON.format(context=context, question=question, thoughts=" ".join(thoughts) or "(none)"))
    return reply, None if "answer is" in reply.text.lower() else reply.text


def reader_step(question: str, context: str, thoughts: list[str], searches: list[str]) -> tuple[object, str | None]:
    """The sprint's reader: search for what is missing; stop when nothing is, or the search repeats."""
    reply = chat(READ.format(searches="; ".join(searches), question=question, context=context), json_mode=True)
    try:
        note = json.loads(reply.text)
    except json.JSONDecodeError:
        return reply, None
    query = str(note.get("next_query") or "").strip()
    if not str(note.get("missing") or "").strip() or query.lower() in {s.strip().lower() for s in searches}:
        return reply, None
    return reply, query


STEPS = {"ircot": ircot_step, "reader": reader_step}


def search_loop(question: str, max_searches: int = MAX_SEARCHES, step: str = "ircot",
                search: str = "bm25", answer: str = "v2") -> PipelineOutput:
    _start()
    find = SEARCHES[search]
    pool, thoughts, replies, searches = find(question), [], [], [question]
    USAGE.update(searches=1, thoughts=thoughts, added=[[h.chunk_id for h in pool]])
    while True:
        _, context = numbered(pool)
        reply, query = STEPS[step](question, context, thoughts, searches)
        replies.append(reply)
        thoughts.append(reply.text)
        if query is None or USAGE["searches"] == max_searches:
            break
        seen = {h.chunk_id for h in pool}
        new = [h for h in find(query) if h.chunk_id not in seen]
        pool += new
        searches.append(query)
        USAGE["added"].append([h.chunk_id for h in new])
        USAGE["searches"] += 1
    return answer_from(question, pool, replies, answer, notes=" ".join(thoughts))


ROUTES = {"none": no_search, "single": one_search, "multi": search_loop}
