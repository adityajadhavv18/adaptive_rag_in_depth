"""The three routes of Adaptive-RAG (Jeong et al., 2024), on the simplest base: BM25 on the bare chunk index.

    none    the LLM answers from memory, no search
    single  one BM25 search (top 5) -> answer
    multi   IRCoT (Trivedi et al., 2023): search with the question, then write one sentence of reasoning and search
            with that sentence; repeat until the reasoning says "So the answer is", at most MAX_SEARCHES searches.
            The answer step then reads every passage the loop collected.

single and multi answer with Fusion #3's answer prompt v2 (the one f6a used: cricket reading rules, [n] citations,
the exact "I don't know" line), each passage under its article › section, match label, as in every earlier build.
Each route returns the harness's PipelineOutput; USAGE holds the last question's number of searches and the loop's
reasoning sentences, for route_eval.py.
"""

import bridge  # noqa: F401
from fusion_answer import PROMPTS
from ingest import BM25
from ladder import labelled
from retrieve import PLAIN, Hit, sparse_search

from eval_harness import PipelineOutput
from llm_cache import CACHED_MS, chat

TOP_K = 5  # passages per search
MAX_SEARCHES = 3  # the loop's brake (Phase 3 varies it)
NO_ANSWER = "I don't know based on the provided documents."
ANSWER = PROMPTS["v2"]
USAGE = {"searches": 0, "thoughts": []}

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


def bm25(query: str, k: int = TOP_K) -> list[Hit]:
    return sparse_search(query, k, BM25, PLAIN)


def numbered(hits: list[Hit]) -> tuple[list[str], str]:
    texts = [labelled(h) for h in hits]
    return texts, "\n\n".join(f"[{i}] {t}" for i, t in enumerate(texts, start=1))


def _output(answer: str, hits: list[Hit], texts: list[str], replies) -> PipelineOutput:
    return PipelineOutput(answer=answer, contexts=texts, context_ids=[h.doc_id for h in hits],
                          tokens_in=sum(r.tokens_in for r in replies), tokens_out=sum(r.tokens_out for r in replies))


def answer_from(question: str, hits: list[Hit], replies: list) -> PipelineOutput:
    texts, context = numbered(hits)
    reply = chat(ANSWER.format(no_answer=NO_ANSWER, context=context, question=question))
    return _output(reply.text, hits, texts, replies + [reply])


def no_search(question: str) -> PipelineOutput:
    CACHED_MS["ms"] = 0.0
    USAGE.update(searches=0, thoughts=[])
    reply = chat(MEMORY.format(question=question))
    return PipelineOutput(answer=reply.text, contexts=[], context_ids=[], tokens_in=reply.tokens_in,
                          tokens_out=reply.tokens_out)


def one_search(question: str) -> PipelineOutput:
    CACHED_MS["ms"] = 0.0
    USAGE.update(searches=1, thoughts=[])
    return answer_from(question, bm25(question), [])


def search_loop(question: str, max_searches: int = MAX_SEARCHES) -> PipelineOutput:
    CACHED_MS["ms"] = 0.0
    pool, thoughts, replies = bm25(question), [], []
    USAGE.update(searches=1, thoughts=thoughts)
    while True:
        _, context = numbered(pool)
        reply = chat(REASON.format(context=context, question=question, thoughts=" ".join(thoughts) or "(none)"))
        replies.append(reply)
        thoughts.append(reply.text)
        if "answer is" in reply.text.lower() or USAGE["searches"] == max_searches:
            break
        seen = {h.chunk_id for h in pool}
        pool += [h for h in bm25(reply.text) if h.chunk_id not in seen]
        USAGE["searches"] += 1
    return answer_from(question, pool, replies)


ROUTES = {"none": no_search, "single": one_search, "multi": search_loop}
