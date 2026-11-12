"""The router of Adaptive-RAG: read the question alone and pick a route (none, single or multi).

The paper trained a small classifier (T5-large) on thousands of labelled questions; 46 tune questions are too few
to train on, so here the LLM routes from a prompt. It sees the bare question, nothing else: no id, no label, no
reference answer. Three versions:

    zero      the three routes described, reply with one word
    few       the same, plus six worked examples. All are about matches before 2007, outside the corpus and outside
              the golden sets, and avoid every name or term the golden sets use: they show the kind of decision,
              not any answer
    self      memory first: the router answers from its own knowledge, says whether it is sure, and whether the
              question names something only indirectly. Sure -> none; else indirect -> multi; else single

A reply that names no route goes to multi (the safe side: too much search costs money, too little costs answers).
"""

import json

from llm_cache import chat

ROUTES = ("none", "single", "multi")

DESCRIBE = """A cricket question-answering system can handle a question three ways, from cheapest to dearest:
  none    answer from the model's own knowledge, no search: cricket rules and terms, and famous results that
          everyone knows
  single  one search of cricket Wikipedia: one specific fact, score, figure or event that the model may not know
          or remember exactly, including anything recent
  multi   search, read, then search again: the question names a match, ground or player only indirectly ("the
          ground that hosted ...", "the player of the match in ..."), so the system must first find which one,
          then look up a fact about it
Pick the cheapest way that will answer the question correctly."""

ZERO = DESCRIBE + """
Reply with one word: none, single or multi.

Question: {question}
Route:"""

FEW = DESCRIBE + """
Reply with one word: none, single or multi.

Examples
Question: What is a free hit in cricket?
Route: none
Question: Who captained India when they won the 1983 World Cup?
Route: none
Question: How many balls did Kapil Dev face in his 175 not out against Zimbabwe in 1983?
Route: single
Question: What total did Sri Lanka chase down in the 1996 World Cup final?
Route: single
Question: Where was the captain of the team that won the 1992 World Cup born?
Route: multi
Question: In what year was the ground that hosted the 1996 World Cup final opened?
Route: multi

Question: {question}
Route:"""

SELF = """Answer this cricket question from your own knowledge, then judge yourself honestly.
Reply as JSON:
{{"answer": "<your answer from memory, briefly>",
  "sure": <true only if you are certain your answer is correct and complete, else false>,
  "indirect": <true if the question names a match, ground or player only indirectly ("the ground that hosted ...",
               "the player of the match in ..."), so one would first have to find which one, else false>}}

Question: {question}"""

PROMPTS = {"zero": ZERO, "few": FEW}


def route(question: str, version: str) -> tuple[str, object, dict]:
    """The route, the LLM reply (for tokens and time), and the self version's JSON (empty for the others)."""
    if version == "self":
        reply = chat(SELF.format(question=question), json_mode=True)
        try:
            note = json.loads(reply.text)
        except json.JSONDecodeError:
            return "multi", reply, {}
        if note.get("sure") is True:
            return "none", reply, note
        return ("multi" if note.get("indirect") is True else "single"), reply, note
    reply = chat(PROMPTS[version].format(question=question), max_tokens=5)
    word = reply.text.strip().lower()
    return next((r for r in ROUTES if word.startswith(r)), "multi"), reply, {}
