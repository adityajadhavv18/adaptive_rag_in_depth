"""Phase 1: check the route-labelled golden sets before anything is run on them.

golden_cricket_adaptive_<split>_v1.jsonl = golden v1 (unchanged) + the new questions:
    rule-    a cricket rule or term                       route none
    fame-    a famous result from before the model's cutoff   route none
    recent-  looks as easy, but happened after the cutoff     route single
    chain-   two steps: match -> ground or player -> fact     route multi
The routes live in labels/route_labels_<split>.jsonl, outside the harness contract.

Checks, for every new question:
  1. the harness loads the file (schema, ids, every source_doc in the corpus)
  2. every evidence part is in at least one indexed chunk, word for word (the harness's matching rule)
  3. the answer part is in the source_doc
  4. chain: no single chunk holds both steps (else it is one search, not two)
  5. every golden id has exactly one route label
With --search, it also runs f6a's search (top 5) on every chain: a chain whose steps all come back is not a real
two-step question for our best single search. That calls the LLM for rewrites and rerank (cached, ~$0.02 once).

The first draft had 9 of 14 chains collapse into one search, three ways:
  - the rewriter knew the ground and wrote it in ("2016 World T20 final venue Eden Gardens"): step one done from
    memory. Fixed by asking about matches after the model's cutoff (Oct 2023).
  - the second fact was one of a kind ("first SCG scoreboard"), so the question found it with no ground named.
    Fixed by asking for facts every ground has: capacity, opening year, former name.
  - the question used the passage's own words ("total capacity", "officially inaugurated"). Fixed by asking the
    way a user would ("how many people can it hold?", "who opened it?").

Run from adaptive_rag_in_depth/ (Qdrant running for --search, OpenAI key sourced):
    uv run adaptive/golden_check.py [--search]
"""

import json
import sys
from pathlib import Path

import bridge  # noqa: F401
from chunks import included_docs, load_chunks
from eval_harness import load_golden
from ladder import fragments, holds

LABELS = Path(__file__).resolve().parents[1] / "labels"
ROUTES = {"none", "single", "multi"}
NEW = ("rule", "fame", "recent", "chain")


def golden_name(split: str) -> str:
    return f"golden_cricket_adaptive_{split}_v1.jsonl"


def labels(split: str) -> dict[str, str]:
    rows = [json.loads(line) for line in (LABELS / f"route_labels_{split}.jsonl").read_text().splitlines() if line]
    return {r["id"]: r["route"] for r in rows}


def check(split: str, chunks, search=None) -> int:
    golden = load_golden(golden_name(split), known_docs=set(included_docs()))
    route, problems = labels(split), []
    if sorted(route) != sorted(g.id for g in golden) or set(route.values()) - ROUTES:
        problems.append("labels do not cover every golden id exactly once with a known route")
    print(f"\n{split}: {len(golden)} questions, routes "
          + ", ".join(f"{r} {list(route.values()).count(r)}" for r in sorted(ROUTES)))
    for g in (g for g in golden if g.id.split("-")[0] in NEW):
        parts = fragments(g)
        where = [[c for c in chunks if holds(p, c.text)] for p in parts]
        note = " | ".join(f"{len(w)} chunks in {len({c.doc_id for c in w})} docs" for w in where)
        if not all(where):
            problems.append(f"{g.id}: an evidence part is in no chunk")
        elif not any(c.doc_id == g.source_doc for c in where[-1]):
            problems.append(f"{g.id}: the answer part is not in {g.source_doc}")
        if g.id.startswith("chain") and any(all(holds(p, c.text) for p in parts) for c in chunks):
            problems.append(f"{g.id}: one chunk holds every step")
        if search and g.id.startswith("chain"):
            texts = [h.text for h in search(g.question, 5)]
            found = [any(holds(p, t) for t in texts) for p in parts]
            note += f"  || f6a top 5 finds {sum(found)}/{len(parts)} parts"
            if all(found):
                problems.append(f"{g.id}: f6a's single search finds every step")
        print(f"  {g.id:10} {route.get(g.id, '?'):6} {note}")
    for p in problems:
        print(f"  PROBLEM {p}")
    return len(problems)


def main():
    search = None
    if "--search" in sys.argv:
        import fusion_ladder  # noqa: F401  (registers f5a, the search of f6a)
        from ladder import RUNGS
        search = RUNGS["f5a"][1]
    chunks = load_chunks()
    bad = sum(check(split, chunks, search) for split in ("tune", "test"))
    print(f"\n{'all checks passed' if not bad else f'{bad} problem(s)'}")


if __name__ == "__main__":
    main()
