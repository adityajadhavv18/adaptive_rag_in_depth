"""Phase 5: the whole system on tune, router in front of the routes, through the harness.

    always_none / always_single / always_multi   one route for every question (Phase 2's runs)
    router_zero / router_few / router_self       Phase 4's routers pick the route per question
    perfect                                      picks the outcome label's route (Phase 2): the cheapest route that
                                                 answered it right. A ceiling no real router can see.

A routed question costs the router call plus its route; its time is the same sum. Every call here was made in
Phases 2 and 4, so a run costs $0 (the cache keeps the original tokens and times).

"Lost to routing": a question the router sent to a cheaper route than the loop, got wrong there, and the loop got
right. "Gap closed": how far a setup gets from always_multi's score toward perfect's.

Run from adaptive_rag_in_depth/ (Qdrant running, OpenAI key sourced):
    uv run adaptive/end_to_end.py
"""

import json
import statistics
from pathlib import Path

import bridge  # noqa: F401
from eval_harness import PipelineOutput, load_golden

import llm_cache
import route_eval
import router
import routes
from router_eval import ORDER, outcome_labels

RESULTS = Path(__file__).resolve().parent / "results" / "end_to_end_tune.json"


def routed(pick, picks: dict):
    """A pipeline: pick(question) names the route (and the router's reply, if any), the route answers.
    Router tokens and time are added in; picks[question] records the route."""
    def pipeline(question: str) -> PipelineOutput:
        llm_cache.CACHED_MS["ms"] = 0.0
        name, reply = pick(question)
        router_cached = llm_cache.CACHED_MS["ms"]  # the route resets the counter, so keep the router's share
        out = routes.ROUTES[name](question)
        llm_cache.CACHED_MS["ms"] += router_cached
        picks[question] = name
        if reply is None:
            return out
        return PipelineOutput(answer=out.answer, contexts=out.contexts, context_ids=out.context_ids,
                              tokens_in=out.tokens_in + reply.tokens_in, tokens_out=out.tokens_out + reply.tokens_out)
    return pipeline


def main():
    golden = {g.id: g for g in load_golden(route_eval.TUNE)}
    outcome = outcome_labels()
    pickers = {f"always_{r}": lambda q, r=r: (r, None) for r in router.ROUTES}
    pickers |= {f"router_{v}": lambda q, v=v: router.route(q, v)[:2] for v in ("zero", "few", "self")}
    ids = {g.question: i for i, g in golden.items()}
    pickers["perfect"] = lambda q: (outcome[ids[q]], None)

    saved = {}
    for name, pick in pickers.items():
        picks = {}
        rows = route_eval.run_route(name, golden, routed(pick, picks))
        for i, row in rows.items():
            row["route"] = picks[golden[i].question]
        saved[name] = rows
    RESULTS.write_text(json.dumps(saved, indent=2, ensure_ascii=False))

    mean = lambda xs: statistics.mean(xs) if xs else 0.0
    score = {n: mean([r["correct"] for r in rows.values()]) for n, rows in saved.items()}
    floor, ceiling = score["always_multi"], score["perfect"]
    chains = [i for i in golden if i.startswith("chain")]
    print("\n| setup | correct | chains | gap closed | routes none / single / multi | searches | $/question "
          "| p50 ms |")
    print("|---|---|---|---|---|---|---|---|")
    for n, rows in saved.items():
        mix = " / ".join(str(sum(r["route"] == k for r in rows.values())) for k in router.ROUTES)
        gap = (score[n] - floor) / (ceiling - floor) if ceiling > floor else 0.0
        print(f"| {n} | {score[n]:.2f} | {mean([rows[i]['correct'] for i in chains]):.2f} | {gap:+.0%} | {mix} "
              f"| {mean([r['searches'] for r in rows.values()]):.1f} | {mean([r['cost'] for r in rows.values()]):.5f} "
              f"| {statistics.median(r['ms'] for r in rows.values()):.0f} |")

    loop = saved["always_multi"]
    for n in ("router_zero", "router_few", "router_self"):
        rows = saved[n]
        lost = [i for i, r in rows.items() if ORDER[r["route"]] < ORDER["multi"] and r["correct"] < loop[i]["correct"]]
        won = [i for i, r in rows.items() if r["correct"] > loop[i]["correct"]]
        print(f"\n{n}: vs always_multi, lost {len(lost)}: "
              + ", ".join(f"{i} (→{rows[i]['route']} {rows[i]['correct']:g} vs loop {loop[i]['correct']:g})"
                          for i in lost))
        print(f"  won {len(won)}: " + ", ".join(f"{i} (→{rows[i]['route']} {rows[i]['correct']:g} vs loop "
                                                f"{loop[i]['correct']:g})" for i in won))


if __name__ == "__main__":
    main()
