"""Phase 6: f6a's search under the routes, the few-shot router in front, and the "unsure -> search more" fallback.

    none     unchanged (memory; Phase 2's run)
    single   one f6a search (top 5) -> answer. On golden v1's 30 questions this is f6a exactly (same search, same
             answer prompt v2, same passage labels), so it should land near f6a's 0.93
    multi    the IRCoT loop (cap 3, Phase 3's choice) with f6a as every search

single and multi run through the harness (the only new LLM calls). The systems are then put together from those
runs, as in Phase 5 (which showed the replay matches a live run exactly):
    always_<route>    one route for every question
    router            the few-shot router (Phase 4's picks, cached) -> its route
    router+fallback   the same, but a route that answers "I don't know" hands the question one step up
                      (none -> single -> multi); the question pays for every route it went through
    perfect           the cheapest route that answered it fully right (new outcome labels for these routes); a
                      ceiling, since it looks at the results

Misroutes (router, no fallback), against the new outcome labels:
    too little search   points lost vs the outcome route
    too much search     dollars spent above the outcome route

Run from adaptive_rag_in_depth/ (Qdrant running, OpenAI key sourced):
    uv run adaptive/stacked.py            # runs single and multi with f6a (~$0.3 the first time, $0 after)
"""

import json
import statistics
from functools import partial
from pathlib import Path

import bridge  # noqa: F401
from eval_harness import load_golden

import golden_check
import route_eval
import routes
from router_eval import ORDER
from router_eval import RESULTS as ROUTER_RESULTS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "adaptive" / "results" / "stacked_tune.json"
F6A_ROUTES = {"single": partial(routes.one_search, search="f6a"), "multi": partial(routes.search_loop, search="f6a")}
ROUTE_NAMES = list(ORDER)


def system(picks: dict[str, str], runs: dict, router: dict | None = None, fallback: bool = False) -> dict:
    """Each question's correct, cost, time and route, from the saved route runs (+ the router call)."""
    rows = {}
    for i, pick in picks.items():
        cost = router[i]["cost"] if router else 0.0
        ms = router[i]["ms"] if router else 0
        for r in ROUTE_NAMES[ORDER[pick]:]:
            run = runs[r][i]
            cost, ms = cost + run["cost"], ms + run["ms"]
            if not (fallback and run["refused"]):
                break
        rows[i] = {"correct": run["correct"], "cost": cost, "ms": ms, "route": r}
    return rows


def main():
    golden = {g.id: g for g in load_golden(route_eval.TUNE)}
    hand = golden_check.labels("tune")
    runs = {"none": json.loads(route_eval.RESULTS.read_text())["none"]}
    for name, fn in F6A_ROUTES.items():
        runs[name] = route_eval.run_route(f"f6a_{name}", golden, fn)
    RESULTS.write_text(json.dumps({"routes": runs}, indent=2, ensure_ascii=False))

    outcome = {i: next((r for r in ROUTE_NAMES if runs[r][i]["correct"] == 1.0), hand[i]) for i in golden}
    (ROOT / "labels" / "route_outcome_f6a_tune.jsonl").write_text("".join(
        json.dumps({"id": i, "route": outcome[i]}) + "\n" for i in golden))

    few = json.loads(ROUTER_RESULTS.read_text())["few"]
    picks = {i: few[i]["route"] for i in golden}
    systems = {f"always_{r}": system({i: r for i in golden}, runs) for r in ROUTE_NAMES}
    systems["router"] = system(picks, runs, few)
    systems["router+fallback"] = system(picks, runs, few, fallback=True)
    systems["perfect"] = system(outcome, runs)
    RESULTS.write_text(json.dumps({"routes": runs, "outcome": outcome, "systems": systems}, indent=2,
                                  ensure_ascii=False))

    mean = lambda xs: statistics.mean(xs) if xs else 0.0
    v1 = [i for i in golden if i.split("-")[0] not in golden_check.NEW]
    print(f"\nCheck: single with f6a on golden v1's {len(v1)} questions: "
          f"{mean([runs['single'][i]['correct'] for i in v1]):.2f} (f6a scored 0.93 in Fusion #3)")
    chains = [i for i in golden if i.startswith("chain")]
    print("\n| system | correct | chains | routes none / single / multi (final) | $/question | p50 ms |")
    print("|---|---|---|---|---|---|")
    for n, rows in systems.items():
        mix = " / ".join(str(sum(r["route"] == k for r in rows.values())) for k in ROUTE_NAMES)
        print(f"| {n} | {mean([r['correct'] for r in rows.values()]):.2f} "
              f"| {mean([rows[i]['correct'] for i in chains]):.2f} | {mix} "
              f"| {mean([r['cost'] for r in rows.values()]):.5f} | {statistics.median(r['ms'] for r in rows.values()):.0f} |")

    print("\nOutcome labels with f6a routes: " + ", ".join(
        f"{r} {list(outcome.values()).count(r)}" for r in ROUTE_NAMES))
    routed = systems["router"]
    little = [i for i in golden if ORDER[picks[i]] < ORDER[outcome[i]]]
    much = [i for i in golden if ORDER[picks[i]] > ORDER[outcome[i]]]
    best = systems["perfect"]
    print(f"Router misroutes: too little search on {len(little)}, "
          f"{sum(best[i]['correct'] - routed[i]['correct'] for i in little):+.1f} points lost: "
          + ", ".join(f"{i} ({outcome[i]}→{picks[i]})" for i in little))
    print(f"  too much search on {len(much)}, "
          f"${sum(routed[i]['cost'] - best[i]['cost'] for i in much):.4f} extra in all: "
          + ", ".join(f"{i} ({outcome[i]}→{picks[i]})" for i in much))
    fb = systems["router+fallback"]
    moved = [i for i in golden if fb[i]["route"] != routed[i]["route"]]
    print(f"Fallback moved {len(moved)} up: " + ", ".join(
        f"{i} ({routed[i]['route']}→{fb[i]['route']} {routed[i]['correct']:g}→{fb[i]['correct']:g})" for i in moved))


if __name__ == "__main__":
    main()
