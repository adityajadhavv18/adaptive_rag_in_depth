"""Phase 8: the test set, once. The system is frozen as tuned:

    router   few-shot (Phase 4)          single   one f6a search -> answer prompt v2 (Phase 6)
    none     memory (Phase 2)            multi    IRCoT loop, cap 3 (Phase 3), f6a searches, answer prompt v2

For reference, the same test questions also go through always_none / always_single (= Fusion #3's f6a) /
always_multi, and the perfect router (the cheapest route that answered right: a ceiling, it looks at the results).
Every answer is graded by the 1-vote grader of Phases 2-6 and the 3-vote grader of Phase 7.

The first run saves adaptive/results/test.json; later runs only print it, so test is never run twice.

Run from adaptive_rag_in_depth/ (Qdrant running, OpenAI key sourced):
    uv run adaptive/test_run.py
"""

import json
import statistics
from functools import partial
from pathlib import Path

import bridge  # noqa: F401
from eval_harness import load_golden, settings
from eval_harness.metrics import cost_usd

import golden_check
import route_eval
import router
import routes
import stacked
from answer_tuning import GRADERS, grade3, graded_by

TEST = golden_check.golden_name("test")
RESULTS = Path(__file__).resolve().parent / "results" / "test.json"
GROUPS = {"old 20": lambda i: i.split("-")[0] not in golden_check.NEW,
          "rule + fame": lambda i: i.split("-")[0] in ("rule", "fame"),
          "recent": lambda i: i.startswith("recent"), "chains": lambda i: i.startswith("chain")}


def run(golden: dict) -> dict:
    routes_ = {"none": routes.no_search, "single": partial(routes.one_search, search="f6a"),
               "multi": partial(routes.search_loop, search="f6a")}
    runs = {name: route_eval.run_route(f"test_{name}", golden, fn, golden_set=TEST) for name, fn in routes_.items()}
    for rows in runs.values():
        for i, row in rows.items():
            row["correct3"] = grade3(golden[i], row["answer"])
    few = {}
    for i, g in golden.items():
        picked, reply, _ = router.route(g.question, "few")
        few[i] = {"route": picked, "ms": round(reply.ms),
                  "cost": cost_usd(reply.tokens_in, reply.tokens_out, settings.llm_model)}
    return {"routes": runs, "router": few}


def main():
    golden = {g.id: g for g in load_golden(TEST)}
    hand = golden_check.labels("test")
    if RESULTS.exists():
        print(f"(test already run: printing {RESULTS.name})")
        saved = json.loads(RESULTS.read_text())
    else:
        saved = run(golden)
    runs, few = saved["routes"], saved["router"]
    picks = {i: r["route"] for i, r in few.items()}

    systems = {}
    for grader, field in GRADERS.items():
        g_runs = graded_by(runs, field)
        outcome = {i: next((r for r in stacked.ROUTE_NAMES if g_runs[r][i]["correct"] == 1.0), hand[i])
                   for i in golden}
        sys_ = {f"always_{r}": stacked.system({i: r for i in golden}, g_runs) for r in stacked.ROUTE_NAMES}
        sys_["router"] = stacked.system(picks, g_runs, few)
        sys_["perfect"] = stacked.system(outcome, g_runs)
        systems[grader] = sys_
    saved["systems"] = systems
    RESULTS.write_text(json.dumps(saved, indent=2, ensure_ascii=False))

    mean = lambda xs: statistics.mean(xs) if xs else 0.0
    ids = {k: [i for i in golden if f(i)] for k, f in GROUPS.items()}
    print(f"\nTEST ({len(golden)} questions). Correct, 1 vote / 3 votes:")
    print("| system | all | " + " | ".join(f"{k} ({len(v)})" for k, v in ids.items())
          + " | routes none / single / multi | $/question | p50 ms |")
    print("|---|---|" + "---|" * len(ids) + "---|---|---|")
    for n in systems["1 vote"]:
        one, three = systems["1 vote"][n], systems["3 votes"][n]
        cell = lambda q: f"{mean([one[i]['correct'] for i in q]):.2f} / {mean([three[i]['correct'] for i in q]):.2f}"
        mix = " / ".join(str(sum(r["route"] == k for r in one.values())) for k in stacked.ROUTE_NAMES)
        print(f"| {n} | {cell(list(golden))} | " + " | ".join(cell(v) for v in ids.values())
              + f" | {mix} | {mean([r['cost'] for r in one.values()]):.5f} "
              f"| {statistics.median(r['ms'] for r in one.values()):.0f} |")

    answerable = [i for i, g in golden.items() if g.question_type != "no_answer"]
    print("\nEvidence recall (answerable, on the questions that searched):")
    for r in ("single", "multi"):
        print(f"  always_{r}: " + ", ".join(
            f"{k} {mean([runs[r][i]['recall'] for i in v if i in answerable]):.2f}" for k, v in ids.items()))
    rt = systems["1 vote"]["router"]
    searched = [i for i in answerable if rt[i]["route"] != "none"]
    print(f"  router: searched {len(searched)}/{len(answerable)}, recall "
          f"{mean([runs[rt[i]['route']][i]['recall'] for i in searched]):.2f}")

    print("\nRouter misses (1 vote): " + ", ".join(
        f"{i} (→{rt[i]['route']} {rt[i]['correct']:g}; " + ", ".join(
            f"{r} {runs[r][i]['correct']:g}" for r in stacked.ROUTE_NAMES) + ")"
        for i in golden if rt[i]["correct"] < 1.0))


if __name__ == "__main__":
    main()
