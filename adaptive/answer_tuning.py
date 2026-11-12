"""Phase 7: answer tuning on tune. One thing changes, the answer prompt (routes.ANSWERS), and every answer
is graded twice: Contextual #2's grader once at temperature 0 (as in every phase so far), and by a steadier 3-vote
grader (the same grader prompt sampled 3 times at temperature 0.7, the middle grade wins).

    v2   Fusion #3's answer prompt (f6a's), Phases 2-6
    v3   v2 + three reading rules: an indirectly named match/ground/player is found first and then answered from
         excerpts about it only; a run out names every fielder; an innings' score is where it ended
    v2n  v2, and the loop's answer step also reads the loop's own notes (IRCoT's answer comes out of its reasoning
         chain). multi only: none and single have no notes, so they keep v2

single and multi run with f6a search, as in Phase 6. Searches and loop notes are cached; only the answer calls and
grades are new. The systems (always-X, few-shot router, perfect) are rebuilt from the runs as in stacked.py.

Run from adaptive_rag_in_depth/ (Qdrant running, OpenAI key sourced):
    uv run adaptive/answer_tuning.py
"""

import json
import statistics
from functools import partial
from pathlib import Path

import bridge  # noqa: F401
from answer import GRADE, GRADES
from eval_harness import load_golden, settings
from eval_harness.metrics import is_refusal

import golden_check
import llm_cache
import route_eval
import routes
import stacked

VOTES, VOTE_TEMPERATURE = 3, 0.7
RESULTS = Path(__file__).resolve().parent / "results" / "answer_tuning_tune.json"
GRADERS = {"1 vote": "correct", "3 votes": "correct3"}


def grade3(g, answer: str) -> float:
    if g.question_type == "no_answer":
        return float(is_refusal(answer))
    if is_refusal(answer):
        return 0.0
    votes = []
    for s in range(1, VOTES + 1):
        reply = llm_cache.chat(GRADE.format(question=g.question, reference=g.ground_truth, answer=answer),
                               model=settings.judge_model, temperature=VOTE_TEMPERATURE, max_tokens=3, sample=s)
        word = reply.text.lower()
        votes.append(next((v for k, v in GRADES.items() if word.startswith(k)), 0.0))
    return statistics.median(votes)


def graded_by(runs: dict, field: str) -> dict:
    return {r: {i: {**row, "correct": row[field]} for i, row in rows.items()} for r, rows in runs.items()}


def main():
    golden = {g.id: g for g in load_golden(route_eval.TUNE)}
    hand = golden_check.labels("tune")
    v2 = json.loads(stacked.RESULTS.read_text())["routes"]
    v3 = {"none": v2["none"]}
    for name, fn in {"single": routes.one_search, "multi": routes.search_loop}.items():
        v3[name] = route_eval.run_route(f"f6a_{name}_v3", golden, partial(fn, search="f6a", answer="v3"))
    v2n = {"none": v2["none"], "single": v2["single"],
           "multi": route_eval.run_route("f6a_multi_v2n", golden, partial(routes.search_loop, search="f6a", answer="v2n"))}
    versions = {"v2": v2, "v3": v3, "v2n": v2n}
    for runs in versions.values():
        for rows in runs.values():
            for i, row in rows.items():
                row["correct3"] = grade3(golden[i], row["answer"])

    few = json.loads(stacked.ROUTER_RESULTS.read_text())["few"]
    picks = {i: r["route"] for i, r in few.items()}
    systems = {}
    for v, runs in versions.items():
        for grader, field in GRADERS.items():
            g_runs = graded_by(runs, field)
            outcome = {i: next((r for r in stacked.ROUTE_NAMES if g_runs[r][i]["correct"] == 1.0), hand[i])
                       for i in golden}
            sys_ = {f"always_{r}": stacked.system({i: r for i in golden}, g_runs) for r in stacked.ROUTE_NAMES}
            sys_["router"] = stacked.system(picks, g_runs, few)
            sys_["perfect"] = stacked.system(outcome, g_runs)
            systems[f"{v} {grader}"] = sys_
    RESULTS.write_text(json.dumps({"routes": versions, "systems": systems}, indent=2, ensure_ascii=False))

    mean = lambda xs: statistics.mean(xs) if xs else 0.0
    cols = list(systems)
    print("\nCorrect on tune (46):\n| system | " + " | ".join(cols) + " | "
          + " | ".join(f"$/question {v}" for v in versions) + " |")
    print("|---|" + "---|" * (len(cols) + len(versions)))
    for n in systems[cols[0]]:
        cells = " | ".join(f"{mean([r['correct'] for r in systems[c][n].values()]):.3f}" for c in cols)
        costs = " | ".join(f"{mean([r['cost'] for r in systems[f'{v} 1 vote'][n].values()]):.5f}" for v in versions)
        print(f"| {n} | {cells} | {costs} |")

    for v in list(versions)[1:]:
        for grader in GRADERS:
            a, b = systems[f"v2 {grader}"]["router"], systems[f"{v} {grader}"]["router"]
            changed = [i for i in golden if a[i]["correct"] != b[i]["correct"]]
            print(f"\nRouter, v2 -> {v}, graded by {grader}: " + (", ".join(
                f"{i} ({a[i]['route']}: {a[i]['correct']:g}→{b[i]['correct']:g})" for i in changed) or "no change"))
    a, b = v2["multi"], v2n["multi"]
    changed = [i for i in golden if a[i]["correct3"] != b[i]["correct3"]]
    print("\nmulti route alone, v2 -> v2n (3 votes): " + (", ".join(
        f"{i} ({a[i]['correct3']:g}→{b[i]['correct3']:g})" for i in changed) or "no change"))
    for v, runs in versions.items():
        flips = [(r, i) for r in ("single", "multi") for i, row in runs[r].items() if row["correct"] != row["correct3"]]
        print(f"{v}: 1 vote and 3 votes disagree on {len(flips)} answers: "
              + ", ".join(f"{r}/{i} ({runs[r][i]['correct']:g} vs {runs[r][i]['correct3']:g})" for r, i in flips))


if __name__ == "__main__":
    main()
