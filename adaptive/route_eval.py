"""Phase 2: every tune question through every route, then the paper's labels.

Each route runs through the harness (free metrics only: evidence recall, cost, latency), then each answer is graded
against the golden reference with Contextual #2's grader (correct 1 / partial 0.5 / wrong 0). A no-answer question
is correct when the answer is a refusal; a refusal on an answerable question is wrong.

Outcome label (Jeong et al.'s way to label a question): the cheapest route that answered it fully correctly,
none < single < multi. A question no route got right keeps its hand label (the paper fell back on the dataset:
single-hop questions -> single, multi-hop -> multi). Labels go to labels/route_outcome_tune.jsonl.

Made-up answers: on the none route, an answerable question answered (not refused) and graded wrong.

Run from adaptive_rag_in_depth/ (Qdrant running, OpenAI key sourced):
    uv run adaptive/route_eval.py                # all three routes (~$0.2 the first time, $0 after)
    uv run adaptive/route_eval.py none single    # some routes; the others are read from the saved results
"""

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import bridge  # noqa: F401
from answer import GRADE, GRADES
from eval_harness import evaluate, load_golden, settings
from eval_harness.metrics import cost_usd, is_refusal

import golden_check
import llm_cache
import routes

TUNE = golden_check.golden_name("tune")
ORDER = ["none", "single", "multi"]  # cheapest first
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "adaptive" / "results" / "routes_tune.json"


def grade(question: str, reference: str, answer: str) -> float:
    reply = llm_cache.chat(GRADE.format(question=question, reference=reference, answer=answer),
                           model=settings.judge_model, max_tokens=3)
    word = reply.text.lower()
    return next((v for k, v in GRADES.items() if word.startswith(k)), 0.0)


def run_route(name: str, golden: dict, fn=None, golden_set: str = TUNE) -> dict:
    fn, extra = fn or routes.ROUTES[name], {}

    def pipeline(question: str):
        out = fn(question)
        extra[question] = {"cached_ms": llm_cache.CACHED_MS["ms"], "searches": routes.USAGE["searches"],
                           "thoughts": list(routes.USAGE["thoughts"]), "added": list(routes.USAGE["added"])}
        return out

    run = evaluate(pipeline, arch=f"cricket_adaptive_{name}", golden_set=golden_set, use_llm_judge=False,
                   compare_to=None)
    rows = {}
    for q in run.questions:
        g, answer = golden[q.golden_id], q.output.answer
        if g.question_type == "no_answer":
            correct = float(is_refusal(answer))
        else:
            correct = 0.0 if is_refusal(answer) else grade(g.question, g.ground_truth, answer)
        x = extra[g.question]
        rows[g.id] = {"correct": correct, "refused": is_refusal(answer),
                      "recall": q.scores.get("evidence_recall"),
                      "cost": cost_usd(q.output.tokens_in, q.output.tokens_out, settings.llm_model),
                      "ms": round(q.latency_ms + x["cached_ms"]), "searches": x["searches"],
                      "thoughts": x["thoughts"], "added": x["added"], "answer": answer}
    return rows


def kind(gid: str) -> str:
    return gid.split("-")[0]


def main():
    golden = {g.id: g for g in load_golden(TUNE)}
    hand = golden_check.labels("tune")
    saved = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    for name in sys.argv[1:] or ORDER:
        saved[name] = run_route(name, golden)
    RESULTS.write_text(json.dumps(saved, indent=2, ensure_ascii=False))
    if any(name not in saved for name in ORDER):
        return

    outcome = {gid: next((r for r in ORDER if saved[r][gid]["correct"] == 1.0), hand[gid]) for gid in golden}
    (ROOT / "labels" / "route_outcome_tune.jsonl").write_text("".join(
        json.dumps({"id": gid, "route": outcome[gid],
                    "how": "cheapest correct route" if any(saved[r][gid]["correct"] == 1.0 for r in ORDER)
                    else "no route correct: hand label"}) + "\n" for gid in golden))

    kinds = list(dict.fromkeys(kind(gid) for gid in golden))
    mean = lambda xs: statistics.mean(xs) if xs else 0.0
    print("\nCorrect, by question kind:\n| kind | n | none | single | multi | hand label | outcome labels |")
    print("|---|---|---|---|---|---|---|")
    for k in kinds + ["all"]:
        ids = [gid for gid in golden if k in ("all", kind(gid))]
        cells = " | ".join(f"{mean([saved[r][i]['correct'] for i in ids]):.2f}" for r in ORDER)
        hands = Counter(hand[i] for i in ids)
        outs = Counter(outcome[i] for i in ids)
        fmt = lambda c: " ".join(f"{r} {c[r]}" for r in ORDER if c[r])
        print(f"| {k} | {len(ids)} | {cells} | {fmt(hands)} | {fmt(outs)} |")

    print("\n| route | correct | refused (answerable) | made up (answerable) | searches | $/question | p50 ms |")
    print("|---|---|---|---|---|---|---|")
    answerable = [gid for gid, g in golden.items() if g.question_type != "no_answer"]
    for r in ORDER:
        rows = saved[r]
        made_up = [i for i in answerable if not rows[i]["refused"] and rows[i]["correct"] == 0.0]
        print(f"| {r} | {mean([x['correct'] for x in rows.values()]):.2f} "
              f"| {sum(rows[i]['refused'] for i in answerable)}/{len(answerable)} | {len(made_up)}/{len(answerable)} "
              f"| {mean([x['searches'] for x in rows.values()]):.1f} | {mean([x['cost'] for x in rows.values()]):.5f} "
              f"| {statistics.median(x['ms'] for x in rows.values()):.0f} |")

    agree = sum(hand[i] == outcome[i] for i in golden)
    print(f"\nHand vs outcome labels agree on {agree}/{len(golden)}. Rows = hand, columns = outcome:")
    print("| hand \\ outcome | " + " | ".join(ORDER) + " |\n|---|---|---|---|")
    for h in ORDER:
        print(f"| {h} | " + " | ".join(str(sum(hand[i] == h and outcome[i] == o for i in golden)) for o in ORDER) + " |")

    by = defaultdict(list)
    for i in golden:
        if hand[i] != outcome[i]:
            by[(hand[i], outcome[i])].append(i)
    for (h, o), ids in sorted(by.items()):
        print(f"  hand {h} -> outcome {o}: {', '.join(ids)}")


if __name__ == "__main__":
    main()
