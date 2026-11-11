"""Phase 0: the bar to beat. Re-runs the retrieval of Contextual #2's best (r4j) and Fusion #3's best (f5a; f6a is
f5a's search with answer prompt v2) on the TUNE set from the caches, and checks them against the numbers saved in
rag_fusion_in_depth/fusion/results. The answers are not re-generated: their saved scores are shown next to them.

Every LLM call here (HyDE, rewrites, rerank) is cached, so this costs $0. Results go to adaptive/results/bar_tune.json.

Run from adaptive_rag_in_depth/ (Qdrant running):
    uv run adaptive/bar.py
"""

import json
from pathlib import Path

import bridge
import fusion_ladder  # noqa: F401  (adds the fusion rungs to Contextual #2's RUNGS)
import ladder as ctx

SAVED = bridge.FUSION / "results"  # Fusion's ladder holds r4j too; r4j's answers are in Contextual #2's results
RESULTS = Path(__file__).resolve().parent / "results" / "bar_tune.json"
BAR = {"r4j": "r4j", "f5a": "f6a"}  # retrieval rung -> its answer rung


def main():
    ladder_saved = json.loads((SAVED / "ladder_tune.json").read_text())
    answers_saved = json.loads((SAVED / "answers_tune.json").read_text())
    answers_saved |= json.loads((Path(ctx.__file__).parent / "results" / "answers_tune.json").read_text())
    out = {}
    print("\n| rung | recall@5 | MRR | recall@20 | same as saved? | answers correct | $/query (answers) |")
    print("|---|---|---|---|---|---|---|")
    for rung, answer_rung in BAR.items():
        now, then, ans = ctx.run_rung(rung), ladder_saved[rung], answers_saved[answer_rung]
        same = all(round(now[m], 3) == round(then[m], 3) for m in ("recall5", "mrr", "recall20"))
        out[rung] = {"recall5": now["recall5"], "mrr": now["mrr"], "recall20": now["recall20"],
                     "matches_saved": same, "answer_rung": answer_rung, "correct": ans["correct"],
                     "faithfulness": ans["faithfulness"], "cost_per_query_usd": ans["cost_per_query_usd"],
                     "by_category": {c: v["correct"] for c, v in ans["by_category"].items()}}
        print(f"| {rung} | {now['recall5']:.2f} | {now['mrr']:.2f} | {now['recall20']:.2f} | {'yes' if same else 'NO'} "
              f"| {answer_rung}: {ans['correct']:.2f} | {ans['cost_per_query_usd']:.5f} |")
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
