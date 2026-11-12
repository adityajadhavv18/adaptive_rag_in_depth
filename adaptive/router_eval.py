"""Phase 4: the router alone, on tune. No answers are generated: each version only names a route per question, and
the route is marked afterwards against two answer keys.

    hand      labels/route_labels_tune.jsonl: the route each question was written for
    outcome   labels/route_outcome_tune.jsonl (Phase 2): the cheapest route that answered it fully correctly. The 9
              questions no route got right keep their hand label there.

Mistakes against the outcome key come in two kinds:
    too little search   the router picked a cheaper route than the outcome: that route did not answer it right
    too much search     a dearer route than needed: the answer is still there, it only costs more

The self version also says whether it is sure of its memory answer; that is checked against how the none route
actually did in Phase 2 (does the model know what it knows?).

Run from adaptive_rag_in_depth/ (OpenAI key sourced):
    uv run adaptive/router_eval.py
"""

import json
import statistics
from pathlib import Path

import bridge  # noqa: F401
from eval_harness import load_golden, settings
from eval_harness.metrics import cost_usd

import golden_check
import route_eval
import router

VERSIONS = ("zero", "few", "self")
ORDER = {r: n for n, r in enumerate(router.ROUTES)}
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "adaptive" / "results" / "router_tune.json"


def outcome_labels() -> dict[str, str]:
    rows = (ROOT / "labels" / "route_outcome_tune.jsonl").read_text().splitlines()
    return {r["id"]: r["route"] for r in map(json.loads, rows)}


def grid(picked: dict[str, str], key: dict[str, str]):
    print("| should be \\ router said | " + " | ".join(router.ROUTES) + " |\n|---|---|---|---|")
    for k in router.ROUTES:
        print(f"| {k} | " + " | ".join(str(sum(key[i] == k and picked[i] == p for i in key)) for p in router.ROUTES)
              + " |")


def main():
    golden = load_golden(route_eval.TUNE)
    hand, outcome = golden_check.labels("tune"), outcome_labels()
    none_route = json.loads(route_eval.RESULTS.read_text())["none"]
    saved = {}
    for v in VERSIONS:
        rows = {}
        for g in golden:
            picked, reply, note = router.route(g.question, v)
            rows[g.id] = {"route": picked, "reply": reply.text, "ms": round(reply.ms),
                          "cost": cost_usd(reply.tokens_in, reply.tokens_out, settings.llm_model), **note}
        saved[v] = rows
    RESULTS.write_text(json.dumps(saved, indent=2, ensure_ascii=False))

    print("\n| router | matches hand key | matches outcome key | too little search | too much search "
          "| $/question | p50 ms |")
    print("|---|---|---|---|---|---|---|")
    for v in VERSIONS:
        rows, n = saved[v], len(golden)
        picked = {i: r["route"] for i, r in rows.items()}
        little = sum(ORDER[picked[i]] < ORDER[outcome[i]] for i in picked)
        much = sum(ORDER[picked[i]] > ORDER[outcome[i]] for i in picked)
        print(f"| {v} | {sum(picked[i] == hand[i] for i in picked)}/{n} | {sum(picked[i] == outcome[i] for i in picked)}/{n} "
              f"| {little} | {much} | {statistics.mean(r['cost'] for r in rows.values()):.6f} "
              f"| {statistics.median(r['ms'] for r in rows.values()):.0f} |")

    for v in VERSIONS:
        picked = {i: r["route"] for i, r in saved[v].items()}
        print(f"\n{v}: routes picked " + ", ".join(f"{r} {list(picked.values()).count(r)}" for r in router.ROUTES))
        print("Against the outcome key:")
        grid(picked, outcome)
        wrong = [i for i in picked if picked[i] != outcome[i]]
        print("  wrong: " + ", ".join(f"{i} ({outcome[i]}→{picked[i]})" for i in wrong))

    rows = saved["self"]
    answerable = [g.id for g in golden if g.question_type != "no_answer"]
    sure = [i for i in answerable if rows[i].get("sure") is True]
    unsure = [i for i in answerable if i not in sure]
    right = lambda ids: sum(none_route[i]["correct"] == 1.0 for i in ids)
    print(f"\nSelf-check vs the none route in Phase 2 (answerable questions):")
    print(f"  said sure on {len(sure)}: memory was fully right on {right(sure)}")
    print(f"  said unsure on {len(unsure)}: memory was fully right on {right(unsure)}")
    print("  sure but wrong: " + ", ".join(i for i in sure if none_route[i]["correct"] < 1.0))


if __name__ == "__main__":
    main()
