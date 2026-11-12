"""Phase 3: the loop's settings, on tune, still on BM25. Only the multi route changes.

  cap      1 to 4 searches. Cap 1 is the one-search route plus one note nobody uses (same passages, same answer
           prompt), so it scores the same as single.
  step     how the loop takes notes between searches:
             ircot   the paper's way: one sentence of reasoning, which is the next search; stops at "So the answer is"
             reader  the week-1 sprint's way: found / missing / next search as JSON; stops when nothing is missing
  stops    when did the pool first hold every evidence part? A loop that ran to the cap with the evidence already
           in hand wasted its last searches; one that stopped by itself without it stopped too soon.
  memory   does a note's names and numbers appear in the passages it was shown (or the question)? A note with a
           name or number from neither came from the model's memory. A word check, no LLM.

ircot_c3 is Phase 2's multi route exactly (the same prompts, so every call is a cache hit).

Run from adaptive_rag_in_depth/ (Qdrant running, OpenAI key sourced):
    uv run adaptive/loop_knobs.py                    # every setup (new calls only for what is not cached)
    uv run adaptive/loop_knobs.py reader_c2 ...      # some setups; the others are read from the saved results
"""

import json
import re
import statistics
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import bridge  # noqa: F401
from eval_harness import load_golden
from ladder import fragments, holds, labelled

import route_eval
import routes

SETUPS = {f"{step}_c{cap}": partial(routes.search_loop, max_searches=cap, step=step)
          for step in routes.STEPS for cap in (1, 2, 3, 4)}
RESULTS = Path(__file__).resolve().parent / "results" / "loop_tune.json"
NOT_NAMES = {"the", "so", "a", "an", "in", "on", "at", "it", "he", "she", "his", "her", "they", "their", "this",
             "that", "these", "there", "which", "who", "what", "when", "where", "after", "during", "as", "of", "for",
             "and", "but", "however", "answer", "next", "test", "cup", "world", "final"}


def cap(name: str) -> int:
    return int(name.split("_c")[1])


def pool_texts(added: list[list[str]], upto: int) -> list[str]:
    """The passages the loop had after `upto` searches, as the model saw them."""
    return [labelled(SimpleNamespace(chunk_id=c)) for ids in added[:upto] for c in ids]


def complete_at(g, added: list[list[str]]) -> int | None:
    """The first search after which the pool held every evidence part, or None."""
    parts = fragments(g)
    for k in range(1, len(added) + 1):
        texts = pool_texts(added, k)
        if all(any(holds(p, t) for t in texts) for p in parts):
            return k
    return None


def note_text(name: str, note: str) -> str:
    if name.startswith("ircot"):
        return note
    try:
        d = json.loads(note)
        return f"{d.get('found') or ''} {d.get('next_query') or ''}"
    except json.JSONDecodeError:
        return note


def numbers(text: str) -> list[str]:
    return re.findall(r"\b\d+(?:,\d{3})*(?:\.\d+)?", text)


def unsupported(note: str, seen: str, notes_so_far: str) -> list[str]:
    """Names and numbers in a note that neither the passages nor the question contain. A number that is the sum or
    difference of two numbers in the loop's notes so far was worked out, not remembered (97 + 91 = 188)."""
    names = [re.sub(r"['’]s$", "", w) for w in re.findall(r"\b[A-Z][\w'’\-]+", note)]
    vals = [float(n.replace(",", "")) for n in numbers(notes_so_far)]
    worked = {a + b for a in vals for b in vals} | {abs(a - b) for a in vals for b in vals}
    seen = seen.lower()
    return [w for w in names if w.lower() not in NOT_NAMES and w.lower() not in seen] + \
        [n for n in numbers(note) if n.lower() not in seen and float(n.replace(",", "")) not in worked]


def main():
    golden = {g.id: g for g in load_golden(route_eval.TUNE)}
    saved = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    for name in sys.argv[1:] or SETUPS:
        saved[name] = route_eval.run_route(name, golden, SETUPS[name])
    RESULTS.write_text(json.dumps(saved, indent=2, ensure_ascii=False))
    names = [n for n in SETUPS if n in saved]
    mean = lambda xs: statistics.mean(xs) if xs else 0.0

    phase2 = json.loads(route_eval.RESULTS.read_text())["multi"]
    if "ircot_c3" in saved:
        same = sum(saved["ircot_c3"][i]["answer"] == phase2[i]["answer"] for i in golden)
        print(f"ircot_c3 vs Phase 2 multi: {same}/{len(golden)} answers identical")

    answerable = [i for i, g in golden.items() if g.question_type != "no_answer"]
    chains = [i for i in golden if i.startswith("chain")]
    print("\n| setup | correct | chains | searches | stopped by itself | $/question | p50 ms |")
    print("|---|---|---|---|---|---|---|")
    for n in names:
        rows = saved[n]
        own = sum(r["searches"] < cap(n) for r in rows.values())
        print(f"| {n} | {mean([r['correct'] for r in rows.values()]):.2f} "
              f"| {mean([rows[i]['correct'] for i in chains]):.2f} | {mean([r['searches'] for r in rows.values()]):.1f} "
              f"| {own}/{len(rows)} | {mean([r['cost'] for r in rows.values()]):.5f} "
              f"| {statistics.median(r['ms'] for r in rows.values()):.0f} |")

    print("\nStops (answerable questions). 'complete' = the pool held every evidence part.")
    print("| setup | complete after search 1 / 2 / 3 / 4 / never | ran to cap, complete earlier "
          "| stopped itself, incomplete | complete but answer wrong |")
    print("|---|---|---|---|---|")
    for n in names:
        rows, at = saved[n], {i: complete_at(golden[i], saved[n][i]["added"]) for i in answerable}
        spread = " / ".join(str(sum(at[i] == k for i in answerable)) for k in (1, 2, 3, 4))
        spread += f" / {sum(at[i] is None for i in answerable)}"
        wasted = [i for i in answerable if rows[i]["searches"] == cap(n) > 1 and at[i] and at[i] < cap(n)]
        early = [i for i in answerable if rows[i]["searches"] < cap(n) and at[i] is None]
        reader_miss = [i for i in answerable if at[i] and rows[i]["correct"] < 1.0]
        print(f"| {n} | {spread} | {len(wasted)} | {len(early)} | {len(reader_miss)} |")

    print("\nMemory: notes with a name or number from neither the passages shown nor the question.")
    print("| setup | notes | from memory | questions with one: correct | without: correct |")
    print("|---|---|---|---|---|")
    examples = {}
    for n in names:
        rows, total, flagged, with_mem = saved[n], 0, 0, set()
        for i, r in rows.items():
            for k, note in enumerate(r["thoughts"], start=1):
                seen = golden[i].question + " " + " ".join(pool_texts(r["added"], k))
                so_far = " ".join(note_text(n, t) for t in r["thoughts"][:k])
                bad = unsupported(note_text(n, note), seen, so_far)
                total += 1
                if bad:
                    flagged += 1
                    with_mem.add(i)
                    examples.setdefault(n, []).append((i, bad, note_text(n, note)))
        others = [i for i in rows if i not in with_mem]
        print(f"| {n} | {total} | {flagged} ({flagged / max(total, 1):.0%}) "
              f"| {len(with_mem)} q: {mean([rows[i]['correct'] for i in with_mem]):.2f} "
              f"| {len(others)} q: {mean([rows[i]['correct'] for i in others]):.2f} |")
    for n in ("ircot_c3", "reader_c3"):
        for i, bad, note in examples.get(n, [])[:4]:
            print(f"  {n} {i}: {bad} <- {note[:150]}")


if __name__ == "__main__":
    main()
