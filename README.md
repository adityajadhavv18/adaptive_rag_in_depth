# Adaptive RAG #4: cricket on Wikipedia

Ask "who first opened the ground that hosted the first Test of India's 2021 tour of England, and in what year?" and one search answers "I don't know": the question never names the ground. Adaptive RAG sees that it names it only indirectly and sends it to a loop. The first search finds the match (Trent Bridge), the next one searches for Trent Bridge, and the answer is "Trent Bridge was first opened in 1841 by William Clarke [7]". An easy question like "how many overs does each team bat in an ODI?" gets no search at all.

```
                         ┌──────────────────────┐
                         │   User's question    │
                         └──────────┬───────────┘
                                    ▼
                         ┌──────────────────────┐
                         │ ROUTER               │   gpt-4o-mini reads the bare question
                         │ few-shot prompt      │   and replies with one word
                         └──┬────────┬────────┬─┘
                             │        │        │
                             ▼        ▼        ▼
                     ┌────────┐ ┌──────────┐ ┌─────────────────────────┐
                     │ NONE   │ │ SINGLE   │ │ MULTI (IRCoT loop)      │
                     │ answer │ │ one f6a  │ │ f6a(question) → note    │
                     │ from   │ │ search,  │ │ → f6a(note) → note      │
                     │ memory │ │ top 5    │ │ → … (at most 3 searches)│
                     │        │ │ → answer │ │ → answer from the pool  │
                     └───┬────┘ └────┬─────┘ └────────────┬────────────┘
                         ▼           ▼                    ▼
                         ┌──────────────────────┐
                         │ Answer with [n]      │
                         │ citations, or        │
                         │ "I don't know"       │
                         └──────────────────────┘
```

Think of a hospital reception. Some patients need a word of advice, some one test, some a series of tests where each result decides the next. A good receptionist sends each patient to the cheapest door that will cure them. The whole build is about three questions: **how good is each door** (the routes), **how good is the receptionist** (the router), and **is the hospital as a whole better** than sending everyone through the most expensive door.

- **Adaptive-RAG** (Jeong et al., NAACL 2024): a classifier picks no retrieval, single-step or multi-step retrieval per question. The paper trains a small T5 on labels made from which route answered. Here an LLM routes from a prompt: 46 tune questions are too few to train on.
- **IRCoT** (Trivedi et al., ACL 2023), the multi-step route: interleave retrieval with chain of thought. Each reasoning sentence is the next search.
- **Self-knowledge** (Kadavath et al., 2022, "Language Models (Mostly) Know What They Know"): one router version asks the model whether it knows the answer.
- **RAG Fusion f6a** ([rag_fusion_in_depth](https://github.com/adityajadhavv18/rag_fusion_in_depth)), the search under the routes from Phase 6 on.

## Same corpus, same index, same ruler as Contextual #2 and Fusion #3

The 140 cricket Wikipedia articles, 4,650 chunks and four Qdrant collections of [contextual-rag-in-depth](https://github.com/adityajadhavv18/contextual-rag-in-depth), and Fusion #3's search, are reused as-is. **Nothing was re-indexed.** `adaptive/bridge.py` puts Fusion's `fusion/` folder (and through it Contextual's `cricket/`) on the import path.

The old golden set (30 tune / 20 test) has one problem for a router: every question needs exactly one search, so a router has nothing to choose. This build adds questions of three new kinds, in `eval_harness/golden_sets/golden_cricket_adaptive_{tune,test}_v1.jsonl`. The old questions are unchanged.

| Kind | Tune | Test | Meant for | Example |
|---|---|---|---|---|
| old (which, twin, pron, num, multi, bio, none) | 30 | 20 | one search | "how was Root out in England's second innings of the first Test of the 2023 Ashes?" |
| **rule / fame**: rules and famous results | 6 | 4 | no search | "how many overs does each team bat in an ODI?" |
| **recent**: as easy, but after the model's training | 2 | 2 | one search | "who won the 2025 Champions Trophy?" |
| **chain**: two steps, match → ground or player → fact | 8 | 6 | the loop | "which school did the player of the match in the 2024 IPL final attend?" |
| **all** | **46** | **32** | | |

A route label for each question lives outside the harness in `labels/route_labels_{tune,test}.jsonl`, so the harness contract is unchanged. `adaptive/golden_check.py` checks every new question: the evidence is word for word in a chunk, the answer is in its source article, and no single chunk, nor f6a's top 5, holds both steps of a chain. The first draft failed that last check on 9 of 14 chains, in three ways:

- the search rewriter knew the ground from memory and wrote it into the query. Fixed by asking about matches after the model's training.
- the second fact was one of a kind ("the first SCG scoreboard"), so it was found with no ground named. Fixed by asking for facts every ground has: capacity, opening year, former name.
- the question copied the passage's words ("total capacity"). Fixed by asking the way a user would ("how many people can it hold?").

Every setting was chosen on tune. The test split was run once, at the end.

## How it works

**1. The router** (`adaptive/router.py`). One gpt-4o-mini call sees the bare question (no id, no label, no reference) and replies `none`, `single` or `multi`. The prompt describes the three routes and gives six examples about matches before 2007, outside the corpus and the golden sets:

```
  none    answer from the model's own knowledge: cricket rules and terms, famous results everyone knows
  single  one search: one specific fact, score or event the model may not remember exactly, or anything recent
  multi   search, read, search again: the question names a match, ground or player only indirectly
          ("the ground that hosted ...", "the player of the match in ..."), so it must first find which one
```

**2. The routes** (`adaptive/routes.py`).

- **none** asks the model to answer from memory, or reply "I don't know."
- **single** runs one f6a search and answers from the top 5. On the old 30 questions this is f6a exactly.
- **multi** is the IRCoT loop, capped at 3 searches:

```
  ┌─────────────────────────────────────────────────────────────────┐
  │ SEARCH 1   f6a( the question ) ──────────────► POOL (5)         │
  └───────────────────────────────┬─────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │ THINK 1    the LLM reads the pool and writes ONE sentence:      │
  │            "The first Test was held at Trent Bridge."           │
  │            Says "So the answer is ..."?  ── yes ──► ANSWER      │
  └───────────────────────────────┬─────────────────────────────────┘
                                  │ no
                                  ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │ SEARCH 2   f6a( that sentence )  ◄── the note is the next search│
  │            new passages join the pool ───────► POOL (≤ 10)      │
  │ THINK 2    "Trent Bridge was first opened by William Clarke."   │
  └───────────────────────────────┬─────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │ SEARCH 3 / THINK 3, then stop (cap = 3 searches)  ► POOL (≤ 15) │
  └───────────────────────────────┬─────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │ ANSWER     the LLM reads the WHOLE pool + the question (not the │
  │            notes) → answer with [n] citations, or               │
  │            "I don't know based on the provided documents."      │
  └─────────────────────────────────────────────────────────────────┘
```

The only difference from one search is one arrow: the note goes back in as the next query.

```
  SINGLE:   question ──► search ──► read ──► answer

  MULTI:    question ──► search ──► think ──┐
                           ▲                │  the note is the next search
                           └────────────────┘  (at most 3 searches)
                                    │
                                    ▼
                          read the whole pool ──► answer
```

**3. The search under single and multi**: Fusion #3's f5a, unchanged. Phases 2–5 used plain BM25 instead, to build the paper's version first.

```
  Plain BM25 (Phases 2–5)              f6a search (Phase 6 on)
  ───────────────────────              ─────────────────────────────────────
  query                                query
    │                                    │
    ▼                                    ▼
  BM25 on the bare chunks              gpt-4o-mini writes 4 keyword rewrites
    │                                    │
    ▼                                    ▼
  top 5                                the query + 4 rewrites, each searched dense,
                                       BM25 and SPLADE on the labelled index ──► 15 lists
                                         │
                                         ▼
                                       RRF (k=1) ──► top 20 ──► LLM rerank ──► top 5
```

**4. The answer step**: Fusion #3's answer prompt v2 (cricket reading rules, `[n]` citations, the exact refusal line), each passage under its article › section and match label.

**5. The ruler.** "Correct" is Contextual #2's grade: gpt-4o-mini compares each answer with the golden reference, **correct 1, partial 0.5, wrong 0**, and averages. A no-answer question is correct only if the system refuses; a refusal on an answerable question scores 0. From Phase 7 on, every answer is also graded by 3 votes at temperature 0.7, majority (median) wins. Every LLM call is cached with its original tokens and time (`adaptive/llm_cache.py`), so re-runs cost $0 and still report the real cost and latency.

## Run it

From `adaptive_rag_in_depth/`, next to working `contextual_rag_in_depth/`, `rag_fusion_in_depth/` and `eval_harness/`. Qdrant runs in Docker (`docker start qdrant`). The OpenAI key is needed for anything not yet cached.

```bash
uv run adaptive/bar.py                 # Phase 0: reproduce r4j and f6a on tune from the caches
uv run adaptive/golden_check.py --search
uv run adaptive/route_eval.py          # Phase 2: every tune question through every route (BM25)
uv run adaptive/loop_knobs.py          # Phase 3: loop cap 1–4, IRCoT vs the sprint reader
uv run adaptive/router_eval.py         # Phase 4: three routers against the labels
uv run adaptive/end_to_end.py          # Phase 5: the routed system on BM25
uv run adaptive/stacked.py             # Phase 6: f6a under the routes
uv run adaptive/answer_tuning.py       # Phase 7: answer prompts v2 / v3 / v2n, 1 vs 3 votes
uv run adaptive/test_run.py            # Phase 8: test, once (later runs only print the saved result)
```

## Results

### Phase 2: each route alone, as in the paper (tune 46, plain BM25)

| Route | Correct | Chains (8) | Searches | $/question | p50 |
|---|---|---|---|---|---|
| none (memory) | 0.46 | 0.12 | 0 | 0.00002 | 1.1 s |
| single (one BM25 search) | 0.38 | 0.00 | 1 | 0.00028 | 1.0 s |
| multi (IRCoT loop, 3 searches) | 0.73 | 0.75 | 2.8 | 0.00162 | 4.4 s |

The paper labels each question by the **cheapest route that answered it right**. Those outcome labels came out none 20 / single 13 / multi 13, against the hand labels' 6 / 32 / 8, and agree on only 25 of 46. gpt-4o-mini remembers much of cricket Wikipedia: 14 questions written for one search were answered from memory. A perfect router on these routes would score 0.80 at $0.00057 a question.

### Phase 3: the loop's settings (tune 46, BM25)

| Setup | Correct | Chains | Searches | $/question |
|---|---|---|---|---|
| IRCoT, cap 1 (= one search) | 0.38 | 0.00 | 1.0 | 0.00053 |
| IRCoT, cap 2 | 0.70 | 0.75 | 2.0 | 0.00106 |
| **IRCoT, cap 3** | **0.73** | **0.75** | 2.8 | 0.00162 |
| IRCoT, cap 4 | 0.73 | 0.81 | 3.5 | 0.00210 |
| sprint reader ("found / missing / next search"), cap 2–4 | 0.49–0.51 | 0.50–0.62 | 1.5–1.7 | 0.00082–0.00094 |

The second search is the big step. A fourth only swapped three questions. The week-1 sprint's reader stops too soon on cricket: 23 times it said "nothing missing" (often wrongly), and 17 times its next search repeated an earlier one.

### Phase 4: the router alone (tune 46)

Scored against the outcome labels. "Too little search" sends a question to a cheaper route than the one that answered it, which loses the answer. "Too much search" only costs money.

| Router | Matches outcome | Too little | Too much | $/question |
|---|---|---|---|---|
| zero-shot | 21/46 | 4 | 21 | 0.00003 |
| **few-shot** | 21/46 | 4 | 21 | 0.00005 |
| self-check (answer from memory, "am I sure?") | 26/46 | **19** | 1 | 0.00005 |

Few-shot is the only one that sends all 8 chains to the loop. Self-check is over-confident: it said "sure" on 35 questions and its memory was right on 19. When it said "unsure", memory was wrong 9 times out of 9.

### Phases 5 and 6: the whole system (tune 46), on BM25 and then on f6a

| System | Correct, BM25 routes | Correct, f6a routes | $/question (f6a) | p50 (f6a) |
|---|---|---|---|---|
| always none | 0.46 | 0.46 | 0.00002 | 1.1 s |
| always single | 0.38 | 0.82 | 0.00123 | 4.6 s |
| always multi | 0.73 | 0.87 | 0.00391 | 14.4 s |
| few-shot router | 0.62 | **0.93** | 0.00255 | 10.1 s |
| few-shot router + "I don't know → search more" | | 0.93 | 0.00274 | 11.3 s |
| perfect router (a ceiling: it looks at the results) | 0.80 | 0.93 | 0.00109 | 3.9 s |

**On BM25 the router lost to always running the loop.** All 6 questions it lost went to single search, which on plain BM25 scores only 0.38. **On f6a the same router matched the perfect router**, with no "too little search" mistakes. Routing pays only when the cheap routes are good.

### Phase 7: answer tuning (tune 46, few-shot router, f6a)

| Answer prompt | 1 vote | 3 votes |
|---|---|---|
| **v2** (Fusion #3's) | **0.935** | **0.935** |
| v3: v2 + "find the indirectly named ground first", run-out and innings-end rules | 0.924 | 0.924 |
| v2n: v2 + the loop's notes shown to the answer step | 0.902 | 0.880 |

v2 kept. The 1-vote and 3-vote graders differed on only 2–3 of 92 answers.

### Phase 8: the final run (held-out test, 32 questions, run once)

| System | All 32 | Old 20 | Rule + fame 4 | Recent 2 | Chains 6 | $/question | p50 |
|---|---|---|---|---|---|---|---|
| always none | 0.36 | 0.30 | 1.00 | 0.00 | 0.25 | 0.00002 | 1.1 s |
| always single (= Fusion #3's f6a) | 0.81 | 0.97 | 0.75 | 1.00 | 0.25 | 0.00122 | 4.3 s |
| always multi | 0.91 | 1.00 | 0.50 | 1.00 | 0.83 | 0.00360 | 13.3 s |
| **few-shot router** | **0.94** | **1.00** | 0.75 | 1.00 | **0.83** | 0.00273 | 11.7 s |
| perfect router (ceiling) | 0.97 | 1.00 | 1.00 | 1.00 | 0.83 | 0.00132 | 4.2 s |

The 1-vote and 3-vote graders agree on every cell. Tune 0.935, test 0.94: the result holds on unseen questions.

- **On Fusion #3's own exam (old 20) it ties f6a**: 20/20 against 19.5/20 (f6a's test score was 0.975 in Fusion #3 too). The half point is twin-08 (Root's first century in Australia, 138\*): one search answered "100", the loop found the full score.
- **On the new two-step chains it is far ahead**: 5 of 6 against 1.5 of 6.
- **Evidence recall** (the share of needed evidence in the passages read) was 0.95 on the 28 questions it searched. f6a's single search reaches 0.50 on chains; the loop reaches 0.92.
- It sent 22 of 32 questions to the loop: about 25% cheaper than always looping, twice the perfect router's cost.

With 32 questions, one answer is worth 0.03. Read every gap under ~0.05 as a tie.

The whole build cost about **$0.40** in this build's own calls (answers, loop notes, routers, grading), plus the f6a search's rewrites and reranks for new queries: under $1 in all.

## What went wrong, and why

- **No search looks strong because the corpus is public Wikipedia.** gpt-4o-mini answered 20 of 46 tune questions right from memory, including the November 2023 World Cup final. On private documents the none route would be much weaker, and the router's labels would look very different.
- **A router is only as good as the cheap routes (Phase 5).** On plain BM25, one search scored 0.38, so every question the router sent there was a gamble. The few-shot router cost 35% less than always looping and lost 0.11.
- **The model doesn't know what it knows (Phase 4).** The self-check router trusted its memory on 35 questions and was right on 19. On a question with no answer in the corpus, it was "sure" and made one up ("India won the fifth Test of the 2014–15 tour").
- **The loop doesn't know when to stop (Phase 3).** 39 of 46 questions used all 3 searches. 17 times the evidence was already in the pool and it kept searching. That costs money, not answers.
- **About 10% of the loop's notes come from memory**, with names or numbers in no passage it was shown: "dismissed by Pat Cummins", "Jasprit Bumrah bowled the last over" (it was Mitchell Johnson). They are harmless because the answer step reads only the passages. Showing it the notes (v2n) fixed chain-07 and broke twin-03, which-05 and three others.
- **More rules made the small model worse (v3).** A rule to "find the indirectly named ground first" did not stop chain-02 answering about the wrong stadium; it named the wrong stadium outright. The extra rules crowded out the partnership rule, and which-06 added 97 + 91 again.
- **gpt-4o-mini struggles to join two passages.** In tune's chain-02 and chain-07, both steps were in the loop's pool and the answer was still wrong or a refusal.
- **Test misses.** fame-05 (highest World Cup score): memory knew Guptill's 237\*, but the router sent it to search, and the answer took Maxwell's 201\* "highest in a chase" as the overall record. chain-14 (Rohit Sharma's birthplace): the loop wrote "born in Nagpur" from memory, said "So the answer is", and stopped before searching for it. Every route refused.

## What it gets right

- **Two-step questions.** Chains on test: 0.83 against one search's 0.25, because the second search looks for the ground or player the first one found.
- **Better than always looping, for less.** Test 0.94 against 0.91, about 25% cheaper. The loop sometimes over-thinks questions one search answers (which-06, pron-01 on tune).
- **No points lost to routing on f6a.** The few-shot router errs on the safe side: it sent too many questions to the loop and never one to too cheap a route, on tune.
- **Honest refusals.** Every no-answer question refused on tune and test.
- **Every step measured.** Each route alone, the loop's knobs, the router alone, then the system, first on the paper's BM25 and then on f6a, against always-X and a perfect router, all on the same chunks and ruler as #2 and #3.

## Ideas not built

- **A grounded stop for the loop**: stop only when the answer's names and numbers are in the passages (Phase 3's word check); otherwise search once more. Would have sent chain-14 to search for the birthplace, and would cut the 17 wasted searches.
- **A qualifier rule in the answer prompt**: a record counts only if its qualifier matches the question ("in a chase", "by a captain", "at this ground"). fame-05.
- **Single first, loop only if needed**: try one search; escalate if it refuses or the question names something indirectly. The perfect router needs the loop for 5 of 32 test questions, not 22. Could roughly halve the cost.
- **A stronger model only for the loop's answer step**, to join facts from two passages.
- **Speed**: run each search's rewrite and rerank calls in parallel, or cap non-chain questions at 2 searches. The loop takes 13 s.
- **A trained router**, as in the paper, once there are thousands of labelled questions.
- **Agentic RAG** with grounding rules, tested on this build's misses: fame-05 and chain-14, and tune's chain-02, chain-04 and chain-07.

## When I'd reach for it

When **questions differ in difficulty**, and the hard ones need **two steps**: "the ground that hosted …", "the player of the match in …". Build the cheap routes **well first**. A router saves money by sending questions to cheap routes, and if those routes are weak, the savings come out of the score. Keep the router **cautious**: an LLM router that leans towards searching loses no answers; one that trusts the model's memory loses many. Let the loop's notes **choose the next search, not the answer**: the notes are where memory errors live. If every question is easy, plain one-search RAG is enough. If memory is useless (private documents), the none route can go.

## Files

| File | Purpose |
|---|---|
| `adaptive/bridge.py` | Puts Fusion #3's `fusion/` and Contextual #2's `cricket/` on the import path; no module here may reuse their names |
| `adaptive/bar.py` | Phase 0: reproduces r4j and f6a on tune from the caches |
| `adaptive/golden_check.py` | Phase 1: checks the new questions and the route labels |
| `adaptive/llm_cache.py` | Every LLM call, cached with its original tokens and time |
| `adaptive/routes.py` | The three routes, the IRCoT loop and the sprint reader, BM25 or f6a search, answer prompts v2 / v3 / v2n |
| `adaptive/route_eval.py` | Phase 2: runs routes through the harness, grades them, writes the outcome labels |
| `adaptive/loop_knobs.py` | Phase 3: loop cap, note style, stops, notes from memory |
| `adaptive/router.py`, `router_eval.py` | Phase 4: the zero-shot, few-shot and self-check routers, scored against the labels |
| `adaptive/end_to_end.py` | Phase 5: the routed system on BM25 |
| `adaptive/stacked.py` | Phase 6: f6a under the routes, the refusal fallback, misroute cost |
| `adaptive/answer_tuning.py` | Phase 7: answer prompts and the 3-vote grader |
| `adaptive/test_run.py` | Phase 8: the frozen system on test, once |
| `adaptive/results/*.json` | Every phase's numbers, per question |
| `labels/route_labels_{tune,test}.jsonl` | Hand route labels |
| `labels/route_outcome_tune.jsonl`, `route_outcome_f6a_tune.jsonl` | Outcome labels: the cheapest route that answered right, on BM25 and on f6a |
