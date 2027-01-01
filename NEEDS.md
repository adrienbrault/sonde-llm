# Needs registry

Every sonde-llm finding names the need it protects. A need exists only because a real serving incident or a client setting requires it; recipe numbers belong in profiles, and a declaration is not a measurement. [needs.json](needs.json) is the machine-readable copy and the source of truth: a test keeps the two in step.

Needs are grouped by category below; gate, check and preflight summaries count their rows the same way (a row naming several needs counts under its first).

Layers: `preflight` reads the launcher and profile without touching the server; `discovery` and `live` probe the running listener; `replay` drives a growing multi-agent session; `cliff` loads the server to find performance cliffs and reads health telemetry; `behaviour` (opt-in, `--behaviour`) runs a probe at its concurrency and again one request at a time, its control; `bench` measures fixed work for the receipt; `identity` compares greedy output between two runs (`identity record` and `identity compare`); `boot` reads an engine's boot log offline (`boot-audit`).

| Category | Needs | What it covers |
| --- | --- | --- |
| [Agent capabilities](#agent-capabilities) | N01, N02, N03, N05, N06, N07, N08, N09, N11, N13, N18 | What a coding agent relies on in every turn: images, reasoning, effort and budgets, tool calls, the served window, growing sessions and the Messages API. |
| [Correctness](#correctness) | N12, N19, N20, N21, N22, N23 | Answers stay right at full speed, at depth and beside other requests. |
| [Interactivity](#interactivity) | N04, N15, N24 | Time to first token and stream continuity under agent traffic: cached prefixes come back fast, a cold prefill does not freeze running streams, and a declared KV tier survives a restart. |
| [Speed](#speed) | N14 | Aggregate decode holds when contexts grow. |
| [Hardware health](#hardware-health) | N16 | GPUs, VRAM, ECC, Xids, preemptions and host memory stay healthy under the load. |
| [Operations](#operations) | N10, N17 | The operator checks the listener actually serving and starts a new model from the settings that always win. |

## Agent capabilities

What a coding agent relies on in every turn: images, reasoning, effort and budgets, tool calls, the served window, growing sessions and the Messages API.

### N01 — The coding agent can read screenshots when the checkpoint and recipe provide vision.

Motivation: A vision checkpoint was served with --language-model-only and the client declared text-only input, so the agent could not read its own screenshots.

Checks: preflight: `vision-expectation`, `client-images`, `vision-served`, `fallback`; live: `image-read`; replay: `agent0.tool*`.

Profile fields: `vision`, `text_only_reason`, `fallback_patterns`.

### N02 — The whole resent conversation can retain the recipe-required number of screenshots.

Motivation: The fifth screenshot hit a per-prompt cap of 4: the cap counts every image in the resent history, not only the newest message.

Checks: preflight: `image-history-cap`; live: `image-history`, `image-ingest`; replay: `agent0.tool*`.

Profile fields: `min_images`, `replay_images`, `unflagged_image_limit`.

### N03 — The client receives cached prompt-token counts and streamed usage.

Motivation: The client dashboard showed 0% cache while the engine reported 93-95%: prompt-token details were not enabled.

Checks: preflight: `cached-token-usage`, `client-stream-usage`; live: `prefix-cache`, `stream-usage`.

Profile fields: `client.compat.supportsUsageInStreaming`.

### N05 — Every effort offered by the client reaches a supported template setting.

Motivation: reasoning_effort never reached the chat template: every effort rendered the same prompt.

Checks: preflight: `effort-template`, `client-effort-compat`, `chat-template`; live: `effort-and-reasoning`, `effort-fallback`.

Profile fields: `template_efforts`, `efforts`, `effort_aliases`, `effort_transport`, `effort_request`, `chat_template`.

### N06 — Client thinking and output budgets leave useful visible output without corruption.

Motivation: A thinking-token budget at temperature > 0 produced runs of '!!!!'; other turns ended on length inside reasoning because max_tokens or the budget was wrong.

Checks: preflight: `client-thinking-budget`; live: `thinking-budget`, `long-visible-answer`, `budget-value`, `budget-boundary`.

Profile fields: `thinking_budget`, `thinking_budget_field`, `max_tokens`, `long_max_tokens`.

### N07 — Reasoning stays in its separate response field and the answer stays visible.

Motivation: Reasoning leaked into visible content when the reasoning parser did not match the template.

Checks: preflight: `reasoning-parser`; live: `effort-and-reasoning`, `long-visible-answer`; replay: `agent*.turn*`, `agent0.tool*`.

Profile fields: `reasoning_parser`.

### N08 — Tool calls are structured OpenAI calls in both JSON and SSE, with usable history.

Motivation: A tool-parser/template mismatch left tool calls as unparsed text in the answer.

`tools-literal-tags` asks for a streamed `write_file` call whose content is `a </think> b <tool_call> c`: agents write code and documents that mention these delimiters. The call must come back structured, with the argument byte for byte and no delimiter in the visible answer. In November one recipe formed no call at all (its tool parser scanned the raw text for `<tool_call>`) and another stripped `</think>` from the argument (its reasoning parser ended thinking on the quoted characters).

`tools-repetitive-write` asks for a streamed `write_file` call containing 24 structured repetitive CSS rules ending with `/* END */`: catches mid-JSON aborts and verbatim repetition loops inside tool arguments.

Checks: preflight: `tool-call-parser`, `auto-tools`; live: `tools-json`, `tools-stream`, `tools-literal-tags`, `tools-repetitive-write`; replay: `agent0.tool*`.

Profile fields: `tool_parser`.

### N09 — Client context estimates and generations fit the served window, including deep sessions.

Motivation: The client's context window plus its prompt-estimate error exceeded the served max_model_len; long sessions failed only once they grew.

Checks: preflight: `context-margin`; replay: `deep-context`, `context-calibration`.

Profile fields: `client.contextWindow`, `context_window`, `context_margin`, `replay_context_tokens`.

### N11 — A client-shaped growing session survives tools, concurrent agents and cancellation within a finite gate.

Motivation: Real agent sessions combine multi-turn history, tool results, >100k context, cancellation and several concurrent agents; single-request probes passed while those sessions failed.

Checks: preflight: `agent-capacity`; replay: `agent*`, `agent-overlap`, `midstream-cancel`, `after-cancel`, `deep-context`, `session-metrics`, `recorded-*`.

Profile fields: `concurrency`, `replay_images`, `replay_context_tokens`, `replay_max_tokens`.

### N13 — Prior assistant reasoning sent back in history reaches the rendered prompt where the template keeps it, through the actual listener.

Motivation: An evaluation harness omitted prior assistant reasoning from resent history while measuring a published tool-calling score; clients, servers and gateways can strip the same field while replies still look fine.

**Status:** Rebuilt to close the four false-PASS paths of the earlier gating review (client-shaped requests, rendered-prompt proof, terminal-completion check, crashed probe = FAIL). Count-only evidence is WARN at best. Promotion to a hard gate awaits an independent review.

Checks: preflight: `tokenizer`; live: `reasoning-history`.

Profile fields: `reasoning_history`, `reasoning_history_reason`, `reasoning_history_field`, `reasoning_history_budget_s`, `client_request`, `tokenizer`, `reasoning_parser`.

### N18 — A server that also offers Anthropic's Messages API serves it as Claude Code uses it: streamed thinking blocks, tool_use blocks and prompt-cache reads in usage.

Motivation: Compatibility routes are often thinner than the OpenAI route they sit beside: reasoning arrives as text with its tags instead of a thinking block, tool calls as text instead of tool_use, and cache hits go unreported, so the agent misbehaves or shows no cache at all while the chat route checks clean.

The rows run only when the profile declares `anthropic` (route `anthropic.path`, default `/v1/messages`, with the `anthropic-version` header). Every request streams and the events are rebuilt into content blocks. `messages-thinking` asks with `thinking` enabled for a known answer: a non-empty thinking block, the exact answer in the text, and no reasoning tags in it (`anthropic.thinking: false` for a model without reasoning drops the thinking block requirement). `messages-tool-use` needs a `tool_use` block named `read_file` with an id, input `{"path": "README.md"}` and stop reason `tool_use`. `messages-cache-read` sends a cacheable system prompt of `anthropic.cache_tokens` twice and needs `usage.cache_read_input_tokens` above zero on the second.

Checks: live: `messages-thinking`, `messages-tool-use`, `messages-cache-read`.

Profile fields: `anthropic.path`, `anthropic.version`, `anthropic.thinking`, `anthropic.cache_tokens`.

## Correctness

Answers stay right at full speed, at depth and beside other requests.

### N12 — Fast decode still produces correct, nonrepetitive answers.

Motivation: A kernel defect produced garbage while speed probes scored fast.

The six known answers run in `gate --smoke` too, so a kernel, quantization or KV cache that corrupts decode fails on the first boot; each also rejects degenerate repetition: a span repeated back to back (three copies over at least eight words), four-word phrases seen four times or more covering half of the last 64 words (a loop with a counter, `Step 7: …`, of any unit length), or a short unit or punctuation mark run. A coherent answer that restates a phrase a few times among other words (a raw continuation that says "the capital of France is" four times in 64 tokens) is not a loop. `deep-needle` asks, over the cached prefix of N14's long prompt, for a four-digit code stated once a tenth of the way in: recall at depth fails when the cache or the long-context attention is corrupted, which short prompts never reach.

`gate --only <row>` replays one of these rows (or another row whose probe can repeat on its own: `image-read`, `image-history`, `tools-json`, `tools-stream`, `tools-literal-tags`, `long-visible-answer`; the image rows on a vision profile) through its own probe, N times with up to C in flight, so a row that failed once is judged on its pass rate, finish reasons and completion tokens against the effective `max_tokens` instead of on another whole gate; a request that gets no response fails its repeat and is counted. Rows whose repeats would change each other (`prefix-cache`, `image-ingest`: a repeat finds the earlier repeat's prefix or image cached) and multi-row probes are refused. `--max-tokens` replays at another budget and `--margin` asks the same requests for top logprobs and reports the first answer token's top-1 minus top-2 logprob (and the sampled token when it is not the top-1), or why it is unavailable; whether the server refuses the logprob fields is decided once, on one uncounted repeat of the row itself (its own requests, streaming, tools and images included) sent with them and, only on an HTTP 400/422, again without them, so a refusal never fails a counted repeat and a 400 inside a counted repeat stays the row's own. Its report (`sonde-llm/gate-row-replay/v1`, command `gate --only`) is never gate evidence.

`stop-sequence` sends one streamed raw completion whose obvious continuation runs into the stop sequence `STOP_HERE` (six identical lines, the seventh cut short), with `stop: ["STOP_HERE"]`: it must finish on `stop`, carry the text before the stop sequence, and nothing at or after it, not even its first characters. A model that runs on without ever writing the stop sequence is soft (WARN in auto mode, FAIL against a profile), not a leak. A speculative decoder can accept the stop sequence and the tokens after it in one step; an engine that checks for stops once per step, not per token, then sends them, and a harness that ends a turn on a marker acts on what leaked. It runs in `check`, `gate` and `gate --smoke`; a server without the raw completions route is SKIP in auto mode.

`sampling-sanity` probes three sampling regimes on one short creative prompt: two greedy (`temperature=0`) sends, three unseeded stochastic (`temperature=1.0`, `top_p=0.95`) sends, and two seeded (`temperature=1.0`, `top_p=0.95`, `seed=42`) sends. Any non-terminal finish, empty visible answer or degenerate repetition fails immediately (catching broken `T>0` sampling paths); three unseeded draws that all stay identical to greedy are soft (WARN in auto mode, FAIL against a profile); greedy or seeded non-repeatability warns unless `bench.determinism_advisory` explains it. It runs in `check` and full `gate` (left out of `gate --smoke`).

`identity record` sends six frozen greedy prompts one at a time and keeps each output's generated token IDs (vLLM's `return_token_ids`), else the sampled tokens of `logprobs`, else the text; `identity compare` diffs a candidate record against a baseline and names, per prompt, the first divergence: the index in the evidence both records carry and the two values there, with the text around it. A token list covers the whole output only when its length equals the output's `completion_tokens`; otherwise (a server whose logprobs cover the answer but not the reasoning, or a record without the count) the text is compared too, and the evidence reads `token_ids+text` or `logprobs+text`. A divergence or a missing prompt fails; identity proven on text alone, or partly on text, warns; records of another prompt set or token budget do not compare. `identity repeat` checks output against itself before a speed A/A: for each `bench.shapes` entry, c streams send what `measure` sends for that shape (its sampling included) on short frozen prompts for a few rounds, and each stream's later rounds are compared with its first as `compare` does. Output that repeats at every shape supports `measure --class identical`; a shape whose output forks, or that samples without a fixed seed, calls for `--class numerics` or `verdict --guard` (tokens per step then follows the text); a shape not measured leaves no advice. It is advice for the operator, not a finding.

`kl record` scores a frozen corpus (two items each of code, math and reasoning, JSON and tool syntax, prose) teacher-forced on `/v1/completions`: vLLM's `prompt_logprobs`, else `echo` with `logprobs`. At every corpus token it keeps the token, its logprob, and the top-k next tokens given everything before it. `kl compare` measures a candidate against a reference at the same positions: mean and p95 forward KL(P_ref ‖ P_cand) over the reference's top-k plus one bucket for the rest of each distribution (a reference token absent from the candidate's top-k gets at most the candidate's k-th probability), top-1 and top-5 agreement, the mean shift of each corpus token's logprob, and the five positions diverging most with the text before them. Identity stops comparing at the first fork; teacher forcing compares every position in the same context, so a quantization or kernel that shifts probabilities without flipping a greedy choice still shows. A breached `--max-kl` or `--min-top1` fails; positions with logprobs on one side only warn; records of another corpus or another tokenization do not compare. A server without prompt logprobs (a chat-only one), or whose prompt logprobs leave a token without its own logprob (no prompt token IDs, no `/tokenize`), is refused with that reason, never scored on something weaker; `identity` still compares its greedy output. `kl sample` writes a corpus the reference sampled itself (built-in prompts at context depths, or a `--prompts` manifest of chat messages, tools and request extras such as a thinking switch), hashed over each prompt as sent and its token IDs, and `kl record --corpus` scores its completion tokens the same way; `kl export` writes a reference and its corpus as one versioned bundle for scorers outside sonde-llm. `bench --kl-report [NAME=]PATH` attaches comparisons to the receipt under their names (one row each in the rendered numbers), refuses one that scored another image than `--image-digest`, and renders a comparison without thresholds as measured, not judged. Every command that reads a record or a report goes through one reader (plain or gzip, current or pre-rename schema), so `kl score` never refuses a reference `kl compare` accepts; an unknown schema or a corrupt archive does not compare. Each record names its producer (engine, execution path, checkpoint), and a comparison whose two sides ran on different engines or execution paths says the number mixes engine and quantization differences unless a same-harness control is given. `kl table` reads comparison reports across checkpoints, corpora and boots: it keeps every run, marks single runs, reads reference repeats as the noise floor, lists missing arms, and ranks two arms only when their runs and spreads separate them.

`numerics` (and `qualify --numerics-ref`) primes multiple concurrent long-context streams and compares autoregressive decode-path top-k next-token logprobs, top-1 agreement and first-fork positions against one or more baseline captures (`WITHIN_FLOOR` vs `SHIFT`).

Checks: live: `raw-paris`, `raw-apollo`, `raw-fib`, `chat-mult`, `chat-canberra`, `chat-reverse`, `stop-sequence`, `sampling-sanity`; replay: `deep-context`, `agent*.turn*`; cliff: `deep-needle`; bench: `determinism`; identity: `identity`; kl: `kl`; numerics: `numerics`.

Profile fields: `bench.reference_digest` (names its evidence, `token_ids:sha256:…` or `text:sha256:…`; a reference of another kind is not comparable and is reported, never passed), `bench.determinism_advisory` (the reason greedy output may differ on this engine, such as kernels that are not batch-invariant: bench's `determinism` row then reads WARN with that reason instead of FAIL when the repeat or the reference differs, and the receipt records the reason and stays publishable; identical output still passes, and the declaration proves nothing).

### N19 — A prefix-cache hit gives the same output as the cold prefill.

Motivation: A published serving-engine study found a one-token shift in a restored recurrent-state checkpoint that raised state error from 0.85 % to 57 % on cache hits while cold prefills stayed correct; only a gate comparing a hit with its cold prefill caught it.

N04's pair (`prefix-cache`) sends one nonce-unique document cold, then warm, at temperature 0, and asks for one of its records copied back, so the warm answer is decoded over the restored prefix. The `prefix-cache` row always reports the comparison in its detail and in `metrics.warm_vs_cold`: identical, or the first divergence with both values, on the evidence the pair returned, ranked and compared as `identity compare` does (token IDs, else logprob tokens, else text, with `+text` when the tokens cover part of the output), and the prompt's size in tokens and cache pages; N04's own three criteria do not depend on it. When both sends return completion logprobs, `metrics.warm_vs_cold` also carries `max_abs_delta_logprob` and `drift_positions` over the token positions they share (the token-equal prefix when both carry token IDs, else the shorter list), and the detail prints the largest gap: a restored state that is close but not exact shows here while the sampled tokens still match. `cache_identity_gate: true` adds the `prefix-cache-identity` row. It passes only when the hit is proven (warm `cached_tokens` at least 0.9 × `prompt_tokens`), both completions are terminal, and the two outputs are identical on token IDs that cover every generated token: ask for them in `cache_request` (`return_token_ids: true` where the server offers it). A divergence, text-only or partial evidence, or an unproven hit fails; when the pair times out, errors or panics, the row is still emitted, as a FAIL, never left out.

A correct engine can fork here: a quantized KV cache, or a warm request that recomputes only the tail in another chunk shape, can flip a near tie. Opt in only for a recipe whose pairs matched over repeated runs; the others keep the comparison in N04's detail. Declaring `cache_max_drift` (nats) opts the row in on its own and fails a larger gap, or a pair that returned no logprobs to measure: the threshold is enforced where its evidence is, never silently unused. Undeclared, the gap is reported only.

Checks: live: `prefix-cache-identity`.

Profile fields: `cache_identity_gate`, `cache_max_drift`, `cache_request`, `cache_records`.

### N20 — Long exact answers stay exact while other requests start and finish beside them.

Motivation: Two quantized builds of one model gave the same known answers one request at a time, yet beside other requests one broke long exact counts, in streams that moved between repeats with batch order (a near tie at the first answer token); the full-precision reference broke a stream too, so only a count measured beside its own control means anything.

`--behaviour` on `check` or `gate` opts into the behaviour layer, under its own cap (`behaviour.budget_s`, 300 s by default). `count-churn` sends `behaviour.count.streams` greedy counting streams at once (4 by default), each after filler of a different length and asked to count from 1 to `behaviour.count.numbers` (200), one number per line, while `behaviour.count.churn` workers (2) keep sending short requests that start and end around them. A stream is exact when every non-empty line is its own number and all of them are there; the detail names each failing stream's first wrong line. The control sends the same prompts one at a time without churn, and when both runs measured, the detail says whether a miss happens only under concurrency or at concurrency 1 too. The prompts are fixed, so a reference and a candidate count the same ones, and each run carries its own `cache_salt` once a check shows that the salt isolates: a prompt of a few cache blocks sent under a fresh salt, under another fresh salt (which must read none of it from the cache) and under the first again (which must read it, so the server reports cache hits at all). A salt that the server refuses or ignores is dropped, and one whose isolation the check cannot show (no cached tokens on the resend) is still sent; either way the detail says that the control may have read what the concurrent run cached (`metrics.cache_salt` is `refused`, `ignored` or `unverified` rather than `isolates`), and no miss is placed on concurrency or on concurrency 1. In auto mode any miss warns; a declared `behaviour.count.min_exact` fails either run that counts fewer streams exactly, and a profile without it reports a miss as WARN. Set it from the reference's own result: a reference model can miss a count too. `behaviour.request` adds fields to every behaviour chat request, such as turning reasoning off; it refuses the fields that move greedy decode off the argmax, end an answer early or ask for several choices (penalties, `logit_bias`, `stop`, `min_tokens`, `ignore_eos`, `n`).

Checks: behaviour: `count-churn`.

Profile fields: `behaviour.budget_s`, `behaviour.request`, `behaviour.count.streams`, `behaviour.count.numbers`, `behaviour.count.churn`, `behaviour.count.min_exact`.

### N21 — A follow-up that resends a turn's generated token IDs gives the same output from the prefix cache as from a cold prefill.

Motivation: An engine that checkpoints recurrent state at cache-block boundaries writes the blocks crossed during decode from the decode path, and only a later request whose prompt extends past them reads them. A build whose cached follow-ups differed from cold ones on several streams passed every one-request check, a prompt-only prefix pair included, because none of them resends generated tokens.

`two-turn-replay` (with `--behaviour`) sends `behaviour.two_turn.streams` conversations at once (4). Turn 1 is a greedy chat request with `return_token_ids`, not streamed, asked to count further than its cap (`turn1_tokens`, 1024) allows, so it ends inside its count; its token IDs must cover every generated token (`usage.completion_tokens`). The follow-up is turn 1's prompt IDs followed by its generated IDs, sent on `/v1/completions` as a token-ID prompt (a chat re-render need not reproduce the generated IDs, and a prompt that leaves them early never reads the blocks decode wrote), greedy, `turn2_tokens` long (32), with token IDs and `logprobs: 1`. Turn 1 and the cached follow-ups carry the run's own `cache_salt`, so a run never reads another run's blocks; every follow-up goes first from the cache, then cold with a fresh salt of its own. The prompts are fixed, and the control sends the same ones. The row reports three numbers apart: cache hits (`cached_tokens` of the cached sends against turn 1's length, how many read past turn 1's prompt into its output, and what the cold sends read), token equality (cached = cold per stream, by token ID, with the first divergence of each stream that differs), and logprob drift (the largest |Δ logprob| over the streams whose sends share a token position, over how many streams and positions; a stream whose sends part at their first token has none, and equality already reports it). A send without `cached_tokens` is read as 0 and said to be. The control repeats the whole probe one conversation at a time.

Missing evidence is never a pass: no token IDs, no `cached_tokens`, a cached send that does not read past turn 1's prompt (prefix caching off, or a cache block longer than turn 1's output: raise `turn1_tokens`), a cold send that read cached tokens (a server that ignores `cache_salt` has no cold baseline), follow-ups compared on anything weaker than token IDs, or a refused route or evidence field (a one-token request refused with the field and answered without it, never read from an error body, which may echo the request; any other refusal, such as a prompt over the window, fails the row). It is SKIP in auto mode, FAIL with a declared `min_equal` or `max_drift`, WARN otherwise. A difference on any stream warns; a declared `min_equal` fails either run with fewer equal streams, and a declared `max_drift` fails a larger drift on the streams that measured one, and counts a stream without logprobs or token IDs as missing evidence. Without it the drift is reported only.

Checks: behaviour: `two-turn-replay`.

Profile fields: `behaviour.two_turn.streams`, `behaviour.two_turn.turn1_tokens`, `behaviour.two_turn.turn2_tokens`, `behaviour.two_turn.min_equal`, `behaviour.two_turn.max_drift`.

### N22 — Decode emits the tokens the same server's prefill ranks first, with the logprobs prefill computes for them.

Motivation: A finite but wrong decode state, such as a recurrent state not replayed after rejected speculative tokens, shifts the next tokens' distribution without garbage or NaNs; prefill never takes that path, so scoring the generated tokens teacher-forced on the same server shows the drift that known answers and NaN canaries miss.

`decode-prefill` (with `--behaviour`) sends `behaviour.decode_prefill.requests` greedy chat generations at once (4, cycling through `identity`'s frozen prompts; the same fixed prompts in every run and every build, each run under its own `cache_salt` once the isolation check of N20 passes, and with N20's caveat and no disagreement placed on either run when it does not), up to `max_tokens` (128) each, not streamed, asking for token IDs, which must cover `usage.completion_tokens`, and each sampled token's logprob. Each prompt plus its generated IDs is then scored teacher-forced, one at a time, on `/v1/completions` with `prompt_logprobs: 1` under a fresh `cache_salt`, so prefill computes every position, read as `kl record` reads it. The row reports two numbers apart: argmax agreement (generated tokens that are the prefill's rank-1 token at their position, and how many requests have a disagreement) and logprob drift (mean and max |decode logprob − prefill logprob| of the same tokens). The control generates the same prompts one at a time. A correct engine is close, never exact (another reduction order, a quantized KV cache): without declared limits, agreement under 0.9 or a mean drift over 0.1 nats warns and the max drift is reported only; declared `min_agreement`, `max_mean_drift` and `max_drift` fail either run that misses them. Set them from a reference build's own run. No token IDs or IDs short of the generated tokens, no prompt logprobs, a refused route or evidence field, or decode logprobs missing or not one per generated token (a server that gives them for the answer only) is missing evidence: SKIP in auto mode, FAIL with a declared limit, WARN otherwise; any other refused request fails the row. Any declared limit, `min_agreement` included, requires decode logprobs: without them the row fails even when agreement was measured.

Checks: behaviour: `decode-prefill`.

Profile fields: `behaviour.decode_prefill.requests`, `behaviour.decode_prefill.max_tokens`, `behaviour.decode_prefill.min_agreement`, `behaviour.decode_prefill.max_mean_drift`, `behaviour.decode_prefill.max_drift`.

### N23 — Greedy output repeats one request at a time and stays the same beside other streams.

Motivation: A server answered greedy requests identically when they were sent one at a time, yet beside other streams its output changed from the first token (batch-variant kernels, a sampler that ignores temperature 0, state mixed between slots). `bench`'s `determinism` row sends its two requests in sequence and never sees it; only the same digest repeated alone and again under load names the difference.

`greedy-repeat` (with `--behaviour`) uses the prompt and request of `bench`'s `determinism` row, so the digest is the one a receipt records and `bench.reference_digest` names. The evidence field (`return_token_ids`, else text) is negotiated once, on the first send, and reused for every round and distractor. Run 1 is alone: `behaviour.repeat.rounds` sends in sequence. Run 2 is loaded: the same rounds, each sent beside `behaviour.repeat.streams − 1` other greedy streams of different fixed prompts, so the target decodes with other requests in flight. The row reports the runs apart: per run the distinct digests and how many rounds carry the run's first digest; whether the loaded first digest equals the alone one; the evidence used (`token_ids` or `text`); and the first divergence of a differing pair, named as `identity compare` names it. When `bench.reference_digest` is set, the detail says whether the alone digest equals it, on the same evidence kind only. A difference warns; a declared `behaviour.repeat.min_identical` fails either run that repeats fewer rounds than it; `bench.determinism_advisory` turns that failure into WARN with its reason, as it does for bench. Text-only evidence or a non-terminal completion is WARN at best: missing token IDs is never a pass. A fork in the alone run is reported as "not repeatable at concurrency 1" and is not blamed on load; only a run that repeats alone and not beside other streams places the change on concurrency. Both runs are always reported.

Checks: behaviour: `greedy-repeat`.

Profile fields: `behaviour.repeat.rounds`, `behaviour.repeat.streams`, `behaviour.repeat.min_identical`.

## Interactivity

Time to first token and stream continuity under agent traffic: cached prefixes come back fast and a cold prefill does not freeze running streams.

### N04 — Repeated agent prefixes actually reuse the cache and give materially lower TTFT.

Motivation: Agents resend a growing history on every turn; a wrapper that fell back to serving without prefix caching still reported SERVING.

At depth: once N14's long stream has ended, `deep-prefix-reuse` sends its prompt again for one token; the warm TTFT must stay within `cliff.deep_warm_ttft_ratio` (default 0.5) of N14's cold prefill, which catches a long prefix that was not kept or not restored, and under `cliff.deep_warm_ttft_max_s` when set. Usage's cached tokens are reported beside it.

The live pair's answer is one record copied from the document; its row also compares the warm output with the cold one, as detail only unless the profile opts into N19. A proven hit whose TTFT is not under `cache_ttft_ratio` × cold is sent once more and timed on that second hit: an engine can compile its cached-prefill kernels on the first prefix hit after boot (a Triton JIT of about a second, then a tenth of that). The detail and `metrics.warm_again` keep the first hit's TTFT; a second hit that is no faster still fails.

`prefix-append` sends a nonce-unique document cold for one token, then the same document plus one short new user turn for one token. The row reports the appended turn's TTFT against the cold prefill's, its `cached_tokens` against the document's prompt tokens, and the tokens the new turn appended. A hit is proven only when `cached_tokens` reaches at least 0.9 × the prefix; unproven or unreported, the row is SKIP in discovery mode and FAIL against a profile, and no TTFT ratio is claimed. A proven hit slower than `cache_append_ttft_ratio` × cold (default `cache_ttft_ratio`) warns in discovery mode and fails against a profile; a first hit that is not faster is timed once more, as the pair is, and `metrics.append_again` keeps that second hit.

`session-metrics` classifies every completed follow-up turn of an agent (each record after that agent's first) by its `cached_tokens` against the previous turn's prompt size: `full` when the read reaches 0.9 × that size, `partial` when it reads some but less, `miss` when it reads none, and `unreported` when either count is missing. The counts are in the detail and the per-turn list in `metrics.turns`. Status is unchanged without a declared floor, so a correct server that misses or evicts a few turns is reported, not failed; `replay_cache_full_floor` (a fraction in (0,1]) fails a lower share of `full` follow-ups, with `unreported` turns counted as not full.

Checks: preflight: `prefix-caching`, `fallback`; live: `prefix-cache`, `prefix-append`; replay: `session-metrics`; cliff: `telemetry`, `deep-prefix-reuse`.

Profile fields: `cache_ttft_ratio`, `cache_append_ttft_ratio`, `replay_cache_full_floor`, `cache_records`, `cache_request` (the pair's request fields; it may ask for token IDs), `cache_identity_gate` (N19), `fallback_patterns`, `telemetry.cache_hit_floor`, `cliff.deep_warm_ttft_ratio`, `cliff.deep_warm_ttft_max_s`.

### N24 — A KV tier a recipe declares persistent keeps cached prefixes across a server restart.

Motivation: An operator restarted a server believing its KV tier persisted, but the first post-restart send recomputed every prefix: the tier was volatile, or the restart did not mount it. Steady-state cache-hit metrics look healthy because the tier is only exercised at startup.

A KV tier a recipe declares persistent (`kv_tier.persist: true`) is probed around a restart the operator performs. `check --tier-seed FILE` sends four nonce-unique prefixes cold and once more, proves each resend is a hit, and writes their digests, prompts, prompt sizes, cold TTFTs and the server's `process_start_time_seconds`. After the restart, `check --tier-verify FILE` resends each once for one token and passes only when the start time changed and every prefix read at least 0.9 × its prompt from the cache on that first send. A prefix the tier did not keep fails under `kv_tier.persist` and warns without it; the same start time, or none on either side, warns "restart not shown", never a pass; no `cached_tokens` is SKIP in discovery mode and FAIL under the declaration. Each kept prefix's first-send TTFT is reported against the seed's cold prefill. The seed file is private local input: a wrong-schema or edited file is refused with exit 2.

Checks: live: `tier-persist`.

Profile fields: `kv_tier.persist`.

### N15 — A cold prefill arriving during active decode does not stall the running streams.

Motivation: Prefill/decode overlap cost about a quarter of decode throughput and froze streams while a long cold prompt was processed.

`mixed-prefill` bounds the gaps of (concurrency − 1) streams during a cold prefill: a frozen stream fails. `prefill-contention` measures how much one stream slows: its pace inside another request's cold deep prefill (`cliff.contention_prefill_tokens`, 60K by default) over its own pace just before, in tokens when every frame carries usage, else in engine steps. Engines that run a long prefill chunk inside each decode step measured 0.19–0.32× with a single-agent client in November; fair prefill scheduling keeps it near 1. A declared `cliff.prefill_contention_min` fails a lower ratio; without one, a ratio under 0.5 warns, so an owner states the floor the engine meets. `gate --smoke` leaves this row out.

Checks: cliff: `mixed-prefill`, `prefill-contention`.

Profile fields: `concurrency`, `cliff.prefill_tokens`, `cliff.itl_p99_max_ms`, `cliff.stall_s`, `cliff.contention_prefill_tokens`, `cliff.prefill_contention_min`.

## Speed

Aggregate decode holds when contexts grow.

### N14 — Aggregate decode does not collapse when one long-context stream joins short concurrent streams.

Motivation: Aggregate decode fell from about 400 to 85 tok/s once one stream passed the captured graph bucket and the engine fell back to eager execution for the whole batch.

Both phases are measured over the window in which all their streams decode together, and every short stream carries `bench.length_field` at its own length. On a fast engine a `cliff.decode_tokens` answer can end before the last of the c streams has finished its prefill: when the baseline's streams decode together for less than half their decode time, the baseline runs once more with answers eight times longer, the short streams that join the long one get that length too, and the detail says so. Overlap still under half after that is WARN, never a ratio.

Checks: cliff: `long-concurrency`.

Profile fields: `concurrency`, `cliff.long_tokens`, `cliff.long_fraction`, `cliff.min_ratio`, `cliff.short_tokens`, `cliff.decode_tokens`.

## Hardware health

GPUs, VRAM, ECC, Xids, preemptions and host memory stay healthy under the load.

### N16 — Server and GPU health invariants hold across the probes: no preemptions, prefix reuse above its floor, VRAM headroom, no ECC errors or Xids.

Motivation: Throughput regressions traced to KV preemption and to GPUs stuck after an Xid were invisible in request-level results.

VRAM is read during the load, not only after it: with `telemetry.nvidia_smi`, a task of its own samples nvidia-smi about once a second from N14's cold long prefill until the deep prefix reuse ends (a slow command only yields fewer samples), and each GPU's lowest free memory over the samples must stay at or above `telemetry.min_free_mib`, besides the reading after the cliff. No usable sample is WARN, never a PASS on the reading after alone.

Any uncorrected volatile ECC error on a board fails `gpu-health`; a board that reports no ECC (most consumer cards) is named in the detail, never counted as clean. With `telemetry.host_memory`, `host-memory` reads the host's /proc/meminfo and /proc/vmstat `pswpin` (through `telemetry.command_prefix`) before and after the cliff: RAM still available after it below `telemetry.min_host_available_mib` fails, active swap-in thrashing (`pswpin` delta >= 1024 pages, or any swap-in alongside swap growth above `telemetry.swap_warn_mib`) warns, and swap taken during it above `telemetry.swap_warn_mib` (default 64 MiB; `0` warns on any growth) warns — except that under the default allowance, idle cold-page swap-out up to 512 MiB with zero swap-ins (`pswpin_delta == 0`) and ample free RAM (`>= max(4 GiB, 2× min_host_available_mib)`) passes while recording the exact MiB. Growth at or under the allowance passes and the detail records the MiB.

`boot-audit` flags what a boot log shows of the same health: an out-of-memory event (even one an autotuner recovered from), host memory that could not be pinned, KV memory lost to layer padding, and, against a baseline boot, a smaller KV pool.

Checks: cliff: `telemetry`, `gpu-health`, `host-memory`; boot: `pinned-memory`, `oom`, `kv-padding`, `kv-pool-shrank`.

Profile fields: `telemetry.metrics_url`, `telemetry.metrics_model`, `telemetry.max_preemptions`, `telemetry.cache_hit_floor`, `telemetry.nvidia_smi`, `telemetry.min_free_mib`, `telemetry.xid_check`, `telemetry.host_memory`, `telemetry.min_host_available_mib`, `telemetry.swap_warn_mib`.

## Operations

The operator checks the listener actually serving and starts a new model from the settings that always win.

### N10 — The operator checks the actual listener and can see when serving configuration is unknown.

Motivation: A dashboard watched the wrong port; wrapper scripts delegated to launchers that were not inspected, so their effective argv could not be certified.

`boot-audit` reads the listener's own boot log: an ERROR line or traceback, no line saying the server is ready, a log it recognises nothing in, a log that spans several boots (the last one is audited and the span is named), environment variables the engine does not know, and, against a baseline boot, weights, engine init or time to ready grown past the thresholds (25 % and 5 s by default). A log from a wrapper (`docker compose logs`' service prefix, journald's date and host) is read through its prefix.

Checks: preflight: `serving-port`, `dashboard-port`, `launcher-boundary`, `unresolved-arguments`, `fixture.*`; discovery: `models`; boot: `error`, `not-ready`, `nothing-recognised`, `multiple-boots`, `unknown-env`, `phase-regression`.

Profile fields: `server_port`, `dashboard_port`, `env`, `delegated_env`, `launcher_commands`, `sourced_files`, `fixtures`.

### N17 — A new model's first boot already has the serving settings that always win, or the profile states why one is off.

Motivation: Every new model bring-up rediscovered the same settings over several boots: a compile cache shared across images loaded a stale ahead-of-time artifact and the server died at warmup on every boot for weeks; a Triton cache outside the mounted cache recompiled every kernel at each boot (195 s to ready instead of 38 s); a CUDA graph capture cap below the decode batch left mixed steps uncaptured (c8 time per output token 10.1 to 18.6 ms); custom all-reduce turned off on a two-GPU PCIe host fell back to NCCL rings.

The rows read the launcher before Boot #1. vLLM: an 8-bit or narrower `--kv-cache-dtype`, an explicit `--async-scheduling`, chunked prefill not turned off, custom all-reduce kept under tensor parallelism (the detail names the profile's `interconnect`), CUDA graphs on (no `--enforce-eager`, `cudagraph_mode` NONE or optimization level 0) with any capture cap at or above `--max-num-seqs` × (1 + `num_speculative_tokens`), and, for a `docker run`, the compile cache root bind-mounted from a host path keyed by the image (12 hex characters of its digest, or its tag other than `latest`) and `TRITON_CACHE_DIR` inside a mount. TabbyAPI: a `cache_mode` of 8 bits or fewer, and `tensor_parallel: true` when `gpu_split` spans more than one GPU. Both: a reasoning model's profile declares `reasoning_history`, so N13 enforces it. A missed setting is WARN, a disabled or undersized CUDA graph FAIL; `day0_accept` turns a deliberate deviation into PASS with its reason echoed, and an acceptance the launcher no longer needs says it passes without it. Delegated launchers have none of these rows.

After a boot, `boot-audit` shows whether the settings held: graphs compiled rather than loaded from the compile cache (a warning when the baseline boot loaded them), recompilations, Triton cache misses, eager decode, a fast all-reduce path turned off, and, against a baseline, compile, warmup, autotune or CUDA graph capture grown past the thresholds.

Checks: preflight: `day0-kv-dtype`, `day0-async-scheduling`, `day0-chunked-prefill`, `day0-allreduce`, `day0-cuda-graphs`, `day0-compile-cache`, `day0-triton-cache`, `day0-reasoning-history`, `day0-tensor-parallel`; boot: `compile-cold`, `recompile`, `triton-cache-miss`, `eager`, `allreduce-fallback`, `phase-regression`.

Profile fields: `interconnect`, `day0_accept`, `reasoning_history`.

Scope: preflight proves only the inspected configuration subset; live proves the exercised API behaviour; replay proves the bounded synthetic (and optional recorded) requests; cliff and telemetry prove behaviour under the configured load on this run. Nothing here ranks engines or tunes GPUs.
