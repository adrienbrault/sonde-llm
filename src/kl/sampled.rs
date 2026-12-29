//! On-policy / long-context KL corpus sampling (`sonde-llm kl sample`) and loading (`kl record --corpus`).
//!
//! Short frozen corpora (< 2K tokens) measure weight quantization well, but never exercise KV-cache quantization or
//! sparse-attention / indexer top-K selection at depth, nor chat templates, tool schemas and thinking switches.
//! `sample` builds deterministic code and prose prompts at configured token depths (e.g. 16K, 64K), or renders the
//! entries of a prompt manifest (`--prompts`: chat messages, OpenAI tools, request extras such as
//! `chat_template_kwargs`), samples completions from a reference server (BF16 weights or BF16 KV), and saves the exact
//! `prompt_token_ids` and `completion_token_ids` under a canonical `corpus_sha256` that also covers each prompt as
//! sent. `kl record --corpus` then teacher-forces only the completion positions on any candidate server so `kl
//! compare` breaks down KL, p95, and top-1 agreement per category.

use std::path::{Path, PathBuf};

use futures_util::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::check::Ctx;
use crate::http::ApiError;
use crate::session::Tier;

/// What `kl sample` writes: the hash covers each item's prompt as sent ([`prompt_sha256`]) and its token IDs.
pub const SAMPLED_CORPUS_SCHEMA: &str = "sonde-llm/kl-corpus/v2";
/// Corpora written before v2 (and by external tools under their own schema strings): the hash covers token IDs only.
pub const SAMPLED_CORPUS_SCHEMA_V1: &str = "sonde-llm/kl-corpus/v1";
/// `kl sample --prompts`: the chat prompts to sample, before any token exists.
pub const PROMPTS_SCHEMA: &str = "sonde-llm/kl-prompts/v1";
/// Request fields `kl sample` sets itself, and their aliases (`max_completion_tokens` wins over `max_tokens` on
/// vLLM; `n` would sample choices the corpus never keeps); an entry's `extra_body` may not set them.
pub const RESERVED: [&str; 11] = [
    "model",
    "messages",
    "tools",
    "max_tokens",
    "max_completion_tokens",
    "n",
    "seed",
    "stream",
    "return_token_ids",
    "add_generation_prompt",
    "prompt",
];
/// The first item's seed; each next item takes the next one, in plan order.
const FIRST_SEED: u64 = 2000;

const CODE_TASK: &str = "Above is an excerpt of a code base. Walk through how its main components fit together, naming \
    the functions and the data that flows between them, in the order a reader should study them.";

const PROSE_TASK: &str = "Above is an excerpt of an operations notebook. List its key decisions in order, each with \
    the reason given for it and the evidence cited, quoting the numbers.";

const SHORT_CODE_PROMPTS: &[&str] = &[
    "Write a Rust function that merges overlapping intervals and explain its time and space complexity.",
    "Implement an LRU cache in Python with O(1) get and put without using OrderedDict, and show a brief test.",
    "Write a SQL query returning, for each customer, their three most recent orders from customers(id, name) and orders(id, customer_id, created_at, total).",
    "Explain why mutating a list while iterating over it by index raises IndexError and show two clean fixes.",
];

const SHORT_PROSE_PROMPTS: &[&str] = &[
    "What are the main trade-offs between PostgreSQL and SQLite for a small single-node web service?",
    "Summarize the causes and consequences of the 1973 oil crisis in three concise paragraphs.",
    "Explain to a curious teenager why the sky is blue during the day and orange-red at sunset.",
    "Outline a practical two-week plan to finish a stalled technical writing project.",
];

fn thinking_extra(enable: bool) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("chat_template_kwargs".into(), json!({"enable_thinking": enable}));
    m
}

/// Deterministic ~18K-char (~5K-token) multi-module synthetic Rust codebase with a subtle compaction bug for
/// `builtin_suite` long-context chat sampling.
fn suite_long_rust_codebase() -> String {
    let mut out = String::with_capacity(20_000);
    out.push_str(
        "// ===== src/ledger/types.rs =====\n\
         use std::collections::{BTreeMap, HashMap};\n\n\
         pub type AccountId = u64;\n\
         pub type Seq = u64;\n\n\
         #[derive(Debug, Clone, Copy, PartialEq, Eq)]\n\
         pub enum Currency { Eur, Usd, Gbp }\n\n\
         #[derive(Debug, Clone)]\n\
         pub struct Entry {\n\
             pub seq: Seq,\n\
             pub key: String,\n\
             pub debit: AccountId,\n\
             pub credit: AccountId,\n\
             pub amount: i64,\n\
             pub currency: Currency,\n\
         }\n\n",
    );
    let services = [
        ("ingest", "validate_amount", "batch_limit"),
        ("clearing", "settle_window", "cutoff_ms"),
        ("escrow", "hold_reserve", "expiry_s"),
        ("payout", "dispatch_wire", "retry_cap"),
        ("ledger_idx", "rollup_bucket", "granularity_s"),
        ("audit", "verify_digest", "window_size"),
        ("quota", "charge_tenant", "burst_slots"),
        ("webhook", "enqueue_event", "backoff_ms"),
        ("reconcile", "compare_batch", "tolerance"),
        ("archive", "seal_segment", "max_frames"),
        ("metrics", "record_latency", "bucket_count"),
        ("router", "pick_partition", "shard_mask"),
        ("policy", "check_limits", "daily_cap"),
        ("notify", "emit_receipt", "template_ver"),
        ("gateway", "decode_frame", "max_bytes"),
        ("health", "probe_store", "timeout_ms"),
    ];
    for (idx, (name, func, param)) in services.iter().enumerate() {
        let cap = 128 + idx * 64;
        let floor = 8 + idx * 3;
        out.push_str(&format!(
            "// ===== src/services/{name}.rs =====\n\
             #[derive(Debug, Clone)]\n\
             pub struct {name}_Config {{\n\
                 pub {param}: usize,\n\
                 pub soft_limit: usize,\n\
                 pub enabled: bool,\n\
             }}\n\n\
             #[derive(Debug, Default)]\n\
             pub struct {name}_State {{\n\
                 pub processed: u64,\n\
                 pub rejected: u64,\n\
                 pub high_water: usize,\n\
                 pub pending: Vec<u64>,\n\
             }}\n\n\
             pub fn {func}(cfg: &{name}_Config, st: &mut {name}_State, batch: &[u64]) -> Result<usize, &'static str> {{\n\
                 if !cfg.enabled {{\n\
                     return Err(\"{name} disabled\");\n\
                 }}\n\
                 if batch.len() > cfg.{param}.max({cap}) {{\n\
                     st.rejected += batch.len() as u64;\n\
                     return Err(\"{name} batch exceeds cap\");\n\
                 }}\n\
                 let mut accepted = 0usize;\n\
                 for &item in batch {{\n\
                     if st.pending.len() >= cfg.soft_limit.max({floor}) {{\n\
                         st.rejected += 1;\n\
                         continue;\n\
                     }}\n\
                     st.pending.push(item);\n\
                     accepted += 1;\n\
                 }}\n\
                 st.processed += accepted as u64;\n\
                 st.high_water = st.high_water.max(st.pending.len());\n\
                 Ok(accepted)\n\
             }}\n\n"
        ));
    }
    out.push_str(
        "// ===== src/ledger/recovery.rs =====\n\
         pub struct WalFrame { pub seq: Seq, pub entry: Entry }\n\
         pub struct Snapshot { pub at_seq: Seq, pub balances: BTreeMap<AccountId, i64> }\n\n\
         pub fn compact_wal(frames: &mut Vec<WalFrame>, snap_seq: Seq) {\n\
             // BUG: uses `>=` instead of `>` after saving snap_seq, or drops `seq == snap_seq + 1`?\n\
             frames.retain(|f| f.seq > snap_seq + 1);\n\
         }\n\n\
         pub fn recover(snap: &Snapshot, frames: &[WalFrame]) -> Result<BTreeMap<AccountId, i64>, String> {\n\
             let mut balances = snap.balances.clone();\n\
             let mut expected = snap.at_seq + 1;\n\
             for f in frames {\n\
                 if f.seq <= snap.at_seq { continue; }\n\
                 if f.seq != expected {\n\
                     return Err(format!(\"gap in WAL: expected seq {expected}, got {}\", f.seq));\n\
                 }\n\
                 *balances.entry(f.entry.debit).or_default() -= f.entry.amount;\n\
                 *balances.entry(f.entry.credit).or_default() += f.entry.amount;\n\
                 expected += 1;\n\
             }\n\
             Ok(balances)\n\
         }\n",
    );
    out
}

/// Deterministic ~18K-char (~5K-token) multi-module synthetic Python service codebase with concrete cross-module bugs
/// for `builtin_suite` long-context chat sampling.
fn suite_long_python_service() -> String {
    let mut out = String::with_capacity(20_000);
    out.push_str(
        "# ===== service/webhook_models.py =====\n\
         from dataclasses import dataclass, field\n\
         from datetime import datetime, timezone\n\
         import hashlib\n\
         import hmac\n\n\
         @dataclass\n\
         class DeliveryJob:\n\
             job_id: str\n\
             endpoint_url: str\n\
             payload: bytes\n\
             secret: bytes\n\
             attempts: int = 0\n\
             max_attempts: int = 5\n\
             next_run_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))\n\n",
    );
    let handlers = [
        ("order_created", "orders", 200, 30),
        ("order_cancelled", "orders", 200, 15),
        ("payment_authorized", "payments", 202, 45),
        ("payment_captured", "payments", 200, 60),
        ("payment_failed", "payments", 200, 20),
        ("refund_requested", "refunds", 202, 40),
        ("refund_settled", "refunds", 200, 35),
        ("shipment_packed", "fulfillment", 200, 25),
        ("shipment_dispatched", "fulfillment", 200, 50),
        ("shipment_delivered", "fulfillment", 200, 55),
        ("invoice_issued", "billing", 201, 45),
        ("invoice_overdue", "billing", 200, 10),
        ("subscription_renewed", "billing", 200, 30),
        ("subscription_paused", "billing", 200, 20),
        ("customer_verified", "identity", 200, 15),
        ("dispute_opened", "risk", 202, 60),
        ("dispute_closed", "risk", 200, 40),
        ("inventory_low", "warehouse", 200, 25),
    ];
    for (idx, (ev, topic, status, ttl)) in handlers.iter().enumerate() {
        let max_kb = 16 + (idx % 6) * 8;
        out.push_str(&format!(
            "# ===== service/handlers/{ev}.py =====\n\
             def build_{ev}_envelope(event_id: str, tenant_id: str, body: dict) -> dict:\n\
                 \"\"\"Normalize `{ev}` event for topic `{topic}` with {ttl}s freshness budget.\"\"\"\n\
                 if not event_id or not tenant_id:\n\
                     raise ValueError(\"event_id and tenant_id are required\")\n\
                 serialized_hint = len(str(body))\n\
                 if serialized_hint > {max_kb} * 1024:\n\
                     raise ValueError(f\"payload exceeds {max_kb} KiB budget for {ev}\")\n\
                 return {{\n\
                     \"event\": \"{ev}\",\n\
                     \"topic\": \"{topic}\",\n\
                     \"expected_status\": {status},\n\
                     \"ttl_seconds\": {ttl},\n\
                     \"event_id\": event_id,\n\
                     \"tenant_id\": tenant_id,\n\
                     \"data\": body,\n\
                 }}\n\n"
        ));
    }
    out.push_str(
        "# ===== service/signer.py =====\n\
         def sign_payload(secret: bytes, timestamp_s: int, payload: bytes) -> str:\n\
             msg = f\"{timestamp_s}.\".encode(\"utf-8\") + payload\n\
             return hmac.new(secret, msg, hashlib.sha256).hexdigest()\n\n\
         def verify_signature(secret: bytes, timestamp_s: int, payload: bytes, header_sig: str, now_s: int) -> bool:\n\
             if abs(now_s - timestamp_s) > 300:\n\
                 return False\n\
             expected = sign_payload(secret, timestamp_s, payload)\n\
             return expected == header_sig\n\n\
         # ===== service/scheduler.py =====\n\
         def compute_backoff_seconds(attempts: int, base_s: float = 2.0, cap_s: float = 300.0) -> float:\n\
             return min(cap_s, base_s * (2 ** max(0, attempts)))\n\n\
         def mark_failure(job: DeliveryJob, now: datetime) -> bool:\n\
             \"\"\"Returns True if the job should be moved to the dead-letter queue.\"\"\"\n\
             job.attempts += 1\n\
             if job.attempts > job.max_attempts:\n\
                 return True\n\
             delay = compute_backoff_seconds(job.attempts)\n\
             job.next_run_at = datetime.fromtimestamp(now.timestamp() + delay)\n\
             return False\n",
    );
    out
}

/// Built-in 14-item chat-templated `sampled/v2` prompt suite for `kl sample` (default when `--prompts`, `--depths`,
/// `--code`, and `--prose` are omitted).
///
/// Covers 7 domains (`code`, `code-think`, `code-long`, `math-think`, `tools`, `structured`, `prose`) through the
/// server's real chat template (avoiding missing-BOS artifacts on raw `/v1/completions` prompts and scoring only
/// completion tokens). `thinking`:
/// - `None`: mixed (thinking ON for `code-think`/`math-think`, OFF for `code`/`code-long`/`tools`/`structured`/`prose`)
/// - `Some(false)`: thinking OFF for all 14 items (`--no-thinking`)
/// - `Some(true)`: thinking ON for all 14 items (`--thinking`)
pub fn builtin_suite(thinking: Option<bool>) -> Vec<PromptEntry> {
    let think_for = |default_on: bool| thinking.unwrap_or(default_on);
    let user = |content: String| json!([{"role": "user", "content": content}]);
    let entry = |id: &str, category: &str, default_think: bool, messages: Value, tools: Option<Value>| PromptEntry {
        id: id.into(),
        category: category.into(),
        messages,
        tools,
        extra_body: Some(thinking_extra(think_for(default_think))),
        max_tokens: None,
        text_tier: None,
    };

    let code_tools = json!([
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a line range from a source file in the repository.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"}
                    },
                    "required": ["path", "start_line", "end_line"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "grep",
                "description": "Search repository files with a regular expression.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "path": {"type": "string"}
                    },
                    "required": ["pattern"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "run_tests",
                "description": "Execute a targeted unit test filter.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filter": {"type": "string"}
                    },
                    "required": ["filter"]
                }
            }
        }
    ]);

    let support_tools = json!([
        {
            "type": "function",
            "function": {
                "name": "get_order",
                "description": "Fetch order metadata and fulfillment status by order ID.",
                "parameters": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "issue_refund",
                "description": "Refund a specific amount in minor currency units for a cancelled or damaged order.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "amount_cents": {"type": "integer"},
                        "reason": {"type": "string"}
                    },
                    "required": ["order_id", "amount_cents", "reason"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "send_email",
                "description": "Send a confirmation message to the customer.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "to": {"type": "string"},
                        "subject": {"type": "string"},
                        "body": {"type": "string"}
                    },
                    "required": ["to", "subject", "body"]
                }
            }
        }
    ]);

    vec![
        entry(
            "code-0",
            "code",
            false,
            user(
                "Write a Rust function `merge_intervals(intervals: &[(i64, i64)]) -> Vec<(i64, i64)>` that merges \
                 all overlapping or touching closed intervals `[start, end]`, handling empty and unsorted inputs. \
                 Include two concise unit tests and state the time and space complexity."
                    .into(),
            ),
            None,
        ),
        entry(
            "code-1",
            "code",
            false,
            user(
                "Implement a thread-safe `TokenBucket` rate limiter in Python using `threading.Lock` and \
                 `time.monotonic()`. Support `capacity`, `refill_per_sec`, and `try_acquire(tokens: float = 1.0) -> bool` \
                 with burst clamping, plus a short test verifying refill and rejection."
                    .into(),
            ),
            None,
        ),
        entry(
            "code-think-0",
            "code-think",
            true,
            user(
                "Consider two worker threads transferring funds between two accounts locked individually:\n\
                 Thread A calls `transfer(acc_1, acc_2, 50)` locking `from` then `to`.\n\
                 Thread B calls `transfer(acc_2, acc_1, 30)` locking `from` then `to`.\n\
                 1. Show the minimal interleaving that deadlocks.\n\
                 2. Explain what breaks if `transfer(acc_1, acc_1, 10)` is called with a non-reentrant mutex.\n\
                 3. Write a clean Rust fix using canonical lock ordering and handle self-transfers."
                    .into(),
            ),
            None,
        ),
        entry(
            "code-think-1",
            "code-think",
            true,
            user(
                "A PostgreSQL table `jobs(id BIGINT PRIMARY KEY, tenant_id INT NOT NULL, status TEXT NOT NULL, \
                 created_at TIMESTAMPTZ NOT NULL)` has 40M rows, of which 99.5% have `status = 'done'` and 0.5% have \
                 `status = 'queued'`. Workers poll:\n\
                 `SELECT id FROM jobs WHERE tenant_id = $1 AND status = 'queued' ORDER BY created_at ASC LIMIT 20;`\n\
                 Compare a full B-tree index on `(tenant_id, created_at)` against a partial index on \
                 `(tenant_id, created_at) WHERE status = 'queued'` in terms of index size, write overhead, and query \
                 plan, and provide the zero-downtime migration SQL."
                    .into(),
            ),
            None,
        ),
        entry(
            "code-long-0",
            "code-long",
            false,
            user(format!(
                "{}\n\n===== end of codebase =====\n\n\
                 Review the codebase above. First summarize how `Entry`, `WalFrame`, `Snapshot`, and the service \
                 modules interact. Then identify the concrete bug in `src/ledger/recovery.rs`, trace the exact \
                 sequence numbers that fail during recovery after `compact_wal`, and write the corrected function.",
                suite_long_rust_codebase()
            )),
            None,
        ),
        entry(
            "code-long-1",
            "code-long",
            false,
            user(format!(
                "{}\n\n===== end of codebase =====\n\n\
                 Audit `service/signer.py` and `service/scheduler.py` in the Python service above. Identify at least \
                 three distinct correctness or security bugs (timing side-channel, timezone-naive timestamp, and \
                 off-by-one retry limit), explain their production impact, and provide fixed implementations.",
                suite_long_python_service()
            )),
            None,
        ),
        entry(
            "math-think-0",
            "math-think",
            true,
            user(
                "A fair 6-sided die is rolled repeatedly until every face in `{1, 2, 3, 4}` has appeared at least once \
                 (faces 5 and 6 are ignored when checking completion). Find the exact expected number of rolls as a \
                 reduced fraction, and double-check your derivation by writing out the recurrence for the number of \
                 remaining target faces."
                    .into(),
            ),
            None,
        ),
        entry(
            "math-think-1",
            "math-think",
            true,
            user(
                "Let `u = [1, 2, -1, 1]^T` and `v = [2, -1, 1, 3]^T`, and define `A = I_4 + u v^T`.\n\
                 1. Find all four eigenvalues of `A` with their algebraic multiplicities.\n\
                 2. Compute `det(A)` using both the eigenvalues and the matrix determinant lemma.\n\
                 3. Write `A^{-1}` explicitly using the Sherman-Morrison formula and verify `A * A^{-1} = I_4` on \
                 the first column."
                    .into(),
            ),
            None,
        ),
        entry(
            "tools-0",
            "tools",
            false,
            json!([
                {"role": "system", "content": "You are a concise coding assistant. Call the appropriate tool before answering."},
                {"role": "user", "content": "The test `parse_header_rejects_crlf` is failing around line 140 of `src/parser.rs`. Inspect lines 120 to 170 of that file first."}
            ]),
            Some(code_tools),
        ),
        entry(
            "tools-1",
            "tools",
            false,
            json!([
                {"role": "system", "content": "You are an order-operations assistant. Use tools accurately and never invent IDs or amounts."},
                {"role": "user", "content": "Customer on order ord-9041 reported a damaged item and requested a full refund."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_order_1",
                        "type": "function",
                        "function": {"name": "get_order", "arguments": "{\"order_id\":\"ord-9041\"}"}
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_order_1",
                    "name": "get_order",
                    "content": "{\"order_id\":\"ord-9041\",\"status\":\"delivered\",\"total_cents\":4850,\"currency\":\"USD\",\"customer_email\":\"buyer@example.invalid\"}"
                },
                {"role": "user", "content": "Go ahead and issue the full refund for the damaged item."}
            ]),
            Some(support_tools),
        ),
        entry(
            "structured-0",
            "structured",
            false,
            user(
                "Return ONLY valid JSON (no markdown fences, no commentary) describing a service deployment with \
                 exact keys: `service` (string \"billing-api\"), `replicas` (integer 3), `rolling_update` (object \
                 with `max_surge`: 1 and `max_unavailable`: 0), `ports` (array of objects with `name`, `port`, \
                 `protocol` for http=8080/TCP and metrics=9090/TCP), and `read_only_rootfs` (boolean true)."
                    .into(),
            ),
            None,
        ),
        entry(
            "structured-1",
            "structured",
            false,
            user(
                "Extract the purchase order below into ONLY a valid JSON object with keys `po_number`, `currency`, \
                 `items` (array of `{sku, qty, unit_price, line_total}`), `subtotal`, `tax_rate`, `tax`, and `total`:\n\n\
                 PO #INV-2026-884 (Currency: EUR)\n\
                 - 4 x USB-C Dock (SKU: DOCK-4K) @ 89.50\n\
                 - 2 x Mechanical Keyboard (SKU: KB-75) @ 124.00\n\
                 - 10 x Cat6A Patch Cable 2m (SKU: C6A-2M) @ 4.20\n\
                 VAT: 20%"
                    .into(),
            ),
            None,
        ),
        entry(
            "prose-0",
            "prose",
            false,
            user(
                "Explain in three concise paragraphs how thermohaline circulation in the Atlantic Ocean transports \
                 heat from the tropics toward northern Europe, why salinity and temperature both drive deep-water \
                 formation, and what coastal climate effects would follow a significant slowdown."
                    .into(),
            ),
            None,
        ),
        entry(
            "prose-1",
            "prose",
            false,
            user(
                "Translate the following short technical summary into clear French, Spanish, and Japanese (one \
                 paragraph per language, keeping numbers exact):\n\n\
                 \"Pumped-storage hydro plants absorb excess midday solar generation by pumping water uphill into an \
                 upper reservoir, then release it through Francis turbines during evening demand peaks at 78% \
                 round-trip efficiency.\""
                    .into(),
            ),
            None,
        ),
    ]
}

/// Built-in 14-item chat-templated prompt suite formatted as a `sonde-llm/kl-prompts/v1` manifest JSON document.
pub fn builtin_suite_manifest(thinking: Option<bool>) -> Value {
    json!({
        "schema": PROMPTS_SCHEMA,
        "prompts": builtin_suite(thinking),
    })
}

/// One sampled corpus item: exact prompt and completion token IDs so every server is teacher-forced on identical IDs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SampledItem {
    pub id: String,
    pub category: String,
    /// Built-in sampling with `--thinking` (the reports group the item under `<category>-think`); the request it
    /// sent is in `extra_body`.
    #[serde(default)]
    pub thinking: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_target: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub messages: Option<Value>,
    /// OpenAI `tools` sent with the messages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Value>,
    /// Request fields merged into `/tokenize` and `/chat/completions` (e.g. `chat_template_kwargs`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_body: Option<Map<String, Value>>,
    /// [`prompt_sha256`] of [`SampledItem::prompt`]; set in v2 corpora.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_sha256: Option<String>,
    pub prompt_token_ids: Vec<u64>,
    pub completion_token_ids: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

impl SampledItem {
    /// The prompt as sent: `messages`, then `tools` and `extra_body` where present.
    pub fn prompt(&self) -> Value {
        let mut p = Map::new();
        for (k, v) in [("messages", &self.messages), ("tools", &self.tools)] {
            if let Some(v) = v {
                p.insert(k.into(), v.clone());
            }
        }
        if let Some(e) = &self.extra_body {
            p.insert("extra_body".into(), Value::Object(e.clone()));
        }
        Value::Object(p)
    }
}

/// A sampled KL corpus written by `kl sample` (or compatible external tools) and consumed by `kl record --corpus`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SampledCorpus {
    pub schema: String,
    pub created_utc: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    pub corpus_sha256: String,
    pub items: Vec<SampledItem>,
    /// The manifest's text tier; absent: public. A raw-tier corpus holds private text and is written only into a
    /// marked directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_tier: Option<Tier>,
}

impl SampledCorpus {
    /// The hash its items give under its schema's rule, its tier folded in ([`tiered_sha256`]).
    pub fn expected_sha256(&self) -> String {
        let items = if self.schema == SAMPLED_CORPUS_SCHEMA {
            sampled_corpus_sha256_v2(&self.items)
        } else {
            sampled_corpus_sha256(&self.items)
        };
        tiered_sha256(items, self.text_tier)
    }
}

/// A corpus hash with its text tier: the items' hash alone when public (as before the tier), else the hash of
/// `[items, tier]`. A copy that drops the tier then fails its hash, so no build reads private text as public.
pub fn tiered_sha256(items: String, tier: Option<Tier>) -> String {
    match tier {
        None => items,
        Some(t) => sha256_hex(&serde_json::to_vec(&json!([items, t])).expect("canonical JSON serialization")),
    }
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    format!("sha256:{}", hex::encode(Sha256::digest(bytes)))
}

/// `v` with every object's keys sorted, recursively: `serde_json` keeps insertion order here (`preserve_order`).
fn canonical(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            Value::Object(keys.into_iter().map(|k| (k.clone(), canonical(&m[k]))).collect())
        }
        Value::Array(a) => Value::Array(a.iter().map(canonical).collect()),
        other => other.clone(),
    }
}

/// Writes floats as Python's `repr` does (`1e-05`, `0.0001`, `1e+16`, `2.0`), where serde_json writes `0.00001` and
/// `1e16`: the canonical JSON then reproduces outside Rust.
struct PyFloats;

impl serde_json::ser::Formatter for PyFloats {
    fn write_f64<W: ?Sized + std::io::Write>(&mut self, w: &mut W, value: f64) -> std::io::Result<()> {
        w.write_all(py_repr(value).as_bytes())
    }
}

/// Python's `repr` of a finite float. The digits are ryu's, the shortest that round-trip, an exact tie rounded to
/// even as Python rounds it (Rust's `{:e}` rounds it up); only the layout is Python's: fixed notation for a decimal
/// point position in (-4, 16], else `d.ddde±XX`.
fn py_repr(x: f64) -> String {
    let mut buffer = ryu::Buffer::new();
    let text = buffer.format_finite(x.abs());
    let (mantissa, exp) = text.split_once(['e', 'E']).unwrap_or((text, "0"));
    let exp: i32 = exp.parse().expect("ryu writes an integer exponent");
    let (int, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let all = format!("{int}{frac}");
    let digits = all.trim_start_matches('0');
    // The value is 0.<digits> x 10^decpt.
    let decpt = int.len() as i32 + exp - (all.len() - digits.len()) as i32;
    let digits = digits.trim_end_matches('0');
    let body = if digits.is_empty() {
        "0.0".to_string()
    } else if decpt <= -4 || decpt > 16 {
        let (head, tail) = digits.split_at(1);
        let dot = if tail.is_empty() { String::new() } else { format!(".{tail}") };
        let e = decpt - 1;
        format!("{head}{dot}e{}{:02}", if e < 0 { '-' } else { '+' }, e.unsigned_abs())
    } else if decpt <= 0 {
        format!("0.{}{digits}", "0".repeat(decpt.unsigned_abs() as usize))
    } else if (decpt as usize) < digits.len() {
        let (int, frac) = digits.split_at(decpt as usize);
        format!("{int}.{frac}")
    } else {
        format!("{digits}{}.0", "0".repeat(decpt as usize - digits.len()))
    };
    if x.is_sign_negative() { format!("-{body}") } else { body }
}

/// Parses JSON text as Python's `json.loads` reads it where serde_json differs: an integer `-0` is the integer 0
/// (serde_json reads the float -0.0, which [`canonical_json`] writes `-0.0` where Python writes `0`).
pub fn parse_json(text: &str) -> serde_json::Result<Value> {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let (mut in_string, mut escaped) = (false, false);
    for (i, c) in text.char_indices() {
        if in_string {
            match c {
                _ if escaped => escaped = false,
                '\\' => escaped = true,
                '"' => in_string = false,
                _ => {}
            }
        } else if c == '"' {
            in_string = true;
        } else if c == '-'
            && bytes.get(i + 1) == Some(&b'0')
            && !matches!(bytes.get(i + 2), Some(b'.' | b'e' | b'E' | b'0'..=b'9'))
        {
            continue;
        }
        out.push(c);
    }
    serde_json::from_str(&out)
}

/// The JSON a hash is taken over: keys sorted, compact, UTF-8, floats as Python's `repr`; byte for byte Python's
/// `json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)` of the same JSON text, read here with
/// [`parse_json`] (integers within 64 bits).
pub fn canonical_json(v: &Value) -> Vec<u8> {
    let mut out = Vec::new();
    canonical(v).serialize(&mut serde_json::Serializer::with_formatter(&mut out, PyFloats)).expect("in-memory JSON");
    out
}

/// `sha256:<hex>` of a prompt's [`canonical_json`].
pub fn prompt_sha256(prompt: &Value) -> String {
    sha256_hex(&canonical_json(prompt))
}

/// The v1 rule: canonical SHA-256 over the corpus's `(id, category, prompt_token_ids, completion_token_ids)`.
pub fn sampled_corpus_sha256(items: &[SampledItem]) -> String {
    let canon: Vec<Value> =
        items.iter().map(|it| json!([it.id, it.category, it.prompt_token_ids, it.completion_token_ids])).collect();
    sha256_hex(&serde_json::to_vec(&canon).expect("canonical JSON serialization"))
}

/// The v2 rule: `(id, category, prompt_sha256, prompt_token_ids, completion_token_ids)`, the prompt hash recomputed,
/// so two corpora that differ only in a request extra (thinking on or off) never compare.
pub fn sampled_corpus_sha256_v2(items: &[SampledItem]) -> String {
    let canon: Vec<Value> = items
        .iter()
        .map(|it| {
            json!([it.id, it.category, prompt_sha256(&it.prompt()), it.prompt_token_ids, it.completion_token_ids])
        })
        .collect();
    sha256_hex(&serde_json::to_vec(&canon).expect("canonical JSON serialization"))
}

/// Load a sampled corpus JSON file, plain or gzip, and verify its `corpus_sha256` (and, in v2, each `prompt_sha256`).
pub fn load_corpus(path: &Path) -> Result<SampledCorpus, String> {
    let raw = super::io::read_bytes(path).map_err(|e| format!("cannot read corpus {e}"))?;
    let raw = String::from_utf8(raw).map_err(|e| format!("invalid sampled corpus {}: {e}", path.display()))?;
    let value = parse_json(&raw).map_err(|e| format!("invalid sampled corpus {}: {e}", path.display()))?;
    if value.get("schema").and_then(Value::as_str) == Some(PROMPTS_SCHEMA) {
        return Err(format!(
            "{} is a prompt manifest, not a sampled corpus: sample it first with `kl sample --prompts {}`",
            path.display(),
            path.display()
        ));
    }
    let corpus: SampledCorpus =
        serde_json::from_value(value).map_err(|e| format!("invalid sampled corpus {}: {e}", path.display()))?;
    if corpus.items.is_empty() {
        return Err(format!("sampled corpus {} has no items", path.display()));
    }
    for it in &corpus.items {
        if it.prompt_token_ids.is_empty() {
            return Err(format!("sampled corpus item {} has empty prompt_token_ids", it.id));
        }
        if it.completion_token_ids.is_empty() {
            return Err(format!("sampled corpus item {} has empty completion_token_ids", it.id));
        }
        if corpus.schema == SAMPLED_CORPUS_SCHEMA {
            let expected = prompt_sha256(&it.prompt());
            if it.prompt_sha256.as_deref() != Some(expected.as_str()) {
                return Err(format!(
                    "sampled corpus {} item {}: prompt_sha256 {} does not match its prompt ({expected})",
                    path.display(),
                    it.id,
                    it.prompt_sha256.as_deref().unwrap_or("(missing)")
                ));
            }
        }
    }
    let expected = corpus.expected_sha256();
    if corpus.corpus_sha256 != expected {
        return Err(format!(
            "sampled corpus {} hash mismatch: file says {}, its items hash to {expected}",
            path.display(),
            corpus.corpus_sha256
        ));
    }
    Ok(corpus)
}

/// One `--prompts` manifest entry: a chat prompt to sample, rendered by the server's template.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptEntry {
    pub id: String,
    pub category: String,
    /// OpenAI chat messages.
    pub messages: Value,
    /// OpenAI `tools`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Value>,
    /// Request fields merged into `/tokenize` and `/chat/completions`, such as `{"chat_template_kwargs":
    /// {"enable_thinking": false}}`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_body: Option<Map<String, Value>>,
    /// Completion tokens for this entry; default `--max-tokens`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    /// The manifest's text tier, repeated on each entry: a build that predates the tier refuses the entry (an unknown
    /// field) rather than sample private text as public.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_tier: Option<Tier>,
}

/// Reads a `--prompts` manifest (`{"schema": PROMPTS_SCHEMA, "text_tier"?, "prompts": [...]}`) and its text tier
/// (absent: public), which each entry repeats; an error names the entry.
pub fn load_prompts(path: &Path) -> Result<(Option<Tier>, Vec<PromptEntry>), String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("cannot read prompts {}: {e}", path.display()))?;
    let value = parse_json(&raw).map_err(|e| format!("prompts {}: {e}", path.display()))?;
    parse_prompts(&value).map_err(|e| format!("prompts {}: {e}", path.display()))
}

pub fn parse_prompts(value: &Value) -> Result<(Option<Tier>, Vec<PromptEntry>), String> {
    let schema = value.get("schema").and_then(Value::as_str);
    if schema != Some(PROMPTS_SCHEMA) {
        return Err(format!("schema {schema:?}, expected {PROMPTS_SCHEMA:?}"));
    }
    let tier = match value.get("text_tier") {
        None => None,
        Some(t) => Some(Tier::deserialize(t).map_err(|_| "`text_tier` is neither raw nor synthetic".to_string())?),
    };
    let list = value.get("prompts").and_then(Value::as_array).ok_or("no `prompts` array")?;
    if list.is_empty() {
        return Err("`prompts` is empty".into());
    }
    let mut out: Vec<PromptEntry> = Vec::with_capacity(list.len());
    for (i, raw) in list.iter().enumerate() {
        let id = raw.get("id").and_then(Value::as_str).unwrap_or("");
        let at = format!("entry {i} (id {id:?})");
        let mut e: PromptEntry = serde_json::from_value(raw.clone()).map_err(|err| format!("{at}: {err}"))?;
        let problem = if e.id.trim().is_empty() {
            Some("an empty id".to_string())
        } else if out.iter().any(|o| o.id == e.id) {
            Some("a duplicate id".into())
        } else if e.category.trim().is_empty() {
            Some("an empty category".into())
        } else if !e
            .messages
            .as_array()
            .is_some_and(|m| !m.is_empty() && m.iter().all(|x| x.get("role").and_then(Value::as_str).is_some()))
        {
            Some("`messages` is not a non-empty array of messages with a `role`".into())
        } else if e.tools.as_ref().is_some_and(|t| !t.as_array().is_some_and(|a| a.iter().all(Value::is_object))) {
            Some("`tools` is not an array of tool objects".into())
        } else if let Some(k) = e.extra_body.iter().flat_map(|m| m.keys()).find(|k| RESERVED.contains(&k.as_str())) {
            Some(format!("`extra_body` sets `{k}`, which kl sample sets itself"))
        } else if e.max_tokens == Some(0) {
            Some("`max_tokens` must be at least 1".into())
        } else if e.text_tier != tier {
            Some("its `text_tier` is not the manifest's text tier".into())
        } else {
            None
        };
        if let Some(p) = problem {
            return Err(format!("{at}: {p}"));
        }
        // An empty object sends nothing: keep it out of the prompt hash.
        e.extra_body = e.extra_body.filter(|m| !m.is_empty());
        out.push(e);
    }
    Ok((tier, out))
}

#[derive(Debug, Clone)]
pub struct SampleOptions {
    /// Target prompt token depths (e.g. `[16_000, 64_000]`). Depth `0` uses short built-in prompts.
    pub depths: Vec<u64>,
    /// Number of items per `(kind, depth)` pair.
    pub per: usize,
    /// Completion tokens to sample per item.
    pub max_tokens: u64,
    /// Enable thinking mode (`chat_template_kwargs.enable_thinking`).
    pub thinking: bool,
    /// Optional code source files; if empty, deterministic synthetic code modules are generated.
    pub code_files: Vec<PathBuf>,
    /// Optional prose source files; if empty, deterministic synthetic operations notebook entries are generated.
    pub prose_files: Vec<PathBuf>,
    /// A `--prompts` manifest: when given, its entries are sampled instead of the depth plan.
    pub prompts: Vec<PromptEntry>,
    /// The manifest's text tier, which the corpus carries.
    pub tier: Option<Tier>,
    /// Concurrent sampling streams in flight (order and seeds are preserved deterministically; default 4).
    pub concurrency: usize,
}

impl Default for SampleOptions {
    fn default() -> Self {
        Self {
            depths: vec![16_000, 64_000],
            per: 2,
            max_tokens: 512,
            thinking: false,
            code_files: Vec::new(),
            prose_files: Vec::new(),
            prompts: Vec::new(),
            tier: None,
            concurrency: 4,
        }
    }
}

fn depth_tag(depth: u64) -> String {
    if depth == 0 {
        "short".into()
    } else if depth.is_multiple_of(1000) {
        format!("{}k", depth / 1000)
    } else {
        format!("{depth}")
    }
}

/// Deterministic synthetic code corpus so `kl sample --depths ...` works out of the box with no external files.
fn synthetic_code(min_chars: usize, rot: usize) -> String {
    let modules =
        ["scheduler", "kv_pool", "router", "spec_verify", "cache_index", "batch_plan", "metrics", "admission"];
    let mut out = String::with_capacity(min_chars + 4096);
    let mut idx = 0usize;
    while out.len() < min_chars {
        let m = modules[(idx + rot) % modules.len()];
        let ver = (idx / modules.len()) + 1;
        let cap = 256 + ((idx * 97 + rot * 31) % 2048);
        let thresh = 4 + ((idx * 13 + rot * 7) % 60);
        out.push_str(&format!(
            "===== {m}_v{ver}.rs =====\n\
             pub struct {m}_{ver}_State {{\n\
                 pub active_slots: usize,\n\
                 pub capacity: usize,\n\
                 pub watermark: usize,\n\
                 pub epoch: u64,\n\
             }}\n\n\
             pub fn {m}_{ver}_admit(state: &mut {m}_{ver}_State, need: usize, priority: u32) -> Result<usize, &'static str> {{\n\
                 if need == 0 {{\n\
                     return Ok(0);\n\
                 }}\n\
                 let headroom = state.capacity.saturating_sub(state.active_slots);\n\
                 if need > headroom && priority < {thresh} {{\n\
                     return Err(\"backpressure: queue exceeds watermark\");\n\
                 }}\n\
                 let granted = need.min(headroom).min({cap});\n\
                 state.active_slots += granted;\n\
                 state.epoch += 1;\n\
                 Ok(granted)\n\
             }}\n\n\
             pub fn {m}_{ver}_release(state: &mut {m}_{ver}_State, freed: usize) -> usize {{\n\
                 let actual = freed.min(state.active_slots);\n\
                 state.active_slots -= actual;\n\
                 state.watermark = state.watermark.max(state.active_slots);\n\
                 actual\n\
             }}\n\n"
        ));
        idx += 1;
    }
    out
}

/// Deterministic synthetic operations notebook so prose long-context sampling needs no external files.
fn synthetic_prose(min_chars: usize, rot: usize) -> String {
    let hosts = ["node-alpha", "node-beta", "node-gamma", "node-delta", "edge-west", "edge-east"];
    let subsystems = ["prefix cache", "KV allocator", "PCIe link", "drafter head", "batch scheduler", "ingress proxy"];
    let mut out = String::with_capacity(min_chars + 4096);
    let mut idx = 0usize;
    while out.len() < min_chars {
        let host = hosts[(idx + rot) % hosts.len()];
        let sub = subsystems[(idx * 3 + rot) % subsystems.len()];
        let day = 1 + (idx % 28);
        let before = 120 + ((idx * 17 + rot * 11) % 380);
        let after = before + 12 + ((idx * 7 + rot * 5) % 45);
        let mem = 1800 + ((idx * 131 + rot * 53) % 4200);
        let kl = 15 + ((idx * 19 + rot * 3) % 40);
        out.push_str(&format!(
            "## Entry {idx:04} — 2026-11-{day:02} — {host} ({sub})\n\
             Decision: kept the {sub} tuning on {host} after verifying steady throughput rose from {before} tok/s \
             to {after} tok/s across 16 concurrent streams.\n\
             Evidence: three paired blocks showed a consistent gain with zero dropped requests, KV pool held at \
             {mem},000 tokens, and teacher-forced divergence stayed at 0.0{kl} nats against the BF16 reference.\n\
             Follow-up: monitor tail latency during cold 64K prefills before folding the change into the weekly image.\n\n"
        ));
        idx += 1;
    }
    out
}

fn load_sources(paths: &[PathBuf], rot: usize) -> Result<String, String> {
    let mut parts = Vec::with_capacity(paths.len());
    for p in paths {
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("source");
        let text = std::fs::read_to_string(p).map_err(|e| format!("cannot read {}: {e}", p.display()))?;
        parts.push(format!("===== {name} =====\n{text}"));
    }
    let k = rot % parts.len();
    let mut rotated = Vec::with_capacity(parts.len());
    rotated.extend_from_slice(&parts[k..]);
    rotated.extend_from_slice(&parts[..k]);
    Ok(rotated.join("\n\n"))
}

fn build_messages(excerpt: &str, is_code: bool) -> Value {
    let task = if is_code { CODE_TASK } else { PROSE_TASK };
    json!([{"role": "user", "content": format!("{excerpt}\n\n===== end of excerpt =====\n\n{task}")}])
}

fn slice_chars(s: &str, max_chars: usize) -> &str {
    if max_chars >= s.len() {
        return s;
    }
    let mut end = max_chars;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

async fn fit_depth(
    ctx: &Ctx,
    source: &str,
    is_code: bool,
    depth: u64,
    thinking: bool,
) -> Result<Result<(Value, Vec<u64>), String>, ApiError> {
    let mut tok_extra = Map::new();
    tok_extra.insert("chat_template_kwargs".into(), json!({"enable_thinking": thinking}));
    let cpt = if is_code { 3.2 } else { 4.0 };
    let mut chars = ((depth as f64) * cpt).round() as usize;
    let mut last_msgs = Value::Null;
    let mut last_tokens = Vec::new();
    for _ in 0..4 {
        if chars > source.len() {
            return Ok(Err(format!(
                "source text ({} chars) is too short for target depth {depth} tokens (needed ~{chars} chars)",
                source.len()
            )));
        }
        let msgs = build_messages(slice_chars(source, chars), is_code);
        let tok = ctx.client.tokenize_messages(&msgs, &tok_extra, None).await?;
        let Some(ids) = tok.tokens else {
            return Ok(Err("/tokenize returned no token IDs".into()));
        };
        let n = ids.len() as u64;
        last_msgs = msgs;
        last_tokens = ids;
        if (n as f64) >= 0.98 * (depth as f64) && n <= depth {
            return Ok(Ok((last_msgs, last_tokens)));
        }
        if n == 0 {
            return Ok(Err("/tokenize returned 0 tokens".into()));
        }
        chars = ((chars as f64) * (depth as f64) * 0.99 / (n as f64)).round().max(64.0) as usize;
    }
    Ok(Ok((last_msgs, last_tokens)))
}

fn ids_of(v: &Value) -> Option<Vec<u64>> {
    v.as_array()?.iter().map(Value::as_u64).collect()
}

/// One item to sample: the prompt as it will be sent, and the token IDs `/tokenize` rendered it to.
struct Planned {
    id: String,
    category: String,
    thinking: bool,
    depth_target: Option<u64>,
    messages: Value,
    tools: Option<Value>,
    extra_body: Option<Map<String, Value>>,
    max_tokens: u64,
    prompt_ids: Vec<u64>,
}

/// Samples one planned item on `/chat/completions` with `return_token_ids`, checking the prompt IDs against `/tokenize`.
async fn sample_one(ctx: &Ctx, p: Planned, seed: u64) -> Result<Result<SampledItem, String>, ApiError> {
    let id = &p.id;
    let mut body = Map::new();
    body.insert("model".into(), json!(ctx.client.model));
    body.insert("messages".into(), p.messages.clone());
    if let Some(t) = &p.tools {
        body.insert("tools".into(), t.clone());
    }
    body.insert("max_tokens".into(), json!(p.max_tokens));
    body.insert("seed".into(), json!(seed));
    body.insert("stream".into(), json!(false));
    body.insert("return_token_ids".into(), json!(true));
    for (k, v) in p.extra_body.iter().flatten() {
        body.insert(k.clone(), v.clone());
    }
    let resp = ctx.client.post_json("/chat/completions", &Value::Object(body)).await?;
    let prompt_ids = ["/prompt_token_ids", "/choices/0/prompt_token_ids"]
        .iter()
        .find_map(|ptr| resp.pointer(ptr).and_then(ids_of))
        .unwrap_or_else(|| p.prompt_ids.clone());
    if prompt_ids != p.prompt_ids {
        return Ok(Err(format!(
            "{id}: prompt_token_ids ({}) differ from /tokenize ({})",
            prompt_ids.len(),
            p.prompt_ids.len()
        )));
    }
    let Some(comp_ids) = resp.pointer("/choices/0/token_ids").and_then(ids_of) else {
        return Ok(Err(format!(
            "{id}: server returned no completion token_ids (return_token_ids requires vLLM Python frontend or equivalent)"
        )));
    };
    if comp_ids.is_empty() {
        return Ok(Err(format!("{id}: server returned empty completion token_ids")));
    }
    let finish_reason = resp.pointer("/choices/0/finish_reason").and_then(Value::as_str).map(str::to_string);
    let mut item = SampledItem {
        id: p.id,
        category: p.category,
        thinking: p.thinking,
        seed: Some(seed),
        depth_target: p.depth_target,
        messages: Some(p.messages),
        tools: p.tools,
        extra_body: p.extra_body,
        prompt_sha256: None,
        prompt_token_ids: prompt_ids,
        completion_token_ids: comp_ids,
        finish_reason,
    };
    item.prompt_sha256 = Some(prompt_sha256(&item.prompt()));
    Ok(Ok(item))
}

/// `/tokenize` of a manifest entry, as the chat route renders it: its tools and request extras included.
async fn plan_entry(ctx: &Ctx, e: &PromptEntry, max_tokens: u64) -> Result<Result<Planned, String>, ApiError> {
    let mut tok_extra = e.extra_body.clone().unwrap_or_default();
    if let Some(t) = &e.tools {
        tok_extra.insert("tools".into(), t.clone());
    }
    let tok = ctx.client.tokenize_messages(&e.messages, &tok_extra, None).await?;
    let Some(prompt_ids) = tok.tokens.filter(|t| !t.is_empty()) else {
        return Ok(Err(format!("{}: /tokenize returned no token IDs", e.id)));
    };
    Ok(Ok(Planned {
        id: e.id.clone(),
        category: e.category.clone(),
        thinking: false,
        depth_target: None,
        messages: e.messages.clone(),
        tools: e.tools.clone(),
        extra_body: e.extra_body.clone(),
        max_tokens: e.max_tokens.unwrap_or(max_tokens),
        prompt_ids,
    }))
}

/// Sample a deterministic on-policy corpus from the target server: the `--prompts` entries when given, else the
/// built-in code and prose prompts at the requested context depths.
pub async fn sample(ctx: &Ctx, opts: &SampleOptions) -> Result<Result<SampledCorpus, String>, ApiError> {
    if opts.prompts.is_empty() && opts.depths.is_empty() {
        return Ok(Err("depths list is empty".into()));
    }
    if opts.per == 0 {
        return Ok(Err("--per must be at least 1".into()));
    }
    if opts.max_tokens == 0 {
        return Ok(Err("--max-tokens must be at least 1".into()));
    }

    let conc = opts.concurrency.max(1);
    let mut work: Vec<(Planned, u64)> = Vec::new();
    let mut seed = FIRST_SEED;

    if !opts.prompts.is_empty() {
        let planned_res: Vec<Result<Result<Planned, String>, ApiError>> = stream::iter(opts.prompts.iter())
            .map(|e| plan_entry(ctx, e, opts.max_tokens))
            .buffered(conc)
            .collect()
            .await;
        for res in planned_res {
            match res? {
                Ok(p) => {
                    work.push((p, seed));
                    seed += 1;
                }
                Err(reason) => return Ok(Err(reason)),
            }
        }
    }
    let depths: &[u64] = if opts.prompts.is_empty() { &opts.depths } else { &[] };
    // The built-in prompts' thinking switch, sent to /tokenize and the chat route alike.
    let mut extra = Map::new();
    extra.insert("chat_template_kwargs".into(), json!({"enable_thinking": opts.thinking}));

    for &depth in depths {
        for is_code in [true, false] {
            let kind = if is_code { "code" } else { "prose" };
            let category = format!("{kind}{}", depth_tag(depth));
            for r in 0..opts.per {
                let id = format!("{category}-{r}");

                let (msgs, prompt_ids) = if depth == 0 {
                    let bank = if is_code { SHORT_CODE_PROMPTS } else { SHORT_PROSE_PROMPTS };
                    let msgs = json!([{"role": "user", "content": bank[r % bank.len()]}]);
                    let tok = ctx.client.tokenize_messages(&msgs, &extra, None).await?;
                    let Some(ids) = tok.tokens else {
                        return Ok(Err(format!("{id}: /tokenize returned no token IDs")));
                    };
                    (msgs, ids)
                } else {
                    let rot = r * 3 + (depth as usize % 7);
                    let source = if is_code && !opts.code_files.is_empty() {
                        match load_sources(&opts.code_files, rot) {
                            Ok(s) => s,
                            Err(e) => return Ok(Err(e)),
                        }
                    } else if !is_code && !opts.prose_files.is_empty() {
                        match load_sources(&opts.prose_files, rot) {
                            Ok(s) => s,
                            Err(e) => return Ok(Err(e)),
                        }
                    } else {
                        let min_chars = ((depth as f64) * 5.5) as usize;
                        if is_code { synthetic_code(min_chars, rot) } else { synthetic_prose(min_chars, rot) }
                    };
                    match fit_depth(ctx, &source, is_code, depth, opts.thinking).await? {
                        Ok(pair) => pair,
                        Err(e) => return Ok(Err(format!("{id}: {e}"))),
                    }
                };
                let planned = Planned {
                    id,
                    category: category.clone(),
                    thinking: opts.thinking,
                    depth_target: (depth > 0).then_some(depth),
                    messages: msgs,
                    tools: None,
                    extra_body: Some(extra.clone()),
                    max_tokens: opts.max_tokens,
                    prompt_ids,
                };
                work.push((planned, seed));
                seed += 1;
            }
        }
    }

    // Run independent item generations concurrently via `.buffered(conc)` so item ordering and `corpus_sha256` remain
    // bit-for-bit identical to sequential sampling while saturating server decode slots.
    let sampled_res: Vec<Result<Result<SampledItem, String>, ApiError>> =
        stream::iter(work).map(|(p, s)| sample_one(ctx, p, s)).buffered(conc).collect().await;
    let mut items = Vec::with_capacity(sampled_res.len());
    for res in sampled_res {
        match res? {
            Ok(item) => items.push(item),
            Err(reason) => return Ok(Err(reason)),
        }
    }

    let mut corpus = SampledCorpus {
        schema: SAMPLED_CORPUS_SCHEMA.into(),
        created_utc: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        model: ctx.client.model.clone(),
        max_tokens: Some(opts.max_tokens),
        corpus_sha256: String::new(),
        items,
        text_tier: opts.tier,
    };
    corpus.corpus_sha256 = corpus.expected_sha256();
    Ok(Ok(corpus))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(extra: Option<Value>) -> SampledItem {
        SampledItem {
            id: "code16k-0".into(),
            category: "code16k".into(),
            thinking: false,
            seed: Some(2000),
            depth_target: Some(16000),
            messages: None,
            tools: None,
            extra_body: extra.and_then(|v| v.as_object().cloned()),
            prompt_sha256: None,
            prompt_token_ids: vec![1, 2, 3],
            completion_token_ids: vec![4, 5],
            finish_reason: Some("stop".into()),
        }
    }

    fn corpus(schema: &str, mut items: Vec<SampledItem>) -> SampledCorpus {
        for it in &mut items {
            it.prompt_sha256 = (schema == SAMPLED_CORPUS_SCHEMA).then(|| prompt_sha256(&it.prompt()));
        }
        let mut c = SampledCorpus {
            schema: schema.into(),
            created_utc: "2026-12-08T00:00:00Z".into(),
            model: "test-model".into(),
            max_tokens: Some(512),
            corpus_sha256: String::new(),
            items,
            text_tier: None,
        };
        c.corpus_sha256 = c.expected_sha256();
        c
    }

    #[test]
    fn canonical_hash_matches_python_schema() {
        let h = sampled_corpus_sha256(&[item(None)]);
        // Must match hashlib.sha256(b'[["code16k-0","code16k",[1,2,3],[4,5]]]').hexdigest()
        let direct = sha256_hex(br#"[["code16k-0","code16k",[1,2,3],[4,5]]]"#);
        assert_eq!(h, direct);
        // A prompt hashes with its keys sorted, whatever order it was written in.
        let p = json!({"messages": [{"role": "user", "content": "hi"}], "extra_body": {"b": 1, "a": [true]}});
        assert_eq!(
            prompt_sha256(&p),
            sha256_hex(br#"{"extra_body":{"a":[true],"b":1},"messages":[{"content":"hi","role":"user"}]}"#)
        );
    }

    #[test]
    fn canonical_json_is_pythons_json_dumps() {
        // json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False) of the same value in Python.
        let v = json!({"z": [1e-5, 0.0001, 1e16, 1e15, -0.0, 2.0, 0.1, 123.456, -1.2345e-5, 1.5e300, 5e-324, 3],
                       "a": "é\n\u{1}\"", "m": {"b": 1, "a": null}});
        let py = r#"{"a":"é\n\u0001\"","m":{"a":null,"b":1},"z":[1e-05,0.0001,1e+16,1000000000000000.0,-0.0,2.0,0.1,123.456,-1.2345e-05,1.5e+300,5e-324,3]}"#;
        assert_eq!(String::from_utf8(canonical_json(&v)).unwrap(), py);
    }

    #[test]
    fn py_repr_is_pythons_repr_ties_included() {
        // repr(float(s)) == s in Python for each: exact decimal ties Python rounds to even (widened float32 logprobs,
        // large magnitudes), confident tokens' logprobs, then the layout boundaries.
        let pinned = [
            "-23.975112915039062",
            "-17.237136840820312",
            "-1.8136672973632812",
            "-19.707962036132812",
            "-29.980728149414062",
            "-25.112869262695312",
            "2234491198984608.2",
            "-651758406200498.2",
            "1125903713108412.2",
            "-1.1536734234596224e-07",
            "-3.54578588712684e-09",
            "-2.2886572992319998e-07",
            "-1.0728171684348808e-09",
            "-5.9305915733887105e-09",
            "0.0",
            "-0.0",
            "2.0",
            "0.1",
            "0.30000000000000004",
            "123.456",
            "0.0001",
            "9.999999999999999e-05",
            "1e-05",
            "-1.2345e-05",
            "1000000000000000.0",
            "9999999999999998.0",
            "1e+16",
            "1.2345678901234568e+16",
            "1e+22",
            "1.5e+300",
            "1.7976931348623157e+308",
            "2.2250738585072014e-308",
            "5e-324",
        ];
        for s in pinned {
            assert_eq!(py_repr(s.parse().unwrap()), s);
            // Read as JSON, the same double: serde_json's float parse round-trips.
            assert_eq!(String::from_utf8(canonical_json(&parse_json(s).unwrap())).unwrap(), s);
        }
    }

    #[test]
    fn an_integer_minus_zero_reads_as_python_reads_it() {
        let text = r#"[-0, -0.0, -0e0, 0, {"a": "-0", "b\"-0": -0, "c": [-0E1, -0.5, -10]}]"#;
        let py = r#"[0,-0.0,-0.0,0,{"a":"-0","b\"-0":0,"c":[-0.0,-0.5,-10]}]"#;
        assert_eq!(String::from_utf8(canonical_json(&parse_json(text).unwrap())).unwrap(), py);
        assert!(parse_json("[-0, oops]").is_err());
    }

    #[test]
    fn load_corpus_validates_hash_and_rejects_tampering() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("corpus.json");
        let mut c = corpus(SAMPLED_CORPUS_SCHEMA_V1, vec![item(None)]);
        std::fs::write(&path, serde_json::to_string(&c).unwrap()).unwrap();
        assert_eq!(load_corpus(&path).unwrap().corpus_sha256, c.corpus_sha256);
        c.items[0].completion_token_ids[0] = 99;
        std::fs::write(&path, serde_json::to_string(&c).unwrap()).unwrap();
        assert!(load_corpus(&path).unwrap_err().contains("hash mismatch"));
        // A prompt manifest is not a corpus: the error says what to run.
        std::fs::write(&path, json!({"schema": PROMPTS_SCHEMA, "prompts": []}).to_string()).unwrap();
        assert!(load_corpus(&path).unwrap_err().contains("kl sample --prompts"));
    }

    #[test]
    fn the_v2_hash_covers_the_prompt_as_sent() {
        let (on, off) = (
            json!({"chat_template_kwargs": {"enable_thinking": true}}),
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
        );
        // The same token IDs: v1 cannot tell the two apart, v2 can.
        let (a, b) =
            (corpus(SAMPLED_CORPUS_SCHEMA, vec![item(Some(on))]), corpus(SAMPLED_CORPUS_SCHEMA, vec![item(Some(off))]));
        assert_ne!(a.corpus_sha256, b.corpus_sha256);
        assert_eq!(sampled_corpus_sha256(&a.items), sampled_corpus_sha256(&b.items));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("corpus.json");
        std::fs::write(&path, serde_json::to_string(&a).unwrap()).unwrap();
        assert_eq!(load_corpus(&path).unwrap(), a);
        // An edited extra without its prompt hash, then with it but not the corpus hash: both refused.
        let mut edited = a.clone();
        edited.items[0].extra_body = b.items[0].extra_body.clone();
        std::fs::write(&path, serde_json::to_string(&edited).unwrap()).unwrap();
        assert!(load_corpus(&path).unwrap_err().contains("prompt_sha256"));
        edited.items[0].prompt_sha256 = b.items[0].prompt_sha256.clone();
        std::fs::write(&path, serde_json::to_string(&edited).unwrap()).unwrap();
        assert!(load_corpus(&path).unwrap_err().contains("hash mismatch"));
    }

    #[test]
    fn a_manifest_entry_is_refused_by_name() {
        let entry = json!({"id": "tool-0", "category": "tool", "messages": [{"role": "user", "content": "weather?"}],
                           "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                           "extra_body": {"chat_template_kwargs": {"enable_thinking": false}}, "max_tokens": 64});
        let ok = parse_prompts(&json!({"schema": PROMPTS_SCHEMA, "prompts": [entry.clone(), {"id": "chat-0",
            "category": "chat", "messages": [{"role": "user", "content": "hi"}], "extra_body": {}}]}))
        .unwrap()
        .1;
        assert_eq!((ok.len(), ok[0].max_tokens, ok[1].extra_body.is_none()), (2, Some(64), true));
        let bad = |patch: Value| {
            let mut e = entry.clone();
            for (k, v) in patch.as_object().unwrap() {
                e[k] = v.clone();
            }
            parse_prompts(&json!({"schema": PROMPTS_SCHEMA, "prompts": [{"id": "fine", "category": "c",
                "messages": [{"role": "user", "content": "x"}]}, e]}))
            .unwrap_err()
        };
        let err = bad(json!({"thinking": true}));
        assert!(err.starts_with("entry 1 (id \"tool-0\"): ") && err.contains("unknown field `thinking`"), "{err}");
        assert!(bad(json!({"id": "fine"})).contains("a duplicate id"));
        assert!(bad(json!({"messages": []})).contains("`messages`"));
        assert!(bad(json!({"messages": [{"content": "no role"}]})).contains("`messages`"));
        assert!(bad(json!({"tools": {"type": "function"}})).contains("`tools`"));
        assert!(bad(json!({"extra_body": {"max_tokens": 5}})).contains("sets `max_tokens`"));
        assert!(bad(json!({"extra_body": {"max_completion_tokens": 4}})).contains("sets `max_completion_tokens`"));
        assert!(bad(json!({"max_tokens": 0})).contains("at least 1"));
        assert!(bad(json!({"category": " "})).contains("empty category"));
        assert!(parse_prompts(&json!({"schema": "x", "prompts": [entry]})).unwrap_err().contains("schema"));
        assert!(parse_prompts(&json!({"schema": PROMPTS_SCHEMA, "prompts": []})).unwrap_err().contains("empty"));
    }

    #[test]
    fn synthetic_generators_reach_target_size() {
        assert!(synthetic_code(200_000, 0).len() >= 200_000);
        assert!(synthetic_prose(200_000, 1).len() >= 200_000);
        assert_ne!(synthetic_code(2000, 0), synthetic_code(2000, 1));
        assert_ne!(synthetic_prose(2000, 0), synthetic_prose(2000, 1));
    }

    #[test]
    fn builtin_suite_manifest_parses_and_covers_all_domains() {
        for mode in [None, Some(false), Some(true)] {
            let manifest = builtin_suite_manifest(mode);
            let (tier, entries) = parse_prompts(&manifest).expect("builtin suite must parse as valid kl-prompts/v1");
            assert_eq!(tier, None);
            assert_eq!(entries.len(), 14);
            let cats: std::collections::BTreeSet<&str> = entries.iter().map(|e| e.category.as_str()).collect();
            assert_eq!(
                cats.into_iter().collect::<Vec<_>>(),
                ["code", "code-long", "code-think", "math-think", "prose", "structured", "tools"]
            );
            for long_it in entries.iter().filter(|e| e.category == "code-long") {
                let text = long_it.messages[0]["content"].as_str().unwrap();
                assert!(text.len() >= 12_000, "{} too short: {} chars", long_it.id, text.len());
            }
            assert_eq!(entries.iter().filter(|e| e.category == "tools" && e.tools.is_some()).count(), 2);
            let think_of = |id: &str| {
                entries
                    .iter()
                    .find(|e| e.id == id)
                    .unwrap()
                    .extra_body
                    .as_ref()
                    .unwrap()["chat_template_kwargs"]["enable_thinking"]
                    .as_bool()
                    .unwrap()
            };
            match mode {
                None => {
                    assert!(!think_of("code-0"));
                    assert!(think_of("code-think-0"));
                    assert!(think_of("math-think-0"));
                    assert!(!think_of("tools-0"));
                }
                Some(v) => assert!(entries.iter().all(|e| think_of(&e.id) == v)),
            }
        }
    }
}
