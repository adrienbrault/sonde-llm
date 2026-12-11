//! sonde-llm: capability checks, performance-cliff gates, reproducible benchmarks, recipe rendering and
//! zero-drift Docker releases for OpenAI-compatible LLM servers.
//!
//! Every subcommand is a module that works on its own: `init` (a starter launcher and profile), `preflight`
//! (CPU-only), `check` (N01–N13), `cliff` (N14–N16), `gate` (all of them under one budget), `bench` (receipt.json),
//! `measure` and `verdict` (a paired speed comparison), `experiment` (a plan run through a host adapter, resumably),
//! `identity` (greedy output compared token by token), `kl` (teacher-forced logprob divergence from a reference),
//! `boot-audit` (a boot log's phases, KV pool and flags), `diff`, `render` (including a recipe README's managed blocks),
//! `history`, `recipe` (a public recipe repository's scaffold and lint), `release`, `hygiene`, `session` (a session
//! corpus checked offline, and workload weights derived from it), `replay` (a session corpus replayed against one
//! arm, as fixed work or live on the arm's own replies, and two fixed-work runs paired offline). Host specifics never
//! live here: they come in through a target profile.

pub mod bench;
pub mod bootaudit;
pub mod check;
pub mod cliff;
#[cfg(unix)]
pub mod experiment;
pub mod http;
pub mod hygiene;
pub mod identity;
pub mod init;
pub mod kl;
pub mod needs;
pub mod numerics;
pub mod preflight;
pub mod profile;
pub mod recipe;
pub mod release;
#[cfg(feature = "render")]
pub mod render;
pub mod replay;
pub mod schema;
pub mod session;
pub mod stats;
pub mod text;
pub mod tokenize;
pub mod workload;
