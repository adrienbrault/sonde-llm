//! Consolidated live/mock-server integration test suite (avoids compiling `tests/common/mod.rs` and linking 10
//! separate ~150 MiB debug binaries). Keep `experiment_runner.rs` separate because it requires `fake-adapter`.

mod common;

#[path = "live/check_live.rs"]
mod check_live;
#[path = "live/cli.rs"]
mod cli;
#[path = "live/cliff.rs"]
mod cliff;
#[path = "live/measure.rs"]
mod measure;
#[path = "live/qualify.rs"]
mod qualify;
#[path = "live/replay.rs"]
mod replay;
#[path = "live/replay_cohort.rs"]
mod replay_cohort;
#[path = "live/replay_pair.rs"]
mod replay_pair;
#[path = "live/sweep.rs"]
mod sweep;
#[path = "live/verdict.rs"]
mod verdict;
