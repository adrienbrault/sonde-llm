//! Consolidated integration test suite (avoids linking 25 separate test binaries).

mod common;

#[path = "suite/bench.rs"]
mod bench;
#[path = "suite/boot_audit.rs"]
mod boot_audit;
#[cfg(feature = "render")]
#[path = "suite/compare.rs"]
mod compare;
#[path = "suite/experiment_planner.rs"]
mod experiment_planner;
#[path = "suite/gate_only.rs"]
mod gate_only;
#[cfg(feature = "render")]
#[path = "suite/history.rs"]
mod history;
#[path = "suite/http_safety.rs"]
mod http_safety;
#[path = "suite/identity.rs"]
mod identity;
#[path = "suite/init.rs"]
mod init;
#[path = "suite/kl_score.rs"]
mod kl_score;
#[path = "suite/kl_tier.rs"]
mod kl_tier;
#[path = "suite/numerics.rs"]
mod numerics;
#[path = "suite/preflight.rs"]
mod preflight;
#[path = "suite/preflight_day0.rs"]
mod preflight_day0;
#[cfg(feature = "render")]
#[path = "suite/quant_card.rs"]
mod quant_card;
#[path = "suite/recipe.rs"]
mod recipe;
#[cfg(unix)]
#[path = "suite/release.rs"]
mod release;
#[cfg(feature = "render")]
#[path = "suite/render.rs"]
mod render;
#[path = "suite/score.rs"]
mod score;
#[path = "suite/session_corpus.rs"]
mod session_corpus;
#[path = "suite/session_coverage.rs"]
mod session_coverage;
#[path = "suite/session_projection.rs"]
mod session_projection;
#[path = "suite/session_split.rs"]
mod session_split;
#[path = "suite/session_weights.rs"]
mod session_weights;
#[cfg(feature = "render")]
#[path = "suite/ship.rs"]
mod ship;
