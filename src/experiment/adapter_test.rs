//! `experiment adapter-test`: a host adapter's itemized checks, each made to fail on its own through `verify` with
//! `inject`, so an aggregate that masks all but its last line fails before any downtime. Only `verify`, which is
//! read-only by contract, on a lease key no run uses: no lease, no boot, no restore, no journal.

use std::collections::BTreeSet;
use std::path::Path;
use std::time::Duration;

use serde_json::json;

use super::adapter::{ADAPTER_SCHEMA, Adapter, Check, Interrupts, Reply, Request, Unknown, Verb};
use super::{EXIT_FAIL, EXIT_INCOMPLETE, EXIT_OK, EXIT_REFUSED, MAX_TIMEOUT_S, checked, shown};

/// One `verify`, `inject` naming the check to fail; its files `DIR/<n>-verify.*`.
async fn verify(a: &Adapter, sig: &mut Interrupts, n: u64, lease: &str, t: f64, inject: Option<&str>) -> Called {
    let inject = inject.map(str::to_string);
    let req =
        Request { schema: ADAPTER_SCHEMA, verb: Verb::Verify, lease: lease.into(), timeout_s: t, boot: None, inject };
    let c = a.call(n, &req, Duration::from_secs_f64(t), sig, false).await;
    c.reply.map_err(|u| (u, c.detail.unwrap_or_default()))
}

type Called = Result<Reply, (Unknown, String)>;

/// An injected reply passes when it lists the clean call's ids, reports `id` failed, keeps every other id's clean
/// value, and does not say ok overall.
fn injected(clean: &[Check], id: &str, r: &Reply) -> Result<(), (&'static str, String)> {
    let got = r.checks.as_deref().unwrap_or_default();
    let ids = |c: &[Check]| c.iter().map(|x| x.id.clone()).collect::<BTreeSet<_>>();
    if ids(got) != ids(clean) {
        return Err(("ids_changed", format!("ids {:?}, the clean call's {:?}", ids(got), ids(clean))));
    }
    let kept = |g: &&Check| g.id == id || clean.iter().any(|c| c.id == g.id && c.ok == g.ok);
    let changed = got.iter().filter(|g| !kept(g)).map(|g| format!("{} {:?}", shown(&g.id), g.ok));
    let changed = changed.collect::<Vec<_>>().join(", ");
    match got.iter().find(|g| g.id == id).and_then(|g| g.ok) {
        Some(false) if !changed.is_empty() => Err(("others_changed", format!("also changed: {changed}"))),
        Some(false) if r.ok == Some(true) => Err(("contradiction", "the reply says ok beside its failed check".into())),
        Some(false) => Ok(()),
        ok => Err(("not_failed", format!("the injected check came back ok: {ok:?}"))),
    }
}

/// `verify` once clean, then once per listed check with `inject`. Rows on stdout carry numbers and enums; the ids and
/// details go to stderr. Exits 0 when every row passed; 1 otherwise, zero checks included; 2 invalid input; 4
/// interrupted (the adapter's group is killed, as in a run).
pub async fn adapter_test(exe: &Path, dir: &Path, verify_s: f64) -> i32 {
    let refuse = |e: String| {
        tell!("invalid input: {e}");
        EXIT_REFUSED
    };
    if !exe.is_file() {
        return refuse(format!("--adapter {}: no such file", exe.display()));
    }
    if !(verify_s > 0.0 && verify_s <= MAX_TIMEOUT_S) {
        return refuse(format!("--verify-timeout {verify_s}: seconds in (0, {MAX_TIMEOUT_S}]"));
    }
    if let Err(e) = std::fs::create_dir_all(dir) {
        return refuse(format!("{}: {e}", dir.display()));
    }
    let mut sig = match Interrupts::new() {
        Ok(s) => s,
        Err(e) => return refuse(format!("cannot watch signals: {e}")),
    };
    // Attempt 0 never opens in a run, so this key never holds the host.
    let lease = format!("adapter-test.{}.0", crate::workload::nonce());
    let a = Adapter { exe: exe.into(), dir: dir.into() };
    let stop = |u: Unknown, d: String, what: &str| {
        tell!("{what}: {d}");
        if u == Unknown::Interrupted {
            say!("exit {EXIT_INCOMPLETE}");
            return EXIT_INCOMPLETE;
        }
        say!("{what}: fail {}", json!(u).as_str().unwrap_or_default());
        say!("exit {EXIT_FAIL}");
        EXIT_FAIL
    };
    let clean = match verify(&a, &mut sig, 0, &lease, verify_s, None).await {
        Ok(r) => r,
        Err((u, d)) => return stop(u, d, "clean verify"),
    };
    let items = clean.checks.clone().unwrap_or_default();
    let judged = match checked(&clean, "verify") {
        _ if items.is_empty() => Err(("no_checks", "the verify lists no checks: nothing to inject".to_string())),
        Err(f) => Err((f.kind, f.detail)),
        Ok(()) => Ok(()),
    };
    if let Err((why, detail)) = judged {
        tell!("clean verify: {detail}");
        say!("clean verify: fail {why}");
        say!("exit {EXIT_FAIL}");
        return EXIT_FAIL;
    }
    let na = items.iter().filter(|c| c.ok.is_none()).count();
    say!("clean verify: pass, {} checks, {na} not applicable to what serves", items.len());
    let mut failed = 0;
    for (n, c) in (1u64..).zip(&items) {
        let row = match verify(&a, &mut sig, n, &lease, verify_s, Some(&c.id)).await {
            Ok(r) => injected(&items, &c.id, &r),
            Err((Unknown::Interrupted, d)) => return stop(Unknown::Interrupted, d, &format!("check {n}")),
            Err((u, d)) => Err((if u == Unknown::Invalid { "invalid" } else { "unknown" }, d)),
        };
        match row {
            Ok(()) => {
                tell!("check {n} {}: fails alone when injected", shown(&c.id));
                say!("check {n}/{}: pass", items.len());
            }
            Err((why, detail)) => {
                failed += 1;
                tell!("check {n} {}: {detail}", shown(&c.id));
                say!("check {n}/{}: fail {why}", items.len());
            }
        }
    }
    let code = if failed == 0 { EXIT_OK } else { EXIT_FAIL };
    say!("adapter-test: {}/{} checks pass", items.len() - failed, items.len());
    say!("exit {code}");
    code
}
