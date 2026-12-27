//! Experiment runner and exclusive host-slot CLI handlers (Unix only).

use std::path::PathBuf;

use clap::Subcommand;

use super::existing_path;

#[derive(Subcommand)]
pub(crate) enum ExperimentCmd {
    /// Run a plan through a host adapter: reconcile any attempt the journal leaves open, then one attempt.
    ///
    /// `--pairs 0` is the adapter conformance run: take a lease for the hold, boot each arm (its argv byte for byte its
    /// dry run's, without preflight), verify it serves, restore and check the route; zero requests. `--pairs N`
    /// measures up to N pairs of blocks into RUN/blocks (same boot: in the seed's arm order; one boot per arm: base,
    /// then candidate), after each arm's dry run passes staleness and preflight, each block on its verified arm inside
    /// the hold, with a verdict look after each pair: PASS, FAIL or VOID stop; same boot, MORE measures verdict's next
    /// pair while the budget past pairs_low and the hold cover the largest pair seen. A PASS is scored; an eligible
    /// candidate (PASS, decidable plan, complete measurement, score decided or covered with its objective met and no
    /// regression) is qualified with --qualify. RUN/report.json and report.md are shareable. A crash inside the hold
    /// resumes; any restore ends a same-boot run (`next: new_run`). Restore runs on every path, SIGINT, SIGTERM and
    /// SIGHUP included; a signal during reconcile ends the run before a new lease. A verify reply may itemize the
    /// host's checks, each judged on its own wherever verify is called, a restore's by a verify after it; a dry run
    /// states the arm's forced values or refuses one the engine does not support, before the lease. Exits, first
    /// matching: 5 restoration failed or unknown, a check failed after the restore, or cleanup outstanding (no boot
    /// until a later run clears it); 4 incomplete (a boot or measure error, panic or timeout, an interrupt, the host
    /// not acquired, the lease lost even beside a failing check, the hold exhausted before any look, a block unmeasured
    /// twice, or a qualification stopped before its judgement other than by a check or a forced value: `next:
    /// qualify`); 2 refused (inputs, pins, an unusable plan, an unknown hold, an argv, identity, image or layout
    /// mismatch, a wrong arm, a failed, contradicted or missing check, a forced value unsupported or not effective, a
    /// stale arm, a run that cannot be completed, a preflight FAIL, a block that cannot be set aside, blocks verdict
    /// cannot compare); 6 qualification failed (gate or bench exited non-zero, or an unpublishable receipt); 1 verdict
    /// FAIL or VOID, or PASS on a descriptive plan; 3 MORE (a stop on budget or hold included); 0 PASS, conformance
    /// passed. Exit 2 means the host or the inputs are wrong and an operator must fix them before any retry, so a
    /// failed check or forced value is 2 before or after the lease, in a qualify attempt too.
    Run {
        /// The plan (`sonde-llm plan`'s plan.json): copied to RUN/plan.json and pinned by sha256.
        #[arg(long)]
        plan: PathBuf,
        /// The profile the plan was made from (pinned by sha256).
        #[arg(long)]
        profile: PathBuf,
        /// The workload profile the plan was made from (pinned by sha256).
        #[arg(long)]
        workload: PathBuf,
        /// The host adapter executable; a relative path resolves against the cwd.
        #[arg(long, value_parser = existing_path)]
        adapter: PathBuf,
        /// The run directory; its name is the run id, and with the journal's nonce prefixes every lease key
        /// (`<run>.<nonce>.<attempt>`).
        #[arg(long, value_name = "RUN")]
        run_dir: PathBuf,
        /// Pairs to measure, at most the plan's pairs_high; 0 is the adapter conformance run.
        #[arg(long)]
        pairs: Option<usize>,
        /// Seconds the lease holds the host, enforced host-side. Default: measuring, the requested pairs priced from
        /// the plan +25 % when fully known; the conformance run, its own steps (both boots or a boot and a switch, two
        /// verifies at --verify-timeout, the restore) +25 %, when the plan prices each; else required. No step (boot,
        /// switch, block) starts that the remaining hold and the restore cannot cover.
        #[arg(long, value_name = "S")]
        hold: Option<f64>,
        /// Seconds a boot may wait in the host's queue before it starts.
        #[arg(long, value_name = "S", default_value_t = 600.0)]
        acquire_timeout: f64,
        /// Seconds a boot may take once the host is acquired.
        #[arg(long, value_name = "S", default_value_t = 1800.0)]
        boot_timeout: f64,
        /// Seconds a verify or a dry run may take.
        #[arg(long, value_name = "S", default_value_t = 60.0)]
        verify_timeout: f64,
        /// Seconds a restore may take; past it the restore is unknown and the cleanup outstanding.
        #[arg(long, value_name = "S", default_value_t = 600.0)]
        restore_timeout: f64,
        /// Qualify an eligible candidate: this build's `gate --strict`, then `bench --mode qualify` with that report
        /// and the boot's image digest, on the candidate's live boot (one boot per arm) or on a candidate-only boot
        /// under a new lease (same boot).
        #[arg(long)]
        qualify: bool,
        /// On clean success, skip the final daily-restore step so a chained next experiment can start immediately;
        /// on any error, failure, or signal/abort, always restore as before.
        #[arg(long)]
        keep_down: bool,
    },
    /// Make each of a host adapter's itemized checks fail on its own, before any downtime: `verify` once clean, then
    /// once per check it lists with `inject: <id>`. Only `verify`, on a lease key no run uses: no lease, no boot, no
    /// restore. Passes when the clean call lists at least one check and none failed, and each injected call fails
    /// exactly its check, keeps every other check's clean value and does not say ok overall. Rows on stdout, ids and
    /// details on stderr. Exits 0 every row passed; 1 a row failed, or no checks; 2 invalid input; 4 interrupted.
    AdapterTest {
        /// The host adapter executable; a relative path resolves against the cwd.
        #[arg(long, value_parser = existing_path)]
        adapter: PathBuf,
        /// The adapter's working directory, where each call leaves its request, reply and stderr (private).
        #[arg(long, value_name = "DIR")]
        out: PathBuf,
        /// Seconds each verify may take; past it the adapter's process group is killed and the row fails.
        #[arg(long, value_name = "S", default_value_t = 60.0)]
        verify_timeout: f64,
    },
    /// Offline and read-only: each attempt's state, outstanding cleanup and the next action. Exits 0; 5 with cleanup
    /// outstanding, or an attempt left open by a runner that is gone (reconcile needed); 2 when the journal cannot be
    /// read.
    Status {
        /// The run directory.
        #[arg(long, value_name = "RUN")]
        run_dir: PathBuf,
    },
}

/// The runner maps every error to its own exit code: none reaches `main`'s generic 1.
pub(super) async fn run_experiment(cmd: ExperimentCmd) -> i32 {
    use sonde_llm::experiment;
    match cmd {
        ExperimentCmd::Run {
            plan,
            profile,
            workload,
            adapter,
            run_dir,
            pairs,
            hold,
            acquire_timeout,
            boot_timeout,
            verify_timeout,
            restore_timeout,
            qualify,
            keep_down,
        } => {
            let timeouts = experiment::Timeouts {
                acquire_s: acquire_timeout,
                boot_s: boot_timeout,
                verify_s: verify_timeout,
                restore_s: restore_timeout,
            };
            let args = experiment::RunArgs {
                plan,
                profile,
                workload,
                adapter,
                run_dir,
                pairs,
                hold_s: hold,
                timeouts,
                qualify,
                keep_down,
            };
            experiment::run(args).await
        }
        ExperimentCmd::AdapterTest { adapter, out, verify_timeout } => {
            experiment::adapter_test::adapter_test(&adapter, &out, verify_timeout).await
        }
        ExperimentCmd::Status { run_dir } => experiment::status(&run_dir),
    }
}
