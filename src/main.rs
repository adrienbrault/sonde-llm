//! `sonde-llm` command line. Exit codes: 0 = PASS (or WARN without --strict), 1 = FAIL (or WARN under
//! --strict), 2 = invalid input or configuration, 3 = `verdict` needs another block pair.

mod cli;

use std::process::ExitCode;

use clap::Parser;

use cli::{Cli, Command, is_config};

fn main() -> ExitCode {
    let cli = Cli::parse();
    if let Command::JudgePython { function, inputs, timeout_s } = &cli.command {
        return ExitCode::from(sonde_llm::check::pyjudge::worker_main(function, inputs, *timeout_s) as u8);
    }
    let rt = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("FAIL: cannot start the runtime: {e}");
            return ExitCode::from(2);
        }
    };
    match rt.block_on(cli::dispatch(cli.command)) {
        Ok(code) => ExitCode::from(code as u8),
        Err(e) => {
            eprintln!("{}: {e:#}", if is_config(&e) { "invalid input" } else { "FAIL" });
            ExitCode::from(if is_config(&e) { 2 } else { 1 })
        }
    }
}

#[cfg(test)]
mod cli_parse_tests {
    use super::*;
    #[cfg(feature = "render")]
    use crate::cli::publish::run_history;
    use crate::cli::{Cli, Command, Release};
    use std::path::PathBuf;

    fn parse(args: &[&str]) -> Cli {
        Cli::try_parse_from(args).unwrap_or_else(|e| panic!("{args:?}: {e}"))
    }

    #[test]
    fn release_publish_accepts_image_as_image_id() {
        for flag in ["--image-id", "--image"] {
            let cli = parse(&[
                "sonde-llm",
                "release",
                "publish",
                flag,
                "sha256:abc",
                "--repo",
                "registry.example/org/recipe",
                "--allow-unqualified",
                "--dry-run",
            ]);
            let Command::Release(release) = cli.command else {
                panic!("parsed a different command");
            };
            let Release::Publish { image_id, repo, dry_run, .. } = *release else {
                panic!("parsed a different release subcommand");
            };
            assert_eq!(
                (image_id.as_str(), repo.as_str(), dry_run),
                ("sha256:abc", "registry.example/org/recipe", true)
            );
        }
    }

    #[test]
    fn bench_accepts_out_as_receipt_out() {
        for flag in ["--receipt-out", "--out"] {
            let cli = parse(&["sonde-llm", "bench", "--base-url", "http://127.0.0.1:9/v1", flag, "block.json"]);
            let Command::Bench(bench) = cli.command else {
                panic!("parsed a different command");
            };
            assert_eq!(bench.receipt_out, PathBuf::from("block.json"));
        }
    }

    #[test]
    fn boot_audit_profile_is_optional() {
        let bare = parse(&["sonde-llm", "boot-audit", "boot.log"]);
        let Command::BootAudit { profile, log, log_flag, .. } = bare.command else {
            panic!("parsed a different command");
        };
        assert!(profile.is_none());
        assert_eq!(log, Some(PathBuf::from("boot.log")));
        assert!(log_flag.is_none());
        let with = parse(&["sonde-llm", "boot-audit", "boot.log", "--profile", "profile.json"]);
        let Command::BootAudit { profile, .. } = with.command else {
            panic!("parsed a different command");
        };
        assert_eq!(profile, Some(PathBuf::from("profile.json")));
        let flagged = parse(&["sonde-llm", "boot-audit", "--log", "boot.log"]);
        let Command::BootAudit { log, log_flag, .. } = flagged.command else {
            panic!("parsed a different command");
        };
        assert!(log.is_none());
        assert_eq!(log_flag, Some(PathBuf::from("boot.log")));
    }

    #[test]
    fn verdict_accepts_baseline_alias() {
        let cli = parse(&["sonde-llm", "verdict", "--guard", "--baseline", "r20", "a.json", "b.json"]);
        let Command::Verdict(verdict) = cli.command else {
            panic!("parsed a different command");
        };
        assert_eq!(verdict.base, "r20");
        assert!(verdict.guard);
    }

    #[cfg(feature = "render")]
    #[test]
    fn history_rejects_svg_file_as_chart_out() {
        let tmp = tempfile::tempdir().unwrap();
        let err = run_history(tmp.path().to_path_buf(), None, None, Some(tmp.path().join("release-history.svg")), None)
            .unwrap_err();
        assert!(err.to_string().contains("--chart-out expects an output directory"), "{err}");
    }
}
