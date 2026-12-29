# Fast 3-tier dev & release workflow for sonde-llm.
# Inner loop sets SONDE_LLM_BUILD=dev so build.rs skips git status and avoids relink hash churn;
# `qc` and `install` leave SONDE_LLM_BUILD unset so receipts and installed binaries stamp the real commit.

set shell := ["bash", "-euo", "pipefail", "-c"]

# List available recipes.
default:
    @just --list

# Fast inner loop: targeted library unit tests via nextest with stable build hash.
fast *filter:
    SONDE_LLM_BUILD=dev cargo nextest run --lib --all-features {{filter}}

# Fast clippy check across all targets/features with stable build hash.
check:
    SONDE_LLM_BUILD=dev cargo clippy --all-targets --all-features -- -D warnings

# Run any filtered unit or integration tests via nextest with stable build hash.
test *args:
    SONDE_LLM_BUILD=dev cargo nextest run --all-features {{args}}

# Full pre-commit quality gate (fmt, clippy, lean check, all tests, hygiene).
qc:
    ./scripts/qc.sh

# Build a clean release binary and atomically install to ~/.local/bin/sonde-llm (refuses -dirty).
install:
    #!/usr/bin/env bash
    set -euo pipefail
    cargo build --release --locked
    ver=$(./target/release/sonde-llm --version)
    echo "$ver"
    if [[ "$ver" == *-dirty* ]]; then
        echo "refusing to install a dirty binary ($ver); commit changes first" >&2
        exit 1
    fi
    mkdir -p "$HOME/.local/bin"
    install -m 755 target/release/sonde-llm "$HOME/.local/bin/sonde-llm.tmp"
    mv -f "$HOME/.local/bin/sonde-llm.tmp" "$HOME/.local/bin/sonde-llm"
    "$HOME/.local/bin/sonde-llm" --version

# Verify version, CHANGELOG.md entry, and full qc.sh before signing a release tag.
release-check version:
    #!/usr/bin/env bash
    set -euo pipefail
    crate_ver=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
    if [[ "$crate_ver" != "{{version}}" ]]; then
        echo "Cargo.toml version ($crate_ver) != {{version}}" >&2
        exit 1
    fi
    if ! grep -q "^## \[v{{version}}\]" CHANGELOG.md; then
        echo "CHANGELOG.md is missing a '## [v{{version}}]' section" >&2
        exit 1
    fi
    ./scripts/qc.sh

# Sign tag v<version>, push main + tag, install clean binary, and list GitHub runs to watch.
release-tag version: (release-check version)
    #!/usr/bin/env bash
    set -euo pipefail
    if ! git diff --quiet || ! git diff --cached --quiet; then
        echo "working tree is not clean; commit changes before tagging v{{version}}" >&2
        exit 1
    fi
    git tag -s "v{{version}}" -m "sonde-llm v{{version}}"
    git push origin main "v{{version}}"
    just install
    sleep 3
    gh run list --limit 4 --json databaseId,workflowName,headBranch,status -q '.[] | "\(.databaseId) | \(.workflowName) | \(.headBranch) | \(.status)"'

# Remove only sonde-llm's own stale build artifacts while preserving compiled dependencies & sccache.
clean-crate:
    cargo clean -p sonde-llm
    @command -v sccache >/dev/null && sccache --show-stats || true
