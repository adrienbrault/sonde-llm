#!/usr/bin/env bash
# Prints the Homebrew formula for one release from its SHA256SUMS: a binary formula over the four release tarballs,
# so `brew install <owner>/tap/sonde-llm` downloads the published build instead of compiling it.
#   usage: scripts/homebrew-formula.sh <version> <SHA256SUMS> [owner/repo]
set -euo pipefail
version=${1:?version (without the v)}
sums=${2:?SHA256SUMS file}
repo=${3:-${GITHUB_REPOSITORY:-adrienbrault/sonde-llm}}

# One url/sha256 pair; a target missing from SHA256SUMS fails the script.
stanza() {
  local file="sonde-llm-$1.tar.gz" hash
  hash=$(awk -v f="$file" '$2 == f || $2 == "*" f { print $1 }' "$sums")
  [[ "$hash" =~ ^[0-9a-f]{64}$ ]] || { echo "no sha256 for $file in $sums" >&2; return 1; }
  printf '      url "https://github.com/%s/releases/download/v%s/%s"\n      sha256 "%s"' "$repo" "$version" "$file" "$hash"
}
# Built before printing: an assignment fails the script under `set -e`, a substitution inside the heredoc would not.
mac_arm=$(stanza aarch64-apple-darwin)
mac_intel=$(stanza x86_64-apple-darwin)
linux_arm=$(stanza aarch64-unknown-linux-musl)
linux_intel=$(stanza x86_64-unknown-linux-musl)

cat <<EOF
class SondeLlm < Formula
  desc "Qualify, gate, benchmark and release OpenAI-compatible LLM servers"
  homepage "https://github.com/$repo"
  version "$version"
  license "MIT"

  on_macos do
    on_arm do
$mac_arm
    end
    on_intel do
$mac_intel
    end
  end

  on_linux do
    on_arm do
$linux_arm
    end
    on_intel do
$linux_intel
    end
  end

  def install
    bin.install "sonde-llm"
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/sonde-llm --version")
  end
end
EOF
