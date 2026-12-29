//! Judge model-written Python by behaviour, in the Monty sandbox.
//!
//! The completion is untrusted model output. It runs in [Monty](https://github.com/pydantic/monty), a
//! Python interpreter written in Rust that has no ambient access to files, environment or network. Monty runs in
//! a worker subprocess (`sonde-llm __judge-python`), so that an abort inside the interpreter (stack or
//! allocator) ends only the worker. The parent kills the worker at the deadline. Every failure to prepare,
//! start or finish the worker becomes a category of this one check, never an error of the caller.

use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use monty::MontyRun;
use monty_types::{CompileOptions, MontyObject, PrintWriter, ResourceLimits, ResourceTracker};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// Hidden CLI subcommand the parent re-executes itself with.
pub const WORKER_COMMAND: &str = "__judge-python";

/// What one call returned: an int, or a short description of anything else.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
pub enum Outcome {
    Int(i64),
    Other(String),
}

impl std::fmt::Display for Outcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Outcome::Int(i) => write!(f, "{i}"),
            Outcome::Other(s) => write!(f, "{s:?}"),
        }
    }
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct WorkerReply {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    values: Option<Vec<Outcome>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    category: Option<String>,
}

fn driver(source: &str, name: &str) -> String {
    format!(
        "{source}\n\ndef sonde_llm_judge(values):\n    out = []\n    for v in values:\n        try:\n            r = {name}(v)\n        \
         except Exception as e:\n            out.append('raised ' + type(e).__name__)\n            continue\n        \
         if type(r) is int:\n            out.append('int ' + str(r))\n        else:\n            \
         out.append('value ' + type(r).__name__ + ' ' + repr(r)[:40])\n    return out\n\nsonde_llm_judge(sonde_llm_inputs)\n"
    )
}

fn safe_timeout_s(timeout_s: f64) -> f64 {
    if timeout_s.is_finite() { timeout_s.clamp(0.1, 5.0) } else { 5.0 }
}

/// Run `name(x)` for each input inside Monty, in this process. Err(category) when the source does not
/// compile, the definition raises, or a limit is hit.
pub fn judge_in_process(source: &str, name: &str, inputs: &[i64], timeout_s: f64) -> Result<Vec<Outcome>, String> {
    if !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') || name.is_empty() {
        return Err("invalid function name".into());
    }
    let timeout_s = safe_timeout_s(timeout_s);
    let code = driver(source, name);
    let limits = ResourceLimits {
        max_feed_duration: Some(Duration::from_secs_f64(timeout_s)),
        max_turn_duration: Some(Duration::from_secs_f64(timeout_s)),
        max_memory: Some(64 << 20),
        max_recursion_depth: 200,
        ..ResourceLimits::default()
    };
    let mut run = MontyRun::new(code, "completion.py", vec!["sonde_llm_inputs".to_string()], CompileOptions::default())
        .map_err(|_| "does not compile".to_string())?;
    let inputs = MontyObject::list(inputs.iter().map(|x| MontyObject::int(*x)));
    let result = run.run(vec![inputs], ResourceTracker::new(limits), PrintWriter::Disabled).map_err(|e| {
        let s = e.to_string();
        if s.contains("time limit") {
            "timed out".to_string()
        } else {
            let kind = s
                .split(|c: char| c == ':' || c.is_whitespace())
                .find(|w| w.ends_with("Error") || w.ends_with("Exception"));
            format!("run raised {}", kind.unwrap_or("an exception"))
        }
    })?;
    let items = result.as_ref().items().ok_or_else(|| "no result".to_string())?;
    let mut out = Vec::new();
    for item in items {
        let s = item.as_str().ok_or_else(|| "no result".to_string())?.to_string();
        out.push(match s.strip_prefix("int ").and_then(|n| n.parse::<i64>().ok()) {
            Some(i) => Outcome::Int(i),
            None => Outcome::Other(s.strip_prefix("value ").unwrap_or(&s).chars().take(60).collect()),
        });
    }
    Ok(out)
}

/// Run `judge_in_process` on a worker thread with a bounded stack (32 MiB, falling back to 8 MiB or the OS default
/// under tight `RLIMIT_AS` containers) so Monty's recursion limit (200) never overflows a 2 MiB default thread stack
/// without reserving 256 MiB of virtual address space.
fn spawn_judged(source: String, name: String, inputs: Vec<i64>, timeout_s: f64) -> Result<Vec<Outcome>, String> {
    for size in [Some(32 << 20), Some(8 << 20), None] {
        let mut builder = std::thread::Builder::new();
        if let Some(bytes) = size {
            builder = builder.stack_size(bytes);
        }
        let (s, n, i) = (source.clone(), name.clone(), inputs.clone());
        if let Ok(handle) = builder.spawn(move || judge_in_process(&s, &n, &i, timeout_s)) {
            return handle.join().unwrap_or_else(|_| Err("interpreter panicked".into()));
        }
    }
    Err("could not spawn judge thread".into())
}

/// Best-effort OS memory ceiling applied inside the isolated `__judge-python` worker subprocess so a corrupted
/// model output (e.g. `1 << (10**9)`) cannot spike multi-GB host RAM before the wall-clock timeout kills the child.
#[cfg(unix)]
fn apply_worker_memory_limit() {
    const CAP_BYTES: libc::rlim_t = 512 * 1024 * 1024;
    // Leave `resource` inferred so this compiles across macOS/musl (`c_int`) and Linux glibc (`__rlimit_resource_t`).
    let clamp = |resource| {
        let mut cur = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        // SAFETY: `getrlimit` / `setrlimit` operate on a valid stack `rlimit` struct for the current worker process.
        unsafe {
            if libc::getrlimit(resource, &mut cur) == 0 {
                let target = CAP_BYTES.min(cur.rlim_max);
                if cur.rlim_cur > target {
                    cur.rlim_cur = target;
                    let _ = libc::setrlimit(resource, &cur);
                }
            }
        }
    };
    clamp(libc::RLIMIT_DATA);
    #[cfg(target_os = "linux")]
    clamp(libc::RLIMIT_AS);
}

/// Worker entry point: source on stdin, one JSON reply on stdout.
pub fn worker_main(name: &str, inputs: &[i64], timeout_s: f64) -> i32 {
    #[cfg(unix)]
    apply_worker_memory_limit();
    let mut source = String::new();
    if std::io::Read::read_to_string(&mut std::io::stdin().take_limit(1 << 20), &mut source).is_err() {
        return 2;
    }
    let reply = spawn_judged(source, name.to_string(), inputs.to_vec(), timeout_s);
    let reply = match reply {
        Ok(values) => WorkerReply { values: Some(values), category: None },
        Err(c) => WorkerReply { values: None, category: Some(c) },
    };
    println!("{}", serde_json::to_string(&reply).unwrap_or_default());
    0
}

trait TakeLimit: std::io::Read + Sized {
    fn take_limit(self, n: u64) -> std::io::Take<Self> {
        std::io::Read::take(self, n)
    }
}
impl<R: std::io::Read> TakeLimit for R {}

/// Run the judge in a worker subprocess of `exe` (normally this sonde-llm binary), or in this process when
/// `exe` is None (library use; an interpreter abort then ends the caller too).
pub async fn judge(
    source: &str,
    name: &str,
    inputs: &[i64],
    timeout_s: f64,
    exe: Option<&Path>,
) -> Result<Vec<Outcome>, String> {
    let Some(exe) = exe else {
        let (s, n, i) = (source.to_string(), name.to_string(), inputs.to_vec());
        return tokio::task::spawn_blocking(move || spawn_judged(s, n, i, timeout_s))
            .await
            .unwrap_or_else(|_| Err("interpreter task failed".into()));
    };
    let timeout_s = safe_timeout_s(timeout_s);
    let inputs_arg = inputs.iter().map(i64::to_string).collect::<Vec<_>>().join(",");
    let mut child = match tokio::process::Command::new(exe)
        .arg(WORKER_COMMAND)
        .arg("--function")
        .arg(name)
        .arg(format!("--inputs={inputs_arg}"))
        .arg(format!("--timeout-s={timeout_s}"))
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return Err(format!("could not run the worker ({})", e.kind())),
    };
    let wall = Duration::from_secs_f64(timeout_s + 5.0);
    let run = async {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(source.as_bytes()).await;
        }
        let mut out = String::new();
        if let Some(mut stdout) = child.stdout.take() {
            let _ = stdout.read_to_string(&mut out).await;
        }
        let status = child.wait().await;
        (out, status)
    };
    let (out, status) = match tokio::time::timeout(wall, run).await {
        Ok(r) => r,
        Err(_) => return Err("timed out".into()),
    };
    match serde_json::from_str::<WorkerReply>(out.trim().lines().last().unwrap_or("")) {
        Ok(WorkerReply { values: Some(v), .. }) => Ok(v),
        Ok(WorkerReply { category: Some(c), .. }) => Err(c),
        _ => {
            #[cfg(unix)]
            if let Ok(s) = &status {
                use std::os::unix::process::ExitStatusExt;
                if let Some(sig) = s.signal() {
                    return Err(format!("worker killed by signal {sig} (stack or memory limit)"));
                }
            }
            Err(format!("worker exited {} without a result", status.ok().and_then(|s| s.code()).unwrap_or(-1)))
        }
    }
}

/// (source, ended): prompt + completion cut at the first top-level line after the function definition;
/// ended is false when no such line came (the body may continue past the response).
pub fn function_source(prompt: &str, completion: &str) -> (String, bool) {
    let all = format!("{prompt}{completion}");
    let lines: Vec<&str> = all.split('\n').collect();
    for (i, line) in lines.iter().enumerate().skip(1) {
        if !line.trim().is_empty() && !line.starts_with(char::is_whitespace) {
            return (format!("{}\n", lines[..i].join("\n")), true);
        }
    }
    (format!("{}\n", lines.join("\n")), false)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROMPT: &str = "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n";

    fn run(body: &str) -> Result<Vec<Outcome>, String> {
        let (src, _) = function_source(PROMPT, body);
        judge_in_process(&src, "fibonacci", &[0, 1, 2, 7], 0.2)
    }

    fn ints(v: &[i64]) -> Vec<Outcome> {
        v.iter().map(|x| Outcome::Int(*x)).collect()
    }

    #[test]
    fn correct_bodies_pass() {
        let iterative = "    if n < 0:\n        raise ValueError(f\"n must be >= 0, got {n}\")\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n";
        assert_eq!(run(iterative), Ok(ints(&[0, 1, 1, 13])));
        let recursive = "    if n <= 1:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n\nprint(fibonacci(10))\n";
        assert_eq!(run(recursive), Ok(ints(&[0, 1, 1, 13])));
        let with_import =
            "    import math\n    phi = (1 + math.sqrt(5)) / 2\n    return round(phi ** n / math.sqrt(5))\n";
        assert_eq!(run(with_import), Ok(ints(&[0, 1, 1, 13])));
    }

    #[test]
    fn wrong_or_hostile_bodies_fail() {
        assert_eq!(run("    return 42\n"), Ok(ints(&[42, 42, 42, 42])));
        assert_eq!(run("    return fibonacci(n - 1)\n").unwrap()[0], Outcome::Other("raised RecursionError".into()));
        assert_eq!(run("    while True:\n        pass\n"), Err("timed out".into()));
        // No host file access: the call fails (and cannot be caught by the sandboxed code itself).
        let hostile =
            run("    try:\n        return len(open('/etc/passwd').read())\n    except Exception:\n        return 0\n");
        assert!(matches!(&hostile, Err(c) if c.starts_with("run raised")), "{hostile:?}");
        assert_eq!(run("    return n +\n"), Err("does not compile".into()));
    }

    #[test]
    fn function_source_cuts_at_top_level() {
        let (src, ended) = function_source(PROMPT, "    return n\n\nprint(1)\n");
        assert!(ended);
        assert!(!src.contains("print"));
    }

    #[test]
    fn non_finite_timeout_and_negative_inputs_do_not_panic() {
        let (src, _) = function_source("def double(n):\n", "    return n * 2\n");
        assert_eq!(judge_in_process(&src, "double", &[-3, -1, 0, 4], f64::NAN), Ok(ints(&[-6, -2, 0, 8])));
        assert_eq!(judge_in_process(&src, "double", &[-2], f64::INFINITY), Ok(ints(&[-4])));
    }
}
