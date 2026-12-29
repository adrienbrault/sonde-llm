use super::*;

/// The listener a TabbyAPI config gets from `network.port` or `--port`; neither leaves it unresolved.
pub(super) fn tabby_port(port: Option<&(Arg, usize)>, at: usize) -> (Arg, usize) {
    port.cloned().unwrap_or_else(|| (Arg::Value(marker("port:neither network.port nor --port")), at))
}

pub(super) type Argv = Vec<(String, usize)>;

pub(super) static YAML_KEY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^  (\w+):\s*(.*?)\s*$").expect("valid regex"));

pub(super) fn push_fields(env: &mut Env, w: &brush_parser::ast::Word, fallback: usize, argv: &mut Argv) {
    let at = line(w).unwrap_or(fallback);
    argv.extend(expand(env, &w.value, Mode::Fields).into_iter().map(|f| (f, at)));
}

/// `NAME=value` as `env` reads it.
pub(super) fn env_pair(w: &str) -> Option<(String, String)> {
    let (k, v) = w.split_once('=')?;
    is_name(k).then(|| (k.to_string(), v.to_string()))
}

/// `docker run` options that take no value; every other option takes one unless written `--opt=value`.
pub(super) fn docker_switch(a: &str) -> bool {
    matches!(
        a,
        "--rm"
            | "--detach"
            | "--init"
            | "--privileged"
            | "--read-only"
            | "--interactive"
            | "--tty"
            | "--publish-all"
            | "--quiet"
            | "--no-healthcheck"
            | "--oom-kill-disable"
            | "--help"
    ) || (a.len() > 1 && !a.starts_with("--") && a[1..].chars().all(|c| "dtiPq".contains(c)))
}

/// A valued short option written attached: `-p8000:80`, `-eNAME=VALUE`, `-vSRC:DST`. One word, never a value.
pub(super) fn attached_short(a: &str) -> bool {
    let mut chars = a.chars();
    chars.next() == Some('-') && chars.next().is_some_and(|c| c != '-' && "acehlmpuvw".contains(c)) && a.len() > 2
}

/// `docker run -p [ip:]host:container[/proto]`: container port → the host port it is published on.
pub(super) fn published(docker: &[(String, usize)]) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let mut words = docker.iter().map(|(w, _)| w.as_str());
    while let Some(w) = words.next() {
        let spec = match w {
            "-p" | "--publish" => words.next(),
            _ => w.strip_prefix("--publish=").or_else(|| w.strip_prefix("-p").filter(|s| !s.is_empty())),
        };
        let Some(spec) = spec else { continue };
        let spec = spec.split('/').next().unwrap_or(spec);
        if let [container, host, ..] = spec.rsplitn(3, ':').collect::<Vec<_>>()[..]
            && !host.is_empty()
        {
            out.insert(container.to_string(), host.to_string());
        }
    }
    out
}

/// `docker|podman [container] run OPTIONS IMAGE ...`: (index of its first option, index just past the image).
pub(super) fn container_run(argv: &[(String, usize)]) -> Option<(usize, usize)> {
    if !matches!(basename(&argv.first()?.0), "docker" | "podman") {
        return None;
    }
    let word = |n: usize| argv.get(n).map(|(w, _)| w.as_str());
    let run = match (word(1), word(2)) {
        (Some("run"), _) => 2,
        (Some("container"), Some("run")) => 3,
        _ => return None,
    };
    Some((run, (run + after_image(&argv[run..])).min(argv.len())))
}

/// The value of `docker run` option `long` (or `short`) in `docker`, the options before the image; each occurrence.
pub(super) fn docker_values<'w>(
    docker: &'w [(String, usize)],
    long: &str,
    short: Option<&str>,
) -> Vec<&'w (String, usize)> {
    let mut out = Vec::new();
    let mut words = docker.iter();
    while let Some(item) = words.next() {
        let w = item.0.as_str();
        if w == long || Some(w) == short {
            out.extend(words.next());
        } else if w.strip_prefix(long).is_some_and(|v| v.starts_with('=')) {
            out.push(item);
        } else if let Some(short) = short
            && let Some(value) = w.strip_prefix(short)
            && !value.is_empty()
            && !value.starts_with('-')
        {
            // `-eNAME=VALUE`, `-vSRC:DST`: a valued short option written attached.
            out.push(item);
        }
    }
    out
}

/// The value of a `docker_values` word: `--opt=value` or `-oVALUE` written in one word, else the word itself.
pub(super) fn option_value(w: &str, long: &str, short: Option<&str>) -> String {
    w.strip_prefix(long)
        .and_then(|v| v.strip_prefix('='))
        .or_else(|| short.and_then(|s| w.strip_prefix(s)))
        .unwrap_or(w)
        .to_string()
}

/// What a container bind-mounts (`-v SRC:DST[:opts]`, `--volume`, `--mount type=bind,source=SRC,target=DST`):
/// (source, destination, line). An anonymous `-v DST` persists nothing across containers and is left out.
pub(super) fn bind_mounts(docker: &[(String, usize)]) -> Vec<(String, String, usize)> {
    let volumes = docker_values(docker, "--volume", Some("-v")).into_iter().filter_map(|(w, l)| {
        let spec = option_value(w, "--volume", Some("-v"));
        let mut parts = spec.splitn(3, ':');
        let src = parts.next().filter(|s| !s.is_empty())?;
        let dst = parts.next().filter(|s| !s.is_empty())?;
        Some((src.to_string(), dst.to_string(), *l))
    });
    let mounts = docker_values(docker, "--mount", None).into_iter().filter_map(|(w, l)| {
        let spec = option_value(w, "--mount", None);
        let field = |keys: &[&str]| {
            spec.split(',').find_map(|kv| keys.iter().find_map(|k| kv.strip_prefix(k)?.strip_prefix('=')))
        };
        let source =
            field(&["source", "src"]).filter(|s| !s.is_empty() && spec.split(',').any(|kv| kv == "type=bind"))?;
        let target = field(&["target", "destination", "dst"]).filter(|t| !t.is_empty())?;
        Some((source.to_string(), target.to_string(), *l))
    });
    volumes.chain(mounts).collect()
}

/// Host paths a container bind-mounts.
pub(super) fn bind_sources(docker: &[(String, usize)]) -> Vec<String> {
    bind_mounts(docker).into_iter().map(|(source, _, _)| source).collect()
}

/// The image, mounts and environment of `docker`: a container's options followed by its image.
pub(super) fn container_facts(docker: &[(String, usize)]) -> Option<Container> {
    let (image, options) = docker.split_last().filter(|(image, _)| !image.0.starts_with('-'))?;
    let mut env = BTreeMap::new();
    for (w, l) in docker_values(options, "--env", Some("-e")) {
        let pair = option_value(w, "--env", Some("-e"));
        let (name, value) = match pair.split_once('=') {
            Some((n, v)) => (n.to_string(), v.to_string()),
            None => (pair.clone(), marker(&format!("{pair}:host-environment"))),
        };
        env.insert(name, (value, *l));
    }
    Some(Container {
        image: image.clone(),
        mounts: bind_mounts(options),
        env,
        env_file: !docker_values(options, "--env-file", None).is_empty(),
    })
}

/// The command line a container runs: its `--entrypoint`, then the words after its image.
pub(super) fn container_command(argv: &[(String, usize)], (run, image_end): (usize, usize)) -> Argv {
    let entry = docker_values(&argv[run..image_end], "--entrypoint", None).last().map(|(w, l)| {
        let w = w.strip_prefix("--entrypoint=").unwrap_or(w);
        (w.to_string(), *l)
    });
    entry.into_iter().chain(argv[image_end..].iter().cloned()).collect()
}

/// Where the program of a command line is: the command, then the script an interpreter (`bash`, `sh`, `python*`)
/// runs, unless it runs `-c` code.
pub(super) fn program_words(line: &[(String, usize)]) -> Vec<usize> {
    let Some((cmd, _)) = line.first() else { return Vec::new() };
    let interpreter = matches!(basename(cmd), "bash" | "sh") || basename(cmd).starts_with("python");
    let script = line.iter().skip(1).position(|(w, _)| !w.starts_with('-') || w == "-c").map(|i| i + 1);
    std::iter::once(0).chain(script.filter(|&i| interpreter && line[i].0 != "-c")).collect()
}

/// TabbyAPI network options no row reads: they override neither the listener port nor a model setting.
pub(super) const TABBY_NETWORK: &[&str] = &["--host", "--disable-auth"];

/// `$1`... become `args`; unknown when one of them is (an unresolved word may stand for several, or none).
pub(super) fn set_args(env: &mut Env, args: &[(String, usize)]) {
    let value = if args.iter().any(|(w, _)| is_unresolved(w)) {
        Val::Str(marker("@:unresolved_arguments"))
    } else {
        Val::Arr(args.iter().map(|(w, _)| w.clone()).collect())
    };
    env.insert(ARGS.into(), value);
}

pub(super) static LOOP_JUMP: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(break|continue)\b").expect("valid regex"));

/// The words a `for` runs over when they are exact: none unresolved or a pattern (globs and braces are not expanded
/// here), at most [`MAX_ITERATIONS`], and no `break`/`continue` in its body. The list is expanded once, as bash does.
pub(super) fn for_words(env: &mut Env, f: &ForClauseCommand) -> Option<Vec<String>> {
    if LOOP_JUMP.is_match(&f.body.to_string()) {
        return None;
    }
    let words: Vec<String> = match &f.values {
        Some(values) => values.iter().flat_map(|w| expand(env, &w.value, Mode::Fields)).collect(),
        None => match env.get(ARGS) {
            Some(Val::Arr(args)) => args.clone(),
            _ => return None,
        },
    };
    let exact = |w: &String| !is_unresolved(w) && !w.contains(['*', '?', '[', '{']);
    (words.len() <= MAX_ITERATIONS && words.iter().all(exact)).then_some(words)
}

/// Index just past the image in `docker run` arguments: the engine's argv starts there.
pub(super) fn after_image(args: &[(String, usize)]) -> usize {
    let mut i = 0;
    while let Some((a, _)) = args.get(i) {
        // `--` ends the options: the next word is the image.
        if a == "--" {
            return (i + 2).min(args.len());
        }
        if !a.starts_with('-') {
            return i + 1;
        }
        i += if a.contains('=') || docker_switch(a) || attached_short(a) { 1 } else { 2 };
    }
    args.len()
}

/// The TabbyAPI entrypoint: `python* main.py`, or a `tabbyapi` command. A validator that reads the same config does
/// not serve it.
pub(super) fn tabby_entrypoint(line: &[(String, usize)]) -> bool {
    let Some((cmd, _)) = line.first() else { return false };
    let base = basename(cmd);
    base.starts_with("tabby") || (base.starts_with("python") && line.iter().any(|(w, _)| basename(w) == "main.py"))
}

/// A container command that runs shell code with `-c`: one simple command is read, anything else is refused.
pub(super) enum ShellCode<'a> {
    NotShell,
    Simple(&'a str),
    Complex(String),
}

/// `bash|sh [flags] -c CODE`: the code when exactly one word follows a `-c`-bearing flag. A script path (no `-c`)
/// is not shell code here.
pub(super) fn shell_code(command: &[(String, usize)]) -> ShellCode<'_> {
    let Some((prog, _)) = command.first() else { return ShellCode::NotShell };
    if !matches!(basename(prog), "bash" | "sh") {
        return ShellCode::NotShell;
    }
    let mut i = 1;
    let mut found = false;
    while let Some((w, _)) = command.get(i) {
        if w == "-c" || (w.starts_with('-') && !w.starts_with("--") && w[1..].contains('c')) {
            found = true;
            i += 1;
            break;
        }
        if w.starts_with('-') {
            i += 1;
            continue;
        }
        return ShellCode::NotShell;
    }
    if !found {
        return ShellCode::NotShell;
    }
    match command.get(i) {
        Some((code, _)) if i + 1 == command.len() => ShellCode::Simple(code),
        Some(_) => ShellCode::Complex("the -c string has words after it".into()),
        None => ShellCode::Complex("the -c flag has no string".into()),
    }
}

/// The words of shell code that is exactly one simple command with literal words. Anything else — a pipeline, a
/// redirect, an assignment, an expansion this analysis cannot resolve — is refused with the reason, never guessed.
pub(super) fn simple_shell_words(code: &str, at: usize) -> Result<Argv, String> {
    let program = Parser::new(BufReader::new(code.as_bytes()), &options())
        .parse_program()
        .map_err(|e| format!("the code does not parse ({e})"))?;
    if program.complete_commands.len() != 1 {
        return Err("it holds more than one command".into());
    }
    let list = &program.complete_commands[0];
    if list.0.len() != 1 {
        return Err("it holds more than one command".into());
    }
    let and_or = &list.0[0].0;
    if !and_or.additional.is_empty() {
        return Err("it joins commands with && or ||".into());
    }
    let pipeline = &and_or.first;
    if pipeline.bang || pipeline.timed.is_some() || pipeline.seq.len() != 1 {
        return Err("it is a pipeline, negated or timed".into());
    }
    let Command::Simple(s) = &pipeline.seq[0] else { return Err("it is not one simple command".into()) };
    if s.prefix.as_ref().is_some_and(|p| !p.0.is_empty()) {
        return Err("it assigns variables before its command".into());
    }
    let mut env = Env::new();
    let mut argv = Argv::new();
    if let Some(w) = &s.word_or_name {
        argv.extend(expand(&mut env, &w.value, Mode::Fields).into_iter().map(|f| (f, at)));
    }
    for item in s.suffix.iter().flat_map(|x| &x.0) {
        match item {
            CommandPrefixOrSuffixItem::Word(w) => {
                argv.extend(expand(&mut env, &w.value, Mode::Fields).into_iter().map(|f| (f, at)));
            }
            CommandPrefixOrSuffixItem::IoRedirect(_) => return Err("it redirects its command".into()),
            CommandPrefixOrSuffixItem::ProcessSubstitution(..) => {
                return Err("it holds a process substitution".into());
            }
            CommandPrefixOrSuffixItem::AssignmentWord(..) => return Err("it assigns a variable".into()),
        }
    }
    if argv.iter().any(|(w, _)| is_unresolved(w)) {
        return Err("it expands a variable this analysis cannot resolve".into());
    }
    if argv.is_empty() {
        return Err("it names no command".into());
    }
    Ok(argv)
}

/// vLLM's short options the rows read, as its parser expands them: `-tp`, `-cc`, `-sc` (with `=value` or `.key`), and
/// `-O3`, `-O=3` or `-O 3` for the optimization level.
pub(super) fn long_option(a: &str) -> Option<String> {
    if a == "-O" {
        return Some("--optimization-level".into());
    }
    if let Some(level) = a.strip_prefix("-O") {
        return Some(format!("--optimization-level={}", level.strip_prefix('=').unwrap_or(level)));
    }
    [("-tp", "--tensor-parallel-size"), ("-cc", "--compilation-config"), ("-sc", "--speculative-config")]
        .into_iter()
        .find_map(|(short, long)| {
            let rest = a.strip_prefix(short)?;
            (rest.is_empty() || rest.starts_with(['=', '.'])).then(|| format!("{long}{rest}"))
        })
}

/// vLLM list options (`nargs="+"`): every following word up to the next option is the value.
pub(super) const LIST_FLAGS: &[&str] = &["--cudagraph-capture-sizes"];

/// SGLang short/alias options normalized to their canonical long spellings.
pub(super) fn sglang_option(a: &str) -> Option<String> {
    [
        ("--tp", "--tensor-parallel-size"),
        ("--tp-size", "--tensor-parallel-size"),
        ("--pp", "--pipeline-parallel-size"),
        ("--pp-size", "--pipeline-parallel-size"),
        ("--dp", "--data-parallel-size"),
        ("--dp-size", "--data-parallel-size"),
        ("--model", "--model-path"),
    ]
    .into_iter()
    .find_map(|(alias, long)| {
        let rest = a.strip_prefix(alias)?;
        (rest.is_empty() || rest.starts_with('=')).then(|| format!("{long}{rest}"))
    })
}

/// `llama-server` short options normalized to their long forms so preflight reads `-c`, `-np`, `-ctk`, `-ctv`, etc.
pub(super) fn llama_cpp_option(a: &str) -> Option<String> {
    [
        ("-c", "--ctx-size"),
        ("-np", "--parallel"),
        ("-m", "--model"),
        ("-ngl", "--n-gpu-layers"),
        ("-fa", "--flash-attn"),
        ("-ctk", "--cache-type-k"),
        ("-ctv", "--cache-type-v"),
        ("-b", "--batch-size"),
        ("-ub", "--ubatch-size"),
        ("-a", "--alias"),
        ("-kvu", "--kv-unified"),
    ]
    .into_iter()
    .find_map(|(short, long)| {
        let rest = a.strip_prefix(short)?;
        (rest.is_empty() || rest.starts_with('=')).then(|| format!("{long}{rest}"))
    })
}

pub(super) fn sglang_flags(args: &[(String, usize)]) -> BTreeMap<String, (Arg, usize)> {
    let norm: Vec<(String, usize)> = args
        .iter()
        .map(|(a, at)| {
            let dashed = if a.starts_with("--") { a.replace('_', "-") } else { a.clone() };
            (sglang_option(&dashed).unwrap_or(dashed), *at)
        })
        .collect();
    flags_inner(&norm, false)
}

pub(super) fn llama_cpp_flags(args: &[(String, usize)]) -> BTreeMap<String, (Arg, usize)> {
    let norm: Vec<(String, usize)> = args
        .iter()
        .map(|(a, at)| {
            let mapped = llama_cpp_option(a)
                .unwrap_or_else(|| if a.starts_with("--") { a.replace('_', "-") } else { a.clone() });
            (mapped, *at)
        })
        .collect();
    flags_inner(&norm, true)
}

/// Engine flags; a later occurrence wins, as in argparse. vLLM's other spellings read as its parser reads them: `_` is
/// `-` in a name, short options name their long form, and `--key.sub value` words fold into one JSON `--key` placed
/// after every other argument.
pub(super) fn flags(args: &[(String, usize)]) -> BTreeMap<String, (Arg, usize)> {
    let args: Vec<(String, usize)> =
        args.iter().map(|(a, at)| (long_option(a).unwrap_or_else(|| a.clone()), *at)).collect();
    flags_inner(&args, false)
}

pub(super) fn flags_inner(args: &[(String, usize)], stop_on_short_opt: bool) -> BTreeMap<String, (Arg, usize)> {
    let mut out = BTreeMap::new();
    let mut dotted: BTreeMap<String, (Map<String, Value>, usize)> = BTreeMap::new();
    for (i, (a, at)) in args.iter().enumerate() {
        if !a.starts_with("--") || a == "--" {
            continue;
        }
        let list = LIST_FLAGS.contains(&a.as_str());
        let (key, val) = match a.split_once('=') {
            Some((k, v)) => (k, Arg::Value(v.to_string())),
            None if list => {
                let words: Vec<&str> =
                    args[i + 1..].iter().map(|(w, _)| w.as_str()).take_while(|w| !w.starts_with('-')).collect();
                (a.as_str(), if words.is_empty() { Arg::Bare } else { Arg::Value(words.join(" ")) })
            }
            None => (
                a.as_str(),
                match args.get(i + 1) {
                    Some((next, _))
                        if !next.starts_with("--")
                            && (!stop_on_short_opt
                                || !next.starts_with('-')
                                || next[1..].starts_with(|c: char| c.is_ascii_digit())) =>
                    {
                        Arg::Value(next.clone())
                    }
                    _ => Arg::Bare,
                },
            ),
        };
        let (name, sub) = key.split_once('.').map_or((key, None), |(n, s)| (n, Some(s)));
        let name = name.replace('_', "-");
        let Some(sub) = sub else {
            out.insert(name, (val, *at));
            continue;
        };
        let v = match val {
            Arg::Value(v) => serde_json::from_str(&v).unwrap_or(Value::String(v)),
            Arg::Bare => Value::String(marker("dotted-flag-value")),
        };
        let (obj, line) = dotted.entry(name).or_default();
        nest(obj, sub, v);
        *line = *at;
    }
    out.extend(dotted.into_iter().map(|(k, (obj, at))| (k, (Arg::Value(Value::Object(obj).to_string()), at))));
    out
}

/// `a.b` sets {"a": {"b": v}} within what earlier dotted words set.
pub(super) fn nest(obj: &mut Map<String, Value>, path: &str, v: Value) {
    let Some((head, rest)) = path.split_once('.') else {
        obj.insert(path.to_string(), v);
        return;
    };
    let child = obj.entry(head).or_insert_with(|| Value::Object(Map::new()));
    if !child.is_object() {
        *child = Value::Object(Map::new());
    }
    if let Value::Object(m) = child {
        nest(m, rest, v);
    }
}

pub(super) fn serves_sglang(argv: &[(String, usize)]) -> bool {
    let flag = |w: &str| {
        ["--model-path", "--mem-fraction-static", "--disable-radix-cache", "--chunked-prefill-size"]
            .iter()
            .any(|f| w.strip_prefix(f).is_some_and(|rest| rest.is_empty() || rest.starts_with('=')))
    };
    argv.windows(2).any(|p| basename(&p[0].0) == "sglang" && p[1].0 == "serve")
        || argv.windows(2).any(|p| p[0].0 == "-m" && p[1].0.starts_with("sglang"))
        || argv.iter().any(|(w, _)| flag(&w.replace('_', "-")))
}

pub(super) fn serves_llama_cpp(argv: &[(String, usize)]) -> bool {
    let flag = |w: &str| {
        ["--ctx-size", "--cache-type-k", "--cache-type-v", "--mmproj", "--n-gpu-layers"]
            .iter()
            .any(|f| w.strip_prefix(f).is_some_and(|rest| rest.is_empty() || rest.starts_with('=')))
    };
    argv.iter().any(|(w, _)| basename(w) == "llama-server") || argv.iter().any(|(w, _)| flag(&w.replace('_', "-")))
}

pub(super) fn serves_vllm(argv: &[(String, usize)]) -> bool {
    let flag = |w: &str| {
        ["--served-model-name", "--max-model-len"]
            .iter()
            .any(|f| w.strip_prefix(f).is_some_and(|rest| rest.is_empty() || rest.starts_with('=')))
    };
    argv.iter().any(|(w, _)| flag(&w.replace('_', "-")))
        || argv.windows(2).any(|p| basename(&p[0].0) == "vllm" && p[1].0 == "serve")
}
