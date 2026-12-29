use super::*;

fn env(pairs: &[(&str, &str)]) -> Env {
    pairs.iter().map(|(k, v)| (k.to_string(), Val::Str(v.to_string()))).collect()
}

fn fields(e: &mut Env, raw: &str) -> Vec<String> {
    expand(e, raw, Mode::Fields)
}

fn analyze_with(text: &str, pairs: &[(&str, &str)]) -> Analysis {
    let env = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    analyze(text, &Inputs { env, ..Inputs::default() }).expect("parses")
}

fn flag(a: &Analysis, i: usize, k: &str) -> Option<String> {
    a.configs[i].flags.get(k).map(|(v, _)| v.text().to_string())
}

#[test]
fn parameter_expansions() {
    let mut e = env(&[("SET", "v"), ("EMPTY", "")]);
    assert_eq!(fields(&mut e, "${SET:-d}"), ["v"]);
    assert_eq!(fields(&mut e, "${EMPTY:-d}"), ["d"]);
    assert_eq!(fields(&mut e, "${EMPTY-d}"), Vec::<String>::new());
    assert_eq!(fields(&mut e, "${NOPE-d}"), ["d"]);
    assert_eq!(fields(&mut e, "${SET:+--flag}"), ["--flag"]);
    assert_eq!(fields(&mut e, "${NOPE:+--flag}"), Vec::<String>::new());
    assert_eq!(fields(&mut e, "${EMPTY+x}"), ["x"]);
    assert_eq!(fields(&mut e, "${SET?}"), ["v"]);
    assert_eq!(fields(&mut e, "${NOPE:?missing}"), ["<unresolved:NOPE>"]);
    assert_eq!(fields(&mut e, "$NOPE"), ["<unresolved:NOPE>"]);
    assert_eq!(fields(&mut e, "${NEW:=assigned}"), ["assigned"]);
    assert_eq!(e.get("NEW"), Some(&Val::Str("assigned".into())));
    assert_eq!(fields(&mut e, "${SET%.*}"), ["<unresolved:SET>"]);
    // A literal pattern removes the same text whether smallest or largest.
    let mut d = env(&[("D", "sha256:ab cd")]);
    assert_eq!(fields(&mut d, "${D#sha256:}"), ["ab", "cd"]);
    assert_eq!(fields(&mut d, "\"${D##sha256:}\""), ["ab cd"]);
    assert_eq!(fields(&mut d, "x${D%% cd}"), ["xsha256:ab"]);
    assert_eq!(fields(&mut d, "${D#nope}"), ["sha256:ab", "cd"]);
    assert_eq!(fields(&mut d, "${NOPE#x}"), ["<unresolved:NOPE>"]);
    // `\c` in a pattern is the literal c; an unescaped glob character is not literal.
    let mut j = env(&[("S", r#"{"a":1}"#), ("T", "a*")]);
    assert_eq!(fields(&mut j, r"${S%\}}"), [r#"{"a":1"#]);
    assert_eq!(fields(&mut j, r"${S#\{}"), [r#""a":1}"#]);
    assert_eq!(fields(&mut j, r#"${S%\}}',"b":2}'"#), [r#"{"a":1,"b":2}"#]);
    assert_eq!(fields(&mut j, r"${T%\*}"), ["a"]);
    assert_eq!(fields(&mut j, r"${T%%\*}"), ["a"]);
    assert_eq!(fields(&mut j, "${T%*}"), ["<unresolved:T>"]);
    assert_eq!(fields(&mut e, "$(date)x"), ["<unresolved:command-substitution>x"]);
    assert_eq!(fields(&mut e, "$1"), ["<unresolved:$1>"]);
}

#[test]
fn substrings() {
    // Literal non-negative offsets and lengths, counted in characters; anything else stays unresolved.
    let mut e = env(&[("SET", "héllo"), ("TWO", "a b c"), ("N", "1")]);
    assert_eq!(fields(&mut e, "${SET:0:2}"), ["hé"]);
    assert_eq!(fields(&mut e, "${SET:1}"), ["éllo"]);
    assert_eq!(fields(&mut e, "${SET:3:10}"), ["lo"]);
    assert_eq!(fields(&mut e, "${SET:5:10}"), Vec::<String>::new());
    assert_eq!(fields(&mut e, "${SET:0:0}"), Vec::<String>::new());
    assert_eq!(fields(&mut e, "\"${SET:0:0}\""), [""]);
    assert_eq!(fields(&mut e, "\"${SET:0:2}\"x"), ["héx"]);
    assert_eq!(fields(&mut e, "${TWO:0:3}"), ["a", "b"]);
    assert_eq!(fields(&mut e, "${NOPE:0:2}"), ["<unresolved:NOPE>"]);
    for raw in ["${SET: -1}", "${SET:$N}", "${SET:1+1}", "${SET:010}", "${SET:0:-1}", "${SET:}"] {
        assert_eq!(fields(&mut e, raw), ["<unresolved:SET>"], "{raw}");
    }
    e.insert("A".into(), Val::Arr(vec!["abc".into()]));
    assert_eq!(fields(&mut e, "${A[0]:0:2}"), ["<unresolved:A>"]);
}

#[test]
fn quoting_and_splitting() {
    let mut e = env(&[("TWO", "a b"), ("N", "64")]);
    assert_eq!(fields(&mut e, "$TWO"), ["a", "b"]);
    assert_eq!(fields(&mut e, "\"$TWO\""), ["a b"]);
    assert_eq!(fields(&mut e, "'$TWO'"), ["$TWO"]);
    assert_eq!(fields(&mut e, r#""{\"image\":${N:-1}}""#), [r#"{"image":64}"#]);
    assert_eq!(fields(&mut e, "${MISSING:-x y}"), ["x", "y"]);
    assert_eq!(fields(&mut e, "\"${MISSING:-x y}\""), ["x y"]);
    assert_eq!(fields(&mut e, "\"\""), [""]);
    assert_eq!(fields(&mut e, "a\\ b"), ["a b"]);
    assert_eq!(fields(&mut e, "$'a\\tb'"), ["a\tb"]);
    assert_eq!(scalar(&mut e, "$TWO"), "a b");
    // Splitting follows the path's IFS; an unknown IFS leaves unquoted expansions unknown.
    e.insert("IFS".into(), Val::Str(",".into()));
    assert_eq!(fields(&mut e, "$TWO"), ["a b"]);
    e.insert("CSV".into(), Val::Str("x,y".into()));
    assert_eq!(fields(&mut e, "$CSV"), ["x", "y"]);
    e.insert("IFS".into(), Val::Str(marker("IFS:branch")));
    assert_eq!(fields(&mut e, "$TWO"), ["<unresolved:IFS>"]);
    assert_eq!(fields(&mut e, "\"$TWO\""), ["a b"]);
}

#[test]
fn arrays() {
    let mut e = env(&[]);
    e.insert("A".into(), Val::Arr(vec!["--x".into(), "y z".into()]));
    e.insert("E".into(), Val::Arr(vec![]));
    assert_eq!(fields(&mut e, "\"${A[@]}\""), ["--x", "y z"]);
    assert_eq!(fields(&mut e, "${A[@]}"), ["--x", "y", "z"]);
    assert_eq!(fields(&mut e, "\"${A[*]}\""), ["--x y z"]);
    assert_eq!(fields(&mut e, "${A[1]}"), ["y", "z"]);
    assert_eq!(fields(&mut e, "${A[-1]}"), ["y", "z"]);
    assert_eq!(fields(&mut e, "$A"), ["--x"]);
    assert_eq!(fields(&mut e, "\"${E[@]}\""), Vec::<String>::new());
    assert_eq!(fields(&mut e, "\"x${E[@]}\""), ["x"]);
    assert_eq!(fields(&mut e, "${A[$i]}"), ["<unresolved:A>"]);
    // ${A[*]} unquoted is a field per element; quoted, the elements join with IFS's first character.
    e.insert("IFS".into(), Val::Str(":".into()));
    assert_eq!(fields(&mut e, "${A[*]}"), ["--x", "y z"]);
    assert_eq!(fields(&mut e, "\"${A[*]}\""), ["--x:y z"]);
}

#[test]
fn conditions() {
    let mut e = env(&[("MODE", "image"), ("N", "7"), ("EMPTY", "")]);
    let ext = |e: &mut Env, s: &str| {
        let text = format!("[[ {s} ]]\n");
        let program = Parser::new(BufReader::new(text.as_bytes()), &options()).parse_program().unwrap();
        let cmd = &program.complete_commands[0].0[0].0.first.seq[0];
        let Command::Compound(CompoundCommand::ExtendedTest(t), _) = cmd else { panic!("not [[") };
        extended_test(e, &t.expr)
    };
    assert_eq!(ext(&mut e, "$MODE == im*"), Some(true));
    assert_eq!(ext(&mut e, "$MODE == \"im*\""), Some(false));
    assert_eq!(ext(&mut e, "$MODE != text"), Some(true));
    assert_eq!(ext(&mut e, "-n $EMPTY || $N -gt 5"), Some(true));
    assert_eq!(ext(&mut e, "-z $EMPTY && $N -lt 5"), Some(false));
    assert_eq!(ext(&mut e, "$N =~ ^[0-9]+$"), Some(true));
    assert_eq!(ext(&mut e, "$UNSET == x"), None);
    assert_eq!(ext(&mut e, "-d /some/dir"), None);
    assert_eq!(ext(&mut e, "-v MODE && ! -v OTHER"), Some(true));
    assert_eq!(ext(&mut e, "$MODE == @(image|text)"), None);
    let t = |e: &Env, args: &[&str]| test_command(e, &args.iter().map(|s| s.to_string()).collect::<Vec<_>>());
    assert_eq!(t(&e, &["a", "=", "a"]), Some(true));
    assert_eq!(t(&e, &["a*", "=", "a"]), Some(false));
    assert_eq!(t(&e, &["-n", "", "-o", "x", "=", "x"]), Some(true));
    assert_eq!(t(&e, &["<unresolved:X>", "=", "x"]), None);
}

#[test]
fn undecided_branches_merge_and_decided_ones_select() {
    let text = "if [[ $MODE == fast ]]; then SEQS=8; else SEQS=4; fi\nSAME=1\nvllm serve m --max-num-seqs \"$SEQS\"\n";
    assert_eq!(flag(&analyze_with(text, &[("MODE", "fast")]), 0, "--max-num-seqs").unwrap(), "8");
    assert_eq!(flag(&analyze_with(text, &[("MODE", "slow")]), 0, "--max-num-seqs").unwrap(), "4");
    let a = analyze_with(text, &[]);
    assert!(is_unresolved(&flag(&a, 0, "--max-num-seqs").unwrap()));
    assert!(a.configs[0].unresolved.is_some());
}

#[test]
fn exits_drop_their_paths() {
    let text = "case $BOOT in\n a) S=1 ;;\n b) S=1 ;;\n *) echo bad >&2; exit 2 ;;\nesac\n[[ -d /x ]] || exit 1\nvllm serve m --max-num-seqs $S\n";
    assert_eq!(flag(&analyze_with(text, &[]), 0, "--max-num-seqs").unwrap(), "1");
    assert!(analyze_with(text, &[]).unserved.is_empty());
    let a = analyze_with(text, &[("BOOT", "z")]);
    assert!(a.configs.is_empty());
    assert_eq!(a.unserved.len(), 1);
    assert_eq!(a.unserved[0].0, 4, "{:?}", a.unserved);
}

#[test]
fn opaque_code_and_case_fall_through() {
    let text = "S=1\nsource ./x\nvllm serve m --a \"$S\" --b \"${T:-d}\" --c \"$U\"\nU=u\n[[ -v V ]] && W=w\nvllm serve m --u $U --w \"${W:-n}\"\n";
    let a = analyze_with(text, &[]);
    for k in ["--a", "--b", "--c"] {
        assert!(flag(&a, 0, k).unwrap().contains("source@line2"), "{k}: {:?}", a.configs[0]);
    }
    // Assigned after the opaque point: known again; and an unquoted expansion needs a known IFS.
    assert!(is_unresolved(&flag(&a, 1, "--u").unwrap()));
    assert!(is_unresolved(&flag(&a, 1, "--w").unwrap()));
    let a = analyze_with("source ./x\nIFS=$' \\t\\n'\nU=u\nvllm serve m --u $U\n", &[]);
    assert_eq!(flag(&a, 0, "--u").unwrap(), "u");
    let text = "case $B in\n a) S=1 ;;&\n b) S=2 ;;\nesac\nvllm serve m --s \"$S\"\n";
    let a = analyze_with(text, &[("B", "b")]);
    assert!(flag(&a, 0, "--s").unwrap().contains("case-fallthrough@line1"), "{:?}", a.configs[0]);
}

#[test]
fn a_published_port_is_the_listener() {
    let a = analyze_with(
        "docker run -d -p 0.0.0.0:8022:8000 img m --max-model-len 4096 --port 8000\n\
         docker run -d --publish=9000:7000/tcp img m --max-model-len 4096 --port 7000\n\
         docker run -d -p 5000:5000 img m --max-model-len 4096 --port 6000\n",
        &[],
    );
    let ports: Vec<String> = (0..3).map(|i| flag(&a, i, "--port").unwrap()).collect();
    assert_eq!(ports, ["8022", "9000", "6000"]);
}

#[test]
fn loops_forget_functions_run_and_reads_forget() {
    let text = "S=1\nfor x in /dev/x*; do S=2; done\nvllm serve m --max-num-seqs $S\nT=1\nf() { T=2; }\nf\nread -r U\nvllm serve m --max-num-seqs $T --port $U\n";
    let a = analyze_with(text, &[]);
    assert!(is_unresolved(&flag(&a, 0, "--max-num-seqs").unwrap()));
    assert_eq!(flag(&a, 1, "--max-num-seqs").unwrap(), "2");
    assert!(is_unresolved(&flag(&a, 1, "--port").unwrap()));
}

/// The served `--max-num-seqs` of `body` appended to `SEQS=8` and a `halve` that sets it to 2.
fn seqs(body: &str, pairs: &[(&str, &str)]) -> (String, Analysis) {
    let text = format!("SEQS=8\nhalve() {{ SEQS=2; }}\n{body}\nexec vllm serve m --max-num-seqs \"$SEQS\"\n");
    let a = analyze_with(&text, pairs);
    (flag(&a, a.configs.len() - 1, "--max-num-seqs").unwrap(), a)
}

#[test]
fn function_bodies_run_at_their_call() {
    // Through another function, a nested definition, a decided condition: exact.
    assert_eq!(seqs("tune() { halve; }\ntune", &[]).0, "2");
    assert_eq!(seqs("setup() { cap() { SEQS=2; }; }\nsetup\ncap", &[]).0, "2");
    assert_eq!(seqs("[[ $M == small ]] && halve", &[("M", "small")]).0, "2");
    assert_eq!(seqs("[[ $M == small ]] && halve", &[("M", "big")]).0, "8");
    // Through an undecided condition or a loop: unresolved, never the old value.
    for body in ["[[ -e /dev/x ]] || halve", "for g in /dev/x*; do halve; done", "while read -r l; do halve; done"] {
        let (v, a) = seqs(body, &[]);
        assert!(is_unresolved(&v), "{body}: {v}");
        assert!(a.unserved.is_empty(), "{body}: {:?}", a.unserved);
    }
    // A definition made in a subshell stays there; `unset -f` removes one.
    assert_eq!(seqs("( cap() { SEQS=2; } )\ncap", &[]).0, "8");
    assert_eq!(seqs("unset -f halve\nhalve", &[]).0, "8");
    // Recursion, a definition on one path only, or one made inside a loop: which code runs is not followed.
    for body in [
        "f() { f; }\nf",
        "if [[ -e /dev/x ]]; then cap() { SEQS=2; }; fi\ncap",
        "for x in /dev/x*; do cap() { SEQS=2; }; done\ncap",
    ] {
        let (v, a) = seqs(body, &[]);
        assert!(is_unresolved(&v), "{body}: {v}");
        assert_eq!(a.unserved.len(), 1, "{body}: {:?}", a.unserved);
        assert!(a.unserved[0].1.contains("runs code that is not read"), "{body}: {:?}", a.unserved);
    }
}

#[test]
fn locals_and_prefix_assignments_are_restored() {
    let text = "A=out; B=out; C=out\nf() { local A=in; declare B=in; declare -g C=in; local D=in; E=in; local X; vllm serve m --a $A --b $B --c $C --u $U --x \"${X:-unset}\"; }\nU=u f\nexec vllm serve m --a $A --b $B --c $C --d \"${D:-unset}\" --e $E --u \"${U:-unset}\"\n";
    let a = analyze_with(text, &[("X", "outer")]);
    for (k, v) in [("--a", "in"), ("--b", "in"), ("--c", "in"), ("--u", "u"), ("--x", "unset")] {
        assert_eq!(flag(&a, 0, k).unwrap(), v, "inside {k}");
    }
    for (k, v) in [("--a", "out"), ("--b", "out"), ("--c", "in"), ("--d", "unset"), ("--e", "in"), ("--u", "unset")] {
        assert_eq!(flag(&a, 1, k).unwrap(), v, "after {k}");
    }
    // Local on one path only: the value after the call differs between paths.
    let (v, _) = seqs("g() { [[ -e /dev/x ]] && local SEQS; SEQS=2; }\ng", &[]);
    assert!(is_unresolved(&v), "{v}");
}

#[test]
fn returns_join_the_call() {
    let body = "pick() { if [[ $M == small ]]; then halve; return; fi; SEQS=4; }\npick";
    assert_eq!(seqs(body, &[("M", "small")]).0, "2");
    assert_eq!(seqs(body, &[("M", "big")]).0, "4");
    assert!(is_unresolved(&seqs(body, &[]).0));
    // `return` in a subshell ends only the subshell; outside a function it is an ordinary command.
    assert_eq!(seqs("f() { ( return ); halve; }\nf", &[]).0, "2");
    assert_eq!(seqs("return\nhalve", &[]).0, "2");
    // `exit` in a body still ends the script path.
    let a = analyze_with("f() { exit 0; }\nf\nexec vllm serve m\n", &[]);
    assert!(a.configs.is_empty());
    assert_eq!(a.unserved[0].0, 1, "{:?}", a.unserved);
    // After an unknown start, a helper's error exit is one row however many calls reach it.
    let text = "fail() { exit 1; }\nbash ./helper.sh\n[[ -e /a ]] || fail\n[[ -e /b ]] || fail\nexec vllm serve m\n";
    let lines: Vec<usize> = analyze_with(text, &[]).unserved.iter().map(|(l, _)| *l).collect();
    assert_eq!(lines, [1, 5]);
}

#[test]
fn loop_bodies_run_once_as_a_possible_path() {
    // A server started in a loop is captured; one exec'd there ends that path only.
    let a = analyze_with(
        "for i in /dev/x*; do exec vllm serve m --max-num-seqs 2; done\nexec vllm serve m --max-num-seqs 8\n",
        &[],
    );
    assert_eq!(
        (flag(&a, 0, "--max-num-seqs").unwrap(), flag(&a, 1, "--max-num-seqs").unwrap()),
        ("2".into(), "8".into())
    );
    assert!(a.unserved.is_empty(), "{:?}", a.unserved);
    // Started in the foreground in a loop: whether it ran is unknown after the loop.
    let a = analyze_with(
        "for i in /dev/x*; do vllm serve m --max-num-seqs 2; done\nexec vllm serve m --max-num-seqs 8\n",
        &[],
    );
    assert_eq!(a.configs.len(), 2);
    assert_eq!(a.unserved.len(), 1, "{:?}", a.unserved);
    // The second iteration reads what the first assigned, through a function the loop defines.
    let (v, _) = seqs("X=8\nfor i in /dev/x*; do g() { SEQS=$X; X=2; }; g; done", &[]);
    assert!(is_unresolved(&v), "{v}");
    // A helper that starts nothing leaves every path's start known.
    let text = "log() { echo \"$*\" | tee -a \"$LOG\"; }\nlog start\nfor i in 1 2; do log \"$i\"; done\nwhile read -r l; do log \"$l\"; done\n[[ -d /m ]] || { log missing; exit 1; }\nexec vllm serve m --max-num-seqs 8\n";
    let a = analyze_with(text, &[]);
    assert!(a.unserved.is_empty(), "{:?}", a.unserved);
    assert_eq!(flag(&a, 0, "--max-num-seqs").unwrap(), "8");
}

#[test]
fn and_or_connectors() {
    let text = "[[ $X == 1 ]] && P=on\n[[ $X == 1 ]] || Q=off\nR=r; [[ $UNK == 1 ]] && R=s\nvllm serve m --a $P --b \"${Q:-unset}\" --c $R\n";
    let a = analyze_with(text, &[("X", "1")]);
    assert_eq!(flag(&a, 0, "--a").unwrap(), "on");
    assert_eq!(flag(&a, 0, "--b").unwrap(), "unset");
    assert!(is_unresolved(&flag(&a, 0, "--c").unwrap()));
}

#[test]
fn appends_and_declarations() {
    let text = "A=(--x)\nA+=(--y 2)\nexport S=a\nS+=b\ndeclare -a B=(--z)\nlocal L=1\nunset L\nvllm serve m \"${A[@]}\" \"${B[@]}\" --s $S --l \"${L:-gone}\"\n";
    let a = analyze_with(text, &[]);
    assert_eq!(flag(&a, 0, "--x").unwrap(), "true");
    assert_eq!(flag(&a, 0, "--y").unwrap(), "2");
    assert_eq!(flag(&a, 0, "--z").unwrap(), "true");
    assert_eq!(flag(&a, 0, "--s").unwrap(), "ab");
    assert_eq!(flag(&a, 0, "--l").unwrap(), "gone");
}

#[test]
fn invocations_and_wrappers() {
    // exec ends the path: the second command never runs.
    let a = analyze_with(
        "exec sudo -u svc nohup python3 -u -m vllm.entrypoints.openai.api_server --port 1\nvllm serve m --port 2\n",
        &[],
    );
    assert_eq!(a.configs.len(), 1);
    assert!(a.unserved.is_empty(), "{:?}", a.unserved);
    let a = analyze_with("docker run --rm -it --name x -e A=B --gpus all img --max-model-len 4 --name served\n", &[]);
    assert_eq!(flag(&a, 0, "--max-model-len").unwrap(), "4");
    // Docker's own --name is not an engine flag.
    assert_eq!(flag(&a, 0, "--name").unwrap(), "served");
    // A docker run without serving flags is a helper, not the server.
    assert!(analyze_with("docker run --rm img python3 check.py\n", &[]).configs.is_empty());
    let a = analyze_with("echo vllm serve m\nvllm serve m --config /etc/v.yaml\n", &[]);
    assert_eq!(a.configs.len(), 1);
    assert!(a.configs[0].unresolved.as_ref().unwrap().0.contains("--config"));
}

#[test]
fn delegated_environment() {
    let delegated_env: BTreeMap<String, String> = [("LISTEN".to_string(), "port".to_string())].into();
    let mapping = Inputs { delegated_env, ..Inputs::default() };
    let text = "env LISTEN=9 OTHER=1 bash ./serve.sh\nLISTEN=10 bash ./serve.sh\nbash ./other.sh\n";
    let a = analyze(text, &mapping).unwrap();
    assert_eq!(a.configs.len(), 2);
    assert_eq!(a.configs[0].backend, Backend::Delegated);
    assert_eq!(flag(&a, 0, "port").unwrap(), "9");
    assert_eq!(flag(&a, 1, "port").unwrap(), "10");
    // An unmapped delegation starts no configuration: the path ends with it unknown.
    let a = analyze("bash ./other.sh\n", &mapping).unwrap();
    assert!(a.configs.is_empty());
    assert_eq!(a.unserved.len(), 1);
    assert!(a.unserved[0].1.contains("./other.sh"), "{:?}", a.unserved);
}

#[test]
fn heredocs() {
    let text = "PORT=5\ncat > c.yml <<EOF\nmodel:\n  max_seq_len: ${LEN:-100} # comment\n  tool_format: 'x'\nEOF\ncat > d.yml <<'EOF'\nmodel:\n  max_seq_len: ${LEN:-100}\nEOF\npython3 - <<'PY'\nprint('model:')\nPY\n";
    let a = analyze_with(text, &[]);
    assert_eq!(a.configs.len(), 2);
    assert_eq!(a.configs[0].flags["max_seq_len"], (Arg::Value("100".into()), 4));
    assert_eq!(flag(&a, 0, "tool_format").unwrap(), "x");
    // $PORT is not TabbyAPI's listener: without network.port or a command line reading the file, it is unknown.
    assert!(is_unresolved(&flag(&a, 0, "port").unwrap()));
    assert_eq!(flag(&a, 1, "max_seq_len").unwrap(), "${LEN:-100}");
    // network.port, then each command line that reads the file: --port overrides it; a second reader adds a copy.
    let text = "cat > c.yml <<EOF\nnetwork:\n  port: 1\nmodel:\n  port: 9\nEOF\nif [[ -f x ]]; then exec python3 main.py --config c.yml --port 2; fi\nexec python3 main.py --config c.yml\n";
    let a = analyze_with(text, &[]);
    assert_eq!(a.configs.len(), 2);
    assert_eq!(a.configs[0].flags["port"], (Arg::Value("2".into()), 7));
    assert_eq!(a.configs[1].flags["port"], (Arg::Value("1".into()), 3));
    assert!(a.unserved.is_empty(), "{:?}", a.unserved);
}

#[test]
fn vllm_spellings() {
    let args: Vec<(String, usize)> =
        ["--max_num_seqs", "2", "--a.b.c=1", "--a.b.d", "x", "--a", "{}", "--e_f.g", "{\"h\":1}"]
            .iter()
            .map(|w| (w.to_string(), 1))
            .collect();
    let f = flags(&args);
    assert_eq!(f["--max-num-seqs"].0, Arg::Value("2".into()));
    // Dotted words come after every other argument, as vLLM appends them.
    assert_eq!(f["--a"].0, Arg::Value(r#"{"b":{"c":1,"d":"x"}}"#.into()));
    assert_eq!(f["--e-f"].0, Arg::Value(r#"{"g":{"h":1}}"#.into()));
}

#[test]
fn json_argv_skips_docker_options() {
    let c = json_argv(r#"["run","-d","--name","x","--env=A=1","img","--max-model-len","8","--port=1"]"#).unwrap();
    assert_eq!(c.flags["--max-model-len"].0, Arg::Value("8".into()));
    assert_eq!(c.flags["--port"].0, Arg::Value("1".into()));
    assert!(!c.flags.contains_key("--name"));
    let container = c.container.unwrap();
    assert_eq!((container.image.0.as_str(), container.env["A"].0.as_str()), ("img", "1"));
    assert!(json_argv(r#"["/model","--port","1"]"#).unwrap().container.is_none());
    assert!(json_argv("{").is_err());
}

#[test]
fn vllm_short_options_and_lists() {
    let words = ["-tp", "2", "-cc.cudagraph_mode=NONE", "-O0", "-sc", "{}", "--cudagraph-capture-sizes", "1", "2"];
    let args: Vec<(String, usize)> =
        words.iter().chain(&["4", "--max-num-seqs", "8"]).map(|w| (w.to_string(), 1)).collect();
    let f = flags(&args);
    assert_eq!(f["--tensor-parallel-size"].0, Arg::Value("2".into()));
    assert_eq!(f["--compilation-config"].0, Arg::Value(r#"{"cudagraph_mode":"NONE"}"#.into()));
    assert_eq!(f["--optimization-level"].0, Arg::Value("0".into()));
    assert_eq!(f["--speculative-config"].0, Arg::Value("{}".into()));
    // A list option takes every word up to the next option.
    assert_eq!(f["--cudagraph-capture-sizes"].0, Arg::Value("1 2 4".into()));
    assert_eq!(f["--max-num-seqs"].0, Arg::Value("8".into()));
    let spaced: Vec<(String, usize)> = ["-O", "3"].iter().map(|w| (w.to_string(), 1)).collect();
    assert_eq!(flags(&spaced)["--optimization-level"].0, Arg::Value("3".into()));
}

#[test]
fn container_mounts_and_environment() {
    let words = [
        "-v",
        "/cache:/root/.cache:rw",
        "--volume=named:/data",
        "-v",
        "/anonymous",
        "--mount",
        "type=bind,source=/src,target=/dst,readonly",
        "--mount",
        "type=bind,source=/notarget",
        "--mount",
        "type=tmpfs,target=/tmp",
        "-e",
        "A=1",
        "--env",
        "B",
        "--env=C=x=y",
        "--env-file",
        "serve.env",
        "img",
    ];
    let docker: Vec<(String, usize)> = words.iter().enumerate().map(|(i, w)| (w.to_string(), i + 1)).collect();
    let c = container_facts(&docker).unwrap();
    let mounts: Vec<(&str, &str)> = c.mounts.iter().map(|(h, t, _)| (h.as_str(), t.as_str())).collect();
    assert_eq!(mounts, [("/cache", "/root/.cache"), ("named", "/data"), ("/src", "/dst")]);
    assert_eq!((c.env["A"].0.as_str(), c.env["C"].0.as_str()), ("1", "x=y"));
    assert!(is_unresolved(&c.env["B"].0), "{:?}", c.env["B"]);
    assert!(c.env_file);
    assert_eq!(c.mount_of("/root/.cache/vllm").map(|m| m.0.as_str()), Some("/cache"));
    assert_eq!(c.mount_of("/root/.cache/").map(|m| m.0.as_str()), Some("/cache"));
    assert!(c.mount_of("/root/.cachex").is_none());
    // covers: a mount below the path covers the subcache the engine writes to.
    assert_eq!(c.covers("/root/.cache/vllm").map(|m| m.0.as_str()), Some("/cache"));
    assert_eq!(c.covers("/root").map(|m| m.0.as_str()), Some("/cache"));
    assert!(c.covers("/root/.cachex").is_none());
    assert_eq!(bind_sources(&docker), ["/cache", "named", "/src"]);

    // Attached short options are one word: the image boundary stays where it is.
    let attached = ["-d", "-p8000:80", "-v/host:/ctr", "-eA=1", "-u1000", "--", "img", "--port", "9"];
    let argv: Vec<(String, usize)> = attached.iter().enumerate().map(|(i, w)| (w.to_string(), i + 1)).collect();
    assert_eq!(after_image(&argv), 7);
    let bare = ["-d", "-p8000:80", "-v/host:/ctr", "-eA=1", "-u1000", "img"];
    let argv: Vec<(String, usize)> = bare.iter().enumerate().map(|(i, w)| (w.to_string(), i + 1)).collect();
    assert_eq!(after_image(&argv), 6);
    let facts = ["-v/host:/ctr", "-eA=1", "-eVLLM_CACHE_ROOT=/tmp/vllm", "img"];
    let argv: Vec<(String, usize)> = facts.iter().enumerate().map(|(i, w)| (w.to_string(), i + 1)).collect();
    let c = container_facts(&argv).unwrap();
    assert_eq!(c.mounts[0].0, "/host");
    assert_eq!((c.env["A"].0.as_str(), c.env["VLLM_CACHE_ROOT"].0.as_str()), ("1", "/tmp/vllm"));
}

#[test]
fn parse_failures_carry_a_line() {
    let e = analyze("ok=1\nif then\n", &Inputs::default()).unwrap_err();
    assert!(e.line >= 2, "{e:?}");
}

#[test]
fn helpers() {
    assert_eq!(uncomment("  a: 'x # y' # z"), "  a: 'x # y' ");
    assert_eq!(uncomment("a#b"), "a#b");
    let mut names = BTreeSet::new();
    arithmetic_targets("N = SEQS * 2, i++", &mut names);
    arithmetic_targets("$X > 1", &mut names);
    assert_eq!(names, ["N", "i"].map(String::from).into());
    assert_eq!(read_targets(&["read", "-r", "-p", "prompt", "A", "B"]), ["A", "B"].map(String::from).into());
    assert_eq!(read_targets(&["read", "-r"]), ["REPLY"].map(String::from).into());
    assert_eq!(read_targets(&["printf", "-v", "V", "%s", "x"]), ["V"].map(String::from).into());
    assert_eq!(read_targets(&["mapfile", "-t", "LINES"]), ["LINES"].map(String::from).into());
}

#[test]
fn known_word_lists_run_each_iteration() {
    let a = analyze_with("S=1\nfor x in a b; do S=$x; done\nvllm serve m --s $S\n", &[]);
    assert_eq!(flag(&a, 0, "--s").unwrap(), "b");
    // An array built over an expanded list.
    let a =
        analyze_with("E=()\nfor e in $DENV; do E+=(--\"$e\"); done\nvllm serve m \"${E[@]}\"\n", &[("DENV", "a b")]);
    assert_eq!((flag(&a, 0, "--a"), flag(&a, 0, "--b")), (Some("true".into()), Some("true".into())));
    // An exec in an iteration ends the path there.
    let a = analyze_with("for i in 1; do exec vllm serve m --s 2; done\nexec vllm serve m --s 8\n", &[]);
    assert_eq!((a.configs.len(), flag(&a, 0, "--s").unwrap()), (1, "2".into()));
    // `for x` runs over the arguments.
    let a = analyze_with("S=0\nfor x; do S=$x; done\nvllm serve m --s $S\n", &[("1", "a"), ("2", "c")]);
    assert_eq!(flag(&a, 0, "--s").unwrap(), "c");
    // break/continue, a pattern, an unresolved word or no known arguments: the coarse loop.
    for (text, env) in [
        ("S=1\nfor x in a b; do S=$x; break; done\nvllm serve m --s $S\n", vec![]),
        ("S=1\nfor x in /dev/x?; do S=$x; done\nvllm serve m --s $S\n", vec![]),
        ("S=1\nfor x in {a,b}; do S=$x; done\nvllm serve m --s $S\n", vec![]),
        ("S=1\nfor x in $(ls); do S=$x; done\nvllm serve m --s $S\n", vec![]),
        ("S=1\nfor x; do S=$x; done\nvllm serve m --s $S\n", vec![]),
    ] {
        assert!(is_unresolved(&flag(&analyze_with(text, &env), 0, "--s").unwrap()), "{text}");
    }
}

#[test]
fn positional_parameters() {
    // The launcher's own, from numeric env names: a multi-mode script selects its serving arm.
    let text = "case $1 in\n serve) exec vllm serve m --s \"${2:-8}\" --n $# ;;\n *) exit 2 ;;\nesac\n";
    let a = analyze_with(text, &[("1", "serve")]);
    assert_eq!((flag(&a, 0, "--s").unwrap(), flag(&a, 0, "--n").unwrap()), ("8".into(), "1".into()));
    assert!(a.unserved.is_empty(), "{:?}", a.unserved);
    assert!(a.assumed[0].1.contains("[\"serve\"]"), "{:?}", a.assumed);
    assert!(analyze_with(text, &[("1", "status")]).configs.is_empty());
    // Without them every arm is possible and `$1` is unknown.
    assert_eq!(analyze_with(text, &[]).unserved.len(), 0);
    assert!(is_unresolved(&flag(&analyze_with(text, &[]), 0, "--n").unwrap()));
    // A call's arguments, `shift`, `"$@"`, `${1:-default}`, and the caller's back after it returns.
    let text = "boot() { [[ ${1:-manual} == manual ]] && S=1; shift; vllm serve m --s ${S:-0} --p \"$1\" \"$@\"; }\nrun() { \"$@\"; }\nboot managed 9 --x\nrun vllm serve m --r \"$1\"\n";
    let a = analyze_with(text, &[("1", "top")]);
    assert_eq!((flag(&a, 0, "--s").unwrap(), flag(&a, 0, "--p").unwrap()), ("0".into(), "9".into()));
    assert_eq!(flag(&a, 0, "--x").unwrap(), "true");
    assert_eq!(flag(&a, 1, "--r").unwrap(), "top");
    // `set --` replaces them, options alone do not; an unresolved argument leaves them unknown.
    let a = analyze_with("set -euo pipefail\nvllm serve m --a $1\nset -- x y\nvllm serve m --b $2\n", &[("1", "a")]);
    assert_eq!((flag(&a, 0, "--a").unwrap(), flag(&a, 1, "--b").unwrap()), ("a".into(), "y".into()));
    let a = analyze_with("f() { vllm serve m --a \"$2\"; }\nf $UNSET b\n", &[]);
    assert!(is_unresolved(&flag(&a, 0, "--a").unwrap()));
}

#[test]
fn arithmetic_commands() {
    let text = "G=one\n(( TP * DP == 2 )) && G=two\n(( TP > 4 )) || H=small\nvllm serve m --g $G --h ${H:-big}\n";
    let a = analyze_with(text, &[("TP", "2"), ("DP", "1")]);
    assert_eq!((flag(&a, 0, "--g").unwrap(), flag(&a, 0, "--h").unwrap()), ("two".into(), "small".into()));
    // An unknown operand, a `$` expansion or an assignment is not evaluated.
    for text in ["(( TP * DP == 2 )) && G=two", "(( $TP == 2 )) && G=two", "(( G = 3 ))"] {
        let a = analyze_with(&format!("G=one\n{text}\nvllm serve m --g $G\n"), &[("TP", "2")]);
        assert!(is_unresolved(&flag(&a, 0, "--g").unwrap()), "{text}");
    }
}

fn with_inputs(text: &str, sources: &[(&str, &str)], commands: &[(&str, CommandRole)]) -> Analysis {
    let inputs = Inputs {
        sources: sources.iter().map(|(k, t)| (k.to_string(), (format!("copy-of-{k}"), t.to_string()))).collect(),
        commands: commands.iter().map(|(k, r)| (k.to_string(), *r)).collect(),
        ..Inputs::default()
    };
    analyze(text, &inputs).expect("parses")
}

#[test]
fn sourced_copies_are_interpreted_in_place() {
    let lib = "SEQS=4\nlock() { LOCKED=yes; }\n[[ -n $1 ]] && MODE=$1\nreturn\nSEQS=99\n";
    let text = "SEQS=8\nf() { . /opt/lib.sh fast; lock; A=${1:-none}; }\nf\nexec vllm serve m --s $SEQS --l $LOCKED --m $MODE --a $A\n";
    for key in ["/opt/lib.sh", "lib.sh"] {
        let a = with_inputs(text, &[(key, lib)], &[]);
        let got: Vec<String> = ["--s", "--l", "--m", "--a"].iter().map(|k| flag(&a, 0, k).unwrap()).collect();
        // `return` ends the sourced file only; its arguments are $1 while it runs, the call's again after.
        assert_eq!(got, ["4", "yes", "fast", "none"], "{key}");
        assert!(a.unserved.is_empty(), "{:?}", a.unserved);
        assert_eq!(a.assumed.len(), 1, "{:?}", a.assumed);
        assert!(a.assumed[0].1.contains("sourced_files"), "{:?}", a.assumed);
    }
    // Another path, or a copy that sources itself, is code that is not read.
    let a = with_inputs(text, &[("/other/lib.sh", lib)], &[]);
    assert!(is_unresolved(&flag(&a, 0, "--s").unwrap()));
    let a = with_inputs(
        "source /opt/lib.sh\nexec vllm serve m --s \"$S\"\n",
        &[("lib.sh", "S=1\nsource /opt/lib.sh\n")],
        &[],
    );
    assert!(flag(&a, 0, "--s").unwrap().contains("source@line2"), "{:?}", a.configs);
    // A copy that does not parse is a parse failure naming the copy.
    let inputs = Inputs { sources: [("x".into(), ("x.sh".into(), "if then\n".into()))].into(), ..Inputs::default() };
    assert!(analyze("true\n", &inputs).unwrap_err().message.contains("x.sh"));
}

#[test]
fn declared_commands() {
    let text = "bash /opt/power.sh stock | grep WARN\nsudo -n /opt/power.sh cap\nexec vllm serve m\n";
    assert_eq!(with_inputs(text, &[], &[]).unserved.len(), 1);
    for key in ["power.sh", "/opt/power.sh"] {
        let a = with_inputs(text, &[], &[(key, CommandRole::Inert)]);
        assert!(a.unserved.is_empty(), "{key}: {:?}", a.unserved);
        assert_eq!(a.assumed.iter().map(|(l, _)| *l).collect::<Vec<_>>(), [1, 2], "{:?}", a.assumed);
    }
    assert_eq!(with_inputs(text, &[], &[("/usr/local/power.sh", CommandRole::Inert)]).unserved.len(), 1);
    // A TabbyAPI wrapper reads the config its container mounts; a container that runs `-c` code does not.
    let text = "CFG=/opt/c.yml\ncat > \"$CFG\" <<YML\nmodel:\n  max_seq_len: 4096\nYML\ndocker run --rm -v \"$CFG\":/app/config.yml:ro --entrypoint python3 img -c 'check()'\ndocker run -d -p 0.0.0.0:9000:5000 --mount type=bind,source=$CFG,target=/app/config.yml --entrypoint python3 img wrap.py --host 0.0.0.0 --port 5000 --disable-auth true\n";
    let a = with_inputs(text, &[], &[("wrap.py", CommandRole::Tabbyapi)]);
    assert_eq!(a.configs.len(), 1, "{:?}", a.configs);
    assert_eq!(a.configs[0].flags["port"], (Arg::Value("9000".into()), 7));
    assert!(a.configs[0].via.as_ref().unwrap().contains("wrap.py"), "{:?}", a.configs[0]);
    assert_eq!((a.configs[0].unresolved.clone(), a.unserved.clone()), (None, vec![]));
    let a = with_inputs(text, &[], &[]);
    assert!(is_unresolved(&flag(&a, 0, "port").unwrap()));
    assert_eq!(a.unserved.len(), 1, "{:?}", a.unserved);
    // Declared, but reading no generated config: whether it serves what is checked is unknown.
    let a = with_inputs("exec python3 wrap.py --port 5000\n", &[], &[("wrap.py", CommandRole::Tabbyapi)]);
    assert!(a.unserved[0].1.contains("no config this analysis saw generated"), "{:?}", a.unserved);
}

#[test]
fn an_optional_assignment_stays_an_assignment() {
    let mapping: BTreeMap<String, String> = [("LISTEN".to_string(), "port".to_string())].into();
    let inputs = Inputs { delegated_env: mapping, ..Inputs::default() };
    let text = "[[ -e /x ]] && T=t\nenv ${T:+T=$T} LISTEN=9 bash ./serve.sh\n";
    let a = analyze(text, &inputs).unwrap();
    assert_eq!((a.configs.len(), flag(&a, 0, "port")), (1, Some("9".into())));
    let mut e = env(&[]);
    e.insert("T".into(), Val::Str(marker("T:branch")));
    assert_eq!(fields(&mut e, "${T:+T=$T}"), ["T=<unresolved:T>"]);
    assert_eq!(fields(&mut e, "${T:+--t x}"), ["<unresolved:T>"]);
}
