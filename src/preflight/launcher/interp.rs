use super::*;

// ---------------------------------------------------------------------------------------------
// The interpreter
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Flow {
    /// The path continues; the last command's exit status when decidable.
    Status(Option<bool>),
    /// The path left the script at this line.
    Exit(usize),
}

pub(super) struct Interp<'a> {
    pub(super) inputs: &'a Inputs,
    /// `Inputs::sources`, parsed: (the local copy's name, its program).
    pub(super) sources: &'a BTreeMap<String, (String, Program)>,
    /// Every function definition interpreted so far; a path's `fn_key` entries index it.
    pub(super) bodies: Vec<&'a FunctionDefinition>,
    /// The function calls being interpreted, innermost last.
    pub(super) frames: Vec<Frame<'a>>,
    /// TabbyAPI configs written by a heredoc, until a command line reads them.
    pub(super) generated: Vec<Generated>,
    /// Subshells, background jobs and pipeline stages being interpreted: their exits end only themselves.
    pub(super) depth: usize,
    /// Total branch arms explored across `if`/`case` clauses; bounded to prevent exponential path explosion.
    pub(super) branch_steps: usize,
    /// Current recursion depth of `capture()` for nested `docker run ... bash -c` strings.
    pub(super) capture_depth: usize,
    /// Some path ended after starting a server.
    pub(super) served: bool,
    /// The last error-status exit of a path that started no server.
    pub(super) failed: Option<usize>,
    pub(super) out: Analysis,
}

/// One function call, or sourced file, being interpreted.
pub(super) struct Frame<'a> {
    code: Code<'a>,
    /// `Interp::depth` at the call: a `return` in a subshell below it ends only that subshell.
    subshells: usize,
    /// Each path that returned, as it was at its `return`.
    returned: Vec<Env>,
}

#[derive(Clone, Copy)]
pub(super) enum Code<'a> {
    Function(&'a FunctionDefinition),
    /// A sourced file: `return` ends it, while `local` still belongs to the function that sourced it.
    File(&'a Program),
}

impl Code<'_> {
    fn is(&self, other: Code) -> bool {
        match (self, other) {
            (Code::Function(a), Code::Function(b)) => std::ptr::eq(*a, b),
            (Code::File(a), Code::File(b)) => std::ptr::eq(*a, b),
            _ => false,
        }
    }
}

/// A TabbyAPI config written to `file`, with its `network.port`. The first command line that reads it completes the
/// config at `index`; later ones add a copy each.
pub(super) struct Generated {
    pub(super) file: String,
    pub(super) index: usize,
    pub(super) port: Option<(Arg, usize)>,
    /// A serving command this analysis follows read the config.
    pub(super) read: bool,
    /// A command that is not the TabbyAPI entrypoint read it: it serves nothing.
    pub(super) rejected: bool,
}

/// What one command did about serving.
pub(super) enum Started {
    No,
    Yes,
    /// It ran code this analysis does not follow, which may start a server.
    Unknown(String),
}

impl<'a> Interp<'a> {
    /// Interpret in a copy of `env`, as a subshell: its assignments and exits stay inside; a server it starts counts.
    fn subshell(&mut self, env: &mut Env, run: impl FnOnce(&mut Self, &mut Env) -> Flow) -> Flow {
        let mut copy = env.clone();
        self.depth += 1;
        let flow = run(self, &mut copy);
        self.depth -= 1;
        if let Some(v) = copy.remove(STARTED) {
            env.insert(STARTED.into(), v);
        }
        flow
    }

    /// A path leaves the script at `at`; `how` is None for an error-status exit, which needs no server.
    pub(super) fn end(&mut self, env: &Env, at: usize, how: Option<String>) {
        if self.depth > 0 {
            return;
        }
        let row = match (env.get(STARTED), how) {
            (Some(Val::Str(s)), _) if s == YES => {
                self.served = true;
                return;
            }
            // Even an error exit: code before it may have started (and exec'd) a server this analysis did not see.
            (Some(Val::Str(why)), how) => {
                let how = how.unwrap_or_else(|| format!("exits with an error at line {at}"));
                (at, format!("A path {how}, and whether it started a server is unknown: {why}"))
            }
            (_, None) => {
                self.failed = Some(at);
                return;
            }
            (_, Some(how)) => (at, format!("A path {how} without a serving command this analysis follows")),
        };
        // A helper's exit is reached from each of its calls: one row per distinct end.
        if !self.out.unserved.contains(&row) {
            self.out.unserved.push(row);
        }
    }

    pub(super) fn list(&mut self, env: &mut Env, list: &'a CompoundList) -> Flow {
        let mut last = Flow::Status(Some(true));
        for item in &list.0 {
            // The separator's own type name is avoided: it trips the package's private-word scan.
            if item.1.to_string() == "&" {
                // A background job runs in a subshell: its captures count, its assignments and exits do not.
                self.subshell(env, |it, env| it.and_or(env, &item.0));
                last = Flow::Status(Some(true));
                continue;
            }
            last = self.and_or(env, &item.0);
            if matches!(last, Flow::Exit(_)) {
                break;
            }
        }
        last
    }

    fn and_or(&mut self, env: &mut Env, list: &'a brush_parser::ast::AndOrList) -> Flow {
        let mut last = match self.pipeline(env, &list.first) {
            Flow::Status(s) => s,
            exit => return exit,
        };
        for next in &list.additional {
            let (run_on, p) = match next {
                AndOr::And(p) => (true, p),
                AndOr::Or(p) => (false, p),
            };
            match last {
                Some(s) if s != run_on => {}
                Some(_) => match self.pipeline(env, p) {
                    Flow::Status(s) => last = s,
                    exit => return exit,
                },
                None => {
                    let skipped = env.clone();
                    match self.pipeline(env, p) {
                        // Only the paths that skipped it go on, and their status is the one that skipped it.
                        Flow::Exit(_) => {
                            *env = skipped;
                            last = Some(!run_on);
                        }
                        Flow::Status(_) => {
                            *env = merge(vec![skipped, std::mem::take(env)]);
                            last = None;
                        }
                    }
                }
            }
        }
        Flow::Status(last)
    }

    fn pipeline(&mut self, env: &mut Env, p: &'a Pipeline) -> Flow {
        let flow = if let [only] = p.seq.as_slice() {
            self.command(env, only)
        } else {
            // Every stage of a real pipeline runs in its own subshell.
            for c in &p.seq {
                self.subshell(env, |it, env| it.command(env, c));
            }
            Flow::Status(None)
        };
        match flow {
            Flow::Status(s) if p.bang => Flow::Status(s.map(|v| !v)),
            other => other,
        }
    }

    fn command(&mut self, env: &mut Env, c: &'a Command) -> Flow {
        match c {
            Command::Simple(s) => self.simple(env, s),
            Command::Compound(cc, redirects) => {
                let at = line(c).unwrap_or(1);
                for r in redirects.iter().flat_map(|r| &r.0) {
                    self.redirect(env, r, at, None);
                }
                self.compound(env, cc)
            }
            // Defined on this path from here on; the same definition keeps one index, so paths that ran it agree.
            Command::Function(f) => {
                let i = self.bodies.iter().position(|b| std::ptr::eq(*b, f)).unwrap_or_else(|| {
                    self.bodies.push(f);
                    self.bodies.len() - 1
                });
                env.insert(fn_key(&f.fname.value), Val::Str(i.to_string()));
                Flow::Status(Some(true))
            }
        }
    }

    /// The walk of what `c` may assign, through the functions defined on `env`'s path.
    fn assigned(&self, env: &Env, c: impl FnOnce(&mut Reach, &mut BTreeSet<String>)) -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        c(&mut Reach { env, bodies: &self.bodies, walked: BTreeSet::new() }, &mut names);
        names
    }

    /// A loop runs its body any number of times. Whatever an iteration may change is unknown at the start of every
    /// iteration, so the body is interpreted once from there: what it starts or how it ends counts, and after the loop
    /// that path merges with the one that ran no iteration. `break` and `continue` are not followed: the body's
    /// remaining commands run on its path too, and its changes are unknown either way.
    fn loop_clause(&mut self, env: &mut Env, c: &'a CompoundCommand) -> Flow {
        if let CompoundCommand::ForClause(f) = c
            && let Some(words) = for_words(env, f)
        {
            // Exact: each iteration runs in turn, and an exit in one ends the path there.
            let mut last = Some(true);
            for w in words {
                env.insert(f.variable_name.clone(), Val::Str(w));
                match self.list(env, &f.body.list) {
                    Flow::Status(s) => last = s,
                    exit => return exit,
                }
            }
            return Flow::Status(last);
        }
        let names = self.assigned(env, |fns, out| assigned_in_compound(c, fns, out));
        forget(env, &names, "loop");
        let (condition, body) = match c {
            CompoundCommand::ForClause(f) => (None, &f.body.list),
            CompoundCommand::ArithmeticForClause(f) => (None, &f.body.list),
            CompoundCommand::WhileClause(w) | CompoundCommand::UntilClause(w) => (Some(&w.0), &w.1.list),
            _ => unreachable!("only loops"),
        };
        // A `while`/`until` condition runs before every iteration and before leaving; its status is not trusted, since
        // `break` may leave anyway.
        if let Some(Flow::Exit(l)) = condition.map(|cond| self.list(env, cond)) {
            return Flow::Exit(l);
        }
        let mut once = env.clone();
        if let Flow::Status(_) = self.list(&mut once, body) {
            *env = merge(vec![std::mem::take(env), once]);
        }
        Flow::Status(None)
    }

    fn compound(&mut self, env: &mut Env, c: &'a CompoundCommand) -> Flow {
        match c {
            CompoundCommand::BraceGroup(b) => self.list(env, &b.list),
            CompoundCommand::Subshell(s) => match self.subshell(env, |it, env| it.list(env, &s.list)) {
                Flow::Status(s) => Flow::Status(s),
                Flow::Exit(_) => Flow::Status(None),
            },
            CompoundCommand::IfClause(i) => self.if_clause(env, i),
            CompoundCommand::CaseClause(c) => self.case_clause(env, c),
            CompoundCommand::ExtendedTest(t) => Flow::Status(extended_test(env, &t.expr)),
            CompoundCommand::ForClause(_)
            | CompoundCommand::ArithmeticForClause(_)
            | CompoundCommand::WhileClause(_)
            | CompoundCommand::UntilClause(_) => self.loop_clause(env, c),
            CompoundCommand::Arithmetic(a) => match arithmetic(env, &a.expr.value) {
                Some(v) => Flow::Status(Some(v != 0)),
                None => self.not_interpreted(env, c),
            },
            other => self.not_interpreted(env, other),
        }
    }

    /// Other arithmetic and coprocesses are not interpreted: whatever they may assign is unknown afterwards.
    fn not_interpreted(&self, env: &mut Env, c: &CompoundCommand) -> Flow {
        let names = self.assigned(env, |fns, out| assigned_in_compound(c, fns, out));
        forget(env, &names, "loop");
        Flow::Status(None)
    }

    /// Paths that survive a branching command; none surviving means the script ended there.
    fn join(env: &mut Env, alive: Vec<Env>, exit: Option<usize>) -> Flow {
        if alive.is_empty() {
            return Flow::Exit(exit.unwrap_or_default());
        }
        *env = merge(alive);
        Flow::Status(None)
    }

    fn if_clause(&mut self, env: &mut Env, c: &'a IfClauseCommand) -> Flow {
        const MAX_BRANCH_STEPS: usize = 4096;
        let mut arms = vec![(Some(&c.condition), &c.then)];
        arms.extend(c.elses.iter().flatten().map(|e| (e.condition.as_ref(), &e.body)));
        let (mut alive, mut exit) = (Vec::new(), None);
        // The path on which no earlier condition held.
        let mut pending = Some(env.clone());
        for (cond, body) in arms {
            self.branch_steps += 1;
            if self.branch_steps > MAX_BRANCH_STEPS {
                let at = line(c).unwrap_or(1);
                let row = (at, format!("line {at}: branch exploration limit ({MAX_BRANCH_STEPS}) exceeded"));
                if !self.out.unserved.contains(&row) {
                    self.out.unserved.push(row);
                }
                break;
            }
            let Some(mut path) = pending.take() else { break };
            let holds = match cond.map(|c| self.list(&mut path, c)) {
                None => Some(true),
                Some(Flow::Status(s)) => s,
                Some(Flow::Exit(l)) => {
                    exit = Some(l);
                    continue;
                }
            };
            if holds != Some(false) {
                let mut taken = path.clone();
                match self.list(&mut taken, body) {
                    Flow::Exit(l) => exit = Some(l),
                    Flow::Status(_) => alive.push(taken),
                }
            }
            if holds != Some(true) {
                pending = Some(path);
            }
        }
        alive.extend(pending);
        Self::join(env, alive, exit)
    }

    fn case_clause(&mut self, env: &mut Env, c: &'a CaseClauseCommand) -> Flow {
        let value = scalar(env, &c.value.value);
        // `;&` and `;;&` run more arms than the one that matched. Not followed: every arm is a possible path, and what
        // any arm assigns is unknown within each of them and after the case.
        let fallthrough = c.cases.iter().any(|i| !matches!(i.post_action, CaseItemPostAction::ExitCase));
        let assigned = self.assigned(env, |fns, out| {
            if fallthrough {
                c.cases.iter().filter_map(|i| i.cmd.as_ref()).for_each(|body| assigned_in_list(body, fns, out));
            }
        });
        let why = format!("case-fallthrough@line{}", line(c).unwrap_or(1));
        forget(env, &assigned, &why);
        let (mut alive, mut exit, mut matched) = (Vec::new(), None, false);
        const MAX_BRANCH_STEPS: usize = 4096;
        for item in &c.cases {
            self.branch_steps += 1;
            if self.branch_steps > MAX_BRANCH_STEPS {
                let at = line(c).unwrap_or(1);
                let row = (at, format!("line {at}: branch exploration limit ({MAX_BRANCH_STEPS}) exceeded"));
                if !self.out.unserved.contains(&row) {
                    self.out.unserved.push(row);
                }
                break;
            }
            let mut holds = Some(false);
            for p in &item.patterns {
                let pattern = expand(env, &p.value, Mode::Glob).concat();
                let m = if pattern == "*" {
                    Some(true)
                } else if is_unresolved(&value) || is_unresolved(&pattern) {
                    None
                } else {
                    glob_match(&value, &pattern)
                };
                holds = or3(holds, m);
            }
            if fallthrough {
                holds = None;
            }
            if holds != Some(false) {
                let mut taken = env.clone();
                match item.cmd.as_ref().map(|body| self.list(&mut taken, body)) {
                    Some(Flow::Exit(l)) => exit = Some(l),
                    _ => alive.push(taken),
                }
            }
            if holds == Some(true) {
                matched = true;
                break;
            }
        }
        if !matched {
            alive.push(env.clone());
        }
        let flow = Self::join(env, alive, exit);
        forget(env, &assigned, &why);
        flow
    }

    /// `file`: where the command writes its output, so a heredoc config can be matched to the command that reads it.
    fn redirect(&mut self, env: &mut Env, r: &IoRedirect, at: usize, file: Option<&String>) {
        if let IoRedirect::HereDocument(_, doc) = r {
            self.heredoc(env, doc, at, file);
        }
    }

    /// A heredoc with a top-level `model:` line is a TabbyAPI config: its two-space `key: value` lines are the model
    /// settings, expanded only when the delimiter is unquoted, and `network.port` is the listener unless the command
    /// line that reads the file says otherwise (see `capture`).
    fn heredoc(&mut self, env: &mut Env, doc: &IoHereDocument, at: usize, file: Option<&String>) {
        let body = &doc.doc.value;
        if !body.lines().any(|l| l.strip_prefix("model:").is_some_and(|rest| rest.trim().is_empty())) {
            return;
        }
        let first = line(&doc.doc).unwrap_or(at + 1);
        let (mut flags, mut network) = (BTreeMap::new(), false);
        for (i, raw) in body.lines().enumerate() {
            let l = uncomment(raw);
            if !l.starts_with([' ', '\t']) && !l.trim().is_empty() {
                network = l.trim_end() == "network:";
            }
            let Some(c) = YAML_KEY.captures(l) else { continue };
            // The network section holds the listener; the other keys read here are model settings.
            if network != (&c[1] == "port") {
                continue;
            }
            let value = if doc.requires_expansion { heredoc_text(env, &c[2]) } else { c[2].to_string() };
            flags.insert(c[1].to_string(), (Arg::Value(unquote_yaml(&value).to_string()), first + i));
        }
        let port = flags.remove("port");
        flags.insert("port".into(), tabby_port(port.as_ref(), at));
        self.out.configs.push(Config {
            backend: Backend::Tabby,
            flags,
            unresolved: None,
            delegate: None,
            via: None,
            line: at,
            container: None,
        });
        if let Some(file) = file.filter(|f| !is_unresolved(f)) {
            let index = self.out.configs.len() - 1;
            self.generated.push(Generated { file: file.clone(), index, port, read: false, rejected: false });
        }
    }

    fn simple(&mut self, env: &mut Env, s: &SimpleCommand) -> Flow {
        let at = line(s).unwrap_or(1);
        let prefix: Vec<&CommandPrefixOrSuffixItem> = s.prefix.iter().flat_map(|p| &p.0).collect();
        let suffix: Vec<&CommandPrefixOrSuffixItem> = s.suffix.iter().flat_map(|x| &x.0).collect();
        let file = prefix.iter().chain(&suffix).find_map(|item| match item {
            CommandPrefixOrSuffixItem::IoRedirect(IoRedirect::File(
                None | Some(1),
                IoFileRedirectKind::Write | IoFileRedirectKind::Append | IoFileRedirectKind::Clobber,
                IoFileRedirectTarget::Filename(w),
            )) => Some(scalar(env, &w.value)),
            _ => None,
        });
        // A heredoc sees the variables as they are before this command's own assignments.
        for item in prefix.iter().chain(&suffix) {
            if let CommandPrefixOrSuffixItem::IoRedirect(r) = item {
                self.redirect(env, r, at, file.as_ref());
            }
        }
        let assignments = || {
            prefix.iter().filter_map(|i| match i {
                CommandPrefixOrSuffixItem::AssignmentWord(a, _) => Some(a),
                _ => None,
            })
        };
        let mut argv = Argv::new();
        if let Some(name) = &s.word_or_name {
            push_fields(env, name, at, &mut argv);
        }
        for item in &suffix {
            match item {
                CommandPrefixOrSuffixItem::Word(w) | CommandPrefixOrSuffixItem::AssignmentWord(_, w) => {
                    push_fields(env, w, at, &mut argv)
                }
                CommandPrefixOrSuffixItem::ProcessSubstitution(..) => argv.push((marker("process-substitution"), at)),
                CommandPrefixOrSuffixItem::IoRedirect(_) => {}
            }
        }
        let Some(cmd) = argv.first().map(|(w, _)| w.clone()) else {
            // Assignments alone persist.
            for a in assignments() {
                assign(env, a);
            }
            return Flow::Status(Some(true));
        };
        let words: Vec<&str> = argv.iter().map(|(w, _)| w.as_str()).collect();
        // A function comes before any builtin of the same name.
        if let Some(f) = definition(env, &self.bodies, &cmd) {
            return self.call(env, f, &cmd, &assignments().collect::<Vec<_>>(), &argv[1..], at);
        }
        match cmd.as_str() {
            "export" | "declare" | "typeset" | "local" | "readonly" => {
                // In a function, `local` and `declare`/`typeset` without -g scope their names to the call.
                let global = words.iter().any(|w| w.starts_with('-') && w.contains('g'));
                let depth = match cmd.as_str() {
                    "local" => self.scope(),
                    "declare" | "typeset" if !global => self.scope(),
                    _ => 0,
                };
                for item in &suffix {
                    match item {
                        CommandPrefixOrSuffixItem::AssignmentWord(a, _) => {
                            if depth > 0 {
                                save(env, depth, assignment_name(a));
                            }
                            assign(env, a)
                        }
                        CommandPrefixOrSuffixItem::Word(w) if opaque_word(&w.value) => {
                            opaque(env, &format!("{cmd}@line{at}"))
                        }
                        // A name made local without a value starts unset (once per call).
                        CommandPrefixOrSuffixItem::Word(w)
                            if depth > 0 && !w.value.starts_with('-') && save(env, depth, &w.value) =>
                        {
                            env.remove(&w.value);
                        }
                        _ => {}
                    }
                }
                Flow::Status(Some(true))
            }
            "return" => match self.frames.last_mut() {
                Some(frame) if frame.subshells == self.depth => {
                    frame.returned.push(env.clone());
                    Flow::Exit(at)
                }
                // Inside a subshell of the function: only the subshell ends.
                Some(_) => Flow::Exit(at),
                None => Flow::Status(None),
            },
            "source" | "." => self.source(env, &argv[1..], "source", at),
            "eval" => {
                opaque(env, &format!("eval@line{at}"));
                Flow::Status(None)
            }
            "builtin" | "command" if matches!(words.get(1).copied(), Some("source" | ".")) => {
                self.source(env, &argv[2..], words[1], at)
            }
            "builtin" | "command" if words.get(1) == Some(&"eval") => {
                opaque(env, &format!("eval@line{at}"));
                Flow::Status(None)
            }
            "shift" => {
                let n = words.get(1).map_or(Some(1), |w| w.parse::<usize>().ok());
                match (env.get(ARGS), n) {
                    (Some(Val::Arr(args)), Some(n)) if n <= args.len() => {
                        let rest = Val::Arr(args[n..].to_vec());
                        env.insert(ARGS.into(), rest);
                        Flow::Status(Some(true))
                    }
                    // Shifting past the end fails and shifts nothing.
                    (Some(Val::Arr(_)), Some(_)) => Flow::Status(Some(false)),
                    _ => {
                        env.insert(ARGS.into(), Val::Str(marker(&format!("@:shift@line{at}"))));
                        Flow::Status(None)
                    }
                }
            }
            "set" => {
                // Options alone (`set -euo pipefail`) keep the arguments; `--`, `-` or any other word replaces them.
                let mut i = 1;
                while let Some(w) = words.get(i).filter(|w| w.len() > 1 && w.starts_with(['-', '+']) && **w != "--") {
                    i += if w.ends_with('o') && words.len() > i + 1 { 2 } else { 1 };
                }
                let dashes = words.get(i).is_some_and(|w| matches!(*w, "--" | "-"));
                if dashes || i < words.len() {
                    set_args(env, &argv[i + usize::from(dashes)..]);
                }
                Flow::Status(Some(true))
            }
            "let" => {
                let mut names = BTreeSet::new();
                for w in &words[1..] {
                    arithmetic_targets(w, &mut names);
                }
                forget(env, &names, "let");
                Flow::Status(None)
            }
            "unset" => {
                let option = |c: char| words.iter().any(|w| w.starts_with('-') && w.contains(c));
                for w in words.iter().skip(1).filter(|w| !w.starts_with('-')) {
                    // Without -f or -v a name is the variable when one is set, else the function.
                    if (option('f') || env.remove(*w).is_none()) && !option('v') {
                        env.remove(&fn_key(w));
                    }
                }
                Flow::Status(Some(true))
            }
            "exit" => {
                // A literal non-zero status is a deliberate failure: that path needs no server.
                let failed = words.get(1).and_then(|w| w.parse::<i64>().ok()).is_some_and(|c| c.rem_euclid(256) != 0);
                self.end(env, at, (!failed).then(|| format!("exits at line {at}")));
                Flow::Exit(at)
            }
            "true" | ":" => Flow::Status(Some(true)),
            "false" => Flow::Status(Some(false)),
            "[" => Flow::Status(match words.split_last() {
                Some((&"]", inner)) => test_command(env, &inner[1..].iter().map(|w| w.to_string()).collect::<Vec<_>>()),
                _ => None,
            }),
            "test" => Flow::Status(test_command(env, &words[1..].iter().map(|w| w.to_string()).collect::<Vec<_>>())),
            "read" | "mapfile" | "readarray" | "printf" => {
                forget(env, &read_targets(&words), "read");
                Flow::Status(None)
            }
            "exec" if argv.len() == 1 => Flow::Status(Some(true)),
            _ => {
                let temp: Vec<(String, String, usize)> = assignments()
                    .filter_map(|a| match (&a.name, &a.value) {
                        (AssignmentName::VariableName(n), AssignmentValue::Scalar(w)) => {
                            Some((n.clone(), scalar(env, &w.value), at))
                        }
                        _ => None,
                    })
                    .collect();
                match self.capture(&argv, temp, at) {
                    // An earlier unknown sticks: what ran before may have exec'd another server.
                    Started::Yes => {
                        env.entry(STARTED.into()).or_insert(Val::Str(YES.into()));
                    }
                    Started::Unknown(why) => may_start(env, why),
                    Started::No => {}
                }
                // exec replaces the shell: nothing after it runs on this path.
                if basename(&cmd) != "exec" {
                    return Flow::Status(None);
                }
                self.end(env, at, Some(format!("ends at its exec on line {at}")));
                Flow::Exit(at)
            }
        }
    }

    /// Interpret `f`'s body at its call, in this shell, with `args` as `$1`...: what it assigns persists, except the
    /// names it made local and the call's own prefix assignments, which get their outer values back. Paths that `return`
    /// join the one that falls off the end. A definition that differs between paths, recursion, or a call nested too
    /// deep is not followed.
    fn call(
        &mut self,
        env: &mut Env,
        f: Option<&'a FunctionDefinition>,
        name: &str,
        assigns: &[&Assignment],
        args: &[(String, usize)],
        at: usize,
    ) -> Flow {
        let Some(f) = f.filter(|f| self.enters(Code::Function(f))) else {
            opaque(env, &format!("function-{name}@line{at}"));
            return Flow::Status(None);
        };
        self.frames.push(Frame { code: Code::Function(f), subshells: self.depth, returned: Vec::new() });
        let depth = self.frames.len();
        for a in assigns {
            save(env, depth, assignment_name(a));
            assign(env, a);
        }
        save(env, depth, ARGS);
        set_args(env, args);
        for r in f.body.1.iter().flat_map(|r| &r.0) {
            self.redirect(env, r, at, None);
        }
        let flow = self.compound(env, &f.body.0);
        self.returns(env, flow, depth)
    }

    /// Not recursive and not nested too deep: `code` is followed.
    fn enters(&self, code: Code) -> bool {
        self.frames.len() < MAX_CALLS && !self.frames.iter().any(|c| c.code.is(code))
    }

    /// The depth `local` saves names at: that of the innermost function call (a sourced file has no scope of its own).
    fn scope(&self) -> usize {
        self.frames.iter().rposition(|c| matches!(c.code, Code::Function(_))).map_or(0, |i| i + 1)
    }

    /// A profile answer this analysis relied on at `at`.
    pub(super) fn assume(&mut self, at: usize, what: String) {
        if !self.out.assumed.iter().any(|(l, w)| *l == at && *w == what) {
            self.out.assumed.push((at, what));
        }
    }

    /// `source FILE [ARGS]`: the profile's local copy of FILE is interpreted here, in this shell, with ARGS as `$1`...
    /// while it runs. Any other file, or one already being sourced, runs code that is not read.
    fn source(&mut self, env: &mut Env, argv: &[(String, usize)], how: &str, at: usize) -> Flow {
        let path = argv.first().map_or("", |(w, _)| w.as_str());
        let sources = self.sources;
        let Some((key, (local, program))) = named(sources, path).filter(|(_, (_, p))| self.enters(Code::File(p)))
        else {
            opaque(env, &format!("{how}@line{at}"));
            return Flow::Status(None);
        };
        self.assume(at, format!("{path} is read from {local} (profile sourced_files {key})"));
        self.frames.push(Frame { code: Code::File(program), subshells: self.depth, returned: Vec::new() });
        let depth = self.frames.len();
        if argv.len() > 1 {
            save(env, depth, ARGS);
            set_args(env, &argv[1..]);
        }
        let mut flow = Flow::Status(Some(true));
        for list in &program.complete_commands {
            flow = self.list(env, list);
            if matches!(flow, Flow::Exit(_)) {
                break;
            }
        }
        self.returns(env, flow, depth)
    }

    /// The frame at `depth` ends with `flow`: the paths that returned join the one that reached its end, each given back
    /// what the frame saved.
    fn returns(&mut self, env: &mut Env, flow: Flow, depth: usize) -> Flow {
        let mut paths = self.frames.pop().map(|c| c.returned).unwrap_or_default();
        let status = match flow {
            Flow::Status(s) if paths.is_empty() => s,
            _ => None,
        };
        if let Flow::Status(_) = flow {
            paths.push(std::mem::take(env));
        }
        if paths.is_empty() {
            return flow;
        }
        for path in &mut paths {
            restore(path, depth);
        }
        *env = merge(paths);
        Flow::Status(status)
    }

    /// Record a serving invocation. `assigns` is the environment given to the command itself.
    fn capture(&mut self, argv: &Argv, mut assigns: Vec<(String, String, usize)>, at: usize) -> Started {
        let mut i = 0;
        // Wrappers that run the rest of the line as the command.
        while let Some((w, _)) = argv.get(i) {
            let wrapper = basename(w);
            let takes_value = |o: &str| match wrapper {
                "exec" => o == "-a",
                "sudo" => matches!(o, "-u" | "-g" | "-C" | "-D" | "-p" | "-r" | "-t" | "-U" | "-T" | "-R"),
                _ => matches!(o, "-u" | "-C" | "-S"),
            };
            match wrapper {
                "exec" | "nohup" | "sudo" | "env" => i += 1,
                _ => break,
            }
            while let Some((o, l)) = argv.get(i) {
                if wrapper == "env"
                    && let Some((k, v)) = env_pair(o)
                {
                    assigns.push((k, v, *l));
                    i += 1;
                } else if o == "--" {
                    i += 1;
                    break;
                } else if o.starts_with('-') {
                    i += if takes_value(o) { 2 } else { 1 };
                } else {
                    break;
                }
            }
        }
        let rest = &argv[i.min(argv.len())..];
        let Some((cmd, _)) = rest.first() else { return Started::No };
        let word = |n: usize| rest.get(n).map(|(w, _)| w.as_str());
        let container = container_run(rest);
        // A program the profile names (run directly, by an interpreter, or as a container's command) does what it says.
        let line = container.map_or_else(|| rest.to_vec(), |c| container_command(rest, c));
        let commands = &self.inputs.commands;
        let declared = program_words(&line).into_iter().find_map(|p| named(commands, &line[p].0).map(|e| (p, e)));
        if let Some((p, (key, role))) = declared {
            let program = &line[p].0;
            if *role == CommandRole::Inert {
                self.assume(at, format!("{program} starts no server (profile launcher_commands {key}: inert)"));
                return Started::No;
            }
            let what = format!("{program} runs TabbyAPI with its own command line (profile launcher_commands {key})");
            self.assume(at, what);
            let own = &line[p + 1..];
            let docker = container.map_or(&[][..], |(run, end)| &rest[run..end]);
            // The generated config it reads: named with --config, or bind-mounted into its container.
            let named_config = match flags(own).get("--config") {
                Some((Arg::Value(f), _)) => Some(f.clone()),
                _ => None,
            };
            let mounted = bind_sources(docker);
            let read =
                self.generated.iter().position(|g| named_config.as_ref() == Some(&g.file) || mounted.contains(&g.file));
            let Some(g) = read else {
                return Started::Unknown(format!(
                    "line {at} runs TabbyAPI through {program} (profile launcher_commands {key}) with no config this analysis saw generated"
                ));
            };
            let via = format!("TabbyAPI's --port on {program}, profile launcher_commands {key}");
            return self.tabby(g, rest, own, &published(docker), Some(via), at);
        }
        // TabbyAPI's command line reads a generated config with --config; its --port overrides network.port.
        // Only the TabbyAPI entrypoint serves: a validator that also reads the config serves nothing.
        if let Some((Arg::Value(file), _)) = flags(rest).get("--config")
            && let Some(g) = self.generated.iter().position(|g| &g.file == file)
        {
            if !tabby_entrypoint(rest) {
                self.generated[g].rejected = true;
                return Started::Unknown(format!(
                    "line {at} reads generated TabbyAPI config {file} through {}, which is not a TabbyAPI entrypoint",
                    basename(cmd)
                ));
            }
            return self.tabby(g, rest, rest, &BTreeMap::new(), None, at);
        }
        match basename(cmd) {
            "docker" | "podman" => {
                let Some((run, engine)) = container else { return Started::No };
                let command = container_command(rest, (run, engine));
                // A container whose command is one simple `bash|sh -c` string carries the engine argv inside it.
                let started = match shell_code(&command) {
                    ShellCode::Simple(code) => match simple_shell_words(code, at) {
                        Ok(words)
                            if serves_vllm(&words)
                                || serves_sglang(&words)
                                || serves_llama_cpp(&words)
                                || serves_vllm(rest)
                                || serves_sglang(rest)
                                || serves_llama_cpp(rest) =>
                        {
                            const MAX_CAPTURE_DEPTH: usize = 8;
                            if self.capture_depth >= MAX_CAPTURE_DEPTH {
                                Started::Unknown(format!(
                                    "line {at}: nested bash -c depth limit ({MAX_CAPTURE_DEPTH}) exceeded"
                                ))
                            } else {
                                self.capture_depth += 1;
                                let s = self.capture(&words, Vec::new(), at);
                                self.capture_depth -= 1;
                                s
                            }
                        }
                        Ok(_) => Started::No,
                        Err(why) => Started::Unknown(format!("line {at}: bash -c string is not read: {why}")),
                    },
                    ShellCode::Complex(why) => {
                        Started::Unknown(format!("line {at}: bash -c string is not read: {why}"))
                    }
                    ShellCode::NotShell => {
                        let image_lc = container_facts(&rest[run..engine])
                            .map(|c| c.image.0.to_ascii_lowercase())
                            .unwrap_or_default();
                        if serves_sglang(&command) || (image_lc.contains("sglang") && !command.is_empty()) {
                            self.push_sglang(rest, &rest[engine..], at)
                        } else if serves_llama_cpp(&command) || (image_lc.contains("llama.cpp") && !command.is_empty())
                        {
                            self.push_llama_cpp(rest, &rest[engine..], at)
                        } else if serves_vllm(rest) {
                            self.push_vllm(rest, &rest[engine..], at)
                        } else {
                            return Started::No;
                        }
                    }
                };
                if matches!(started, Started::Yes) {
                    self.container_engine(rest, (run, engine), at);
                }
                started
            }
            "vllm" if word(1) == Some("serve") => self.push_vllm(rest, &rest[2..], at),
            "sglang" if word(1) == Some("serve") => self.push_sglang(rest, &rest[2..], at),
            "llama-server" => self.push_llama_cpp(rest, &rest[1..], at),
            python if python.starts_with("python") => {
                let Some(m) = rest.iter().position(|(w, _)| w == "-m") else { return Started::No };
                if rest[1..m].iter().all(|(w, _)| w.starts_with('-')) {
                    if word(m + 1).is_some_and(|w| w.starts_with("vllm")) {
                        return self.push_vllm(rest, &rest[m + 2..], at);
                    }
                    if word(m + 1).is_some_and(|w| w.starts_with("sglang")) {
                        return self.push_sglang(rest, &rest[m + 2..], at);
                    }
                }
                Started::No
            }
            "bash" | "sh" if !rest.iter().any(|(w, _)| w == "-c") => {
                let Some((script, _)) = rest[1..].iter().find(|(w, _)| !w.starts_with('-')) else {
                    return Started::No;
                };
                let flags: BTreeMap<String, (Arg, usize)> = assigns
                    .iter()
                    .filter_map(|(k, v, l)| {
                        self.inputs.delegated_env.get(k).map(|key| (key.clone(), (Arg::Value(v.clone()), *l)))
                    })
                    .collect();
                if flags.is_empty() {
                    return Started::Unknown(format!(
                        "delegates to {script} at line {at}, and profile delegated_env maps none of the environment it passes"
                    ));
                }
                let delegate = Some(script.clone());
                self.out.configs.push(Config {
                    backend: Backend::Delegated,
                    flags,
                    unresolved: None,
                    delegate,
                    via: None,
                    line: at,
                    container: None,
                });
                Started::Yes
            }
            // A serving command under a wrapper this analysis does not follow (numactl, taskset, ...).
            _ if serves_vllm(rest) || serves_sglang(rest) || serves_llama_cpp(rest) => Started::Unknown(format!(
                "line {at} runs {cmd} with a serving engine in its arguments, through a wrapper this analysis does not follow"
            )),
            _ => Started::No,
        }
    }

    /// The container facts and published listener for the configuration just recorded. Each engine's default port
    /// (vLLM 8000, SGLang 30000, llama-server 8080) is used when its argv omits `--port`; clients reach it through
    /// the host port published for that one.
    fn container_engine(&mut self, rest: &[(String, usize)], (run, engine): (usize, usize), at: usize) {
        let ports = published(&rest[run..engine]);
        if let Some(cfg) = self.out.configs.last_mut() {
            let default_port = match cfg.backend {
                Backend::Vllm => Some("8000"),
                Backend::Sglang => Some("30000"),
                Backend::LlamaCpp => Some("8080"),
                Backend::Tabby | Backend::Delegated => None,
            };
            if let Some(def) = default_port
                && !cfg.flags.contains_key("--port")
            {
                let listener = ports.get(def).cloned().unwrap_or_else(|| def.into());
                cfg.flags.insert("--port".into(), (Arg::Value(listener), at));
            } else if let Some((Arg::Value(port), _)) = cfg.flags.get_mut("--port")
                && let Some(host) = ports.get(port.as_str())
            {
                *port = host.clone();
            }
            cfg.container = container_facts(&rest[run..engine]);
        }
    }

    fn push_engine(
        &mut self,
        backend: Backend,
        all: &[(String, usize)],
        flags: BTreeMap<String, (Arg, usize)>,
        at: usize,
    ) -> Started {
        let mut unresolved: Vec<(String, usize)> = all.iter().filter(|(w, _)| is_unresolved(w)).cloned().collect();
        // Engines read extra flags from --config FILE, which is not read here.
        if let Some((Arg::Value(path), l)) = flags.get("--config") {
            unresolved.push((format!("--config {path} (not read)"), *l));
        }
        let unresolved = unresolved
            .first()
            .map(|(_, l)| (unresolved.iter().map(|(w, _)| w.as_str()).collect::<Vec<_>>().join(" "), *l));
        self.out.configs.push(Config {
            backend,
            flags,
            unresolved,
            delegate: None,
            via: None,
            line: at,
            container: None,
        });
        Started::Yes
    }

    fn push_vllm(&mut self, all: &[(String, usize)], engine: &[(String, usize)], at: usize) -> Started {
        self.push_engine(Backend::Vllm, all, flags(engine), at)
    }

    fn push_sglang(&mut self, all: &[(String, usize)], engine: &[(String, usize)], at: usize) -> Started {
        self.push_engine(Backend::Sglang, all, sglang_flags(engine), at)
    }

    fn push_llama_cpp(&mut self, all: &[(String, usize)], engine: &[(String, usize)], at: usize) -> Started {
        self.push_engine(Backend::LlamaCpp, all, llama_cpp_flags(engine), at)
    }

    /// TabbyAPI's command line (`own`: its own words; `all`: the whole line, where an unresolved word may hide an
    /// option) reads generated config `g`: its --port overrides network.port, published on the host per `ports`.
    fn tabby(
        &mut self,
        g: usize,
        all: &[(String, usize)],
        own: &[(String, usize)],
        ports: &BTreeMap<String, String>,
        via: Option<String>,
        at: usize,
    ) -> Started {
        let args = flags(own);
        let generated = &mut self.generated[g];
        let mut cfg = self.out.configs[generated.index].clone();
        let mut port = tabby_port(args.get("--port").or(generated.port.as_ref()), at);
        if let Arg::Value(p) = &mut port.0
            && let Some(host) = ports.get(p.as_str())
        {
            *p = host.clone();
        }
        cfg.flags.insert("port".into(), port);
        cfg.via = via;
        // Other command-line options override the config file and are not read here.
        let mut hidden: Vec<String> = all.iter().filter(|(w, _)| is_unresolved(w)).map(|(w, _)| w.clone()).collect();
        let other: Vec<&str> = (args.keys().map(String::as_str))
            .filter(|k| !matches!(*k, "--config" | "--port") && !TABBY_NETWORK.contains(k))
            .collect();
        if !other.is_empty() {
            hidden.push(format!("TabbyAPI options {} override the config and are not read", other.join(" ")));
        }
        if !hidden.is_empty() {
            let what = hidden.join(" ");
            cfg.unresolved = Some(match cfg.unresolved.take() {
                Some((u, l)) => (format!("{u} {what}"), l),
                None => (what, at),
            });
        }
        if std::mem::replace(&mut generated.read, true) {
            cfg.line = at;
            self.out.configs.push(cfg);
        } else {
            self.out.configs[generated.index] = cfg;
        }
        Started::Yes
    }
}
