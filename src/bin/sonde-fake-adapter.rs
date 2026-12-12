//! A scripted host for the experiment runner's tests (feature `fake-adapter`; release builds leave it out). It speaks
//! `sonde-llm/host-adapter/v1`. `SONDE_FAKE_SCENARIO` names the scenario, which scripts per verb and call a reply
//! (merged over the computed one), a delay, an exit code, a hang or no effect, and can plant a sentinel in every
//! free-text field, and can name the listener's `model`, each arm's listener and the `argv` every boot reports.
//! `SONDE_FAKE_STATE` is the host across invocations, hold clock included; every call is logged to `<state>.log`.
//! `checks` (`{kind: [id, ...]}`) itemizes every verify: each id true where its kind serves, else null; false when
//! injected or in the step's `fail_checks`; `mask` keeps only the last id's failure (a `set -e` in a subshell), and
//! `aggregate` adds the reply's own `ok`.
//! Called as `gate ...` or `bench ...` (the runner's `SONDE_FAKE_QUALIFY`), it stands in for a qualification child.

use std::io::{Read as _, Write as _};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

fn digest(s: &str) -> String {
    format!("sha256:{}", hex::encode(Sha256::digest(s.as_bytes())))
}

fn save(path: &str, v: &Value) {
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, v.to_string()).unwrap();
    std::fs::rename(tmp, path).unwrap();
}

fn log(path: &str, entry: Value) {
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(format!("{path}.log")).unwrap();
    f.write_all(format!("{entry}\n").as_bytes()).unwrap();
}

/// A qualification child: its argv logged; for `qualify`, writes both `--gate-out` and (when gate passes)
/// `--receipt-out`; for legacy `gate`/`bench`, writes `--json-out` or `--receipt-out`. A hang (a grandchild in its
/// group) or the scripted exit.
fn qualify_child(sc: &Value, path: &str, args: &[String]) -> ! {
    let flag = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1));
    log(path, json!({"phase": "child", "argv": args, "pid": std::process::id()}));
    if args[0] == "qualify" {
        let gate = &sc["qualify"]["gate"];
        let bench = &sc["qualify"]["bench"];
        if gate["hang"] == true || bench["hang"] == true || sc["qualify"]["qualify"]["hang"] == true {
            let mut child = std::process::Command::new("sleep").arg("60").spawn().unwrap();
            log(path, json!({"phase": "hang", "child": child.id()}));
            let _ = child.wait();
            std::process::exit(9);
        }
        let gate_exit = gate["exit"].as_i64().unwrap_or(0) as i32;
        let gate_doc = gate
            .get("report")
            .cloned()
            .unwrap_or_else(|| json!({"command": "gate", "status": if gate_exit == 0 { "PASS" } else { "FAIL" }}));
        if let Some(out) = flag("--gate-out") {
            std::fs::write(out, gate_doc.to_string()).unwrap();
        }
        if gate_exit != 0 {
            std::process::exit(gate_exit);
        }
        let mut receipt_doc = bench["receipt"].clone();
        if let (Some(d), Some(r)) = (flag("--image-digest"), receipt_doc.get_mut("recipe")) {
            r["image_digest"] = d.as_str().into();
        }
        if let Some(out) = flag("--receipt-out").filter(|_| !receipt_doc.is_null()) {
            std::fs::write(out, receipt_doc.to_string()).unwrap();
        }
        std::process::exit(bench["exit"].as_i64().unwrap_or(0) as i32)
    }
    let step = &sc["qualify"][&args[0]];
    if step["hang"] == true {
        // A minute: past any test's signal, and short-lived should a kill miss it.
        let mut child = std::process::Command::new("sleep").arg("60").spawn().unwrap();
        log(path, json!({"phase": "hang", "child": child.id()}));
        let _ = child.wait();
        std::process::exit(9);
    }
    let (out, mut doc) = match args[0].as_str() {
        "gate" => (flag("--json-out"), step.get("report").cloned().unwrap_or(json!({"command": "gate"}))),
        _ => (flag("--receipt-out"), step["receipt"].clone()),
    };
    if let (Some(d), Some(r)) = (flag("--image-digest"), doc.get_mut("recipe")) {
        r["image_digest"] = d.as_str().into();
    }
    if let Some(out) = out.filter(|_| !doc.is_null()) {
        std::fs::write(out, doc.to_string()).unwrap();
    }
    std::process::exit(step["exit"].as_i64().unwrap_or(0) as i32)
}

fn main() {
    let sc: Value =
        serde_json::from_slice(&std::fs::read(std::env::var("SONDE_FAKE_SCENARIO").unwrap()).unwrap()).unwrap();
    let path = std::env::var("SONDE_FAKE_STATE").unwrap();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if matches!(args.first().map(String::as_str), Some("gate" | "bench" | "qualify")) {
        qualify_child(&sc, &path, &args);
    }
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text).unwrap();
    let req: Value = serde_json::from_str(&text).unwrap();
    let tag = |s: &str| sc["sentinel"].as_str().map_or(s.to_string(), |x| format!("{s}-{x}"));
    let route = json!({"kind": "route", "id": tag("route"), "boot_id": tag("route-boot"),
        "image_digest": digest("route"), "model": tag("route-model")});
    let initial = match sc["busy"].as_str() {
        Some(other) => json!({"kind": "arm", "id": other, "boot_id": "other-boot", "image_digest": digest(other)}),
        None => route.clone(),
    };
    let mut st: Value = std::fs::read(&path)
        .map(|b| serde_json::from_slice(&b).unwrap())
        .unwrap_or_else(|_| json!({"calls": 0, "counts": {}, "leases": {}, "serving": initial}));

    let (verb, lease) = (req["verb"].as_str().unwrap().to_string(), req["lease"].as_str().unwrap().to_string());
    let (arm, dry) = (req["arm"].as_str().unwrap_or_default().to_string(), req["dry_run"] == true);
    let key = if dry { "dry_run".to_string() } else { verb.clone() };
    let n = st["counts"][&key].as_u64().unwrap_or(0) + 1;
    st["counts"][&key] = n.into();
    let calls = st["calls"].as_u64().unwrap() + 1;
    st["calls"] = calls.into();
    // The hold clock, and a scripted expiry at one call: the host restores its own route.
    let expire_now = sc["expire_on_call"].as_u64() == Some(calls);
    let mut expired = false;
    for (_, l) in st["leases"].as_object_mut().unwrap().iter_mut() {
        if l["state"] == "held"
            && (expire_now || now() >= l["acquired"].as_f64().unwrap() + l["hold_s"].as_f64().unwrap())
        {
            l["state"] = "expired".into();
            expired = true;
        }
    }
    if expired {
        st["serving"] = route.clone();
    }
    let step = sc["steps"].as_array().into_iter().flatten().find(|s| s["verb"] == key.as_str() && s["n"] == n);
    let step = step.cloned().unwrap_or(json!({}));
    // SAFETY: getpgrp has no preconditions.
    let (pid, pgid) = (std::process::id(), unsafe { libc::getpgrp() });
    log(&path, json!({"phase": "start", "verb": key, "n": n, "lease": lease, "arm": arm, "pid": pid, "pgid": pgid}));
    save(&path, &st);

    let delay = || std::thread::sleep(Duration::from_secs_f64(step["delay_s"].as_f64().unwrap_or(0.0)));
    let hang = || {
        if step["hang"] == true {
            // A child in the adapter's own group: the runner's timeout kill must take both.
            let mut child = std::process::Command::new("sleep").arg("600").spawn().unwrap();
            log(&path, json!({"phase": "hang", "pid": pid, "child": child.id()}));
            let _ = child.wait();
            std::process::exit(9);
        }
    };
    let mut effect = step["noop"] != true;
    let l = st["leases"][&lease].clone();
    let lstate = l["state"].as_str().unwrap_or("none").to_string();
    let mut reply = json!({});
    match key.as_str() {
        "dry_run" => effect = false,
        "boot" if lstate == "none" || lstate == "queued" => match sc["busy"].as_str() {
            Some(_) => {
                st["leases"][&lease] = json!({"state": "queued", "held": false});
                reply["waited_s"] = req["acquire_timeout_s"].clone();
                effect = false;
            }
            None => {
                let hold_s = sc["grant_s"].as_f64().or(req["hold_s"].as_f64()).unwrap();
                st["leases"][&lease] = json!({"state": "held", "held": true, "acquired": now(), "hold_s": hold_s});
                st["serving"] = json!({"kind": "none"});
                save(&path, &st);
                log(&path, json!({"phase": "acquired", "lease": lease}));
                hang();
                delay();
            }
        },
        "boot" if lstate == "held" => delay(),
        "boot" => effect = false,
        _ => {
            effect &= key == "restore";
            hang();
            delay();
        }
    }
    let boot_id =
        if sc["same_boot"] == true { tag(&format!("boot-{lease}")) } else { tag(&format!("boot-{lease}-{arm}")) };
    // `model` and `argv` in the scenario stand for a real listener's model and a launcher preflight reads.
    let model = sc["model"].as_str().map_or_else(|| tag(&format!("model-{arm}")), str::to_string);
    let argv = sc.get("argv").cloned().unwrap_or_else(|| json!(["serve", "--model", model]));
    // One process serves one image: under `same_boot` both arms report it, unless `one_image` says otherwise.
    let one_image = sc["one_image"].as_bool().unwrap_or(sc["same_boot"] == true);
    let image = digest(if one_image { "one-image" } else { &arm });
    let identity = json!({"argv": argv, "image_digest": image, "model": model});
    let lstate = st["leases"][&lease]["state"].as_str().unwrap_or("none").to_string();
    match key.as_str() {
        "dry_run" => merge(&mut reply, &identity),
        "boot" if effect && lstate == "held" => {
            st["serving"] =
                json!({"kind": "arm", "id": arm, "boot_id": boot_id, "image_digest": image, "model": model});
            merge(&mut reply, &identity);
            // `base_urls` gives an arm its own listener (a candidate that is really faster).
            let url = sc["base_urls"][&arm].as_str().or(sc["base_url"].as_str()).unwrap_or("http://127.0.0.1:9/v1");
            // The base URL as given: a sentinel in it must still reach the listener.
            merge(&mut reply, &json!({"boot_id": boot_id, "base_url": url, "boot_log": tag("ready")}));
        }
        "restore" => {
            let l = &mut st["leases"][&lease];
            let status = match l["state"].as_str().unwrap_or("none") {
                _ if !effect => "failed".to_string(),
                "none" | "queued" => {
                    *l = json!({"state": "none", "held": false});
                    effect = false;
                    "not_held".into()
                }
                "held" => {
                    l["state"] = "released".into();
                    let s = if sc["defer_to"].is_string() { "deferred" } else { "restored" };
                    st["serving"] = if s == "deferred" { json!({"kind": "none"}) } else { route.clone() };
                    s.into()
                }
                _ => {
                    effect = false;
                    l["status"].as_str().unwrap_or("restored").to_string()
                }
            };
            st["leases"][&lease]["status"] = status.clone().into();
            reply["status"] = status.into();
        }
        _ => {}
    }
    let l = &st["leases"][&lease];
    let state = l["state"].as_str().unwrap_or("none");
    let left = (state == "held").then(|| l["acquired"].as_f64().unwrap() + l["hold_s"].as_f64().unwrap() - now());
    let holder = match (state, sc["busy"].as_str(), sc["defer_to"].as_str()) {
        ("held", _, _) => json!({"holder": "self"}),
        (_, Some(o), _) | ("released", _, Some(o)) => json!({"holder": "other", "holder_name": tag(o)}),
        _ => json!({"holder": "none"}),
    };
    let mut out = json!({"schema": "sonde-llm/host-adapter/v1", "state": state, "held": l["held"] == true,
        "lease_remaining_s": left.map(|s| s.max(0.0)), "serving": st["serving"],
        "route_target": {"id": tag("route"), "image_digest": digest("route")}});
    merge(&mut out, &holder);
    merge(&mut out, &reply);
    if key == "verify"
        && let Some(scoped) = sc["checks"].as_object()
    {
        let kind = st["serving"]["kind"].as_str().unwrap_or("none");
        let ids: Vec<(&str, &str)> = scoped
            .iter()
            .flat_map(|(k, ids)| {
                ids.as_array().into_iter().flatten().filter_map(|i| i.as_str().map(|i| (k.as_str(), i)))
            })
            .collect();
        let failing =
            |id: &str| req["inject"] == id || step["fail_checks"].as_array().is_some_and(|f| f.contains(&id.into()));
        let last = ids.last().map(|x| x.1);
        let items: Vec<Value> = ids
            .iter()
            .map(|(k, id)| {
                let ok = match failing(id) && (sc["mask"] != true || Some(*id) == last) {
                    true => json!(false),
                    false if *k == kind => json!(true),
                    false => Value::Null,
                };
                json!({"id": id, "ok": ok, "detail": tag(&format!("{id} detail"))})
            })
            .collect();
        if sc["aggregate"] == true {
            out["ok"] = (!items.iter().any(|c| c["ok"] == false)).into();
        }
        out["checks"] = items.into();
    }
    merge(&mut out, &step["reply"]);
    save(&path, &st);
    log(&path, json!({"phase": "end", "verb": key, "n": n, "lease": lease, "arm": arm, "effect": effect}));
    eprintln!("{}", tag("fake adapter stderr"));
    println!("{out}");
    std::process::exit(step["exit"].as_i64().unwrap_or(0) as i32);
}

fn merge(into: &mut Value, from: &Value) {
    for (k, v) in from.as_object().into_iter().flatten() {
        into[k] = v.clone();
    }
}
