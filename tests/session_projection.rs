//! The boundary between the private session corpus and what may be shared: the hygiene marker rule, the
//! private-directory writer and the summary's projection.

use sonde_llm::hygiene;

#[test]
fn the_marker_rule_flags_a_marked_tree_and_a_raw_tier_line_but_not_schema_strings() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    // Schema strings, the marker's name in prose and a synthetic line: sonde-llm's own sources and fixtures.
    let synthetic = r#"{"schema":"sonde-llm/session-replay-corpus/v1","text_tier":"synthetic"}"#;
    std::fs::write(root.join("corpus.jsonl"), format!("{synthetic}\n")).unwrap();
    let doc = "Schemas: sonde-llm/session-replay-corpus/v1, sonde-llm/kl-prompts/v1. A `.sonde-private` marker.\n";
    std::fs::write(root.join("notes.md"), doc).unwrap();
    let rules = hygiene::rules(None).unwrap();
    assert_eq!(hygiene::scan(root, &rules).unwrap(), vec![]);

    std::fs::create_dir(root.join("private")).unwrap();
    std::fs::write(root.join("private").join(hygiene::PRIVATE_MARKER), "").unwrap();
    // Assembled at run time so this source file does not trip its own scan.
    let raw = format!("{{\"schema\": \"x\", \"text_tier\" : \"{}\"}}\n", "raw");
    std::fs::write(root.join("leak.jsonl"), format!("{synthetic}\n{raw}")).unwrap();
    let got: Vec<(String, usize, String)> = hygiene::scan(root, &rules)
        .unwrap()
        .into_iter()
        .map(|h| (h.path.display().to_string().replace('\\', "/"), h.line, h.label))
        .collect();
    assert_eq!(
        got,
        vec![
            ("leak.jsonl".into(), 2, "raw-tier line".into()),
            ("private/.sonde-private".into(), 0, "private-tier marker".into()),
        ]
    );
}
