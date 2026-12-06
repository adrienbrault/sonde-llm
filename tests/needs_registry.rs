//! needs.json is the source of truth: NEEDS.md must carry every need with the same requirement and checks, under
//! its category's heading, with a summary table listing each category's needs; IDs stay unique and contiguous and
//! every need belongs to a declared category.

use serde_json::Value;

fn registry() -> Value {
    serde_json::from_str(include_str!("../needs.json")).expect("needs.json parses")
}

fn categories(r: &Value) -> Vec<(String, String)> {
    let cats = r["categories"].as_array().expect("needs.json lists categories");
    cats.iter().map(|c| (c["id"].as_str().unwrap().to_string(), c["title"].as_str().unwrap().to_string())).collect()
}

#[test]
fn ids_are_unique_and_contiguous() {
    let r = registry();
    let ids: Vec<&str> = r["needs"].as_array().unwrap().iter().map(|n| n["id"].as_str().unwrap()).collect();
    let expected: Vec<String> = (1..=ids.len()).map(|i| format!("N{i:02}")).collect();
    assert_eq!(ids, expected);
    let cats = categories(&r);
    for n in r["needs"].as_array().unwrap() {
        let cat = n["category"].as_str().unwrap_or_else(|| panic!("{}: no category", n["id"]));
        assert!(cats.iter().any(|(id, _)| id == cat), "{}: undeclared category {cat}", n["id"]);
        let layers: Vec<&str> = n["layers"].as_array().unwrap().iter().map(|l| l.as_str().unwrap()).collect();
        for (layer, checks) in n["checks"].as_object().unwrap() {
            assert!(layers.contains(&layer.as_str()), "{}: checks for undeclared layer {layer}", n["id"]);
            assert!(!checks.as_array().unwrap().is_empty(), "{}: empty check list for {layer}", n["id"]);
        }
    }
    for (id, _) in &cats {
        let used = r["needs"].as_array().unwrap().iter().any(|n| n["category"] == id.as_str());
        assert!(used, "category {id} has no need");
    }
}

#[test]
fn needs_md_matches_the_registry() {
    let md = include_str!("../NEEDS.md");
    let r = registry();
    let cats = categories(&r);
    // Category headings, in registry order.
    let mut at = 0;
    let mut spans = Vec::new();
    for (id, title) in &cats {
        let heading = format!("\n## {title}\n");
        let start =
            md[at..].find(&heading).map(|i| at + i).unwrap_or_else(|| panic!("NEEDS.md lacks {heading:?} in order"));
        spans.push((id.clone(), start));
        at = start + 1;
    }
    let section_of = |cat: &str| {
        let i = spans.iter().position(|(id, _)| id == cat).unwrap();
        &md[spans[i].1..spans.get(i + 1).map_or(md.len(), |s| s.1)]
    };
    // The summary table, before the first category heading, lists each category's needs.
    let top = &md[..spans[0].1];
    for (id, title) in &cats {
        let ids: Vec<&str> = r["needs"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|n| n["category"] == id.as_str())
            .map(|n| n["id"].as_str().unwrap())
            .collect();
        let row = format!("| [{title}](#{}) | {} |", title.to_lowercase().replace(' ', "-"), ids.join(", "));
        assert!(top.contains(&row), "NEEDS.md summary table lacks {row:?}");
    }
    for n in r["needs"].as_array().unwrap() {
        let cat = n["category"].as_str().unwrap();
        let group = section_of(cat);
        let heading = format!("### {} — {}", n["id"].as_str().unwrap(), n["requirement"].as_str().unwrap());
        let start = group.find(&heading).unwrap_or_else(|| panic!("NEEDS.md lacks {heading:?} under {cat}"));
        let rest = &group[start + 1..];
        let section = &group[start..start + 1 + rest.find("\n### ").unwrap_or(rest.len())];
        for (layer, checks) in n["checks"].as_object().unwrap() {
            for c in checks.as_array().unwrap() {
                let c = c.as_str().unwrap();
                assert!(section.contains(&format!("`{c}`")), "{}: NEEDS.md misses {layer} check {c}", n["id"]);
            }
        }
    }
}
