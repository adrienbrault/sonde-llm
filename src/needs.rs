//! The needs registry as data: each need's category, read from the embedded `needs.json`, so a report can group its
//! rows the way NEEDS.md does.

use std::collections::HashMap;
use std::sync::LazyLock;

use serde_json::Value;

/// The category of rows whose need is not in the registry.
pub const OTHER: &str = "other";

struct Registry {
    /// Category ids, in registry (NEEDS.md) order.
    order: Vec<String>,
    by_need: HashMap<String, String>,
}

static REGISTRY: LazyLock<Registry> = LazyLock::new(|| {
    let r: Value = serde_json::from_str(include_str!("../needs.json")).expect("needs.json parses");
    let ids = |k: &str| r[k].as_array().into_iter().flatten();
    Registry {
        order: ids("categories").filter_map(|c| c["id"].as_str().map(String::from)).collect(),
        by_need: ids("needs")
            .filter_map(|n| Some((n["id"].as_str()?.to_string(), n["category"].as_str()?.to_string())))
            .collect(),
    }
});

/// The category of a finding's need field (`N16` or `N16,N04`): its first need's, or [`OTHER`].
pub fn category(need: &str) -> &'static str {
    let first = need.split(',').next().unwrap_or("").trim();
    REGISTRY.by_need.get(first).map_or(OTHER, String::as_str)
}

/// The categories in registry order, [`OTHER`] last.
pub fn order() -> impl Iterator<Item = &'static str> {
    REGISTRY.order.iter().map(String::as_str).chain([OTHER])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_need_maps_to_its_first_ids_category() {
        assert_eq!(category("N16,N04"), "hardware");
        assert_eq!(category("N04"), "interactivity");
        assert_eq!(category("N99"), OTHER);
        assert_eq!(order().next(), Some("agent"));
        assert_eq!(order().last(), Some(OTHER));
    }
}
