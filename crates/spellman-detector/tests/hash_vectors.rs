//! Feature-space compatibility test: verifies `token_keys` / `bucket_tokens`
//! against `fixtures/hash_vectors.json`, the frozen v3 model compatibility
//! vector fixture.
//!
//! If this test fails after a change to `features.rs` or `hash.rs`, feature
//! extraction has drifted and shipped v3 models would score incorrectly.

use std::fs;
use std::path::Path;

use serde::Deserialize;
use spellman_detector::features::{FeatureConfig, bucket_tokens, token_keys};
use spellman_detector::hash::{FeatureHasher, HashId};

#[derive(Deserialize)]
struct Case {
    text: String,
    hash_id: String,
    seed: u32,
    n_min: u8,
    n_max: u8,
    log2_d: u32,
    keys: Vec<String>,
    buckets: Vec<u32>,
    negs: Vec<u8>,
}

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

#[test]
fn matches_v3_hash_vectors_fixture() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/hash_vectors.json");
    let fixture: Fixture = serde_json::from_str(&fs::read_to_string(&path).unwrap())
        .unwrap_or_else(|e| panic!("parse {}: {e}", path.display()));

    assert!(
        !fixture.cases.is_empty(),
        "empty fixture — restore fixtures/hash_vectors.json"
    );
    for case in &fixture.cases {
        let cfg = FeatureConfig {
            n_min: case.n_min,
            n_max: case.n_max,
        };
        let hasher = FeatureHasher {
            id: HashId::from_id(&case.hash_id)
                .unwrap_or_else(|| panic!("unknown hash id {}", case.hash_id)),
            seed: case.seed,
        };

        let keys: Vec<String> = token_keys(&case.text, &cfg)
            .into_iter()
            .map(|k| k.to_string())
            .collect();
        let expected_keys: Vec<String> = case.keys.clone();
        assert_eq!(
            keys,
            expected_keys,
            "token keys diverge for {:?} ({})",
            case.text.chars().take(30).collect::<String>(),
            case.hash_id
        );

        let toks = bucket_tokens(&case.text, &cfg, &hasher, case.log2_d);
        let buckets: Vec<u32> = toks.iter().map(|t| t.bucket).collect();
        let negs: Vec<u8> = toks.iter().map(|t| t.neg as u8).collect();
        assert_eq!(
            buckets,
            case.buckets,
            "buckets diverge for {:?} ({}, log2_d={})",
            case.text.chars().take(30).collect::<String>(),
            case.hash_id,
            case.log2_d
        );
        assert_eq!(negs, case.negs, "sign bits diverge for {}", case.hash_id);
    }
}
