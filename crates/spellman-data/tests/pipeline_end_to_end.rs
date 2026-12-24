//! End-to-end offline integration test for `spellman-data`:
//! fetch (local Parquet, `.jsonl.gz`, CSV, TSV) -> clean (synthetic Detector +
//! lexicon gate) -> mix (dedup, holdout, zero cross-script leakage, short_floor,
//! script_caps, Zstd-19 Parquet output).

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Write;
use std::sync::Arc;

use arrow_array::{Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use flate2::Compression as GzCompression;
use flate2::write::GzEncoder;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use spellman_data::clean::{LexiconGate, hygiene_judge_rows};
use spellman_data::diverse::DiverseConfig;
use spellman_data::fetch::{cache_shard_path, fetch_recipe};
use spellman_data::formats::{read_cached_parquet, write_rows_parquet};
use spellman_data::mix::mix_recipe;
use spellman_data::recipe::{DataFormat, IngestMode, Recipe, SourceKind, SourceSpec, TranslitMode};
use spellman_detector::features::FeatureConfig;
use spellman_detector::hash::FeatureHasher;
use spellman_detector::model::{ColumnInt8, Model, ModelMetadata, QuantSpec};
use spellman_detector::{Detector, MODEL_LANGS, NUM_MODEL_LANGS};

fn make_zero_detector() -> Detector {
    let log2_d = 8u32;
    let d = 1usize << log2_d;
    let model = Model {
        metadata: ModelMetadata {
            format: "spellman-model".into(),
            version: 3,
            languages: MODEL_LANGS.iter().map(|l| l.code().to_string()).collect(),
            log2_d,
            hash: "fmix32".into(),
            seed: 0x9E37_79B9,
            n_min: 1,
            n_max: 5,
            canonicalize: true,
            lexical: true,
            theta: 0.5,
            quant: QuantSpec {
                dtype: "int8".into(),
                scheme: "column".into(),
            },
        },
        languages: MODEL_LANGS.to_vec(),
        table: ColumnInt8 {
            q: vec![0i8; (d + 1) * NUM_MODEL_LANGS],
            scales: vec![0.01f32; NUM_MODEL_LANGS],
        },
        bias: vec![0.0f32; NUM_MODEL_LANGS],
        log2_d,
        features: FeatureConfig::default(),
        hasher: FeatureHasher::default(),
    };
    Detector::from_model(model)
}

fn default_source(name: &str, kind: SourceKind) -> SourceSpec {
    SourceSpec {
        name: name.into(),
        license: "CC0-1.0".into(),
        kind,
        lang: None,
        lang_column: None,
        text_column: "text".into(),
        conversation_user_turns: false,
        tokens_join: false,
        register: "web".into(),
        where_eq: HashMap::new(),
        exclude_prefix: HashMap::new(),
        required_script: None,
        min_script_ratio: 0.0,
        forbid_scripts: Vec::new(),
        no_chars: None,
        strip_tags: Vec::new(),
        strip_literals: Vec::new(),
        ingest: IngestMode::default(),
        max_docs: 0,
        max_rows: 0,
        sample: 0,
        transliterate: None,
        diverse: None,
    }
}

#[test]
fn offline_fetch_clean_and_mix_end_to_end() {
    let tmp = tempfile::tempdir().unwrap();
    let in_dir = tmp.path().join("inputs");
    let cache_dir = tmp.path().join("cache");
    let out_dir = tmp.path().join("out");
    std::fs::create_dir_all(&in_dir).unwrap();

    // 1. Local Parquet: Kazakh Cyrillic rows (one row will be held out).
    let kaz_sents: Vec<String> = (0..40)
        .map(|i| format!("Қазақстан қалалары өте әдемі және үлкен ел {i}"))
        .collect();
    let pq_path = in_dir.join("kaz.parquet");
    {
        let schema = Arc::new(Schema::new(vec![
            Field::new("lang", DataType::Utf8, false),
            Field::new("text", DataType::Utf8, false),
        ]));
        let langs = StringArray::from(vec!["kaz"; kaz_sents.len()]);
        let texts = StringArray::from(kaz_sents.iter().map(String::as_str).collect::<Vec<_>>());
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(langs), Arc::new(texts)]).unwrap();
        let mut writer =
            ArrowWriter::try_new(File::create(&pq_path).unwrap(), schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    // 2. Local `.jsonl.gz`: Turkish UGC with one Azerbaijani `ə` row filtered by `no_chars`
    // and one `Notr` row filtered by `exclude_prefix`.
    let gz_path = in_dir.join("tur.jsonl.gz");
    {
        let file = File::create(&gz_path).unwrap();
        let mut enc = GzEncoder::new(file, GzCompression::default());
        writeln!(
            enc,
            r#"{{"text":"Bugün hava çok güzel arkadaşlar","label":"Pos"}}"#
        )
        .unwrap();
        writeln!(
            enc,
            r#"{{"text":"Bu ürün harika teşekkürler","label":"Pos"}}"#
        )
        .unwrap();
        writeln!(
            enc,
            r#"{{"text":"Lorem ipsum dolor sit amet","label":"Notr"}}"#
        )
        .unwrap();
        writeln!(enc, r#"{{"text":"Mən çox yaxşıyəm bu gün","label":"Pos"}}"#).unwrap();
        for i in 0..20 {
            writeln!(enc, r#"{{"text":"harika {i}","label":"Pos"}}"#).unwrap();
        }
        enc.finish().unwrap();
    }

    // 3. Local CSV with quoted embedded newline: Romanian reviews.
    let csv_path = in_dir.join("ron.csv");
    {
        let mut f = File::create(&csv_path).unwrap();
        writeln!(f, "language,text").unwrap();
        writeln!(f, "ro,\"Bună ziua,\nfoarte frumos produsul acesta\"").unwrap();
        writeln!(f, "it,\"Ciao mondo bellissimo prodotto\"").unwrap();
    }

    // 4. Local TSV: headerless `lang<TAB>text`.
    let tsv_path = in_dir.join("extra.tsv");
    {
        let mut f = File::create(&tsv_path).unwrap();
        writeln!(f, "pol\tCześć świecie bardzo dobry produkt").unwrap();
        writeln!(f, "hye\tԲարև աշխարհ").unwrap(); // direct-script: skipped at mix time
    }

    // 5. Holdout TSV containing kaz_sents[0].
    let holdout_path = in_dir.join("holdout.tsv");
    {
        let mut f = File::create(&holdout_path).unwrap();
        writeln!(f, "kaz\t{}", kaz_sents[0]).unwrap();
    }

    let mut kaz_cyrl_src = default_source(
        "kaz_cyrl",
        SourceKind::Local {
            paths: vec![pq_path.clone()],
            format: Some(DataFormat::Parquet),
        },
    );
    kaz_cyrl_src.lang_column = Some("lang".into());
    kaz_cyrl_src.required_script = Some("Cyrl".into());

    let mut kaz_latn_src = default_source(
        "kaz_latn",
        SourceKind::Local {
            paths: vec![pq_path],
            format: Some(DataFormat::Parquet),
        },
    );
    kaz_latn_src.lang = Some("kaz_Latn".into());
    kaz_latn_src.required_script = Some("Cyrl".into());
    kaz_latn_src.transliterate = Some(TranslitMode::KazCyrlToLatn);

    let mut tur_src = default_source(
        "tur_ugc",
        SourceKind::Local {
            paths: vec![gz_path],
            format: Some(DataFormat::Jsonl),
        },
    );
    tur_src.lang = Some("tur_Latn".into());
    tur_src.register = "ugc".into();
    tur_src
        .exclude_prefix
        .insert("label".into(), vec!["Notr".into()]);
    tur_src.no_chars = Some("əƏ".into());
    tur_src.diverse = Some(DiverseConfig::with_budget(18));

    let mut ron_src = default_source(
        "ron_csv",
        SourceKind::Local {
            paths: vec![csv_path],
            format: Some(DataFormat::Csv),
        },
    );
    ron_src.lang = Some("ron_Latn".into());
    ron_src.where_eq.insert("language".into(), "ro".into());

    let mut tsv_src = default_source(
        "extra_tsv",
        SourceKind::Local {
            paths: vec![tsv_path],
            format: Some(DataFormat::Tsv),
        },
    );
    tsv_src.lang_column = Some("lang".into());

    let mut script_caps = HashMap::new();
    script_caps.insert("kaz_Cyrl".into(), 20);
    script_caps.insert("kaz_Latn".into(), 20);

    let recipe = Recipe {
        version: 99,
        seed: 42,
        cap_per_lang: 100,
        cap_overrides: HashMap::new(),
        script_caps,
        short_floor: 0.50,
        wild_augment_frac: 0.10,
        short_augment_frac: 0.10,
        augment_base_short: false,
        holdout_files: vec![holdout_path],
        sources: vec![kaz_cyrl_src, kaz_latn_src, tur_src, ron_src, tsv_src],
    };
    recipe.validate().unwrap();

    // Fetch all sources.
    fetch_recipe(&recipe, &cache_dir, &[], false, 2).unwrap();

    // Verify Turkish filters removed Notr + `ə` rows.
    let tur_rows = read_cached_parquet(&cache_shard_path(&cache_dir, "tur_ugc")).unwrap();
    assert_eq!(tur_rows.len(), 18);
    assert!(
        tur_rows
            .iter()
            .all(|r| !r.text.contains('ə') && !r.text.contains("Lorem"))
    );

    // Verify Romanian CSV filter kept only `ro` row with collapsed newline.
    let ron_rows = read_cached_parquet(&cache_shard_path(&cache_dir, "ron_csv")).unwrap();
    assert_eq!(ron_rows.len(), 1);
    assert_eq!(ron_rows[0].text, "Bună ziua, foarte frumos produsul acesta");

    // Clean step with synthetic detector + lexicon gate runs cleanly.
    let det = make_zero_detector();
    let (kept_tur, _) = hygiene_judge_rows(tur_rows, &det, 0.995, 8);
    let gate = LexiconGate::from_map(
        spellman_detector::Lang::Aze,
        spellman_detector::Lang::Tur,
        HashMap::from([("yaxşı".into(), 5.0)]),
        4.0,
    );
    let kept_tur: Vec<_> = kept_tur
        .into_iter()
        .filter(|r| gate.keeps(r, 4.0))
        .collect();
    write_rows_parquet(&cache_shard_path(&cache_dir, "tur_ugc"), &kept_tur, 6, true).unwrap();

    // Mix into final Zstd-19 Parquet splits.
    let manifest = mix_recipe(&recipe, &cache_dir, &out_dir, 6).unwrap();
    assert!(manifest.holdout_dropped >= 1);
    assert!(out_dir.join("manifest.json").exists());
    assert!(out_dir.join("LICENSES.md").exists());

    // Read splits and verify schema + zero cross-script Kazakh leakage.
    let mut kaz_cyrl_splits: HashMap<String, &str> = HashMap::new();
    let mut kaz_latn_splits: HashMap<String, &str> = HashMap::new();
    let mut all_langs = HashSet::new();
    for split in ["train", "val", "test"] {
        let p = out_dir
            .join("data")
            .join(format!("{split}-00000-of-00001.parquet"));
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&p).unwrap())
            .unwrap()
            .build()
            .unwrap();
        for batch in reader {
            let b = batch.unwrap();
            assert_eq!(b.num_columns(), 5);
            let langs = b.column(0).as_any().downcast_ref::<StringArray>().unwrap();
            let texts = b.column(1).as_any().downcast_ref::<StringArray>().unwrap();
            let sources = b.column(2).as_any().downcast_ref::<StringArray>().unwrap();
            let scripts = b.column(3).as_any().downcast_ref::<StringArray>().unwrap();
            for i in 0..b.num_rows() {
                all_langs.insert(langs.value(i).to_owned());
                if langs.value(i) == "kaz" {
                    assert_ne!(texts.value(i), kaz_sents[0]);
                    if let Some(suffix) = texts.value(i).split_whitespace().last()
                        && suffix.chars().all(|c| c.is_ascii_digit())
                    {
                        if sources.value(i) == "kaz_cyrl" && scripts.value(i) == "Cyrl" {
                            kaz_cyrl_splits.insert(suffix.to_owned(), split);
                        } else if sources.value(i) == "kaz_latn" && scripts.value(i) == "Latn" {
                            kaz_latn_splits.insert(suffix.to_owned(), split);
                        }
                    }
                }
            }
        }
    }
    assert!(all_langs.contains("kaz"));
    assert!(all_langs.contains("tur"));
    assert!(all_langs.contains("ron"));
    assert!(all_langs.contains("pol"));
    assert!(
        !all_langs.contains("hye"),
        "direct-script lang excluded from model table"
    );
    assert!(!kaz_cyrl_splits.is_empty() && !kaz_latn_splits.is_empty());
    for (id, lat_split) in &kaz_latn_splits {
        if let Some(cyr_split) = kaz_cyrl_splits.get(id) {
            assert_eq!(
                lat_split, cyr_split,
                "cross-script split leakage for kaz row {id}"
            );
        }
    }
}
