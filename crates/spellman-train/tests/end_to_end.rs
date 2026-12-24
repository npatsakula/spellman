//! End-to-end integration test: Parquet -> load -> train -> quantize -> export
//! -> `Detector::load` -> inference.

use std::collections::HashMap;
use std::fs::File;
use std::sync::Arc;

use arrow_array::{RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use fearless_simd::Level;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use spellman_detector::features::FeatureConfig;
use spellman_detector::hash::FeatureHasher;
use spellman_detector::{Detector, Lang, Script};
use spellman_train::data::{LoadOptions, discover_split_files, load_split};
use spellman_train::quantize::{ExportConfig, export_model};
use spellman_train::trainer::{SpellmanTrainer, TrainConfig};

#[test]
fn parquet_train_export_and_detect_end_to_end() {
    let tmp = tempfile::tempdir().unwrap();
    let data_dir = tmp.path().join("data");
    std::fs::create_dir_all(&data_dir).unwrap();

    let rows: Vec<(&str, &str)> = vec![
        ("rus", "Привет, как дела сегодня? Очень хорошая погода."),
        ("rus", "Я люблю программировать на языке раст."),
        ("rus", "Сегодня утром я выпил чашку горячего кофе."),
        ("rus", "Мы пошли гулять в парк возле реки."),
        ("rus", "Эта книга оказалась очень интересной и полезной."),
        ("rus", "Завтра будет важная встреча в офисе."),
        (
            "eng",
            "Hello, how are you doing today? The weather is great.",
        ),
        ("eng", "I love programming in the Rust language."),
        ("eng", "This morning I drank a cup of hot coffee."),
        ("eng", "We went for a walk in the park near the river."),
        (
            "eng",
            "This book turned out to be very interesting and useful.",
        ),
        (
            "eng",
            "Tomorrow there will be an important meeting at the office.",
        ),
        ("ukr", "Привіт, як справи сьогодні? Дуже гарна погода."),
        ("ukr", "Я люблю програмувати мовою раст щодня."),
        ("ukr", "Сьогодні вранці я випив філіжанку гарячої кави."),
        ("ukr", "Ми пішли гуляти до парку біля річки."),
        ("ukr", "Ця книжка виявилася дуже цікавою та корисною."),
        ("ukr", "Завтра буде важлива зустріч в офісі."),
        ("tur", "Merhaba, bugün nasılsın? Hava çok güzel ve güneşli."),
        ("tur", "Rust programlama dilini öğrenmeyi çok seviyorum."),
        ("tur", "Bu sabah sıcak bir fincan türk kahvesi içtim."),
        ("tur", "Nehir kenarındaki parkta uzun bir yürüyüşe çıktık."),
        ("tur", "Bu kitap gerçekten çok ilginç ve faydalı çıktı."),
        ("tur", "Yarın ofiste önemli bir toplantımız olacak."),
    ];

    let schema = Arc::new(Schema::new(vec![
        Field::new("lang", DataType::Utf8, false),
        Field::new("text", DataType::Utf8, false),
    ]));
    let langs = StringArray::from(rows.iter().map(|r| r.0).collect::<Vec<_>>());
    let texts = StringArray::from(rows.iter().map(|r| r.1).collect::<Vec<_>>());
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(langs), Arc::new(texts)]).unwrap();
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3).unwrap()))
        .build();
    let parquet_path = data_dir.join("train-00000-of-00001.parquet");
    let mut writer =
        ArrowWriter::try_new(File::create(&parquet_path).unwrap(), schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();

    let files = discover_split_files(tmp.path(), "train").unwrap();
    let features = FeatureConfig::default();
    let hasher = FeatureHasher::default();
    let overrides = HashMap::new();
    let opts = LoadOptions {
        cfg: &features,
        hasher: &hasher,
        log2_d: 12,
        level: Level::new(),
        max_tokens: 128,
        tag_lexical: true,
        per_lang_cap: 0,
        cap_overrides: &overrides,
        seed: 42,
    };
    let train = load_split(&files, &opts).unwrap();
    assert_eq!(train.len(), rows.len());

    let cfg = TrainConfig {
        log2_d: 12,
        hasher,
        features,
        dim: 32,
        epochs: 20,
        batch_size: 6,
        k: 128,
        lr: 0.05,
        weight_decay: 0.01,
        per_lang_cap: 0,
        lexical_dropout: 0.1,
        dense: false,
        train_seed: 42,
        quant_max_drop: 1.0,
    };
    let mut trainer = SpellmanTrainer::new(cfg.clone(), train.len());
    let (metrics, theta) = trainer.fit(&train, &train);
    assert!(metrics.last().unwrap().val_acc > 0.99);
    assert!(theta.is_finite() && (0.0..=1.0).contains(&theta));

    let out_dir = tmp.path().join("model");
    let folded = trainer.fold();
    let export_cfg = ExportConfig {
        log2_d: cfg.log2_d,
        hash_id: cfg.hasher.id,
        seed: cfg.hasher.seed,
        features: cfg.features,
        theta,
        max_drop_pp: cfg.quant_max_drop,
    };
    export_model(&folded, &trainer.b, &export_cfg, &train, &out_dir).unwrap();

    let detector = Detector::load(&out_dir).unwrap();
    assert_eq!(detector.metadata().version, 3);
    assert_eq!(detector.metadata().languages.len(), 32);
    assert_eq!(detector.metadata().log2_d, 12);
    let rus = detector.detect("Привет, как дела сегодня?").unwrap();
    assert_eq!((rus.lang, rus.script), (Lang::Rus, Script::Cyrillic));
    let eng = detector.detect("Hello, how are you today?").unwrap();
    assert_eq!((eng.lang, eng.script), (Lang::Eng, Script::Latin));
    let ukr = detector.detect("Привіт, як справи сьогодні?").unwrap();
    assert_eq!((ukr.lang, ukr.script), (Lang::Ukr, Script::Cyrillic));
    let tur = detector.detect("Merhaba, bugün nasılsın?").unwrap();
    assert_eq!((tur.lang, tur.script), (Lang::Tur, Script::Latin));
    let hye = detector.detect("Բարև աշխարհ").unwrap();
    assert_eq!((hye.lang, hye.script), (Lang::Hye, Script::Armenian));
    let kat = detector.detect("გამარჯობა მსოფლიო").unwrap();
    assert_eq!((kat.lang, kat.script), (Lang::Kat, Script::Georgian));
    let kor = detector.detect("안녕하세요 세계").unwrap();
    assert_eq!((kor.lang, kor.script), (Lang::Kor, Script::Hangul));
}
