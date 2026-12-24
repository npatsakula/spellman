//! `spellman` — command-line interface for the detector.
//!
//! Subcommands:
//! - `detect` — read stdin, write ISO 639-3 codes: the whole input as one
//!   document by default, one document per line with `--lines`, `und` when
//!   no supported-script letters are found;
//! - `eval`   — accuracy + throughput over eval TSV files (`code<TAB>text`);
//! - `bench`  — probe detections + single- and multi-thread timing.
//!
//! The language inventory is used exclusively through spellman-detector's
//! re-exports — this crate has no direct `spellman-language` dependency.

use std::error::Error;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use rayon::prelude::*;
use spellman_detector::{
    Detection, Detector, Lang, LanguageSpan, MultiLangPreset, Script, summarize_spans,
};

const PAR_MIN_BATCH: usize = 64;

fn detect_par(detector: &Detector, texts: &[&str]) -> Vec<Option<Detection>> {
    if texts.len() < PAR_MIN_BATCH {
        return detector.detect_batch(texts);
    }
    texts
        .par_iter()
        .with_min_len(PAR_MIN_BATCH)
        .map(|t| detector.detect(t))
        .collect()
}

#[derive(Parser)]
#[command(
    name = "spellman",
    version,
    about = "Cyrillic-optimized language detection (42 languages: 32 trained in a 32-byte SIMD row + 10 direct-script)"
)]
struct Cli {
    /// Model directory (model.json + model.safetensors), or
    /// `hf:<owner>/<repo>[/variant]` to fetch it from the Hugging Face Hub.
    #[arg(long, global = true, default_value = "model", env = "SPELLMAN_MODEL")]
    model: PathBuf,

    #[command(subcommand)]
    command: Command,
}

#[derive(Copy, Clone, Debug, Default, ValueEnum)]
enum CliPreset {
    Conservative,
    #[default]
    Balanced,
    Sensitive,
}

impl From<CliPreset> for MultiLangPreset {
    fn from(value: CliPreset) -> Self {
        match value {
            CliPreset::Conservative => MultiLangPreset::Conservative,
            CliPreset::Balanced => MultiLangPreset::Balanced,
            CliPreset::Sensitive => MultiLangPreset::Sensitive,
        }
    }
}

#[derive(Subcommand)]
enum Command {
    /// Detect the language of stdin; prints one ISO 639-3 code (`und` when
    /// the text contains no supported-script letters).
    Detect {
        /// Treat each input line as its own document (one code per line).
        #[arg(long)]
        lines: bool,
        /// Print JSON records (lang/script/name/confidence/uncertain) instead of bare codes.
        #[arg(long)]
        json: bool,
        /// Segment mixed-language text into contiguous spans without retraining.
        #[arg(long)]
        multi: bool,
        /// Sensitivity preset for `--multi`.
        #[arg(long, value_enum, default_value_t = CliPreset::Balanced)]
        preset: CliPreset,
    },
    /// Accuracy + throughput over eval TSV files (`code<TAB>text` per line).
    Eval {
        /// Eval TSV files to score.
        #[arg(required = true)]
        files: Vec<PathBuf>,
        /// Run sequentially on one thread instead of across all cores.
        #[arg(long)]
        single_thread: bool,
        /// Timed eval repeats (reports median when > 1).
        #[arg(long, default_value_t = 1)]
        repeats: usize,
    },
    /// Probe texts, detections, and steady-state single- and multi-thread timing.
    Bench {
        /// Timed batch repeats.
        #[arg(long, default_value_t = 20)]
        repeats: usize,
        /// Documents per timed batch.
        #[arg(long, default_value_t = 4096)]
        batch: usize,
    },
}

/// Resolve `--model` to a local model directory: `hf:<owner>/<repo>[/variant]`
/// goes through the detector crate's Hub support (standard HF cache, replayed
/// when warm); anything else is a local path, used as-is.
fn resolve_model(spec: &str) -> Result<PathBuf, Box<dyn Error>> {
    match spellman_detector::hub::parse_hub_ref(spec) {
        Some((repo, variant)) => Ok(spellman_detector::hub::download_model(
            &repo,
            variant.as_deref(),
        )?),
        None => Ok(spec.into()),
    }
}

fn main() {
    let cli = Cli::parse();
    let model_dir = match resolve_model(&cli.model.to_string_lossy()) {
        Ok(dir) => dir,
        Err(err) => {
            eprintln!("spellman: {err}");
            std::process::exit(1);
        }
    };
    let result = match &cli.command {
        Command::Detect {
            lines,
            json,
            multi,
            preset,
        } => detect(&model_dir, *lines, *json, *multi, (*preset).into()),
        Command::Eval {
            files,
            single_thread,
            repeats,
        } => eval(&model_dir, files, *single_thread, *repeats),
        Command::Bench { repeats, batch } => bench(&model_dir, *repeats, *batch),
    };
    if let Err(err) = result {
        eprintln!("spellman: {err}");
        std::process::exit(1);
    }
}

/// ISO 639-3 code of a detection; `und` (undetermined) when the router
/// found no letters from a supported script.
fn code_of(d: Option<Detection>) -> &'static str {
    d.map(|d| d.lang.code()).unwrap_or("und")
}

fn write_detection(out: &mut impl Write, d: Option<Detection>, json: bool) -> io::Result<()> {
    if json {
        let record = match d {
            Some(d) => serde_json::json!({
                "lang": d.lang.code(),
                "script": d.script.code(),
                "name": d.lang.name(),
                "confidence": d.confidence,
                "uncertain": d.is_uncertain,
            }),
            None => serde_json::json!({
                "lang": "und",
                "script": serde_json::Value::Null,
                "name": "Undetermined",
                "confidence": 0.0,
                "uncertain": true,
            }),
        };
        writeln!(out, "{record}")
    } else {
        writeln!(out, "{}", code_of(d))
    }
}

fn write_spans(
    out: &mut impl Write,
    text: &str,
    spans: &[LanguageSpan],
    json: bool,
) -> io::Result<()> {
    if json {
        let shares = summarize_spans(text, spans);
        let spans_json: Vec<serde_json::Value> = spans
            .iter()
            .map(|s| {
                let slice = &text[s.range()];
                match s.detection {
                    Some(d) => serde_json::json!({
                        "start": s.start,
                        "end": s.end,
                        "lang": d.lang.code(),
                        "script": d.script.code(),
                        "nllb": d.nllb(),
                        "confidence": d.confidence,
                        "uncertain": d.is_uncertain,
                        "text": slice,
                    }),
                    None => serde_json::json!({
                        "start": s.start,
                        "end": s.end,
                        "lang": "und",
                        "script": serde_json::Value::Null,
                        "nllb": "und",
                        "confidence": 0.0,
                        "uncertain": true,
                        "text": slice,
                    }),
                }
            })
            .collect();
        let shares_json: Vec<serde_json::Value> = shares
            .iter()
            .map(|sh| {
                serde_json::json!({
                    "lang": sh.lang.map_or("und", Lang::code),
                    "script": sh.script.map(Script::code),
                    "share": sh.share,
                    "bytes": sh.bytes,
                    "span_count": sh.span_count,
                })
            })
            .collect();
        let record = serde_json::json!({
            "spans": spans_json,
            "shares": shares_json,
        });
        writeln!(out, "{record}")
    } else {
        for s in spans {
            let (tag, conf) = match s.detection {
                Some(d) => (d.nllb(), d.confidence),
                None => ("und".to_owned(), 0.0),
            };
            let snippet = text[s.range()].escape_default();
            writeln!(out, "{}..{}\t{tag}\t{conf:.3}\t{snippet}", s.start, s.end)?;
        }
        Ok(())
    }
}

fn detect(
    model_dir: &Path,
    lines: bool,
    json: bool,
    multi: bool,
    preset: MultiLangPreset,
) -> Result<(), Box<dyn Error>> {
    let mut input = String::new();
    let mut stdin = io::stdin().lock();
    stdin.read_to_string(&mut input)?;

    let detector = Detector::load(model_dir)?;
    let stdout = io::stdout();
    let mut out = stdout.lock();

    if multi {
        if lines {
            let docs: Vec<&str> = input.lines().collect();
            let results: Vec<Vec<LanguageSpan>> = if docs.len() < PAR_MIN_BATCH {
                docs.iter()
                    .map(|t| detector.detect_spans_with_preset(t, preset))
                    .collect()
            } else {
                docs.par_iter()
                    .with_min_len(PAR_MIN_BATCH)
                    .map(|t| detector.detect_spans_with_preset(t, preset))
                    .collect()
            };
            for (doc, spans) in docs.iter().zip(&results) {
                write_spans(&mut out, doc, spans, json)?;
            }
        } else {
            let trimmed = input.trim();
            let spans = detector.detect_spans_with_preset(trimmed, preset);
            write_spans(&mut out, trimmed, &spans, json)?;
        }
    } else if lines {
        let docs: Vec<&str> = input.lines().collect();
        for d in detect_par(&detector, &docs) {
            write_detection(&mut out, d, json)?;
        }
    } else {
        let d = detector.detect(input.trim());
        write_detection(&mut out, d, json)?;
    }
    out.flush()?;
    Ok(())
}

fn eval(
    model_dir: &Path,
    files: &[PathBuf],
    single_thread: bool,
    repeats: usize,
) -> Result<(), Box<dyn Error>> {
    let repeats = repeats.max(1);
    let mut rows: Vec<(Lang, String)> = Vec::new();
    let mut skipped = 0usize;
    for path in files {
        let text = std::fs::read_to_string(path)?;
        for line in text.lines() {
            let Some((code, text)) = line.split_once('\t') else {
                skipped += 1;
                continue;
            };
            match code.trim().parse::<Lang>() {
                Ok(lang) => rows.push((lang, text.to_string())),
                Err(_) => skipped += 1,
            }
        }
    }
    if rows.is_empty() {
        return Err(format!("no usable rows (skipped {skipped}) in {files:?}").into());
    }
    let note = if skipped > 0 {
        format!(" ({skipped} rows skipped)")
    } else {
        String::new()
    };
    println!(
        "eval: {} samples from {} file(s){note}",
        rows.len(),
        files.len()
    );

    let detector = Detector::load(model_dir)?;
    let refs: Vec<&str> = rows.iter().map(|(_, t)| t.as_str()).collect();

    // Warm up caches, thread-local scratch buffers, and (for parallel runs)
    // the rayon thread pool so `dt` reflects steady-state detection time.
    if single_thread {
        std::hint::black_box(detector.detect_batch(&refs[..refs.len().min(256)]));
    } else {
        std::hint::black_box(detect_par(&detector, &refs[..refs.len().min(8192)]));
    }

    let mut preds = Vec::new();
    let mut durations = Vec::with_capacity(repeats);
    for i in 0..repeats {
        let t = Instant::now();
        let batch = if single_thread {
            detector.detect_batch(&refs)
        } else {
            detect_par(&detector, &refs)
        };
        let dt = t.elapsed();
        durations.push(dt);
        if i == 0 {
            preds = batch;
        } else {
            std::hint::black_box(batch);
        }
    }
    durations.sort();
    let med = durations[durations.len() / 2];

    let ok = rows
        .iter()
        .zip(&preds)
        .filter(|((gold, _), d)| d.is_some_and(|d| d.lang == *gold))
        .count();
    println!(
        "accuracy:   {}/{} ({:.2}%)",
        ok,
        rows.len(),
        100.0 * ok as f64 / rows.len() as f64
    );
    let us = med.as_nanos() as f64 / rows.len() as f64 / 1000.0;
    if repeats == 1 {
        println!("throughput: {med:?} total, {us:.2} µs/sample");
    } else {
        println!(
            "throughput (median of {repeats}): {med:?} total, {us:.2} µs/sample (min {:?})",
            durations[0]
        );
    }
    Ok(())
}

/// Probe texts: one per hard pair plus the script-routed and no-script
/// cases (indices 8/9/10 are asserted below — keep them last).
const PROBES: [&str; 11] = [
    "Съешь ещё этих мягких французских булок, да выпей чаю",
    "The quick brown fox jumps over the lazy dog",
    "Швидкість світла у вакуумі є фундаментальною фізичною константою",
    "Ґей, хлопці, не вспію на вербі гнізде, а на світанку повені",
    "Абдыгапардың әжейі өңірлі ғажайып үй құдықын шолып жүр",
    "El veloz murciélago hindú comía feliz cardillo y kiwi",
    "Portez ce vieux whisky au juge blond qui fume",
    "Victor jagt zwölf Boxkämpfer quer über den großen Sylter Deich",
    "快速棕色狐狸跳过了懒狗", // cmn — script-routed
    "こんにちは世界",         // jpn — script-routed
    "12345 !!!",              // no supported-script letters
];

fn bench(model_dir: &Path, repeats: usize, batch: usize) -> Result<(), Box<dyn Error>> {
    let batch = batch.max(PROBES.len());
    let t = Instant::now();
    let detector = Detector::load(model_dir)?;
    let load = t.elapsed();

    let results = detector.detect_batch(&PROBES);
    assert_eq!(
        results[8].map(|d| (d.lang, d.script)),
        Some((Lang::Cmn, Script::Han))
    );
    assert_eq!(
        results[9].map(|d| (d.lang, d.script)),
        Some((Lang::Jpn, Script::Kana))
    );
    assert_eq!(results[10], None);

    println!("load: {load:?}");
    println!("probes:");
    for (text, d) in PROBES.iter().zip(&results) {
        match d {
            Some(d) => {
                let flag = if d.is_uncertain { "  (uncertain)" } else { "" };
                println!("  {:>40.40}  {d:<8}  conf={:.3}{flag}", text, d.confidence);
            }
            None => println!("  {:>40.40}  {:<8}  (no script)", text, "und"),
        }
    }

    let full: Vec<&str> = PROBES.iter().copied().cycle().take(batch).collect();
    let per = |d: std::time::Duration| d.as_nanos() as f64 / batch as f64 / 1000.0;

    let mut seq_times = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let t = Instant::now();
        std::hint::black_box(detector.detect_batch(&full));
        seq_times.push(t.elapsed());
    }
    seq_times.sort();
    println!("batch sequential, {repeats} x {batch}:");
    println!(
        "  min {:?} ({:.2} µs/sample)  median {:?} ({:.2} µs/sample)",
        seq_times[0],
        per(seq_times[0]),
        seq_times[seq_times.len() / 2],
        per(seq_times[seq_times.len() / 2])
    );

    let mut par_times = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let t = Instant::now();
        std::hint::black_box(detect_par(&detector, &full));
        par_times.push(t.elapsed());
    }
    par_times.sort();
    println!("batch parallel, {repeats} x {batch}:");
    println!(
        "  min {:?} ({:.2} µs/sample)  median {:?} ({:.2} µs/sample)",
        par_times[0],
        per(par_times[0]),
        par_times[par_times.len() / 2],
        per(par_times[par_times.len() / 2])
    );

    for text in PROBES.iter().cycle().take(64) {
        std::hint::black_box(detector.detect(text));
    }
    let iters = 2000usize;
    let t = Instant::now();
    for i in 0..iters {
        std::hint::black_box(detector.detect(PROBES[i % PROBES.len()]));
    }
    let ns = t.elapsed().as_nanos() as f64 / iters as f64;
    println!("single: {ns:.0} ns/doc over {iters} docs");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn detection(lang: Lang, script: Script, confidence: f32, uncertain: bool) -> Detection {
        Detection {
            lang,
            script,
            confidence,
            is_uncertain: uncertain,
        }
    }

    #[test]
    fn bare_code_output() {
        let mut buf = Vec::new();
        write_detection(
            &mut buf,
            Some(detection(Lang::Kaz, Script::Cyrillic, 0.99, false)),
            false,
        )
        .unwrap();
        assert_eq!(String::from_utf8(buf).unwrap(), "kaz\n");
    }

    #[test]
    fn undetermined_and_json_output() {
        let mut buf = Vec::new();
        write_detection(&mut buf, None, false).unwrap();
        assert_eq!(String::from_utf8(buf).unwrap(), "und\n");

        let mut buf = Vec::new();
        write_detection(&mut buf, None, true).unwrap();
        let record: serde_json::Value =
            serde_json::from_str(String::from_utf8(buf).unwrap().trim()).unwrap();
        assert_eq!(record["lang"], "und");
        assert!(record["script"].is_null());
        assert_eq!(record["uncertain"], true);

        let mut buf = Vec::new();
        write_detection(
            &mut buf,
            Some(detection(Lang::Kaz, Script::Cyrillic, 0.99, false)),
            true,
        )
        .unwrap();
        let record: serde_json::Value =
            serde_json::from_str(String::from_utf8(buf).unwrap().trim()).unwrap();
        assert_eq!(record["lang"], "kaz");
        assert_eq!(record["script"], "Cyrl");
        assert_eq!(record["name"], "Kazakh");
        assert_eq!(record["uncertain"], false);

        let mut buf = Vec::new();
        write_detection(
            &mut buf,
            Some(detection(Lang::Kaz, Script::Latin, 0.99, false)),
            true,
        )
        .unwrap();
        let record: serde_json::Value =
            serde_json::from_str(String::from_utf8(buf).unwrap().trim()).unwrap();
        assert_eq!(record["lang"], "kaz");
        assert_eq!(record["script"], "Latn");
        assert_eq!(record["name"], "Kazakh");
        assert_eq!(record["uncertain"], false);
    }

    #[test]
    fn write_spans_plain_and_json_output() {
        let text = "Привет, \"Hello world\"";
        let spans = vec![
            LanguageSpan {
                start: 0,
                end: "Привет, ".len(),
                detection: Some(detection(Lang::Rus, Script::Cyrillic, 0.99, false)),
            },
            LanguageSpan {
                start: "Привет, ".len(),
                end: text.len(),
                detection: Some(detection(Lang::Eng, Script::Latin, 0.95, false)),
            },
        ];

        let mut plain = Vec::new();
        write_spans(&mut plain, text, &spans, false).unwrap();
        let plain = String::from_utf8(plain).unwrap();
        let lines: Vec<&str> = plain.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("\trus_Cyrl\t0.990\t"));
        assert!(lines[1].contains("\teng_Latn\t0.950\t"));

        let mut json_buf = Vec::new();
        write_spans(&mut json_buf, text, &spans, true).unwrap();
        let val: serde_json::Value =
            serde_json::from_str(String::from_utf8(json_buf).unwrap().trim()).unwrap();
        assert_eq!(val["spans"].as_array().unwrap().len(), 2);
        assert_eq!(val["spans"][0]["nllb"], "rus_Cyrl");
        assert_eq!(val["spans"][1]["nllb"], "eng_Latn");
        assert_eq!(val["shares"].as_array().unwrap().len(), 2);
    }
}
