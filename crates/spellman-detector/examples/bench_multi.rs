//! Benchmark & tuning harness for `Detector::detect_spans*` on real eval sets.
//!
//! Run:
//!   cargo run --release -p spellman-detector --example bench_multi -- --model model-v17 --presets

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use rayon::prelude::*;
use spellman_detector::{Detector, Lang, MultiLangConfig, MultiLangPreset, Script};

#[derive(Parser)]
struct Args {
    /// Local model directory (model.json + model.safetensors).
    #[arg(long, default_value = "model-v17")]
    model: PathBuf,
    /// Evaluate all three presets side-by-side.
    #[arg(long)]
    presets: bool,
    /// Evaluate a single preset (conservative, balanced, sensitive).
    #[arg(long, default_value = "balanced")]
    preset: String,
    /// Skip the 5 MB throughput benchmark.
    #[arg(long)]
    skip_throughput: bool,
    /// Print failure diagnostics for same-script Latin+eng and Tatoeba.
    #[arg(long)]
    diag: bool,
}

type Key = (Lang, Script);

fn load_flores(path: &str) -> HashMap<Key, Vec<String>> {
    let mut map: HashMap<Key, Vec<String>> = HashMap::new();
    let Ok(raw) = std::fs::read_to_string(path) else {
        return map;
    };
    for line in raw.lines() {
        let Some((code, text)) = line.split_once('\t') else {
            continue;
        };
        if let Some(key) = Lang::from_nllb(code.trim()) {
            map.entry(key).or_default().push(text.to_string());
        }
    }
    map
}

fn load_iso3_tsv(path: &str) -> Vec<(Lang, String)> {
    let mut rows = Vec::new();
    let Ok(raw) = std::fs::read_to_string(path) else {
        return rows;
    };
    for line in raw.lines() {
        let Some((code, text)) = line.split_once('\t') else {
            continue;
        };
        if let Ok(lang) = code.trim().parse::<Lang>() {
            rows.push((lang, text.to_string()));
        }
    }
    rows
}

fn first_n_words(s: &str, n: usize) -> String {
    s.split_whitespace().take(n).collect::<Vec<_>>().join(" ")
}

fn has_span(spans: &[spellman_detector::LanguageSpan], want: Key) -> bool {
    spans
        .iter()
        .any(|s| s.detection.is_some_and(|d| (d.lang, d.script) == want))
}

fn dominant_char_ok(
    text: &str,
    spans: &[spellman_detector::LanguageSpan],
    want_lang: Lang,
    want_script: Option<Script>,
) -> (usize, usize, bool) {
    let mut ok_chars = 0usize;
    let mut tot_chars = 0usize;
    for s in spans {
        let alpha = text[s.range()]
            .chars()
            .filter(|c| c.is_alphabetic())
            .count();
        tot_chars += alpha;
        if let Some(d) = s.detection
            && d.lang == want_lang
            && want_script.is_none_or(|ws| d.script == ws)
        {
            ok_chars += alpha;
        }
    }
    (ok_chars, tot_chars, spans.len() == 1)
}

fn eval_mono_flores(
    det: &Detector,
    cfg: &MultiLangConfig,
    flores: &HashMap<Key, Vec<String>>,
) -> (f64, f64, usize) {
    let mut ok_c = 0usize;
    let mut tot_c = 0usize;
    let mut single_span = 0usize;
    let mut total = 0usize;
    for (&(lang, script), docs) in flores {
        for doc in docs.iter().take(200) {
            let spans = det.detect_spans_with_config(doc, cfg);
            let (oc, tc, one) = dominant_char_ok(doc, &spans, lang, Some(script));
            ok_c += oc;
            tot_c += tc;
            if one {
                single_span += 1;
            }
            total += 1;
        }
    }
    (
        100.0 * ok_c as f64 / tot_c.max(1) as f64,
        100.0 * single_span as f64 / total.max(1) as f64,
        total,
    )
}

fn eval_mono_rows(det: &Detector, cfg: &MultiLangConfig, rows: &[(Lang, String)]) -> (f64, f64) {
    let mut ok_c = 0usize;
    let mut tot_c = 0usize;
    let mut single_span = 0usize;
    let total = rows.len().max(1);
    for (lang, doc) in rows {
        let spans = det.detect_spans_with_config(doc, cfg);
        let (oc, tc, one) = dominant_char_ok(doc, &spans, *lang, None);
        ok_c += oc;
        tot_c += tc;
        if one {
            single_span += 1;
        }
    }
    (
        100.0 * ok_c as f64 / tot_c.max(1) as f64,
        100.0 * single_span as f64 / total as f64,
    )
}

struct EvalSets<'a> {
    flores: &'a HashMap<Key, Vec<String>>,
    tatoeba: &'a [(Lang, String)],
    lit_rus: &'a [(Lang, String)],
    tweets: &'a [(Lang, String)],
}

fn eval_preset(
    name: &str,
    det: &Detector,
    cfg: &MultiLangConfig,
    sets: &EvalSets<'_>,
    skip_throughput: bool,
) {
    let EvalSets {
        flores,
        tatoeba,
        lit_rus,
        tweets,
    } = *sets;
    println!("\n=== Preset: {name} ===");
    println!(
        "  cfg: min_same={} min_cross={} lam_same={} lam_cross={} soft={} strong={} verify={}",
        cfg.min_words,
        cfg.min_words_cross_script,
        cfg.switch_penalty,
        cfg.cross_script_penalty,
        cfg.soft_boundary_discount,
        cfg.strong_boundary_discount,
        cfg.verify_same_script
    );

    let (fl_char, fl_one, fl_n) = eval_mono_flores(det, cfg, flores);
    let (tat_char, tat_one) = eval_mono_rows(det, cfg, tatoeba);
    let (lit_char, lit_one) = eval_mono_rows(det, cfg, lit_rus);
    let (tw_char, tw_one) = eval_mono_rows(det, cfg, tweets);
    println!("  mono FLORES ({fl_n}): char={fl_char:.2}%  1-span={fl_one:.2}%");
    println!(
        "  mono Tatoeba ({}): char={tat_char:.2}%  1-span={tat_one:.2}%",
        tatoeba.len()
    );
    println!(
        "  mono lit_rus ({}): char={lit_char:.2}%  1-span={lit_one:.2}%",
        lit_rus.len()
    );
    println!(
        "  mono rusentitweet ({}): char={tw_char:.2}%  1-span={tw_one:.2}%",
        tweets.len()
    );

    // Build insertion tests from FLORES-200 slices.
    let eng_key = (Lang::Eng, Script::Latin);
    let Some(eng_docs) = flores.get(&eng_key) else {
        println!("  (FLORES eng_Latn missing, skipping synthetic insertion tests)");
        return;
    };

    // 1. Cross-script X + Eng (2w, 3w, 5w, 10w) + full switch.
    let cross_hosts: &[Key] = &[
        (Lang::Rus, Script::Cyrillic),
        (Lang::Ukr, Script::Cyrillic),
        (Lang::Kaz, Script::Cyrillic),
        (Lang::Bul, Script::Cyrillic),
    ];
    for &n in &[2usize, 3, 5, 10] {
        let mut hit = 0usize;
        let mut tot = 0usize;
        for &hk in cross_hosts {
            let Some(hdocs) = flores.get(&hk) else {
                continue;
            };
            for i in 0..40.min(hdocs.len()).min(eng_docs.len()) {
                let ins = first_n_words(&eng_docs[(i * 3) % eng_docs.len()], n);
                if ins.split_whitespace().count() < n {
                    continue;
                }
                let doc = format!("{} {} {}", hdocs[i], ins, hdocs[(i + 1) % hdocs.len()]);
                let spans = det.detect_spans_with_config(&doc, cfg);
                if has_span(&spans, hk) && has_span(&spans, eng_key) {
                    hit += 1;
                }
                tot += 1;
            }
        }
        println!(
            "  cross X+eng {n:>2}w (mid-clause): {hit}/{tot} ({:.1}%)",
            100.0 * hit as f64 / tot.max(1) as f64
        );
    }

    // 2. Same-script Latin + Eng (3w, 5w, 10w): mid-clause vs quoted.
    let lat_hosts: &[Key] = &[
        (Lang::Fra, Script::Latin),
        (Lang::Deu, Script::Latin),
        (Lang::Spa, Script::Latin),
        (Lang::Por, Script::Latin),
        (Lang::Ita, Script::Latin),
        (Lang::Pol, Script::Latin),
        (Lang::Tur, Script::Latin),
        (Lang::Ron, Script::Latin),
        (Lang::Kaz, Script::Latin),
        (Lang::Uzn, Script::Latin),
    ];
    for &n in &[3usize, 5, 10] {
        let mut hit_mid = 0usize;
        let mut hit_q = 0usize;
        let mut tot = 0usize;
        for &hk in lat_hosts {
            let Some(hdocs) = flores.get(&hk) else {
                continue;
            };
            for i in 0..25.min(hdocs.len()).min(eng_docs.len()) {
                let ins = first_n_words(&eng_docs[(i * 3 + 7) % eng_docs.len()], n);
                if ins.split_whitespace().count() < n {
                    continue;
                }
                let mid = format!("{} {} {}", hdocs[i], ins, hdocs[(i + 1) % hdocs.len()]);
                let quoted = format!("{}: \"{}\" {}", hdocs[i], ins, hdocs[(i + 1) % hdocs.len()]);
                let sm = det.detect_spans_with_config(&mid, cfg);
                let sq = det.detect_spans_with_config(&quoted, cfg);
                if has_span(&sm, hk) && has_span(&sm, eng_key) {
                    hit_mid += 1;
                }
                if has_span(&sq, hk) && has_span(&sq, eng_key) {
                    hit_q += 1;
                }
                tot += 1;
            }
        }
        println!(
            "  same  Latn+eng {n:>2}w: mid={hit_mid}/{tot} ({:.1}%)  quoted={hit_q}/{tot} ({:.1}%)",
            100.0 * hit_mid as f64 / tot.max(1) as f64,
            100.0 * hit_q as f64 / tot.max(1) as f64,
        );
    }

    // 3. Same-script Cyrillic + Cyrillic (5w, 10w).
    let cyr_pairs: &[(Key, Key)] = &[
        ((Lang::Rus, Script::Cyrillic), (Lang::Ukr, Script::Cyrillic)),
        ((Lang::Rus, Script::Cyrillic), (Lang::Bel, Script::Cyrillic)),
        ((Lang::Rus, Script::Cyrillic), (Lang::Kaz, Script::Cyrillic)),
        ((Lang::Rus, Script::Cyrillic), (Lang::Bul, Script::Cyrillic)),
    ];
    for &n in &[5usize, 10] {
        let mut hit_mid = 0usize;
        let mut hit_q = 0usize;
        let mut tot = 0usize;
        for &(ak, bk) in cyr_pairs {
            let (Some(adocs), Some(bdocs)) = (flores.get(&ak), flores.get(&bk)) else {
                continue;
            };
            for i in 0..25.min(adocs.len()).min(bdocs.len()) {
                let ins = first_n_words(&bdocs[(i * 2) % bdocs.len()], n);
                if ins.split_whitespace().count() < n {
                    continue;
                }
                let mid = format!("{} {} {}", adocs[i], ins, adocs[(i + 1) % adocs.len()]);
                let quoted = format!("{}: «{}» {}", adocs[i], ins, adocs[(i + 1) % adocs.len()]);
                if has_span(&det.detect_spans_with_config(&mid, cfg), ak)
                    && has_span(&det.detect_spans_with_config(&mid, cfg), bk)
                {
                    hit_mid += 1;
                }
                if has_span(&det.detect_spans_with_config(&quoted, cfg), ak)
                    && has_span(&det.detect_spans_with_config(&quoted, cfg), bk)
                {
                    hit_q += 1;
                }
                tot += 1;
            }
        }
        println!(
            "  same  Cyrl+Cyrl {n:>2}w: mid={hit_mid}/{tot} ({:.1}%)  quoted={hit_q}/{tot} ({:.1}%)",
            100.0 * hit_mid as f64 / tot.max(1) as f64,
            100.0 * hit_q as f64 / tot.max(1) as f64,
        );
    }

    // 4. Full A -> B switches (cross, same, digraphic).
    let mut sw_x_ok = 0usize;
    let mut sw_x_tot = 0usize;
    for &hk in cross_hosts {
        let Some(hdocs) = flores.get(&hk) else {
            continue;
        };
        for i in 0..30.min(hdocs.len()).min(eng_docs.len()) {
            let doc = format!("{} {}", hdocs[i], eng_docs[i]);
            let spans = det.detect_spans_with_config(&doc, cfg);
            if has_span(&spans, hk) && has_span(&spans, eng_key) {
                sw_x_ok += 1;
            }
            sw_x_tot += 1;
        }
    }
    let mut sw_s_ok = 0usize;
    let mut sw_s_tot = 0usize;
    for &hk in lat_hosts {
        let Some(hdocs) = flores.get(&hk) else {
            continue;
        };
        for i in 0..20.min(hdocs.len()).min(eng_docs.len()) {
            let doc = format!("{} {}", hdocs[i], eng_docs[i]);
            let spans = det.detect_spans_with_config(&doc, cfg);
            if has_span(&spans, hk) && has_span(&spans, eng_key) {
                sw_s_ok += 1;
            }
            sw_s_tot += 1;
        }
    }
    let digraphic_pairs: &[(Key, Key)] = &[
        ((Lang::Kaz, Script::Cyrillic), (Lang::Kaz, Script::Latin)),
        ((Lang::Uzn, Script::Cyrillic), (Lang::Uzn, Script::Latin)),
        ((Lang::Srp, Script::Cyrillic), (Lang::Srp, Script::Latin)),
    ];
    let mut sw_d_ok = 0usize;
    let mut sw_d_tot = 0usize;
    for &(ak, bk) in digraphic_pairs {
        let (Some(adocs), Some(bdocs)) = (flores.get(&ak), flores.get(&bk)) else {
            continue;
        };
        for i in 0..25.min(adocs.len()).min(bdocs.len()) {
            let doc = format!("{} {}", adocs[i], bdocs[i]);
            let spans = det.detect_spans_with_config(&doc, cfg);
            if has_span(&spans, ak) && has_span(&spans, bk) {
                sw_d_ok += 1;
            }
            sw_d_tot += 1;
        }
    }
    println!(
        "  switch A->B: cross={sw_x_ok}/{sw_x_tot} ({:.1}%)  same-latn={sw_s_ok}/{sw_s_tot} ({:.1}%)  digraphic={sw_d_ok}/{sw_d_tot} ({:.1}%)",
        100.0 * sw_x_ok as f64 / sw_x_tot.max(1) as f64,
        100.0 * sw_s_ok as f64 / sw_s_tot.max(1) as f64,
        100.0 * sw_d_ok as f64 / sw_d_tot.max(1) as f64,
    );

    // 5. Loanword absorption (1w / 2w) and tech/path probes.
    let loan_1w = [
        "Сегодня мы обсудим дедлайн и новый workflow на встрече команды.",
        "Вчера я купил себе новый MacBook для работы дома.",
        "Das ist ein sehr interessanter Begriff, nämlich Schadenfreude, im Alltag.",
        "Nous avons mangé un excellent croissant ce matin à Paris.",
        "Проверь лог в /usr/local/bin/python и ошибку std::collections::HashMap пожалуйста.",
        "Отредактируй файл crates/spellman-detector/src/multi.rs и запусти тесты.",
    ];
    let loan_2w = [
        "Наша команда использует pull request для ревью каждого изменения в проекте.",
        "Я хочу выпить хороший flat white в этой маленькой кофейне.",
        "Он просто сделал force push прямо в главную ветку репозитория.",
    ];
    let abs1 = loan_1w
        .iter()
        .filter(|t| det.detect_spans_with_config(t, cfg).len() == 1)
        .count();
    let abs2 = loan_2w
        .iter()
        .filter(|t| det.detect_spans_with_config(t, cfg).len() == 1)
        .count();
    let short_mixed = det.detect_spans_with_config("Ошибка: access denied", cfg);
    let rus_thai = det.detect_spans_with_config("Привет, я сейчас в Бангкоке: สวัสดีชาวโลกครับ!", cfg);
    println!(
        "  absorbed: 1w+paths={abs1}/{}  2w={abs2}/{}  short_mixed_spans={}  rus_thai_spans={}",
        loan_1w.len(),
        loan_2w.len(),
        short_mixed.len(),
        rus_thai.len(),
    );

    // 6. Throughput on ~5 MB synthetic multilingual doc + paragraph batch.
    if !skip_throughput {
        let seed_para = "Это длинный русский абзац с небольшой английской цитатой: \"This is a completely natural English quotation inside Russian prose\", и продолжением мысли. \
            Nous continuons avec une phrase en français qui explique le contexte général. \
            Қазақ тілінде жазылған сөйлем, содан кейін латын әліпбиімен: Qazaq tilinde jazylǵan sóılem.\n\n";
        let mut book = String::with_capacity(5_200_000);
        while book.len() < 5_000_000 {
            book.push_str(seed_para);
        }
        let t0 = Instant::now();
        let book_spans = det.detect_spans_with_config(&book, cfg);
        let dt = t0.elapsed();
        let mb_s = (book.len() as f64 / 1_000_000.0) / dt.as_secs_f64();
        println!(
            "  throughput 5MB 1-doc: {:.1} ms ({mb_s:.1} MB/s, {} spans)",
            dt.as_secs_f64() * 1000.0,
            book_spans.len()
        );

        let paras: Vec<&str> = book.split("\n\n").filter(|s| !s.is_empty()).collect();
        let total_mb = paras.iter().map(|p| p.len()).sum::<usize>() as f64 / 1_000_000.0;
        let t1 = Instant::now();
        let par_spans: Vec<_> = paras
            .par_iter()
            .map(|p| det.detect_spans_with_config(p, cfg))
            .collect();
        let dt_par = t1.elapsed();
        let mb_s_par = total_mb / dt_par.as_secs_f64();
        println!(
            "  throughput {} paras (all cores): {:.1} ms ({mb_s_par:.1} MB/s)",
            par_spans.len(),
            dt_par.as_secs_f64() * 1000.0
        );
    }
}

fn main() {
    let args = Args::parse();
    let t_load = Instant::now();
    let det = Detector::load(&args.model).expect("failed to load model");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    // Warm up lazy calibration.
    let _ = det.detect_spans("Привет мир");
    println!("loaded {} in {load_ms:.2} ms", args.model.display());

    let flores = load_flores("eval/v17_flores_eval.tsv");
    let tatoeba = load_iso3_tsv("eval/tatoeba_eval.tsv");
    let lit_rus = load_iso3_tsv("eval/lit_rus_eval.tsv");
    let tweets = load_iso3_tsv("eval/rusentitweet_eval_v2.tsv");
    println!(
        "eval sets: flores={} slices, tatoeba={}, lit_rus={}, tweets={}",
        flores.len(),
        tatoeba.len(),
        lit_rus.len(),
        tweets.len()
    );

    if args.diag {
        let eng_key = (Lang::Eng, Script::Latin);
        let eng_docs = flores.get(&eng_key).unwrap();
        let lat_hosts: &[Key] = &[
            (Lang::Fra, Script::Latin),
            (Lang::Deu, Script::Latin),
            (Lang::Spa, Script::Latin),
            (Lang::Por, Script::Latin),
            (Lang::Ita, Script::Latin),
            (Lang::Pol, Script::Latin),
            (Lang::Tur, Script::Latin),
            (Lang::Ron, Script::Latin),
            (Lang::Kaz, Script::Latin),
            (Lang::Uzn, Script::Latin),
        ];
        println!("\n=== DIAG: sweep lam_same (with verify) ===");
        let cyr_pairs: &[(Key, Key)] = &[
            ((Lang::Rus, Script::Cyrillic), (Lang::Ukr, Script::Cyrillic)),
            ((Lang::Rus, Script::Cyrillic), (Lang::Bel, Script::Cyrillic)),
            ((Lang::Rus, Script::Cyrillic), (Lang::Kaz, Script::Cyrillic)),
            ((Lang::Rus, Script::Cyrillic), (Lang::Bul, Script::Cyrillic)),
        ];
        for &lam in &[1.4f32, 1.8, 2.1, 2.4, 2.8, 3.2, 3.8] {
            let c = MultiLangPreset::Balanced.config().with_switch_penalty(lam);
            let (fl_char, fl_one, _) = eval_mono_flores(&det, &c, &flores);
            let (lit_char, lit_one) = eval_mono_rows(&det, &c, &lit_rus);
            let (tw_char, tw_one) = eval_mono_rows(&det, &c, &tweets);
            let mut m5 = 0usize;
            let mut q5 = 0usize;
            let mut m10 = 0usize;
            let mut q10 = 0usize;
            let mut tot = 0usize;
            for &hk in lat_hosts {
                let hdocs = flores.get(&hk).unwrap();
                for i in 0..25 {
                    let ins5 = first_n_words(&eng_docs[(i * 3 + 7) % eng_docs.len()], 5);
                    let ins10 = first_n_words(&eng_docs[(i * 3 + 7) % eng_docs.len()], 10);
                    if ins10.split_whitespace().count() < 10 {
                        continue;
                    }
                    let dm5 = format!("{} {} {}", hdocs[i], ins5, hdocs[(i + 1) % hdocs.len()]);
                    let dq5 = format!(
                        "{}: \"{}\" {}",
                        hdocs[i],
                        ins5,
                        hdocs[(i + 1) % hdocs.len()]
                    );
                    let dm10 = format!("{} {} {}", hdocs[i], ins10, hdocs[(i + 1) % hdocs.len()]);
                    let dq10 = format!(
                        "{}: \"{}\" {}",
                        hdocs[i],
                        ins10,
                        hdocs[(i + 1) % hdocs.len()]
                    );
                    if has_span(&det.detect_spans_with_config(&dm5, &c), eng_key) {
                        m5 += 1;
                    }
                    if has_span(&det.detect_spans_with_config(&dq5, &c), eng_key) {
                        q5 += 1;
                    }
                    if has_span(&det.detect_spans_with_config(&dm10, &c), eng_key) {
                        m10 += 1;
                    }
                    if has_span(&det.detect_spans_with_config(&dq10, &c), eng_key) {
                        q10 += 1;
                    }
                    tot += 1;
                }
            }
            let mut c5 = 0usize;
            let mut ctot = 0usize;
            for &(ak, bk) in cyr_pairs {
                let (Some(adocs), Some(bdocs)) = (flores.get(&ak), flores.get(&bk)) else {
                    continue;
                };
                for i in 0..25.min(adocs.len()).min(bdocs.len()) {
                    let ins = first_n_words(&bdocs[(i * 2) % bdocs.len()], 5);
                    let dq = format!("{}: «{}» {}", adocs[i], ins, adocs[(i + 1) % adocs.len()]);
                    if has_span(&det.detect_spans_with_config(&dq, &c), bk) {
                        c5 += 1;
                    }
                    ctot += 1;
                }
            }
            println!(
                "  lam={lam:.1} | FL={fl_char:.2}%({fl_one:.1}%) lit={lit_char:.2}%({lit_one:.1}%) tw={tw_char:.2}%({tw_one:.1}%) | L+e m5={:.1}% q5={:.1}% m10={:.1}% q10={:.1}% | C+C q5={:.1}%",
                100.0 * m5 as f64 / tot as f64,
                100.0 * q5 as f64 / tot as f64,
                100.0 * m10 as f64 / tot as f64,
                100.0 * q10 as f64 / tot as f64,
                100.0 * c5 as f64 / ctot.max(1) as f64,
            );
        }
        println!("\n=== DIAG: sample FLORES splits (lam=2.1) ===");
        let c = MultiLangPreset::Balanced.config().with_switch_penalty(2.1);
        let mut shown_fl = 0usize;
        for &hk in lat_hosts {
            let hdocs = flores.get(&hk).unwrap();
            for doc in hdocs.iter().take(200) {
                let spans = det.detect_spans_with_config(doc, &c);
                if spans.len() > 1 && shown_fl < 10 {
                    let sdesc: Vec<String> = spans
                        .iter()
                        .map(|s| {
                            format!(
                                "{:?}:{:?}",
                                s.detection.map(|d| (d.lang, d.script)),
                                &doc[s.range()]
                            )
                        })
                        .collect();
                    println!("  [{hk:?}] {}", sdesc.join(" | "));
                    shown_fl += 1;
                }
            }
        }
        return;
    }

    let sets = EvalSets {
        flores: &flores,
        tatoeba: &tatoeba,
        lit_rus: &lit_rus,
        tweets: &tweets,
    };
    if args.presets {
        for (name, preset) in [
            ("conservative", MultiLangPreset::Conservative),
            ("balanced", MultiLangPreset::Balanced),
            ("sensitive", MultiLangPreset::Sensitive),
        ] {
            eval_preset(name, &det, &preset.config(), &sets, args.skip_throughput);
        }
    } else {
        let preset = match args.preset.as_str() {
            "conservative" => MultiLangPreset::Conservative,
            "balanced" => MultiLangPreset::Balanced,
            "sensitive" => MultiLangPreset::Sensitive,
            other => panic!("unknown preset: {other}"),
        };
        eval_preset(
            &args.preset,
            &det,
            &preset.config(),
            &sets,
            args.skip_throughput,
        );
    }
}
