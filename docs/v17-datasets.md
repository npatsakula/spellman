# v17 Commercially Clean Dataset Survey

Audited dataset inventory for expanding `spellman` from 26 trained languages (v16) to **32 trained languages** (21 Cyrillic + 11 Latin inside the exact 32-byte SIMD row) plus **10 direct-script languages** resolved by script routing alone.

**License policy:** Only commercially clean licenses are allowed (`CC0-1.0`, `MIT`, `Apache-2.0`, `ODC-By-1.0`, `CC-BY` 2.0/3.0/4.0, `CC-BY-SA` 3.0/4.0, `BSD`, `GPL-3.0`, Public Domain). Every `CC-BY-NC*`, `OpenRAIL`, academic-only, or unstated-license repo is explicitly rejected. `spellman-data validate` enforces this policy on [`recipes/v17.json`](../recipes/v17.json).

## 1. Selected Sources (11 New Slices)

| Slice | Web Backbone | Wild / Short UGC Anchor | Clean / Literary | Held-Out Eval |
|---|---|---|---|---|
| `azj_Latn` | `HuggingFaceFW/fineweb-2` (`azj_Latn`, ~7.32M, ODC-By-1.0) · `HPLT/HPLT2.0_cleaned` (`azj_Latn`, ~6.48M, CC0-1.0) · `wikimedia/wikipedia` (`20231101.az`, CC-BY-SA-3.0) | `hajili/azerbaijani_review_sentiment_classification` (159k Play Store reviews, MIT — LID/lex-filter vs `tur`/`rus`/`eng`) | `az.wikisource` (~12k, CC-BY-SA-4.0) | `openlanguagedata/flores_plus` (`azj_Latn`) · `vpermilp/tatoeba-sentences` (`aze`) |
| `azj_Cyrl` | `HuggingFaceFW/fineweb-2` (`azj_Cyrl`, ~5.79k docs, ODC-By-1.0) | — (windowed sentences from `azj_Cyrl`) | — | — |
| `tur_Latn` | `HuggingFaceFW/fineweb-2` (`tur_Latn`, ~95M+, ODC-By-1.0) · `HPLT/HPLT2.0_cleaned` (`tur_Latn`, ~117M, CC0-1.0) · `wikimedia/wikipedia` (`20231101.tr`, CC-BY-SA-3.0) | `turkish-nlp-suite/ForumSohbetleri` (~2.65M forum posts, CC-BY-SA-4.0) · `fthbrmnby/turkish_product_reviews` (235k, CC-BY-SA-4.0) · `winvoker/turkish-sentiment-analysis-dataset` (**Pos/Neg only — drop `Notr`**, CC-BY-SA-4.0) · `trmteb/offenseval` (~35k tweets, CC-BY-4.0) | `turkish-nlp-suite/OzenliDerlem` (1.3M, CC-BY-SA-4.0) · `turkish-nlp-suite/Havadis` (745k, CC-BY-SA-4.0) | `flores_plus` (`tur_Latn`) · `tatoeba` (`tur`) |
| `tuk_Latn` | `HuggingFaceFW/fineweb-2` (`tuk_Latn`, ~240k, ODC-By-1.0) · `HPLT/HPLT2.0_cleaned` (`tuk_Latn`, ~171k, CC0-1.0) · `allenai/MADLAD-400` (`tk`, ODC-By-1.0) · `wikimedia/wikipedia` (`20231101.tk`, CC-BY-SA-3.0) | *True UGC gap* (optional capped dialog proxy: `ptrdvn/kakugo-tuk`, 40k, Apache-2.0, strip `<think>`) | Sentence-windowed backbone | `flores_plus` (`tuk_Latn`) · `tatoeba` (`tuk`) |
| `tuk_Cyrl` | `HuggingFaceFW/fineweb-2` (`tuk_Cyrl`, ~833 docs, ODC-By-1.0) | — (windowed sentences from `tuk_Cyrl`) | — | — |
| `uzn_Latn` | `HuggingFaceFW/fineweb-2` (`uzn_Latn`, ~1.25M, ODC-By-1.0) · `HPLT/HPLT2.0_cleaned` (`uzn_Latn`, ~707k, CC0-1.0) · `wikimedia/wikipedia` (`20231101.uz`, CC-BY-SA-3.0) | `Digitaluz/uzbek-language-corpus` (5.64M docs incl. Telegram, ODC-By-1.0; strip `[PHONE]`/`[NAME]`) · `tahrirchi/uz-crawl` (`telegram_blogs` Latin ~90k, Apache-2.0) · `risqaliyevds/sentiment-analysis-uzbek` (352k Uzum reviews, MIT) | `tahrirchi/uz-books-v2` (`lat`, MIT) · `elmurod1202/uz-news-classification` (512k, CC-BY-4.0) | `flores_plus` (`uzn_Latn`) · `tahrirchi/uzlib` (MIT) · `tatoeba` (`uzb`, Latn) |
| `kaz_Latn` | Derived via deterministic multi-orthography transliteration (**50% Apr-2021 diacritic / 25% Feb-2018 acute / 25% informal ASCII**) from clean `kaz_Cyrl`: `fineweb-2` (`kaz_Cyrl`, ODC-By-1.0) · `HPLT2.0` (`kaz_Cyrl`, CC0-1.0) | Transliterated `IS2AI KazSAnDRA` (175k short reviews, CC-BY-4.0) | Transliterated `issai/kazparc` (`kk`, CC-BY-4.0) | Transliterated `flores_plus` (`kaz_Cyrl`) & `tatoeba` (`kaz`) |
| `ita_Latn` | `HuggingFaceFW/fineweb-2` (`ita_Latn`, ~239M, ODC-By-1.0) · `HPLT/HPLT2.0_cleaned` (`ita_Latn`, ~222M, CC0-1.0) · `wikimedia/wikipedia` (`20231101.it`, CC-BY-SA-3.0) | `avramandrei/RoIt-XMASA` (`it` ~119k reviews, CC-BY-4.0) · `AmazonScience/massive` (`it-IT`, 16.5k, CC-BY-4.0) · `cardiffnlp/tweet_sentiment_multilingual` (UMSAB `italian` train/val, CC-BY-3.0) · `allenai/WildChat-1M` (`Italian` user turns, ODC-By-1.0) | `PleIAs/Italian-PD` (PD) · `wikimedia/wikisource` (`it`) | `tatoeba` (`ita`) · `flores_plus` (`ita_Latn`) · UMSAB `italian` test (869) |
| `pol_Latn` | `HuggingFaceFW/fineweb-2` (`pol_Latn`, ~152M, ODC-By-1.0) · `HPLT/HPLT2.0_cleaned` (`pol_Latn`, ~175M, CC0-1.0) · `wikimedia/wikipedia` (`20231101.pl`, CC-BY-SA-3.0) | `NASK-NLP/BAN-PL` (24k+ Wykop.pl, CC-BY-4.0) · `allegro/klej-allegro-reviews` (10.6k train/val, CC-BY-SA-4.0) · `allegro/klej-cbd` (10k train tweets, BSD-3-Clause) · `AmazonScience/massive` (`pl-PL`, 16.5k, CC-BY-4.0) · `WildChat-1M` (`Polish` user turns, ODC-By-1.0) | `PleIAs/Polish-PD` (PD) · `clarin-pl/poquad` (63.7k, CC-BY-4.0) · `wikimedia/wikisource` (`pl`) | `tatoeba` (`pol`) · `flores_plus` (`pol_Latn`) · `klej-cbd` test · `klej-allegro-reviews` test |
| `ron_Latn` | `HuggingFaceFW/fineweb-2` (`ron_Latn`, ~58M, ODC-By-1.0) · `HPLT/HPLT2.0_cleaned` (`ron_Latn`, ~66M, CC0-1.0) · `wikimedia/wikipedia` (`20231101.ro`, CC-BY-SA-3.0) | `avramandrei/RoIt-XMASA` (`ro` ~119k reviews, CC-BY-4.0) · `readerbench/ro-offense` (~22k comments, Apache-2.0) · `readerbench/ro-fb-offense` (4.5k FB live comments, Apache-2.0) · `universityofbucharest/laroseda` (15k reviews, CC-BY-SA-4.0) · `Alegzandra/REDv2` (5.4k tweets, MIT) · `AmazonScience/massive` (`ro-RO`, 16.5k, CC-BY-4.0) | `readerbench/ro-stories` (12.5k, Apache-2.0) · `readerbench/AlephNews` (42.9k, CC-BY-4.0) · `wikimedia/wikisource` (`ro`) | `tatoeba` (`ron`) · `flores_plus` (`ron_Latn`) · `ro-offense` test |
| `srp_Latn` | **`CLASSLA-web.sr 2.0`** (`script=Latin`, CC0-1.0, `.rs` TLD) · `HuggingFaceFW/fineweb-2` (`srp_Latn`, ODC-By-1.0; HPLT2.0 has no `srp_Latn`) | **`CLASSLA-web.sr 2.0`** (`script=Latin AND genre=Forum`, CC0-1.0) · `classla/reldi_sr` (`train`/`val`, Latn-filtered, CC-BY-SA-4.0) · `WildChat-1M` (`Serbian` Latn user turns, ODC-By-1.0) | `jerteh/SrpKorNews` (Latn-filtered, CC-BY-4.0) · `UD_Serbian-SET` (CC-BY-SA-4.0) | `tatoeba` (`srp`, Latn) · `reldi_sr` test · `UD_Serbian-SET` test |

## 2. Rejected Non-Commercial / Unstated Traps

Do **not** ingest these repos:

- **Azerbaijani:** `LocalDoc/sentiments_dataset_azerbaijani` (CC-BY-NC), `LocalDoc/news_azerbaijan` (CC-BY-NC), `hajili/azerbaijani-various-corpus` (CC-BY-NC), `azcorpus/azcorpus_v0` (OpenRAIL), `hajili/azerbaijani_tweet_emotion_classification` (unstated).
- **Turkish:** `alibayram/hepsiburada_yorumlar` (CC-BY-NC), `alibayram/beyazperde_yorumlar` (NC/gated), `BOUN Web Corpus` / `TS Corpus` (academic).
- **Turkmen:** `rozumov/TurkmenSpeech` (CC-BY-NC), `mamed0v/turkmen-sentence-dataset` (no-production license), `mmkan/Turkmen-Academic-Parallel-Corpus-800K` (unstated).
- **Uzbek:** `Leipzig uzb_community_2017` (CC-BY-NC-SA), `elmurod1202/uzbek-sentiment-analysis` (unstated/research).
- **Kazakh:** `kurumikz/telegram-corpus-russian-kazakh` (CC-BY-NC-SA).
- **Italian:** `gsarti/change_it` (CC-BY-NC-SA), `cosimoiaia/Loquace-102k` (CC-BY-NC), `mrinaldi/TestiMole` (academic EULA), `pere/italian_tweets_10M` (unstated).
- **Polish:** **`clarin-pl/polemo2-official` & `allegro/klej-polemo2-*`** (upstream CLARIN-PL is CC-BY-NC-SA!), `allegro/klej-cdsc-{e,r}` (CC-BY-NC-SA), `community-datasets/hate_speech_pl` (unstated).
- **Romanian:** `dumitrescustefan/ro_sent` (unstated), `CoRoSeOf` (academic), `universityofbucharest/moroco` (academic), `Iulian277/romanian-tweets` (unstated).
- **Serbian:** `SentiComments.SR` (CC-BY-NC-SA), `Twitter-HBS` (academic), `AbCoSER` (academic/unstated), `srWaC` (academic).

## 3. Script & Orthographic Hygiene Rules

- **`tur_Latn`:** Exclude `əƏ` (`no_chars`). Drop `Notr` rows from `winvoker` (contains `"Lorem ipsum"`).
- **`tuk_Latn`:** Exclude `əƏğĞıİ` on web crawls; validate false-positive rate against `tatoeba`/`wikipedia` before full fetch.
- **`uzn_Latn`:** Exclude `əƏçÇğĞıİöÖşŞüÜäÄňŇýÝžŽūŪŋŊ` on crawls; preserve real-world apostrophe variants (`o'`, `o‘`, `oʻ`, `o’`). Strip `[PHONE]`/`[NAME]` placeholders in `Digitaluz/uzbek-language-corpus`.
- **`kaz_Latn`:** Split by **original Cyrillic text** (`split_key`) before transliterating so a sentence never lands in `kaz_Cyrl` train and `kaz_Latn` test (or two orthographies across splits).
- **`azj_Cyrl`:** Do **not** exclude `ы` (used for Latin `ı`). Distinctive letters: `ҝ, ҹ, ј, ә, ғ, ө, ү, һ`.
- **`pol_Latn`:** Exclude Czech/Slovak-only letters (`řěůľĺôäďťň`) on web crawls; keep ASCII-folded Polish UGC.
- **`ron_Latn`:** Retain comma-below (`ș`/`ț`), legacy cedilla (`ş`/`ţ`), and diacritic-stripped UGC; forbid Cyrillic (`cyr == 0`).
- **`srp_Latn`:** Prefer `.rs` provenance (`CLASSLA-web.sr 2.0`) over generic web crawls to minimize Croatian/Bosnian bleed; enforce `forbid_scripts: ["Cyrl"]`.
- **Digraphic balancing:** Configure per-`(lang, script)` caps in `script_caps` so Latin and Cyrillic share digraphic `Lang` columns cleanly instead of starving each other under `--per-lang-cap`.

## 4. Live-Audit Adjustments in `recipes/v17.json`

Verified against live Hugging Face Hub APIs and HTTP endpoints before running the v17 fetch:

- **Dropped `fthbrmnby/turkish_product_reviews`**: HF dataset card YAML declares `license: ['unknown']`.
- **Swapped `issai/kazparc` → `wikimedia/wikipedia` (`20231101.kk`, CC-BY-SA-3.0)**: `kazparc` is gated (`gated=auto`).
- **Dropped legacy script-only / zip-only repos** without `refs/convert/parquet` (`AmazonScience/massive`, `clarin-pl/poquad`, `universityofbucharest/laroseda`, `classla/reldi_sr`); supplemented Italian, Polish, and Romanian with `wikimedia/wikipedia` (`20231101.{it,pl,ro}`, CC-BY-SA-3.0).
- **Dropped `ptrdvn/kakugo-tuk`**: nested `List<Struct>` synthetic LLM output.
- **Verified schemas**: `turkish-nlp-suite/ForumSohbetleri` stores token arrays under `"texts"` (`tokens_join: true`); `avramandrei/RoIt-XMASA` uses uppercase `"IT"`/`"RO"` in `language`; `risqaliyevds/sentiment-analysis-uzbek` uses `normalized_review_text`; `hajili/azerbaijani_review_sentiment_classification` uses lowercase `content`; `CLASSLA-web.sr.2.0.jsonl.gz` uses scalar `"text"`, `"script": "Latin"`, and `"genre": "Forum"` (~74% of the first 4 MiB sample, capped at `max_docs: 60000` / `max_rows: 80000` for practical fetch time at ~340 KB/s from clarin.si).
- **Note on `allegro/klej-*`**: README returned 404 on HF; kept with upstream KLEJ (`CC-BY-SA-4.0`) and PolEval 2019 (`BSD-3-Clause`) attribution.
