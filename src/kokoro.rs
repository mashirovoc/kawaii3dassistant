//! Kokoro-82M (ONNX) による日本語/英語TTS。
//! 日本語の音素変換は misaki の cutlet 版(Kokoro の学習時と同じ表記)の移植で、
//! 読みは jpreprocess(OpenJTalk の Rust 版)から取る。英語は misaki の us_gold 辞書。
use std::collections::HashMap;
use std::error::Error;

use jpreprocess::{JPreprocess, JPreprocessConfig, SystemDictionaryConfig};
use ort::session::Session;
use ort::value::Tensor;

type Res<T> = Result<T, Box<dyn Error>>;

pub const SAMPLE_RATE: u32 = 24000;

/// U+3041..=U+3096 のひらがな → 音素 ("" は っ/ん で別扱い)
const SINGLE: [&str; 86] = [
    "a", "a", "i", "i", "ɯ", "ɯ", "e", "e", "o", "o", // ぁ..お
    "ka", "ɡa", "kʲi", "ɡʲi", "kɯ", "ɡɯ", "ke", "ɡe", "ko", "ɡo", // か..ご
    "sa", "ʣa", "ɕi", "ʥi", "sɨ", "zɨ", "se", "ʣe", "so", "ʣo", // さ..ぞ
    "ta", "da", "ʨi", "ʥi", "", "ʦɨ", "zɨ", "te", "de", "to", "do", // た..ど(っ=空)
    "na", "ɲi", "nɯ", "ne", "no", // な..の
    "ha", "ba", "pa", "çi", "bʲi", "pʲi", "ɸɯ", "bɯ", "pɯ", "he", "be", "pe", "ho", "bo", "po", // は..ぽ
    "ma", "mʲi", "mɯ", "me", "mo", // ま..も
    "ja", "ja", "jɯ", "jɯ", "jo", "jo", // ゃ..ょ
    "ɾa", "ɾʲi", "ɾɯ", "ɾe", "ɾo", // ら..ろ
    "βa", "βa", "i", "e", "o", "", // ゎ わ ゐ ゑ を ん(空)
    "vɯ", "ka", "ke", // ゔ ゕ ゖ
];

const KATA_EXTRA: &[(char, &str)] = &[('ヷ', "va"), ('ヸ', "vʲi"), ('ヹ', "ve"), ('ヺ', "vo")];

const COMBOS: &[(&str, &str)] = &[
    ("いぇ", "je"), ("うぃ", "βi"), ("うぇ", "βe"), ("うぉ", "βo"),
    ("きぇ", "kʲe"), ("きゃ", "kʲa"), ("きゅ", "kʲɨ"), ("きょ", "kʲo"),
    ("ぎゃ", "ɡʲa"), ("ぎゅ", "ɡʲɨ"), ("ぎょ", "ɡʲo"),
    ("くぁ", "kᵝa"), ("くぃ", "kᵝi"), ("くぇ", "kᵝe"), ("くぉ", "kᵝo"),
    ("ぐぁ", "ɡᵝa"), ("ぐぃ", "ɡᵝi"), ("ぐぇ", "ɡᵝe"), ("ぐぉ", "ɡᵝo"),
    ("しぇ", "ɕe"), ("しゃ", "ɕa"), ("しゅ", "ɕɨ"), ("しょ", "ɕo"),
    ("じぇ", "ʥe"), ("じゃ", "ʥa"), ("じゅ", "ʥɨ"), ("じょ", "ʥo"),
    ("ちぇ", "ʨe"), ("ちゃ", "ʨa"), ("ちゅ", "ʨɨ"), ("ちょ", "ʨo"),
    ("ぢゃ", "ʥa"), ("ぢゅ", "ʥɨ"), ("ぢょ", "ʥo"),
    ("つぁ", "ʦa"), ("つぃ", "ʦʲi"), ("つぇ", "ʦe"), ("つぉ", "ʦo"),
    ("てぃ", "tʲi"), ("てゅ", "tʲɨ"), ("でぃ", "dʲi"), ("でゅ", "dʲɨ"),
    ("とぅ", "tɯ"), ("どぅ", "dɯ"),
    ("にぇ", "ɲe"), ("にゃ", "ɲa"), ("にゅ", "ɲɨ"), ("にょ", "ɲo"),
    ("ひぇ", "çe"), ("ひゃ", "ça"), ("ひゅ", "çɨ"), ("ひょ", "ço"),
    ("びゃ", "bʲa"), ("びゅ", "bʲɨ"), ("びょ", "bʲo"),
    ("ぴゃ", "pʲa"), ("ぴゅ", "pʲɨ"), ("ぴょ", "pʲo"),
    ("ふぁ", "ɸa"), ("ふぃ", "ɸʲi"), ("ふぇ", "ɸe"), ("ふぉ", "ɸo"), ("ふゅ", "ɸʲɨ"), ("ふょ", "ɸʲo"),
    ("みゃ", "mʲa"), ("みゅ", "mʲɨ"), ("みょ", "mʲo"),
    ("りゃ", "ɾʲa"), ("りゅ", "ɾʲɨ"), ("りょ", "ɾʲo"),
    ("ゔぁ", "va"), ("ゔぃ", "vʲi"), ("ゔぇ", "ve"), ("ゔぉ", "vo"), ("ゔゅ", "bʲɨ"), ("ゔょ", "bʲo"),
];

const SUTEGANA: &str = "ゃゅょぁぃぅぇぉ";
const PUNCT_KEEP: &str = "!\"(),.:;?—“”…";

fn symbol_map(c: char) -> Option<&'static str> {
    Some(match c {
        '。' | '.' => ".",
        '、' | '，' | ',' => ",",
        '？' | '?' => "?",
        '！' | '!' => "!",
        '「' | '『' | '«' => "“",
        '」' | '』' | '»' => "”",
        '：' | ':' => ":",
        '；' | ';' => ";",
        '（' | '《' | '(' => "(",
        '）' | '》' | ')' => ")",
        '【' => "[",
        '】' => "]",
        '・' => " ",
        '～' | '〜' | '—' => "—",
        '…' => "…",
        '"' => "“",
        _ => return None,
    })
}

/// 英単語を辞書で引けなかったときの、アルファベット読み
fn letter_name(c: char) -> &'static str {
    match c.to_ascii_lowercase() {
        'a' => "ˈA", 'b' => "bˈi", 'c' => "sˈi", 'd' => "dˈi", 'e' => "ˈi", 'f' => "ˈɛf", 'g' => "ʤˈi",
        'h' => "ˈAʧ", 'i' => "ˈI", 'j' => "ʤˈA", 'k' => "kˈA", 'l' => "ˈɛl", 'm' => "ˈɛm", 'n' => "ˈɛn",
        'o' => "ˈO", 'p' => "pˈi", 'q' => "kjˈu", 'r' => "ˈɑɹ", 's' => "ˈɛs", 't' => "tˈi", 'u' => "jˈu",
        'v' => "vˈi", 'w' => "dˈʌbəljˌu", 'x' => "ˈɛks", 'y' => "wˈI", 'z' => "zˈi",
        _ => "",
    }
}

fn kata2hira(s: &str) -> String {
    s.chars()
        .map(|c| if ('ァ'..='ヶ').contains(&c) { char::from_u32(c as u32 - 0x60).unwrap() } else { c })
        .collect()
}

struct Tables {
    single: HashMap<char, &'static str>,
    combo: HashMap<&'static str, &'static str>,
}

impl Tables {
    fn new() -> Self {
        let mut single = HashMap::new();
        for (i, p) in SINGLE.iter().enumerate() {
            if !p.is_empty() {
                single.insert(char::from_u32(0x3041 + i as u32).unwrap(), *p);
            }
        }
        single.extend(KATA_EXTRA.iter().copied());
        Self { single, combo: COMBOS.iter().copied().collect() }
    }

    fn get(&self, key: &str) -> Option<&'static str> {
        let mut it = key.chars();
        match (it.next(), it.next()) {
            (Some(c), None) => self.single.get(&c).copied(),
            _ => self.combo.get(key).copied(),
        }
    }

    /// cutlet の _get_single_mapping
    fn kana_to_phonemes(&self, hira: &str) -> String {
        let cs: Vec<char> = hira.chars().collect();
        let mut out = String::new();
        for (i, &kk) in cs.iter().enumerate() {
            let pk = i.checked_sub(1).map(|j| cs[j]);
            let nk = cs.get(i + 1).copied();
            out.push_str(&self.single_mapping(pk, kk, nk));
        }
        out
    }

    fn single_mapping(&self, pk: Option<char>, kk: char, nk: Option<char>) -> String {
        if let Some(pk) = pk {
            if let Some(p) = self.get(&format!("{pk}{kk}")) {
                return p.into();
            }
        }
        if let Some(nk) = nk {
            if self.get(&format!("{kk}{nk}")).is_some() {
                return String::new();
            }
            if SUTEGANA.contains(nk) {
                if kk == 'っ' {
                    return String::new();
                }
                let (Some(a), Some(b)) = (self.get(&kk.to_string()), self.get(&nk.to_string())) else { return String::new() };
                let mut a = a.to_string();
                a.pop();
                return a + b;
            }
        }
        if SUTEGANA.contains(kk) {
            return String::new();
        }
        match kk {
            'ー' => "ː".into(),
            'っ' => "ʔ".into(),
            'ん' => {
                let tnk = nk.and_then(|n| self.get(&n.to_string()));
                match tnk {
                    Some(t) if t.starts_with(['m', 'p', 'b']) => "m",
                    Some(t) if t.starts_with(['k', 'ɡ']) => "ŋ",
                    Some(t) if t.starts_with(['ɲ', 'ʨ', 'ʥ']) => "ɲ",
                    Some(t) if t.starts_with(['n', 't', 'd', 'ɾ', 'z']) => "n",
                    _ => "ɴ",
                }
                .into()
            }
            c => self.get(&c.to_string()).unwrap_or("").into(),
        }
    }
}

struct Tok {
    text: String,
    space: bool,
}

pub struct Kokoro {
    session: Session,
    _env: ort::environment::Environment,
    jp: JPreprocess<jpreprocess::DefaultTokenizer>,
    tables: Tables,
    vocab: HashMap<char, i64>,
    voice: Vec<f32>,
    en_dict: HashMap<String, String>,
    user_dict: Vec<(String, String)>,
}

impl Kokoro {
    pub fn new(model_dir: &str, voice: &str) -> Res<Self> {
        let env = crate::onnx::shared_env();
        let session = Session::builder(&env)?.with_intra_threads(4)?.commit_from_file(format!("{model_dir}/model.onnx"))?;
        #[allow(deprecated)]
        let jp = JPreprocess::from_config(JPreprocessConfig {
            dictionary: SystemDictionaryConfig::Bundled(jpreprocess::kind::JPreprocessDictionaryKind::NaistJdic),
            user_dictionary: None,
        })?;
        let tok: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{model_dir}/tokenizer.json"))?)?;
        let mut vocab = HashMap::new();
        for (k, v) in tok["model"]["vocab"].as_object().ok_or("vocab が見つかりません")? {
            if let (Some(c), Some(id)) = (k.chars().next(), v.as_i64()) {
                vocab.insert(c, id);
            }
        }
        let bytes = std::fs::read(format!("{model_dir}/voices/{voice}.bin"))?;
        let voice = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();

        // 英語辞書 (値は文字列か、品詞別の {DEFAULT: ...})
        let mut en_dict = HashMap::new();
        if let Ok(data) = std::fs::read(format!("{model_dir}/us_gold.json")) {
            let v: serde_json::Value = serde_json::from_slice(&data)?;
            for (k, val) in v.as_object().into_iter().flatten() {
                let ph = val.as_str().or_else(|| val["DEFAULT"].as_str());
                if let Some(ph) = ph {
                    en_dict.insert(k.clone(), ph.to_string());
                }
            }
        }
        // ユーザー辞書: 「Python=パイソン」形式。英単語を日本語読みに置き換える
        let mut user_dict = Vec::new();
        if let Ok(s) = std::fs::read_to_string(format!("{model_dir}/user_dict.txt")) {
            for line in s.lines() {
                if let Some((k, v)) = line.split_once('=') {
                    if !k.trim().is_empty() {
                        user_dict.push((k.trim().to_string(), v.trim().to_string()));
                    }
                }
            }
            user_dict.sort_by_key(|(k, _)| std::cmp::Reverse(k.len()));
        }
        Ok(Self { session, _env: env, jp, tables: Tables::new(), vocab, voice, en_dict, user_dict })
    }

    /// テキスト → 音素。英字の連なりは英語辞書、それ以外は日本語として処理する。
    pub fn phonemize(&self, text: &str) -> Res<String> {
        let mut text = text.to_string();
        for (k, v) in &self.user_dict {
            text = replace_ci(&text, k, v);
        }
        let mut parts: Vec<String> = Vec::new();
        let mut buf = String::new();
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            if c.is_ascii_alphabetic() {
                if !buf.trim().is_empty() {
                    parts.push(self.phonemize_ja(&buf)?);
                }
                buf.clear();
                let mut word = c.to_string();
                while let Some(&n) = chars.peek() {
                    let next_is_letter = {
                        let mut it = chars.clone();
                        it.next();
                        it.next().is_some_and(|x| x.is_ascii_alphabetic())
                    };
                    if n.is_ascii_alphabetic() || ((n == '\'' || n == '-') && next_is_letter) {
                        word.push(n);
                        chars.next();
                    } else {
                        break;
                    }
                }
                parts.push(self.phonemize_en(&word));
            } else {
                buf.push(c);
            }
        }
        if !buf.trim().is_empty() {
            parts.push(self.phonemize_ja(&buf)?);
        }
        let mut out = String::new();
        for p in parts.into_iter().filter(|p| !p.is_empty()) {
            let starts_punct = p.chars().next().is_some_and(|c| ".,!?:;”)".contains(c));
            if !out.is_empty() && !starts_punct {
                out.push(' ');
            }
            out.push_str(&p);
        }
        Ok(out)
    }

    fn phonemize_en(&self, word: &str) -> String {
        let lower = word.to_lowercase();
        if let Some(p) = self.en_dict.get(word).or_else(|| self.en_dict.get(&lower)) {
            return p.clone();
        }
        // 辞書にない語は1文字ずつアルファベット読み
        word.split(['-', '\'']).flat_map(|w| w.chars()).map(letter_name).collect::<Vec<_>>().join(" ")
    }

    /// 日本語テキスト → cutlet 方式の音素文字列
    fn phonemize_ja(&self, text: &str) -> Res<String> {
        let mut toks: Vec<Tok> = Vec::new();
        for feat in self.jp.run_frontend(text)? {
            let f: Vec<&str> = feat.split(',').collect();
            if f.len() < 11 {
                continue;
            }
            let surface = f[0];
            let pos = f[1];
            let mora_size: usize = f[10].split('/').nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);

            let roma = if mora_size > 0 && f[9] != "*" {
                self.tables.kana_to_phonemes(&kata2hira(f[9]))
            } else if pos == "記号" || surface.chars().all(|c| symbol_map(c).is_some() || PUNCT_KEEP.contains(c)) {
                surface
                    .chars()
                    .map(|c| symbol_map(c).map(String::from).unwrap_or_else(|| if PUNCT_KEEP.contains(c) { c.to_string() } else { String::new() }))
                    .collect()
            } else {
                String::new()
            };

            let is_open = surface.chars().all(|c| "「『«".contains(c)) && !surface.is_empty() || roma == "(" || roma == "[" || roma.is_empty();
            let is_close = surface.chars().all(|c| "」』»".contains(c)) && !surface.is_empty() || matches!(roma.as_str(), "]" | ")" | "." | "," | "?" | "!" | ":");
            let mut space = true;
            if is_open {
                if let Some(p) = toks.last_mut() {
                    p.space = true;
                }
                space = false;
            } else if is_close {
                if let Some(p) = toks.last_mut() {
                    p.space = false;
                }
            } else if roma == " " {
                space = false;
            }
            // 長音「ー」で始まるトークンは前の語に直接つなげる
            if roma.starts_with('ː') {
                if let Some(p) = toks.last_mut() {
                    p.space = false;
                }
            }
            toks.push(Tok { text: roma, space });
        }

        let joined: String = toks.iter().map(|t| format!("{}{}", t.text, if t.space { " " } else { "" })).collect();
        let joined = joined.split_whitespace().collect::<Vec<_>>().join(" ").replace('(', "«").replace(')', "»");
        // ʔ(促音)の前後の空白を詰める
        let cs: Vec<char> = joined.chars().collect();
        let mut out = String::new();
        for (i, &c) in cs.iter().enumerate() {
            if c == ' ' {
                let prev = i.checked_sub(1).map(|j| cs[j]);
                let next = cs.get(i + 1).copied();
                let before_glottal = next == Some('ʔ') && !prev.is_some_and(|p| "!\",.:;?»—…”".contains(p));
                let after_glottal = prev == Some('ʔ') && !next.is_some_and(|n| "\"«“".contains(n));
                if before_glottal || after_glottal {
                    continue;
                }
            }
            out.push(c);
        }
        Ok(out)
    }

    /// 音素列 → 24kHz mono 波形
    pub fn synth_phonemes(&mut self, phonemes: &str, speed: f32) -> Res<Vec<f32>> {
        let mut ids: Vec<i64> = vec![0];
        for c in phonemes.chars() {
            match self.vocab.get(&c) {
                Some(&id) => ids.push(id),
                None => eprintln!("[kokoro] 語彙にない音素を無視: {c:?} (U+{:04X})", c as u32),
            }
        }
        let n = ids.len() - 1;
        if n == 0 {
            return Ok(vec![]);
        }
        ids.push(0);
        let idx = n.min(509);
        let style = self.voice[idx * 256..(idx + 1) * 256].to_vec();

        let outputs = self.session.run(ort::inputs![
            "input_ids" => Tensor::from_array(([1usize, ids.len()], ids))?,
            "style" => Tensor::from_array(([1usize, 256usize], style))?,
            "speed" => Tensor::from_array(([1usize], vec![speed]))?,
        ])?;
        let (_, data) = outputs[0].try_extract_tensor::<f32>()?;
        Ok(data.to_vec())
    }

    pub fn synth(&mut self, text: &str, speed: f32) -> Res<(Vec<f32>, String)> {
        let ph = self.phonemize(text)?;
        let wav = self.synth_phonemes(&ph, speed)?;
        Ok((wav, ph))
    }
}

/// 大文字小文字を無視した置換(ASCIIキーのみ想定)
fn replace_ci(text: &str, key: &str, val: &str) -> String {
    let (tl, kl) = (text.to_ascii_lowercase(), key.to_ascii_lowercase());
    let mut out = String::new();
    let mut i = 0;
    while let Some(pos) = tl[i..].find(&kl) {
        out.push_str(&text[i..i + pos]);
        out.push_str(val);
        i += pos + kl.len();
    }
    out.push_str(&text[i..]);
    out
}
