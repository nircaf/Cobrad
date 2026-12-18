//! Python string formatting needed to reproduce the stringified metadata columns of
//! `edf_cleaning.process_file`: `repr(str)`, `str(list_of_str)`, `str(datetime)` and
//! `str(mne.Annotations)` (which goes through `textwrap.shorten(width=77)`).

use crate::edf::EdfAnnotation;

/// Python `str.isspace()`.
pub fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python `str.isprintable()` for one character (latin-1 range exact; above that an
/// approximation: control / format / separator characters other than ' ' are non-printable).
fn py_isprintable(c: char) -> bool {
    let u = c as u32;
    if u < 0x20 || (0x7f..=0xa0).contains(&u) || u == 0xad {
        return false;
    }
    if u < 0x100 {
        return true;
    }
    !(c.is_control() || c.is_whitespace() || matches!(u, 0x200b..=0x200f | 0x2028..=0x202e | 0x2060..=0x2064 | 0xfeff))
}

/// Python `repr(s)` for a str.
pub fn py_repr_str(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::new();
    out.push(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c if !py_isprintable(c) => {
                let u = c as u32;
                if u < 0x100 {
                    out.push_str(&format!("\\x{u:02x}"));
                } else if u < 0x10000 {
                    out.push_str(&format!("\\u{u:04x}"));
                } else {
                    out.push_str(&format!("\\U{u:08x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

/// Python `str(list_of_str)`.
pub fn py_str_list(v: &[String]) -> String {
    format!("[{}]", v.iter().map(|s| py_repr_str(s)).collect::<Vec<_>>().join(", "))
}

/// Python `str(datetime)` of a UTC-aware datetime (`YYYY-MM-DD HH:MM:SS[.ffffff]+00:00`).
pub fn py_str_datetime_utc(d: &chrono::NaiveDateTime) -> String {
    use chrono::Timelike;
    let base = d.format("%Y-%m-%d %H:%M:%S").to_string();
    let us = d.nanosecond() / 1000;
    if us != 0 {
        format!("{base}.{us:06}+00:00")
    } else {
        format!("{base}+00:00")
    }
}

// ------------------------------------------------------------------------------- textwrap

fn is_w(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}
fn is_d(c: char) -> bool {
    c.is_ascii_digit() || (c.is_numeric() && c.to_digit(10).is_some())
}
/// regex `[^\d\W]`
fn is_letter(c: char) -> bool {
    is_w(c) && !is_d(c)
}
/// regex `[\w!"\'&.,?]`
fn is_wp(c: char) -> bool {
    is_w(c) || matches!(c, '!' | '"' | '\'' | '&' | '.' | ',' | '?')
}
const TW_WS: [char; 6] = ['\t', '\n', '\x0b', '\x0c', '\r', ' '];
fn is_tw_ws(c: char) -> bool {
    TW_WS.contains(&c)
}

/// `TextWrapper.wordsep_re.split(text)` (break_on_hyphens=True), empty chunks dropped.
fn tw_split(t: &[char]) -> Vec<String> {
    let n = t.len();
    let mut chunks = Vec::new();
    let mut s = 0;
    let dashes_then_w = |p: usize| -> bool {
        // text[p..] matches -{2,}(?=\w)
        let mut q = p;
        while q < n && t[q] == '-' {
            q += 1;
        }
        q - p >= 2 && q < n && is_w(t[q])
    };
    while s < n {
        // alt 1: whitespace run
        if is_tw_ws(t[s]) {
            let mut e = s;
            while e < n && is_tw_ws(t[e]) {
                e += 1;
            }
            chunks.push(t[s..e].iter().collect());
            s = e;
            continue;
        }
        // alt 2: em-dash between words  (?<=wp) -{2,} (?=\w)
        if s > 0 && is_wp(t[s - 1]) && dashes_then_w(s) {
            let mut e = s;
            while e < n && t[e] == '-' {
                e += 1;
            }
            chunks.push(t[s..e].iter().collect());
            s = e;
            continue;
        }
        // alt 3: nws+? followed by (hyphen | end of word | em-dash)
        let mut end = None;
        let mut p = s + 1;
        while p <= n {
            // (a) hyphenated word: '-' at p with lookbehind / lookahead
            if p < n && t[p] == '-' {
                let lb1 = p >= 2 && is_letter(t[p - 2]) && is_letter(t[p - 1]);
                let lb2 = p >= 3 && is_letter(t[p - 3]) && t[p - 2] == '-' && is_letter(t[p - 1]);
                let la = p + 1 < n && is_letter(t[p + 1]) && {
                    (p + 2 < n && is_letter(t[p + 2])) || (p + 3 < n && t[p + 2] == '-' && is_letter(t[p + 3]))
                };
                if (lb1 || lb2) && la {
                    end = Some(p + 1);
                    break;
                }
            }
            // (b) end of word
            if p == n || is_tw_ws(t[p]) {
                end = Some(p);
                break;
            }
            // (c) em-dash
            if is_wp(t[p - 1]) && dashes_then_w(p) {
                end = Some(p);
                break;
            }
            if is_tw_ws(t[p]) {
                break;
            }
            p += 1;
        }
        let e = end.unwrap_or(n);
        chunks.push(t[s..e].iter().collect());
        s = e;
    }
    chunks
}

/// `textwrap.shorten(text, width, placeholder=" ...")`
pub fn shorten(text: &str, width: usize) -> String {
    let placeholder = " ...";
    let collapsed = text.split(py_isspace).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ");
    let chars: Vec<char> = collapsed.chars().collect();
    let mut chunks = tw_split(&chars);
    let len = |s: &String| s.chars().count();
    chunks.reverse();
    let mut lines: Vec<String> = Vec::new();
    while !chunks.is_empty() {
        let mut cur: Vec<String> = Vec::new();
        let mut cur_len = 0usize;
        if chunks.last().map(|c| c.trim_matches(py_isspace).is_empty()).unwrap_or(false) && !lines.is_empty() {
            chunks.pop();
        }
        while let Some(c) = chunks.last() {
            let l = len(c);
            if cur_len + l <= width {
                cur_len += l;
                cur.push(chunks.pop().unwrap());
            } else {
                break;
            }
        }
        if let Some(c) = chunks.last() {
            if len(c) > width {
                // _handle_long_word (break_long_words=True, break_on_hyphens=True)
                let space_left = if width < 1 { 1 } else { width - cur_len };
                let c = chunks.pop().unwrap();
                let cc: Vec<char> = c.chars().collect();
                let mut end = space_left;
                if let Some(h) = cc[..space_left.min(cc.len())].iter().rposition(|&x| x == '-') {
                    if h > 0 && cc[..h].iter().any(|&x| x != '-') {
                        end = h + 1;
                    }
                }
                cur.push(cc[..end].iter().collect());
                chunks.push(cc[end..].iter().collect());
                cur_len = cur.iter().map(len).sum();
            }
        }
        if cur.last().map(|c| c.trim_matches(py_isspace).is_empty()).unwrap_or(false) {
            cur_len -= len(cur.last().unwrap());
            cur.pop();
        }
        if !cur.is_empty() {
            let last_ok = chunks.is_empty() || (chunks.len() == 1 && chunks[0].trim_matches(py_isspace).is_empty());
            if last_ok && cur_len <= width {
                lines.push(cur.concat());
            } else {
                loop {
                    if cur.is_empty() {
                        if let Some(prev) = lines.last() {
                            let p = prev.trim_end().to_string();
                            if p.chars().count() + placeholder.len() <= width {
                                *lines.last_mut().unwrap() = p + placeholder;
                                break;
                            }
                        }
                        lines.push(placeholder.trim_start().to_string());
                        break;
                    }
                    let last = cur.last().unwrap();
                    if !last.trim_matches(py_isspace).is_empty() && cur_len + placeholder.len() <= width {
                        cur.push(placeholder.to_string());
                        lines.push(cur.concat());
                        break;
                    }
                    cur_len -= len(last);
                    cur.pop();
                }
                break;
            }
        }
    }
    lines.join("\n")
}

/// `str(raw.annotations)` (`Annotations.__repr__`).
pub fn annotations_repr(ann: &[EdfAnnotation]) -> String {
    use std::collections::BTreeMap;
    let mut counter: BTreeMap<Vec<u32>, (String, usize)> = BTreeMap::new();
    for a in ann {
        // Python sorts str by code point
        let k: Vec<u32> = a.description.chars().map(|c| c as u32).collect();
        counter.entry(k).or_insert_with(|| (a.description.clone(), 0)).1 += 1;
    }
    let kinds = counter.values().map(|(d, c)| format!("{d} ({c})")).collect::<Vec<_>>().join(", ");
    let kinds = if kinds.is_empty() { kinds } else { format!(": {kinds}") };
    let ch_specific = if ann.iter().any(|a| !a.ch_names.is_empty()) { ", channel-specific" } else { "" };
    let n = ann.len();
    let s = format!("Annotations | {n} segment{}{ch_specific}{kinds}", if n == 1 { "" } else { "s" });
    format!("<{}>", shorten(&s, 77))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shorten_basic() {
        assert_eq!(shorten("Hello  world!", 12), "Hello world!");
        assert_eq!(shorten("Hello world!", 11), "Hello ...");
        assert_eq!(shorten("Hello world, how are you", 15), "Hello ...");
    }
    #[test]
    fn repr() {
        assert_eq!(py_str_list(&["Fp1".into(), "it's".into()]), "['Fp1', \"it's\"]");
    }
}

/// Python `repr(float)`.
pub fn py_repr_float(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    // shortest round-trip digits via Rust's `{:e}`
    let e = format!("{:e}", x);
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let neg = mant.starts_with('-');
    let digits: String = mant.chars().filter(|c| c.is_ascii_digit()).collect();
    let sign = if neg { "-" } else { "" };
    if exp < -4 || exp >= 16 {
        let m = if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits.clone() };
        format!("{sign}{m}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    } else if exp >= 0 {
        let e = exp as usize;
        if digits.len() > e + 1 {
            format!("{sign}{}.{}", &digits[..e + 1], &digits[e + 1..])
        } else {
            format!("{sign}{}{}.0", digits, "0".repeat(e + 1 - digits.len()))
        }
    } else {
        format!("{sign}0.{}{}", "0".repeat((-exp - 1) as usize), digits)
    }
}
