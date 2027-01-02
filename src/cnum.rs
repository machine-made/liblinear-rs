// SPDX-License-Identifier: BSD-3-Clause
//! Numbers as the C library of glibc reads them: `strtod`, `strtol`, `atoi`
//! and the conversions of `fscanf`.
//!
//! LIBLINEAR reads data files, model files and options with these functions.
//! `tests/fixtures/c_numbers.json` holds their results for odd texts.

/// What `strtod` or `strtol` finds at the start of a text.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Found<T> {
    pub(crate) value: T,
    /// How many bytes belong to the number. 0 means no number.
    pub(crate) length: usize,
    /// True if C sets `errno` to `ERANGE`.
    pub(crate) out_of_range: bool,
}

/// `isspace` in the C locale.
pub(crate) fn is_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t'..=b'\r')
}

fn skip(text: &[u8], mut keep: impl FnMut(u8) -> bool) -> usize {
    text.iter()
        .position(|&byte| !keep(byte))
        .unwrap_or(text.len())
}

fn rest(text: &[u8], start: usize) -> &[u8] {
    text.get(start..).unwrap_or_default()
}

fn part(text: &[u8], start: usize, end: usize) -> &[u8] {
    text.get(start..end).unwrap_or_default()
}

/// Return the length of an optional sign, and if it is a minus.
fn sign(text: &[u8]) -> (usize, bool) {
    match text.first() {
        Some(b'-') => (1, true),
        Some(b'+') => (1, false),
        _ => (0, false),
    }
}

fn starts_with(text: &[u8], word: &[u8]) -> bool {
    part(text, 0, word.len()).eq_ignore_ascii_case(word)
}

/// C `strtol` with base 10 on a system where `long` has 64 bits.
pub(crate) fn strtol(text: &[u8]) -> Found<i64> {
    let none = Found {
        value: 0,
        length: 0,
        out_of_range: false,
    };
    let start = skip(text, is_space);
    let (width, negative) = sign(rest(text, start));
    let start = start.saturating_add(width);
    let digits = rest(text, start);
    let count = skip(digits, |byte| byte.is_ascii_digit());
    if count == 0 {
        return none;
    }
    let mut value = 0_i64;
    let mut out_of_range = false;
    for &digit in part(digits, 0, count) {
        let digit = i64::from(digit.wrapping_sub(b'0'));
        let digit = if negative {
            digit.wrapping_neg()
        } else {
            digit
        };
        if let Some(next) = value.checked_mul(10).and_then(|v| v.checked_add(digit)) {
            value = next;
        } else {
            out_of_range = true;
            value = if negative { i64::MIN } else { i64::MAX };
            break;
        }
    }
    Found {
        value,
        length: start.saturating_add(count),
        out_of_range,
    }
}

/// The C cast of `long` to `int`, which keeps the low 32 bits.
#[expect(
    clippy::cast_possible_truncation,
    reason = "C drops the high bits here too"
)]
pub(crate) fn to_int(value: i64) -> i32 {
    value as i32
}

/// C `atoi`.
pub(crate) fn atoi(text: &[u8]) -> i32 {
    to_int(strtol(text).value)
}

/// C `atof`.
pub(crate) fn atof(text: &[u8]) -> f64 {
    strtod(text).value
}

/// C `strtod`.
pub(crate) fn strtod(text: &[u8]) -> Found<f64> {
    let space = skip(text, is_space);
    let (width, negative) = sign(rest(text, space));
    let start = space.saturating_add(width);
    let body = rest(text, start);
    let mut found = unsigned(body);
    if negative && found.length > 0 {
        found.value = -found.value;
    }
    if found.length > 0 {
        found.length = found.length.saturating_add(start);
    }
    found
}

fn unsigned(body: &[u8]) -> Found<f64> {
    let word = |value, length| Found {
        value,
        length,
        out_of_range: false,
    };
    if starts_with(body, b"infinity") {
        return word(f64::INFINITY, 8);
    }
    if starts_with(body, b"inf") {
        return word(f64::INFINITY, 3);
    }
    if starts_with(body, b"nan") {
        let tail = rest(body, 3);
        let name = skip(rest(tail, 1), |b| b.is_ascii_alphanumeric() || b == b'_');
        let close = name.saturating_add(1);
        let named = tail.first() == Some(&b'(') && tail.get(close) == Some(&b')');
        let payload = if named { part(tail, 1, close) } else { &[] };
        let number = if payload.starts_with(b"0x") || payload.starts_with(b"0X") {
            let digits = std::str::from_utf8(rest(payload, 2)).unwrap_or_default();
            u64::from_str_radix(digits, 16).ok().or_else(|| {
                (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_hexdigit()))
                    .then_some(u64::MAX)
            })
        } else if payload.first() == Some(&b'0') && payload.len() > 1 {
            let digits = std::str::from_utf8(payload).unwrap_or_default();
            u64::from_str_radix(digits, 8).ok().or_else(|| {
                (!digits.is_empty() && digits.bytes().all(|b| matches!(b, b'0'..=b'7')))
                    .then_some(u64::MAX)
            })
        } else {
            let digits = std::str::from_utf8(payload).unwrap_or_default();
            digits.parse::<u64>().ok().or_else(|| {
                (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
                    .then_some(u64::MAX)
            })
        };
        let bits = 0x7ff8_0000_0000_0000 | number.unwrap_or(0) & 0x0007_ffff_ffff_ffff;
        return word(
            f64::from_bits(bits),
            if named { close.saturating_add(4) } else { 3 },
        );
    }
    if starts_with(body, b"0x")
        && let Some(found) = hexadecimal(body)
    {
        return found;
    }
    decimal(body)
}

/// The parts of a number: digits, then a point with digits, then an exponent.
struct Shape<'a> {
    whole: &'a [u8],
    fraction: &'a [u8],
    exponent: i64,
    length: usize,
}

fn shape(text: &[u8], is_digit: fn(u8) -> bool, mark: u8) -> Option<Shape<'_>> {
    let whole = part(text, 0, skip(text, is_digit));
    let mut length = whole.len();
    let mut fraction: &[u8] = &[];
    if text.get(length) == Some(&b'.') {
        let tail = rest(text, length.saturating_add(1));
        fraction = part(tail, 0, skip(tail, is_digit));
        length = length.saturating_add(1).saturating_add(fraction.len());
    }
    if whole.is_empty() && fraction.is_empty() {
        return None;
    }
    let mut exponent = 0;
    if text
        .get(length)
        .is_some_and(|byte| byte.to_ascii_lowercase() == mark)
    {
        let after = length.saturating_add(1);
        let tail = rest(text, after);
        let next = tail.get(sign(tail).0);
        if next.is_some_and(u8::is_ascii_digit) {
            let found = strtol(tail);
            exponent = found.value;
            length = after.saturating_add(found.length);
        }
    }
    Some(Shape {
        whole,
        fraction,
        exponent,
        length,
    })
}

fn decimal(text: &[u8]) -> Found<f64> {
    let Some(shape) = shape(text, |byte| byte.is_ascii_digit(), b'e') else {
        return Found {
            value: 0.0,
            length: 0,
            out_of_range: false,
        };
    };
    // Rust rounds to the nearest number and ties to even, as glibc does.
    let value = std::str::from_utf8(part(text, 0, shape.length))
        .ok()
        .and_then(|number| number.parse::<f64>().ok())
        .unwrap_or(0.0);
    let out_of_range =
        value.is_infinite() || value <= f64::MIN_POSITIVE && underflows(&digits(&shape), value);
    Found {
        value,
        length: shape.length,
        out_of_range,
    }
}

/// Return the digits from the first to the last that is not zero.
fn digits(shape: &Shape<'_>) -> Vec<u8> {
    let all = shape.whole.iter().chain(shape.fraction).copied();
    let mut digits: Vec<u8> = all.skip_while(|&digit| digit == b'0').collect();
    while digits.last() == Some(&b'0') {
        digits.pop();
    }
    digits
}

/// glibc reports a range error for a number below the normal range that does
/// not fit exactly. `value` is the rounded number, at most `MIN_POSITIVE`.
fn underflows(digits: &[u8], value: f64) -> bool {
    if digits.is_empty() {
        return false;
    }
    if value >= f64::MIN_POSITIVE {
        // The number went up to the limit. It counts as too small if it also
        // stays below with 53 bits, that is below 2^-1022 - 2^-1076.
        const LIMIT: &[u8] = b"2225073858507201259573821257020768020077017763406988739288";
        return digits < LIMIT;
    }
    let exact = format!("{value:.1100e}");
    let exact = exact.split('e').next().unwrap_or_default();
    let mut exact: Vec<u8> = exact.bytes().filter(u8::is_ascii_digit).collect();
    while exact.last() == Some(&b'0') {
        exact.pop();
    }
    exact != digits
}

fn hexadecimal(text: &[u8]) -> Option<Found<f64>> {
    let shape = shape(rest(text, 2), |byte| byte.is_ascii_hexdigit(), b'p')?;
    let mut mantissa = 0_u64;
    // True if a digit that did not fit is not zero.
    let mut sticky = false;
    let mut exponent = shape.exponent;
    for (place, &digit) in shape.whole.iter().chain(shape.fraction).enumerate() {
        let digit = char::from(digit).to_digit(16).unwrap_or(0);
        if mantissa >> 60 == 0 {
            mantissa = mantissa << 4 | u64::from(digit);
        } else {
            sticky |= digit != 0;
            exponent = exponent.saturating_add(4);
        }
        if place >= shape.whole.len() {
            exponent = exponent.saturating_sub(4);
        }
    }
    let (value, out_of_range) = round(mantissa, sticky, exponent);
    Some(Found {
        value,
        length: shape.length.saturating_add(2),
        out_of_range,
    })
}

/// Round `mantissa * 2^exponent`, plus a bit if `sticky`, to the nearest number.
fn round(mantissa: u64, sticky: bool, exponent: i64) -> (f64, bool) {
    const INFINITE: u64 = f64::INFINITY.to_bits();
    if mantissa == 0 {
        return (0.0, false);
    }
    let zeros = mantissa.leading_zeros();
    let mantissa = mantissa << zeros;
    // The number is `mantissa / 2^63 * 2^top`.
    let top = exponent.saturating_add(63_i64.saturating_sub(i64::from(zeros)));
    if top > 1023 {
        return (f64::INFINITY, true);
    }
    // A normal number keeps 53 bits, a smaller one the bits down to 2^-1074.
    let kept = top.saturating_add(1075).min(53);
    let cut = |kept: i64| {
        let drop = u32::try_from(64_i64.saturating_sub(kept)).unwrap_or(u32::MAX);
        let high = mantissa.checked_shr(drop).unwrap_or(0);
        let dropped = mantissa ^ high.checked_shl(drop).unwrap_or(0);
        // With more than 64 bits dropped the rest is below one half.
        let half = if drop > 64 {
            return (0, true);
        } else {
            1_u64
                .checked_shl(drop.saturating_sub(1))
                .unwrap_or_default()
        };
        let odd = high & 1 == 1;
        let up = dropped > half || dropped == half && (sticky || odd);
        (high.saturating_add(u64::from(up)), dropped != 0 || sticky)
    };
    let (rounded, inexact) = cut(kept);
    let steps = u64::try_from(top.saturating_add(1022)).unwrap_or(0);
    let bits = (steps << 52).saturating_add(rounded);
    if bits >= INFINITE {
        return (f64::INFINITY, true);
    }
    let value = f64::from_bits(bits);
    // See `underflows`: the limit itself counts if 53 bits stay below it.
    let below = value < f64::MIN_POSITIVE || top == -1023 && cut(53).0 < 1 << 53;
    (value, inexact && below)
}

/// A text that C reads with `fscanf`, number by number.
pub(crate) struct Scanner<'a> {
    text: &'a [u8],
}

impl<'a> Scanner<'a> {
    pub(crate) fn new(text: &'a [u8]) -> Self {
        Self { text }
    }

    fn skip_spaces(&mut self) {
        self.take(skip(self.text, is_space));
    }

    fn take(&mut self, count: usize) -> &'a [u8] {
        let (taken, left) = self
            .text
            .split_at_checked(count)
            .unwrap_or((self.text, &[]));
        self.text = left;
        taken
    }

    /// `%80s`: the next word, at most 80 bytes of it.
    pub(crate) fn word(&mut self) -> Option<&'a [u8]> {
        self.skip_spaces();
        let length = skip(self.text, |byte| !is_space(byte)).min(80);
        (length > 0).then(|| self.take(length))
    }

    /// `%d`.
    pub(crate) fn int(&mut self) -> Option<i32> {
        let found = strtol(self.text);
        self.take(found.length);
        (found.length > 0).then(|| to_int(found.value))
    }

    /// `%lf`.
    pub(crate) fn double(&mut self) -> Option<f64> {
        self.skip_spaces();
        let length = self.double_length()?;
        let found = strtod(self.take(length));
        (found.length == length).then_some(found.value)
    }

    /// How far `%lf` reads. It can read more than `strtod` uses, as in "1e+".
    fn double_length(&self) -> Option<usize> {
        let (width, _) = sign(self.text);
        let body = rest(self.text, width);
        if starts_with(body, b"nan") {
            let tail = rest(body, 3);
            if tail.first() == Some(&b'(') {
                let name = skip(rest(tail, 1), |b| b.is_ascii_alphanumeric() || b == b'_');
                return (tail.get(name.saturating_add(1)) == Some(&b')'))
                    .then(|| width.saturating_add(name).saturating_add(5));
            }
            return Some(width.saturating_add(3));
        }
        if starts_with(body, b"inf") {
            if !starts_with(rest(body, 3), b"i") {
                return Some(width.saturating_add(3));
            }
            return starts_with(body, b"infinity").then(|| width.saturating_add(8));
        }
        let hex = starts_with(body, b"0x");
        let (prefix, mark) = if hex { (2, b'p') } else { (0, b'e') };
        let (mut digit, mut point, mut exponent, mut last) = (false, false, false, 0);
        let count = skip(rest(body, prefix), |byte| {
            let low = byte.to_ascii_lowercase();
            let good = if byte.is_ascii_digit() || hex && !exponent && byte.is_ascii_hexdigit() {
                digit = true;
                true
            } else if exponent && last == mark && matches!(byte, b'+' | b'-') {
                true
            } else if digit && !exponent && low == mark {
                exponent = true;
                true
            } else if byte == b'.' && !point && !exponent {
                point = true;
                true
            } else {
                false
            };
            last = low;
            good
        });
        (count > 0).then(|| width.saturating_add(prefix).saturating_add(count))
    }
}

#[cfg(test)]
mod glibc_tests {
    use super::{Scanner, strtod};

    #[test]
    #[expect(clippy::expect_used, reason = "The test reads measured C numbers")]
    #[expect(clippy::indexing_slicing, reason = "The test reads known JSON fields")]
    fn fscanf_matches_the_measured_numbers() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/c_numbers.json"))
                .expect("measured C numbers");
        for row in fixture["cases"].as_array().expect("cases") {
            let text = row["text"].as_str().expect("text");
            let mut scanner = Scanner::new(text.as_bytes());
            let value = scanner.double();
            if let Some(length) = row["accepted_length"].as_u64() {
                let bits = u64::from_str_radix(row["value_bits"].as_str().expect("bits"), 16)
                    .expect("hex bits");
                assert_eq!(value.expect(text).to_bits(), bits, "{text}");
                assert_eq!(
                    text.len() - scanner.text.len(),
                    usize::try_from(length).expect("length"),
                    "{text}"
                );
                assert_eq!(
                    scanner.text,
                    row["leftover"].as_str().expect("leftover").as_bytes(),
                    "{text}"
                );
            } else {
                assert!(value.is_none(), "{text}");
            }
        }
    }

    #[test]
    fn strtod_reads_the_numbers_of_glibc() {
        // Bits, consumed bytes, and ERANGE were measured with glibc strtod.
        for (text, bits, length, out_of_range) in [
            ("  -0", 0x8000_0000_0000_0000, 4, false),
            ("+.5tail", 0x3fe0_0000_0000_0000, 3, false),
            ("0x1.8p+2!", 0x4018_0000_0000_0000, 8, false),
            ("1e-310", 0x0000_1268_8b70_e62b, 6, true),
            ("1e999", 0x7ff0_0000_0000_0000, 5, true),
            ("-inf", 0xfff0_0000_0000_0000, 4, false),
            ("Infinityx", 0x7ff0_0000_0000_0000, 8, false),
            ("0x1p-1074", 1, 9, false),
            ("0x1p-1075", 0, 9, true),
            ("2.2250738585072014e-308", 0x0010_0000_0000_0000, 23, false),
        ] {
            let found = strtod(text.as_bytes());
            assert_eq!(found.value.to_bits(), bits, "{text}");
            assert_eq!(found.length, length, "{text}");
            assert_eq!(found.out_of_range, out_of_range, "{text}");
        }
        for (text, length) in [("nan(tag)", 8), ("nan(", 3)] {
            let found = strtod(text.as_bytes());
            assert!(found.value.is_nan(), "{text}");
            assert_eq!(found.length, length, "{text}");
            assert!(!found.out_of_range, "{text}");
        }
    }
}
