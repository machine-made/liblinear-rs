// SPDX-License-Identifier: BSD-3-Clause
//! The C `printf` conversion `%.{n}g`, which model files and commands use.

/// Write one number as C `printf("%.{precision}g")` does.
///
/// A precision of zero acts as one, as in C.
pub fn general(value: f64, precision: usize) -> String {
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value.is_nan() {
        return format!("{sign}nan");
    }
    if value.is_infinite() {
        return format!("{sign}inf");
    }
    let precision = precision.max(1);
    let text = format!("{:.*e}", precision.saturating_sub(1), value.abs());
    let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let limit = i32::try_from(precision).unwrap_or(i32::MAX);
    if exponent < -4 || exponent >= limit {
        let (first, rest) = digits.split_at_checked(1).unwrap_or((&digits, ""));
        let mark = if exponent < 0 { '-' } else { '+' };
        return format!(
            "{sign}{}e{mark}{:02}",
            join(first, rest),
            exponent.unsigned_abs()
        );
    }
    if exponent < 0 {
        let zeros = "0".repeat(exponent.unsigned_abs().saturating_sub(1) as usize);
        return format!("{sign}{}", join("0", &format!("{zeros}{digits}")));
    }
    let whole = (exponent.unsigned_abs() as usize).saturating_add(1);
    let (whole, fraction) = digits.split_at_checked(whole).unwrap_or((&digits, ""));
    format!("{sign}{}", join(whole, fraction))
}

// C drops zeros at the end of the fraction only. Zeros of the whole part stay.
fn join(whole: &str, fraction: &str) -> String {
    let fraction = fraction.trim_end_matches('0');
    if fraction.is_empty() {
        whole.to_owned()
    } else {
        format!("{whole}.{fraction}")
    }
}

#[cfg(test)]
mod tests {
    use super::general;

    #[test]
    #[expect(clippy::unwrap_used, reason = "The test reads a known file")]
    fn matches_c_printf() {
        let table: Vec<[String; 3]> =
            serde_json::from_str(include_str!("../reference/interface/numbers.json")).unwrap();
        assert_eq!(table.len(), 2500);
        for [bits, long, short] in table {
            let value = f64::from_bits(u64::from_str_radix(&bits, 16).unwrap());
            assert_eq!(general(value, 17), long);
            assert_eq!(general(value, 6), short);
        }
        assert_eq!(general(f64::INFINITY, 6), "inf");
        assert_eq!(general(f64::NEG_INFINITY, 6), "-inf");
        assert_eq!(general(f64::NAN, 6), "nan");
        assert_eq!(general(1234.0, 0), "1e+03");
    }
}
