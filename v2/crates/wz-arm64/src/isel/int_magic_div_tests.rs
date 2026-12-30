use super::{magic_i32, magic_i64, magic_u32, magic_u64};

fn eval_u32(n: u32, d: u32) -> (u32, u32) {
    let (m, s, add) = magic_u32(d);
    let t = ((u64::from(n) * u64::from(m)) >> 32) as u32;
    let q = if !add {
        if s == 0 { t } else { t >> s }
    } else {
        let sum = t.wrapping_add(n.wrapping_sub(t) >> 1);
        if s <= 1 { sum } else { sum >> (s - 1) }
    };
    (q, n.wrapping_sub(q.wrapping_mul(d)))
}

fn eval_u64(n: u64, d: u64) -> (u64, u64) {
    let (m, s, add) = magic_u64(d);
    let t = ((u128::from(n) * u128::from(m)) >> 64) as u64;
    let q = if !add {
        if s == 0 { t } else { t >> s }
    } else {
        let sum = t.wrapping_add(n.wrapping_sub(t) >> 1);
        if s <= 1 { sum } else { sum >> (s - 1) }
    };
    (q, n.wrapping_sub(q.wrapping_mul(d)))
}

fn eval_i32(n: i32, d: i32) -> (i32, i32) {
    let (m, s, adj) = magic_i32(d);
    let mut t = ((i64::from(n) * i64::from(m)) >> 32) as i32;
    if adj > 0 {
        t = t.wrapping_add(n);
    } else if adj < 0 {
        t = t.wrapping_sub(n);
    }
    if s > 0 {
        t >>= s;
    }
    let q = t.wrapping_add(((t as u32) >> 31) as i32);
    (q, n.wrapping_sub(q.wrapping_mul(d)))
}

fn eval_i64(n: i64, d: i64) -> (i64, i64) {
    let (m, s, adj) = magic_i64(d);
    let mut t = ((i128::from(n) * i128::from(m)) >> 64) as i64;
    if adj > 0 {
        t = t.wrapping_add(n);
    } else if adj < 0 {
        t = t.wrapping_sub(n);
    }
    if s > 0 {
        t >>= s;
    }
    let q = t.wrapping_add(((t as u64) >> 63) as i64);
    (q, n.wrapping_sub(q.wrapping_mul(d)))
}

#[test]
fn magic_u32_exact_edge_cases() {
    let divisors = [
        3u32, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 17, 19, 25, 100, 1000, 10000, 65535,
        1_000_000_007, u32::MAX - 1, u32::MAX,
    ];
    let dividends = [
        0u32, 1, 2, 3, 6, 7, 8, 9, 10, 11, 99, 100, 101, 9999, 10000, 10001, 0x7fff_fffe,
        0x7fff_ffff, 0x8000_0000, 0x8000_0001, u32::MAX - 2, u32::MAX - 1, u32::MAX,
    ];
    for &d in &divisors {
        for &n in &dividends {
            assert_eq!(eval_u32(n, d), (n / d, n % d), "u32 {n} / {d}");
        }
        // Test neighborhood around multiples of d
        for k in [1u32, 2, 7, 100, u32::MAX / d] {
            let base = k.saturating_mul(d);
            for delta in [-2i64, -1, 0, 1, 2] {
                if let Ok(n) = u32::try_from(i64::from(base) + delta) {
                    assert_eq!(eval_u32(n, d), (n / d, n % d), "u32 {n} / {d}");
                }
            }
        }
    }
}

#[test]
fn magic_u64_exact_edge_cases() {
    let divisors = [
        3u64, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 17, 19, 25, 100, 1000, 10000,
        1_000_000_000, 1_000_000_007, (1u64 << 32) + 1, u64::MAX - 1, u64::MAX,
    ];
    let dividends = [
        0u64, 1, 2, 3, 6, 7, 8, 9, 10, 11, 99, 100, 101, 9999, 10000, 10001,
        (1u64 << 32) - 1, 1u64 << 32, (1u64 << 63) - 1, 1u64 << 63, (1u64 << 63) + 1,
        u64::MAX - 2, u64::MAX - 1, u64::MAX,
    ];
    for &d in &divisors {
        for &n in &dividends {
            assert_eq!(eval_u64(n, d), (n / d, n % d), "u64 {n} / {d}");
        }
    }
}

#[test]
fn magic_i32_exact_edge_cases() {
    let divisors = [
        3i32, -3, 5, -5, 6, -6, 7, -7, 9, -9, 10, -10, 11, -11, 12, -12, 13, -13, 100, -100,
        10000, -10000, 1_000_000_007, -1_000_000_007, i32::MAX, i32::MIN + 1,
    ];
    let dividends = [
        i32::MIN, i32::MIN + 1, i32::MIN + 2, -10001, -10000, -9999, -101, -100, -99, -11,
        -10, -9, -8, -7, -6, -3, -2, -1, 0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 99, 100, 101, 9999,
        10000, 10001, i32::MAX - 2, i32::MAX - 1, i32::MAX,
    ];
    for &d in &divisors {
        for &n in &dividends {
            assert_eq!(eval_i32(n, d), (n / d, n % d), "i32 {n} / {d}");
        }
    }
}

#[test]
fn magic_i64_exact_edge_cases() {
    let divisors = [
        3i64, -3, 5, -5, 6, -6, 7, -7, 9, -9, 10, -10, 11, -11, 12, -12, 13, -13, 100, -100,
        10000, -10000, 1_000_000_007, -1_000_000_007, i64::MAX, i64::MIN + 1,
    ];
    let dividends = [
        i64::MIN, i64::MIN + 1, i64::MIN + 2, -10001, -10000, -9999, -101, -100, -99, -11,
        -10, -9, -8, -7, -6, -3, -2, -1, 0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 99, 100, 101, 9999,
        10000, 10001, i64::MAX - 2, i64::MAX - 1, i64::MAX,
    ];
    for &d in &divisors {
        for &n in &dividends {
            assert_eq!(eval_i64(n, d), (n / d, n % d), "i64 {n} / {d}");
        }
    }
}

#[test]
fn magic_subword_u8_exhaustive_and_u16_edge_cases() {
    use super::magic_subword_unsigned;
    for d in 3u64..=255 {
        if d.is_power_of_two() {
            assert_eq!(magic_subword_unsigned(8, d), None);
            continue;
        }
        let (m, s) = magic_subword_unsigned(8, d).expect("u8 magic");
        assert!(255u64 * u64::from(m) <= u64::from(u32::MAX), "u8 d={d} must fit 32-bit mul");
        for x in 0u64..=255 {
            let q = ((x as u32) * m) >> s;
            assert_eq!(u64::from(q), x / d, "u8 {x} / {d} (m={m}, s={s})");
        }
    }
    assert_eq!(magic_subword_unsigned(8, 10), Some((205, 11)));
    let u16_divs = [3u64, 5, 6, 7, 9, 10, 11, 12, 13, 15, 17, 25, 100, 1000, 10000, 65534, 65535];
    let u16_xs = [0u64, 1, 2, 9, 10, 99, 100, 255, 256, 999, 1000, 9999, 10000, 32767, 32768, 65533, 65534, 65535];
    for &d in &u16_divs {
        let (m, s) = magic_subword_unsigned(16, d).expect("u16 magic");
        for &x in &u16_xs {
            let q = (x * u64::from(m)) >> s;
            assert_eq!(q, x / d, "u16 {x} / {d} (m={m}, s={s})");
        }
    }
}
