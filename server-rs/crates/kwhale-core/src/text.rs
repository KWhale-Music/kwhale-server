//! Safe UTF-8 string slicing and identifier validation helpers.

/// Return a suffix of `s` at most `max_bytes` long, aligned on a UTF-8 char boundary.
pub fn tail_chars(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len() - max_bytes;
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

/// Return a prefix of `s` at most `max_bytes` long, aligned on a UTF-8 char boundary.
pub fn head_chars(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Return true iff `s` is a valid 64-character hexadecimal SHA-256 digest.
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_slices_never_panic_on_cyrillic_or_emoji() {
        let s = "Ошибка: путь /данные/трек 🎵 не найден";
        for n in 0..=s.len() + 5 {
            let h = head_chars(s, n);
            let t = tail_chars(s, n);
            assert!(h.len() <= n || n == 0);
            assert!(t.len() <= n || n == 0);
            assert!(s.starts_with(h));
            assert!(s.ends_with(t));
        }
    }

    #[test]
    fn validates_sha256_hex_strictly() {
        assert!(is_valid_sha256_hex(
            "0123456789abcdef0123456789ABCDEF0123456789abcdef0123456789abcdef"
        ));
        assert!(!is_valid_sha256_hex("../etc/passwd"));
        assert!(!is_valid_sha256_hex("0123456789abcdef"));
        assert!(!is_valid_sha256_hex(
            "z123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        ));
    }
}
