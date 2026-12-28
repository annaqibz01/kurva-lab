//! `kurva-lab` — Rust R&D sandbox for Kurva (porting & algorithm experiments).

pub fn hello() -> &'static str {
    "kurva-lab ready"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_test() {
        assert_eq!(hello(), "kurva-lab ready");
    }
}
