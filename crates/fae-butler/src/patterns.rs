use std::sync::OnceLock;

use regex::Regex;

/// A regex compiled once, on first use.
macro_rules! regex {
    ($pattern:expr) => {{
        static CELL: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
        $crate::patterns::compiled(&CELL, $pattern)
    }};
}
pub(crate) use regex;

/// Patterns are constants, so a failure is a build defect. Stop, as `fae-membrane` does
/// for its secret rules, rather than run without a guard.
pub(crate) fn compiled(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| match Regex::new(pattern) {
        Ok(regex) => regex,
        Err(err) => {
            eprintln!("FATAL: fae-butler pattern failed to compile: {err}");
            std::process::abort();
        }
    })
}
