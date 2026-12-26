//! Names the owner has given to agents.

use fae_membrane::{is_invisible_format_char, AgentId};
use thiserror::Error;

/// Longest accepted name, in characters.
const MAX_NAME_CHARS: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PeerBookError {
    #[error("peer names must be 1 to 64 visible characters without surrounding spaces")]
    InvalidName,
    #[error("a peer name must not be an agent id")]
    AgentIdAsName,
    #[error("two peers have the same name")]
    DuplicateName,
}

/// Owner-supplied names for agents, unique without regard to case.
#[derive(Debug, Clone, Default)]
pub struct PeerBook {
    entries: Vec<(String, AgentId)>,
}

impl PeerBook {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, name: &str, id: AgentId) -> Result<(), PeerBookError> {
        let bad_char = |c: char| c.is_control() || is_invisible_format_char(c);
        if name.is_empty()
            || name.trim() != name
            || name.chars().count() > MAX_NAME_CHARS
            || name.contains(bad_char)
        {
            return Err(PeerBookError::InvalidName);
        }
        // Commands take it for the id, so the name would never be found.
        if AgentId::parse(name).is_ok() {
            return Err(PeerBookError::AgentIdAsName);
        }
        if self.find(name).is_some() {
            return Err(PeerBookError::DuplicateName);
        }
        self.entries.push((name.to_owned(), id));
        Ok(())
    }

    /// Every name with its agent, in the order they were added.
    pub fn entries(&self) -> impl Iterator<Item = (&str, &AgentId)> {
        self.entries.iter().map(|(name, id)| (name.as_str(), id))
    }

    pub fn name_of(&self, id: &AgentId) -> Option<&str> {
        self.entries
            .iter()
            .find(|(_, peer)| peer == id)
            .map(|(name, _)| name.as_str())
    }

    /// The agent whose name is all of `name`, ignoring case.
    pub fn find(&self, name: &str) -> Option<AgentId> {
        self.entries
            .iter()
            .find(|(known, _)| prefix_len(name, known) == Some(name.len()))
            .map(|(_, id)| *id)
    }

    /// The longest name that `text` starts with, and how many bytes of `text` it covers.
    ///
    /// The name must end there: "Ann" does not match "Anna", "Ann's mum", "Ann-Marie" or
    /// "ann@example.com".
    pub fn match_prefix(&self, text: &str) -> Option<(&str, AgentId, usize)> {
        self.entries
            .iter()
            .filter_map(|(name, id)| {
                let len = prefix_len(text, name)?;
                let mut after = text[len..].chars();
                let joined = match after.next() {
                    Some('\'' | '’' | '-' | '@') => {
                        after.next().is_some_and(char::is_alphanumeric)
                    }
                    Some(c) => c.is_alphanumeric(),
                    None => false,
                };
                (!joined).then_some((name.as_str(), *id, len))
            })
            .max_by_key(|(_, _, len)| *len)
    }
}

/// Bytes of `text` that equal `name` ignoring case.
fn prefix_len(text: &str, name: &str) -> Option<usize> {
    let mut chars = text.char_indices();
    for expected in name.chars() {
        let (_, actual) = chars.next()?;
        if !actual.to_lowercase().eq(expected.to_lowercase()) {
            return None;
        }
    }
    Some(chars.next().map_or(text.len(), |(i, _)| i))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_validated_and_match_whole_words_longest_first() {
        let id = |b| AgentId::from_bytes([b; 32]);
        let mut book = PeerBook::new();
        book.insert("Ann", id(1)).expect("ann");
        book.insert("Ann Smith", id(2)).expect("ann smith");
        book.insert("Zoë", id(3)).expect("zoë");
        assert_eq!(book.insert("ANN", id(4)), Err(PeerBookError::DuplicateName));
        for bad in ["", " Bob", "Bob\n", "B\u{200b}ob", &"x".repeat(65)] {
            assert_eq!(book.insert(bad, id(5)), Err(PeerBookError::InvalidName));
        }
        for hex in ["ab", "AB"].map(|byte| byte.repeat(32)) {
            assert_eq!(book.insert(&hex, id(5)), Err(PeerBookError::AgentIdAsName));
        }
        let matched = |text| book.match_prefix(text).map(|(n, _, len)| (n, len));
        assert_eq!(matched("ann that"), Some(("Ann", 3)));
        assert_eq!(matched("Ann Smith: hi"), Some(("Ann Smith", 9)));
        assert_eq!(matched("ZOË"), Some(("Zoë", 4)));
        for none in [
            "Anna",
            "Ann's mum",
            "Ann-Marie",
            "ann@example.com",
            "An",
            "",
            "Bob",
        ] {
            assert_eq!(matched(none), None, "{none}");
        }
        assert_eq!(book.find("ann smith"), Some(id(2)));
        for none in ["", "An", "Ann ", "Ann Smith hi"] {
            assert_eq!(book.find(none), None, "{none:?}");
        }
        assert_eq!(book.name_of(&id(2)), Some("Ann Smith"));
        assert_eq!(book.name_of(&id(9)), None);
        assert!(book
            .entries()
            .eq([("Ann", &id(1)), ("Ann Smith", &id(2)), ("Zoë", &id(3))]));

        // Lowercasing a whole word gives its last sigma another form. Names are compared
        // letter by letter, so these two are the same one, whichever comes first.
        book.insert("ΑΣ", id(6)).expect("ας");
        assert_eq!(book.insert("ασ", id(7)), Err(PeerBookError::DuplicateName));
        assert_eq!(book.find("ασ"), Some(id(6)));
    }
}
