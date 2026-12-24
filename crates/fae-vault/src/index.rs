use std::collections::HashMap;

use fae_membrane::{Compartment, DataTier, Label};
use zeroize::Zeroizing;

use crate::model::RecordId;

struct Entry {
    compartment: Compartment,
    lowercase: Zeroizing<String>,
    updated_ms: u64,
}

/// In-RAM search index over decrypted text, zeroized on drop.
#[derive(Default)]
pub(crate) struct SearchIndex {
    entries: HashMap<RecordId, Entry>,
}

impl SearchIndex {
    /// Index a record, replacing any older entry. `T0Secret` text is never held here.
    pub(crate) fn put(&mut self, id: RecordId, label: &Label, updated_ms: u64, text: &str) {
        self.entries.remove(&id);
        if label.tier == DataTier::T0Secret {
            return;
        }
        // Lowercasing grows UTF-8 text by at most 3/2; reserving more than enough
        // avoids a reallocation that would leave an unzeroized copy.
        let mut lowercase = Zeroizing::new(String::with_capacity(text.len() * 2));
        lowercase.extend(text.chars().flat_map(char::to_lowercase));
        self.entries.insert(
            id,
            Entry {
                compartment: label.compartment.clone(),
                lowercase,
                updated_ms,
            },
        );
    }

    pub(crate) fn remove(&mut self, id: &RecordId) {
        self.entries.remove(id);
    }

    /// Ids in `scope` containing every query term, best match first: most
    /// occurrences, then newest, then lowest id. A query without letters or digits
    /// matches nothing.
    pub(crate) fn search(&self, scope: &Compartment, query: &str) -> Vec<RecordId> {
        let query = query.to_lowercase();
        let terms: Vec<&str> = query
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty())
            .collect();
        if terms.is_empty() {
            return Vec::new();
        }
        let mut hits: Vec<(usize, u64, RecordId)> = self
            .entries
            .iter()
            .filter(|(_, e)| e.compartment == *scope)
            .filter_map(|(id, e)| {
                let mut score = 0;
                for term in &terms {
                    let count = e.lowercase.matches(term).count();
                    if count == 0 {
                        return None;
                    }
                    score += count;
                }
                Some((score, e.updated_ms, *id))
            })
            .collect();
        hits.sort_by(|a, b| (b.0, b.1).cmp(&(a.0, a.1)).then(a.2.cmp(&b.2)));
        hits.into_iter().map(|(_, _, id)| id).collect()
    }

    #[cfg(test)]
    pub(crate) fn contains(&self, id: &RecordId) -> bool {
        self.entries.contains_key(id)
    }
}
