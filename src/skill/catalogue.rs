//! The catalogue: a thing you ask questions of, and the questions that need no catalogue.

use std::collections::BTreeSet;

use async_trait::async_trait;

use super::{Skill, SkillName};
use crate::error::Result;
use crate::search::Query;

/// Something a reader accepted, and a caller may want to know about.
///
/// Distinct from [`Error`](crate::Error) on purpose: this is a skill that **loaded**. A reader that
/// turned it into a failure would refuse skills that work; a reader that dropped it without a word
/// would make the oddity invisible.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Warning {
    /// What it is about, as a path a human can open.
    pub about: String,
    /// What is odd about it.
    pub message: String,
}

/// A catalogue.
///
/// One method, because a catalogue answers one kind of question: **what matches**. `list` is the same
/// question with an empty query, so a store cannot disagree with itself about what "everything" means.
///
/// The query goes **into** the storage. An implementation over a directory walks its files; one over a
/// database runs `WHERE name LIKE ?`; one over a vector store compares embeddings. That is why this is
/// a method and not a filter over a slice: filtering a slice would force every store to hand over
/// everything first, which is the one thing a large catalogue cannot afford.
///
/// A prompt renders the catalogue on every turn, so a caller loads it once and holds it:
///
/// ```
/// # use async_trait::async_trait;
/// # use purr_kit::search::Query;
/// # use purr_kit::skill::{Skill, SkillIndex};
/// # struct Any;
/// # #[async_trait]
/// # impl SkillIndex for Any {
/// #     async fn search(&self, _: Query<'_>) -> purr_kit::Result<Vec<Skill>> { Ok(Vec::new()) }
/// # }
/// # async fn run(index: &Any) -> purr_kit::Result<()> {
/// let catalogue = index.list().await?;                 // once
/// for skill in &catalogue {                      // every turn: no query, no IO
///     let _ = (&skill.name, &skill.description);
/// }
/// let few = index.search(Query::new("pdf").limit(5)).await?; // only when the catalogue is too big
/// # let _ = few;
/// # Ok(())
/// # }
/// ```
///
/// Which means `search` is for the case where the catalogue does not fit in a prompt: a tool the
/// application registers, or a pre-filter before rendering. It is not the turn path.
///
/// The trait is async so a genuinely remote store can await its I/O. Implementations own their
/// timeouts and retries; the trait creates no runtime, thread or background task. Local snapshots
/// stay synchronous: [`Query`], [`crate::search::Document`] and [`crate::search::Bm25`] do no I/O,
/// and the directory and live indexes answer from the snapshot they already hold. [`Sources`] awaits
/// each source in order, keeping first-source precedence, paging and whole-query failure.
#[async_trait]
pub trait SkillIndex: Send + Sync {
    /// The skills matching a query, in the order they should be presented, at most `query.limit` of
    /// them when one is given.
    ///
    /// An empty query means everything. What "matching" means is the storage's decision: the directory
    /// index tokenises the name and the description and ranks them, so a term prefix matches and a
    /// substring *inside* a term does not; a database runs its own `LIKE`; an embedding store answers
    /// by similarity. The crate does not
    /// define the rule — defining it would let two stores answer the same question differently while
    /// both claiming to implement this trait.
    ///
    /// The one question with a fixed answer is [`find`]: a name resolves exactly, never by prefix.
    ///
    /// # Errors
    ///
    /// The storage could not be read, or an entry claims to be a skill and is not one.
    async fn search(&self, query: Query<'_>) -> Result<Vec<Skill>>;

    /// Every offered skill, in the order it should be presented.
    ///
    /// Defaulted to the empty query, so the two questions cannot disagree. A store with a cheaper way
    /// to list everything can override it.
    ///
    /// # Errors
    ///
    /// The same as [`SkillIndex::search`].
    async fn list(&self) -> Result<Vec<Skill>> {
        self.search(Query::all()).await
    }
}

/// Several indexes read as one, in the order they were given.
///
/// A deployment keeps instructions in more than one place — a directory shipped with the application,
/// one beside the project, one the user maintains — and should not have to teach the application to
/// merge them. Composition lives here because it is a fact about catalogues, not about one storage.
///
/// **The first index to offer a name keeps it.** Order is the policy: overriding one shipped skill is a
/// matter of listing a directory first, not of deleting a file. The dropped copy is not lost silently,
/// because the winner carries its own [`Skill::directory`] — the catalogue says where each skill came
/// from, so which copy is active is answerable from the catalogue itself.
///
/// A failing index fails the whole query, including [`Sources::list`]. Skipping a source that could not
/// be read would present a partial catalogue as a whole one, so every source is asked even when an
/// earlier one has already filled the page: an error in a later source is still an error.
pub struct Sources {
    indexes: Vec<Box<dyn SkillIndex>>,
}

impl Sources {
    /// Ask these indexes, in this order.
    #[must_use]
    pub fn new(indexes: Vec<Box<dyn SkillIndex>>) -> Self {
        Self { indexes }
    }
}

#[async_trait]
impl SkillIndex for Sources {
    async fn search(&self, query: Query<'_>) -> Result<Vec<Skill>> {
        // Each index has to be asked for enough to fill the page *after* the merge: the leading
        // `offset` entries are dropped here, and a source asked for `limit` alone would have stopped
        // before contributing the entries the page actually starts at. A shadowed name does not count
        // either, so the probe is `offset + limit` and the answer is cut afterwards.
        // `offset: 0` because the skipping happens once, here: a source that also skipped would have
        // the page start twice as far in.
        let probe = match query.limit {
            Some(limit) => Query {
                limit: Some(query.offset.saturating_add(limit)),
                offset: 0,
                ..query
            },
            None => Query { offset: 0, ..query },
        };
        let mut seen = BTreeSet::new();
        let mut catalogue = Vec::new();
        for index in &self.indexes {
            for skill in index.search(probe).await? {
                if seen.insert(skill.name.clone()) {
                    catalogue.push(skill);
                }
            }
        }

        let skip = query.offset.min(catalogue.len());
        catalogue.drain(..skip);
        if let Some(limit) = query.limit {
            catalogue.truncate(limit);
        }
        Ok(catalogue)
    }
}

/// The skill with this name, if the catalogue has one.
///
/// Exact match, because the name is what a model returns: `review` must not resolve to
/// `review-deep`, or a prompt that offered one skill would load another. The comparison is on
/// [`SkillName`], which is already the validated form of both sides.
#[must_use]
pub fn find<'a>(catalogue: &'a [Skill], name: &SkillName) -> Option<&'a Skill> {
    catalogue.iter().find(|skill| &skill.name == name)
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::skill::SkillMeta;

    fn skill(name: &str, description: &str) -> Skill {
        Skill::new(
            SkillName::new(name).unwrap(),
            description,
            format!("/srv/skills/{name}"),
            SkillMeta::default(),
        )
        .unwrap()
    }

    fn catalogue() -> Vec<Skill> {
        vec![
            skill("review", "Check a diff against the house rules"),
            skill("review-deep", "Walk a diff hunk by hunk"),
            skill("release", "Cut a version and write its notes"),
        ]
    }

    /// An index that answers with a fixed list, whatever the query.
    struct Fixed(Vec<Skill>);

    #[async_trait]
    impl SkillIndex for Fixed {
        async fn search(&self, query: Query<'_>) -> Result<Vec<Skill>> {
            let out: Vec<Skill> = self.0.iter().skip(query.offset).cloned().collect();
            Ok(match query.limit {
                Some(limit) => out.into_iter().take(limit).collect(),
                None => out,
            })
        }
    }

    fn sources(entries: Vec<Vec<Skill>>) -> Sources {
        Sources::new(
            entries
                .into_iter()
                .map(|e| Box::new(Fixed(e)) as Box<dyn SkillIndex>)
                .collect(),
        )
    }

    #[test]
    fn a_name_resolves_exactly_and_never_by_prefix() {
        let catalogue = catalogue();
        let name = SkillName::new("review").unwrap();

        let found = find(&catalogue, &name).unwrap();
        assert_eq!(found.name.as_str(), "review");
        assert_eq!(
            found.description, "Check a diff against the house rules",
            "a prefix match would hand back the wrong skill"
        );

        let absent = SkillName::new("reviewer").unwrap();
        assert!(find(&catalogue, &absent).is_none());
    }

    #[tokio::test]
    async fn the_first_source_to_offer_a_name_keeps_it() {
        // Order is the policy: a project directory listed first overrides one skill from a shipped
        // set, without deleting the file. The winner says where it came from, so the catalogue can be
        // read without guessing which copy is active.
        let combined = sources(vec![
            vec![skill("review", "Project rules")],
            vec![
                skill("review", "House rules"),
                skill("release", "Cut a version"),
            ],
        ])
        .list()
        .await
        .unwrap();

        assert_eq!(
            combined.len(),
            2,
            "the shadowed copy is dropped, not merged"
        );
        assert_eq!(combined[0].description, "Project rules");
        assert_eq!(combined[0].directory, "/srv/skills/review");
        assert_eq!(
            combined[1].name.as_str(),
            "release",
            "unique skills survive"
        );
    }

    #[tokio::test]
    async fn sources_read_in_the_order_they_were_listed() {
        let combined = sources(vec![
            vec![skill("a-first", "One")],
            vec![skill("b-second", "Two")],
        ])
        .list()
        .await
        .unwrap();

        let names: Vec<_> = combined
            .iter()
            .map(|s| s.name.as_str().to_owned())
            .collect();
        assert_eq!(names, ["a-first", "b-second"]);
    }

    #[tokio::test]
    async fn a_failing_source_fails_the_whole_load() {
        // The alternative — skipping the broken source — would present a partial catalogue as a whole
        // one, which is the failure `search` returns a `Result` to prevent.
        struct Broken;

        #[async_trait]
        impl SkillIndex for Broken {
            async fn search(&self, _query: Query<'_>) -> Result<Vec<Skill>> {
                Err(crate::error::Error::invalid("root is not mounted").at("root"))
            }
        }

        let combined = Sources::new(vec![
            Box::new(Fixed(vec![skill("review", "Fine")])),
            Box::new(Broken),
        ]);
        let error = combined.search(Query::all()).await.unwrap_err();
        assert_eq!(error.field.as_deref(), Some("root"));
    }

    #[tokio::test]
    async fn a_query_reaches_the_storage_instead_of_filtering_a_full_read() {
        // The reason `search` is a method and not a slice filter: a store that can answer a query
        // cheaply must be able to, and `Sources` must not defeat it by asking for everything first.
        struct Recording(Arc<Mutex<Vec<String>>>);

        #[async_trait]
        impl SkillIndex for Recording {
            async fn search(&self, query: Query<'_>) -> Result<Vec<Skill>> {
                self.0.lock().unwrap().push(query.text.to_owned());
                Ok(if query.text.is_empty() {
                    vec![skill("review", "Everything")]
                } else {
                    Vec::new()
                })
            }
        }

        let asked = Arc::new(Mutex::new(Vec::new()));
        let sources = Sources::new(vec![Box::new(Recording(Arc::clone(&asked)))]);

        assert!(
            sources
                .search(Query::new("pdf tables"))
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            asked.lock().unwrap().as_slice(),
            ["pdf tables"],
            "the query went in as written, not as a full read followed by a filter"
        );
    }

    #[tokio::test]
    async fn a_limit_is_answered_and_the_answer_is_at_most_that_long() {
        let index = Fixed(vec![
            skill("one", "First"),
            skill("two", "Second"),
            skill("three", "Third"),
        ]);

        assert_eq!(
            index.search(Query::new("").limit(2)).await.unwrap().len(),
            2
        );
        assert!(
            index
                .search(Query::all().limit(0))
                .await
                .unwrap()
                .is_empty(),
            "zero asks for none of them, which is not the same as unlimited"
        );
        assert_eq!(index.search(Query::all()).await.unwrap().len(), 3);
    }

    #[tokio::test]
    async fn a_limit_survives_the_merge_and_counts_distinct_names() {
        // Two sources, each asked for two, both offering `review`. A merge that took two from each and
        // concatenated would answer with four entries for a query that asked for two.
        let combined = sources(vec![
            vec![skill("review", "Project rules")],
            vec![
                skill("review", "House rules"),
                skill("release", "Cut a version"),
                skill("deploy", "Ship it"),
            ],
        ]);

        let answer = combined.search(Query::all().limit(2)).await.unwrap();
        assert_eq!(answer.len(), 2);
        assert_eq!(answer[0].description, "Project rules", "order still holds");
        assert_eq!(answer[1].name.as_str(), "release");
    }

    #[tokio::test]
    async fn an_offset_skips_before_the_limit_is_applied() {
        let index = Fixed(vec![
            skill("one", "First"),
            skill("two", "Second"),
            skill("three", "Third"),
        ]);

        let second = index.search(Query::all().offset(1).limit(1)).await.unwrap();
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].name.as_str(), "two", "offset is not a filter");

        let tail = index.search(Query::all().offset(1)).await.unwrap();
        assert_eq!(tail.len(), 2, "no limit means the rest");

        assert!(
            index
                .search(Query::all().offset(99))
                .await
                .unwrap()
                .is_empty(),
            "past the end is empty, not an error"
        );
    }

    #[tokio::test]
    async fn a_page_across_sources_is_cut_after_the_merge() {
        // The bug this pins: asking each source for `limit` alone. With two entries in the first
        // source and two in the second, the merged order is one, two, three, four; a page of two at
        // offset one is two, three — and the second source must have been asked for enough to
        // contribute `three`.
        let combined = sources(vec![
            vec![skill("one", "First"), skill("two", "Second")],
            vec![skill("three", "Third"), skill("four", "Fourth")],
        ]);

        let page = combined
            .search(Query::all().offset(1).limit(2))
            .await
            .unwrap();
        let names: Vec<_> = page.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["two", "three"]);
    }

    #[tokio::test]
    async fn a_later_source_failing_still_fails_a_page_an_earlier_source_filled() {
        struct Broken;

        #[async_trait]
        impl SkillIndex for Broken {
            async fn search(&self, _query: Query<'_>) -> Result<Vec<Skill>> {
                Err(crate::error::Error::invalid("later source is broken").at("root"))
            }
        }

        let combined = Sources::new(vec![
            Box::new(Fixed(vec![skill("one", "First"), skill("two", "Second")])),
            Box::new(Broken),
        ]);
        let error = combined.search(Query::all().limit(1)).await.unwrap_err();
        assert_eq!(error.field.as_deref(), Some("root"));
        let error = combined.search(Query::all().limit(0)).await.unwrap_err();
        assert_eq!(error.field.as_deref(), Some("root"));
    }

    #[tokio::test]
    async fn a_zero_limit_still_asks_every_source() {
        struct Counting(Arc<Mutex<usize>>);

        #[async_trait]
        impl SkillIndex for Counting {
            async fn search(&self, _query: Query<'_>) -> Result<Vec<Skill>> {
                *self.0.lock().unwrap() += 1;
                Ok(vec![skill("one", "First")])
            }
        }

        let first = Arc::new(Mutex::new(0));
        let second = Arc::new(Mutex::new(0));
        let combined = Sources::new(vec![
            Box::new(Counting(Arc::clone(&first))),
            Box::new(Counting(Arc::clone(&second))),
        ]);
        assert!(
            combined
                .search(Query::all().limit(0))
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(*first.lock().unwrap(), 1);
        assert_eq!(*second.lock().unwrap(), 1);
    }

    #[tokio::test]
    async fn no_sources_is_an_empty_catalogue_not_an_error() {
        assert!(Sources::new(Vec::new()).list().await.unwrap().is_empty());
    }
}
