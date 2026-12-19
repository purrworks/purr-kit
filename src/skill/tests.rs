#![expect(
    clippy::unwrap_used,
    reason = "a test asserts, so a panic is how it reports the failure"
)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;

use super::*;
use crate::error::Result;
use crate::search::Query;

fn skill(name: &str, directory: &str) -> Skill {
    Skill::new(
        SkillName::new(name).unwrap(),
        "Check a diff against the house rules",
        directory,
        SkillMeta::default(),
    )
    .unwrap()
}

#[test]
fn a_name_follows_the_specification() {
    assert!(SkillName::new("review").is_ok());
    assert!(SkillName::new("pdf-2-tables").is_ok());

    for invalid in [
        "",
        "-lead",
        "trail-",
        "two--hyphen",
        "Under_Score",
        "has space",
        "É",
    ] {
        assert!(SkillName::new(invalid).is_err(), "accepted {invalid:?}");
    }
    assert!(SkillName::new("a".repeat(65)).is_err());
}

#[cfg(windows)]
#[test]
fn a_drive_relative_resource_is_refused() {
    // `C:foo` is neither rooted nor a parent, and `Path::join` replaces the whole base with it — so
    // without this guard the model could name a resource outside the skill, on one platform only.
    let skill = skill("review", "C:\\srv\\skills\\review");
    for escaping in ["C:foo", "c:windows\\system32"] {
        let error = skill.resource(escaping).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("relative"), "{escaping}");
    }

    // The rule is about prefixes, not about colons: a colon inside a file name is a normal name.
    assert!(skill.resource("scripts/a:b.py").is_ok());
}

#[test]
fn a_deserialized_skill_is_checked_like_a_constructed_one() {
    // Otherwise the rules are only as strong as the way a value was built, and a catalogue read from a
    // configuration file would be exempt from the rule a directory scan enforces.
    let valid = r#"{"name":"review","description":"x","directory":"/srv/x","meta":{"license":null,"compatibility":null,"metadata":{}}}"#;
    assert!(serde_json::from_str::<Skill>(valid).is_ok());

    let relative = r#"{"name":"review","description":"x","directory":"relative/path","meta":{}}"#;
    let error = serde_json::from_str::<Skill>(relative).unwrap_err();
    assert!(error.to_string().contains("rooted"), "{error}");

    let empty = r#"{"name":"review","description":"","directory":"/srv/x","meta":{}}"#;
    let error = serde_json::from_str::<Skill>(empty).unwrap_err();
    assert!(error.to_string().contains("description"), "{error}");

    let invalid_name = r#"{"name":"Bad Name","description":"x","directory":"/srv/x","meta":{}}"#;
    assert!(serde_json::from_str::<Skill>(invalid_name).is_err());
}

#[test]
fn a_description_is_bounded_in_characters_not_bytes() {
    // The specification caps a description at 1024 characters. Measuring bytes would reject a valid
    // Chinese description at about a third of its allowance — the rule would be about the encoding
    // rather than about what a prompt carries.
    let name = SkillName::new("review").unwrap();
    let at_limit = "表".repeat(1024);
    assert!(Skill::new(name.clone(), at_limit, "/srv/review", SkillMeta::default()).is_ok());

    let over = "表".repeat(1025);
    let error = Skill::new(name, over, "/srv/review", SkillMeta::default()).unwrap_err();
    assert_eq!(error.field.as_deref(), Some("description"));
}

#[test]
fn a_description_is_required_and_bounded() {
    let name = SkillName::new("review").unwrap();
    assert!(Skill::new(name.clone(), "", "/srv/review", SkillMeta::default()).is_err());
    assert!(
        Skill::new(
            name.clone(),
            "d".repeat(1025),
            "/srv/review",
            SkillMeta::default()
        )
        .is_err()
    );
    assert!(Skill::new(name, "d".repeat(1024), "/srv/review", SkillMeta::default()).is_ok());
}

#[test]
fn a_directory_must_be_rooted() {
    // Rooted, not "absolute": `/srv/review` names no drive and is still not read against a working
    // directory, while `review` is. `is_absolute()` would have refused the first on Windows, which
    // is how this test found the difference.
    let name = SkillName::new("review").unwrap();
    let error = Skill::new(name.clone(), "one line", "review", SkillMeta::default()).unwrap_err();
    assert_eq!(error.field.as_deref(), Some("directory"));

    assert!(Skill::new(name, "one line", "/srv/review", SkillMeta::default()).is_ok());
}

#[test]
fn the_entry_point_is_the_file_the_specification_names() {
    let skill = skill("review", "/srv/skills/review");
    assert!(skill.entry().ends_with("SKILL.md"), "{}", skill.entry());
    assert!(
        skill.entry().starts_with("/srv/skills/review"),
        "{}",
        skill.entry()
    );
}

#[test]
fn a_resource_stays_inside_the_directory() {
    let skill = skill("review", "/srv/skills/review");
    let ok = skill.resource("scripts/validate.py").unwrap();
    assert!(ok.starts_with("/srv/skills/review"), "{ok}");
    assert!(ok.ends_with("validate.py"), "{ok}");

    for outside in ["/etc/passwd", "../other/SKILL.md", "scripts/../../escape"] {
        let error = skill.resource(outside).unwrap_err();
        assert_eq!(error.field.as_deref(), Some("relative"), "{outside}");
    }
}

/// A catalogue that cannot fail, which is what every in-memory one is.
struct Fixture;

#[async_trait]
impl SkillIndex for Fixture {
    async fn search(&self, query: Query<'_>) -> Result<Vec<Skill>> {
        // Written out on purpose: the crate does not define what "matching" means, so a test that
        // claims to exercise the interface writes the rule it means.
        let text = query.text.to_lowercase();
        let mut hits: Vec<Skill> = self
            .entries()
            .into_iter()
            .filter(|skill| {
                skill.name.as_str().contains(&text)
                    || skill.description.to_lowercase().contains(&text)
            })
            .collect();
        if let Some(limit) = query.limit {
            hits.truncate(limit);
        }
        Ok(hits)
    }
}

impl Fixture {
    fn entries(&self) -> Vec<Skill> {
        vec![
            skill("review", "/srv/skills/review"),
            Skill::new(
                SkillName::new("release").unwrap(),
                "Cut a version and write its notes",
                "/srv/skills/release",
                SkillMeta::default(),
            )
            .unwrap(),
        ]
    }
}

#[tokio::test]
async fn a_catalogue_answers_a_query_and_lists_everything() {
    let catalogue = Fixture.list().await.unwrap();
    assert_eq!(catalogue.len(), 2);
    assert_eq!(
        Fixture.search(Query::new("release")).await.unwrap().len(),
        1
    );
    assert_eq!(
        Fixture.search(Query::new("house rules")).await.unwrap()[0]
            .name
            .as_str(),
        "review"
    );
    assert!(
        Fixture
            .search(Query::new("nothing matches this"))
            .await
            .unwrap()
            .is_empty()
    );
    assert!(find(&catalogue, &SkillName::new("release").unwrap()).is_some());
}

#[tokio::test]
async fn an_index_that_cannot_read_says_so_instead_of_returning_nothing() {
    // The reason `load` is fallible. A source that swallowed the error would hand back an empty
    // catalogue, and an agent with no skills looks exactly like an agent whose skills failed to mount
    // — while one of those is fine and the other is broken.
    struct Unmounted;

    #[async_trait]
    impl SkillIndex for Unmounted {
        async fn search(&self, _query: Query<'_>) -> Result<Vec<Skill>> {
            Err(crate::error::Error::invalid("the skills root is not mounted").at("root"))
        }
    }

    let error = Unmounted.list().await.unwrap_err();
    assert_eq!(error.field.as_deref(), Some("root"));

    // And the empty catalogue stays representable, because it is a different fact.
    struct Empty;

    #[async_trait]
    impl SkillIndex for Empty {
        async fn search(&self, _query: Query<'_>) -> Result<Vec<Skill>> {
            Ok(Vec::new())
        }
    }

    assert!(Empty.list().await.unwrap().is_empty());
}

#[tokio::test]
async fn a_remote_index_awaits_a_delayed_answer_without_blocking_the_executor() {
    struct Remote;

    #[async_trait]
    impl SkillIndex for Remote {
        async fn search(&self, query: Query<'_>) -> Result<Vec<Skill>> {
            tokio::time::sleep(Duration::from_millis(20)).await;
            Ok(match query.text {
                "" | "review" => vec![skill("review", "/srv/skills/review")],
                _ => Vec::new(),
            })
        }
    }

    let progressed = Arc::new(AtomicBool::new(false));
    let watcher = {
        let progressed = Arc::clone(&progressed);
        tokio::spawn(async move {
            tokio::task::yield_now().await;
            progressed.store(true, Ordering::SeqCst);
        })
    };

    let hits = Remote.search(Query::new("review")).await.unwrap();
    assert!(
        progressed.load(Ordering::SeqCst),
        "another task ran while the remote index awaited its answer"
    );
    watcher.await.unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].name.as_str(), "review");

    assert_eq!(Remote.list().await.unwrap().len(), 1);
}

#[test]
fn the_optional_fields_survive_a_round_trip() {
    let skill = Skill::new(
        SkillName::new("review").unwrap(),
        "Check a diff",
        "/srv/review",
        SkillMeta {
            license: Some("Apache-2.0".to_owned()),
            compatibility: Some("Requires python3".to_owned()),
            metadata: [("version".to_owned(), "2.1".to_owned())].into(),
        },
    )
    .unwrap();
    let json = serde_json::to_string(&skill).unwrap();
    let back: Skill = serde_json::from_str(&json).unwrap();
    assert_eq!(back, skill);
    assert_eq!(back.meta.metadata["version"], "2.1");
}
