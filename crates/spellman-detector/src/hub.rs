//! Hugging Face Hub model sources: fetch through the standard HF cache
//! (`hf-hub` sync API), then load from the snapshot directory. A warmed cache
//! means the second call is a pure local load.
//!
//! The default repo ships one model at its root, in the runtime's only
//! storage format (int8 with per-column scales, ~8 MB at 2^18). Other
//! repos may still keep a model under a subdirectory (`hf:owner/repo/dir`).

use std::fmt;
use std::path::PathBuf;

/// Default Hub repo: the int8-col model at the root.
pub const DEFAULT_HUB_REPO: &str = "vpermilp/spellman";

#[derive(Debug)]
pub enum HubError {
    Api {
        source: Box<hf_hub::api::sync::ApiError>,
    },
    BadRef {
        spec: String,
    },
    NoParent,
}

impl fmt::Display for HubError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HubError::Api { source } => write!(f, "hugging face hub: {source}"),
            HubError::BadRef { spec } => {
                write!(
                    f,
                    "bad hub ref {spec:?} (expected hf:<owner>/<repo>[/variant])"
                )
            }
            HubError::NoParent => write!(f, "hub snapshot path has no parent directory"),
        }
    }
}

impl std::error::Error for HubError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            HubError::Api { source } => Some(source.as_ref()),
            _ => None,
        }
    }
}

impl From<hf_hub::api::sync::ApiError> for HubError {
    fn from(source: hf_hub::api::sync::ApiError) -> Self {
        HubError::Api {
            source: Box::new(source),
        }
    }
}

/// Parse `hf:<owner>/<repo>[/variant]` into `(repo id, variant)`;
/// `None` when the string is not a hub ref (i.e. a local path).
pub fn parse_hub_ref(spec: &str) -> Option<(String, Option<String>)> {
    let rest = spec.strip_prefix("hf:")?;
    let mut parts = rest.split('/');
    let owner = parts.next()?;
    let name = parts.next()?;
    let variant = parts.next();
    if owner.is_empty() || name.is_empty() || parts.next().is_some() || variant == Some("") {
        return None;
    }
    Some((format!("{owner}/{name}"), variant.map(str::to_string)))
}

/// Download (or replay from cache) `model.json` + `model.safetensors`
/// from `repo_id`, optionally under a `variant` subdirectory, and return
/// the snapshot directory — a drop-in for the local model directories
/// the loaders take.
pub fn download_model(repo_id: &str, variant: Option<&str>) -> Result<PathBuf, HubError> {
    let api = hf_hub::api::sync::Api::new()?;
    let repo = api.repo(hf_hub::Repo::with_revision(
        repo_id.to_string(),
        hf_hub::RepoType::Model,
        "main".into(),
    ));
    let prefix = variant.map(|v| format!("{v}/")).unwrap_or_default();
    repo.get(&format!("{prefix}model.json"))?;
    let weights = repo.get(&format!("{prefix}model.safetensors"))?;
    Ok(weights.parent().ok_or(HubError::NoParent)?.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hub_refs() {
        assert_eq!(parse_hub_ref("model"), None);
        assert_eq!(parse_hub_ref("/opt/models/x"), None);
        assert_eq!(
            parse_hub_ref("hf:vpermilp/spellman"),
            Some(("vpermilp/spellman".into(), None))
        );
        assert_eq!(
            parse_hub_ref("hf:vpermilp/spellman/int8-col"),
            Some(("vpermilp/spellman".into(), Some("int8-col".into())))
        );
        assert_eq!(parse_hub_ref("hf:only-owner"), None);
        assert_eq!(parse_hub_ref("hf:a/b/c/d"), None);
        assert_eq!(parse_hub_ref("hf:a/b/"), None);
    }

    #[test]
    #[ignore = "hits the network / HF cache"]
    fn downloads_default_repo() {
        let dir = download_model(DEFAULT_HUB_REPO, None).unwrap();
        assert!(dir.join("model.json").is_file());
        assert!(dir.join("model.safetensors").is_file());
    }
}
