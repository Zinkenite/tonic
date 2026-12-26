use serde::{de::DeserializeOwned, Serialize};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

pub fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let save = || -> std::io::Result<()> {
        let parent = path.parent().unwrap_or(Path::new("."));
        fs::create_dir_all(parent)?;
        let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
        tmp.write_all(bytes)?;
        tmp.as_file().sync_all()?;
        tmp.persist(path)?;
        Ok(())
    };
    save().map_err(|e| format!("Cannot save {}: {e}", path.display()))
}
fn backup(path: &Path) -> PathBuf {
    path.with_extension("json.bak")
}
pub fn save_json<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    let bytes = serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?;
    if path.try_exists().map_err(|e| e.to_string())? {
        let old = fs::read(path).map_err(|e| e.to_string())?;
        if old == bytes {
            return Ok(());
        }
        atomic_write(&backup(path), &old)?;
    }
    atomic_write(path, &bytes)
}
pub fn load_json<T: DeserializeOwned + Default>(path: &Path, warnings: &mut Vec<String>) -> T {
    let read = |p: &Path| -> Result<T, String> {
        serde_json::from_slice(&fs::read(p).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
    };
    if !path.exists() && !backup(path).exists() {
        return T::default();
    }
    match read(path) {
        Ok(v) => v,
        Err(e) => {
            let copy = path.with_extension(format!("invalid-{}", uuid::Uuid::new_v4()));
            if path.exists() {
                if let Err(err) = fs::rename(path, &copy) {
                    warnings.push(format!("Failed to preserve {}: {err}", path.display()));
                }
            }
            let recovered = read(&backup(path)).ok();
            warnings.push(format!(
                "Could not load {} ({e}). Using {}.",
                path.display(),
                if recovered.is_some() {
                    "backup"
                } else {
                    "defaults"
                }
            ));
            recovered.unwrap_or_default()
        }
    }
}

// Keep the previous directory until both activation and metadata persistence succeed.
pub fn activate(
    stage: &Path,
    dest: &Path,
    commit: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    let prior = dest.with_file_name(format!(".tonic-previous-{}", uuid::Uuid::new_v4()));
    let exists = dest.try_exists().map_err(|e| e.to_string())?;
    if exists {
        fs::rename(dest, &prior).map_err(|e| format!("Cannot move {}: {e}", dest.display()))?;
    }
    let result = fs::rename(stage, dest)
        .map_err(|e| e.to_string())
        .and_then(|_| {
            commit().inspect_err(|_| {
                let _ = fs::rename(dest, stage);
            })
        });
    if let Err(e) = result {
        if exists {
            fs::rename(&prior, dest)
                .map_err(|err| format!("{e}. Restore {} manually: {err}", prior.display()))?;
        }
        return Err(e);
    }
    if exists {
        if let Err(e) = fs::remove_dir_all(&prior) {
            eprintln!("Previous version retained at {}: {e}", prior.display());
        }
    }
    Ok(())
}
