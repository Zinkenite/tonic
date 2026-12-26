use std::{
    fs,
    path::{Path, PathBuf},
    sync::OnceLock,
};

const SHERPA: &[u8] = include_bytes!(env!("TONIC_SHERPA_BIN"));

pub fn sherpa() -> Result<PathBuf, String> {
    static INSTALLED: OnceLock<PathBuf> = OnceLock::new();
    if let Some(path) = INSTALLED.get().filter(|p| p.is_file()) {
        return Ok(path.clone());
    }
    let dir = dirs::data_local_dir()
        .ok_or("Cannot locate local application data")?
        .join("Tonic")
        .join("adapters");
    let path = install(&dir, SHERPA)?;
    let _ = INSTALLED.set(path.clone());
    Ok(path)
}

fn install(dir: &Path, bytes: &[u8]) -> Result<PathBuf, String> {
    let name = if cfg!(windows) {
        "tonic-sherpa.exe"
    } else {
        "tonic-sherpa"
    };
    let path = dir.join(name);
    if fs::read(&path).is_ok_and(|b| b == bytes) {
        return Ok(path);
    }
    // A loaded Windows executable can be locked until llama-swap unloads the model.
    let path = match crate::persistence::atomic_write(&path, bytes) {
        Ok(()) => path,
        Err(err) if path.is_file() => {
            use std::hash::{DefaultHasher, Hasher};
            let mut hash = DefaultHasher::new();
            hash.write(bytes);
            let alternate = dir.join(format!("{:016x}", hash.finish())).join(name);
            if !fs::read(&alternate).is_ok_and(|b| b == bytes) {
                crate::persistence::atomic_write(&alternate, bytes)
                    .map_err(|other| format!("{err}. {other}"))?;
            }
            alternate
        }
        Err(err) => return Err(err),
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn provisions_and_reuses_standalone_adapter() {
        let dir = tempfile::tempdir().unwrap();
        let path = install(dir.path(), SHERPA).unwrap();
        let modified = path.metadata().unwrap().modified().unwrap();
        let again = install(dir.path(), SHERPA).unwrap();
        assert_eq!(again.metadata().unwrap().modified().unwrap(), modified);
        let output = std::process::Command::new(path)
            .arg("--version")
            .output()
            .unwrap();
        assert!(output.status.success());
        assert!(output.stdout.starts_with(b"tonic-sherpa "));
    }
}
