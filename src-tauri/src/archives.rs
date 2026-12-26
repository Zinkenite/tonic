use std::{
    fs,
    io::{Read, Write},
    path::Path,
};
use tokio_util::sync::CancellationToken;
struct ProgressReader<R, F> {
    inner: R,
    bytes_read: u64,
    last_emit: std::time::Instant,
    on_progress: F,
}

impl<R: Read, F: FnMut(u64)> ProgressReader<R, F> {
    fn new(inner: R, on_progress: F) -> Self {
        Self {
            inner,
            bytes_read: 0,
            last_emit: std::time::Instant::now(),
            on_progress,
        }
    }
}

impl<R: Read, F: FnMut(u64)> Read for ProgressReader<R, F> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            self.bytes_read += n as u64;
            if self.last_emit.elapsed().as_millis() >= 100 {
                self.last_emit = std::time::Instant::now();
                (self.on_progress)(self.bytes_read);
            }
        }
        Ok(n)
    }
}

pub(crate) const WINDOWS_ERROR_VIRUS_INFECTED: i32 = 225;

pub(crate) fn format_fs_io_error(context: &str, path: &Path, err: &std::io::Error) -> String {
    if err.raw_os_error() == Some(WINDOWS_ERROR_VIRUS_INFECTED) {
        let target_dir = path
            .parent()
            .map(|p| {
                if p.file_name().and_then(|n| n.to_str()) == Some(".tmp") {
                    p.parent().unwrap_or(p)
                } else {
                    p
                }
            })
            .unwrap_or(path);
        return format!(
            "{}: blocked by Windows Security / antivirus (os error 225). Unsigned upstream release binaries can trigger false positives — check Windows Security -> Protection history or add an exclusion for {}.",
            context,
            target_dir.display()
        );
    }
    format!("{}: {}", context, err)
}

fn unpack_tar(reader: impl Read, dest: &Path, token: &CancellationToken) -> Result<(), String> {
    let mut archive = tar::Archive::new(reader);
    for entry in archive.entries().map_err(|e| e.to_string())? {
        if token.is_cancelled() {
            return Err("Download cancelled".into());
        }
        let mut entry = entry.map_err(|e| e.to_string())?;
        let kind = entry.header().entry_type();
        if !(kind.is_dir() || kind.is_file()) {
            return Err("Unsupported archive link or special file".into());
        }
        if !entry
            .unpack_in(dest)
            .map_err(|e| format_fs_io_error("Failed to extract archive", dest, &e))?
        {
            return Err("Invalid archive path".into());
        }
    }
    Ok(())
}
pub(crate) fn extract_archive_with_progress<F>(
    token: &CancellationToken,
    archive_path: &Path,
    dest_dir: &Path,
    mut on_progress: F,
) -> Result<(), String>
where
    F: FnMut(u64, u64),
{
    let lower = archive_path
        .file_name()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();

    if lower.ends_with(".tar.bz2") || lower.ends_with(".tbz2") {
        let file = fs::File::open(archive_path)
            .map_err(|e| format_fs_io_error("Failed to open archive", archive_path, &e))?;
        let total_bytes = file.metadata().map(|m| m.len()).unwrap_or(0);
        on_progress(0, total_bytes);
        {
            let reader = ProgressReader::new(file, |read| {
                let clamped = if total_bytes > 0 {
                    read.min(total_bytes)
                } else {
                    read
                };
                on_progress(clamped, total_bytes);
            });
            let decoder = bzip2::read::BzDecoder::new(reader);
            unpack_tar(decoder, dest_dir, token)?;
        }
        on_progress(total_bytes, total_bytes);
        return Ok(());
    }

    if lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
        let file = fs::File::open(archive_path)
            .map_err(|e| format_fs_io_error("Failed to open archive", archive_path, &e))?;
        let total_bytes = file.metadata().map(|m| m.len()).unwrap_or(0);
        on_progress(0, total_bytes);
        {
            let reader = ProgressReader::new(file, |read| {
                let clamped = if total_bytes > 0 {
                    read.min(total_bytes)
                } else {
                    read
                };
                on_progress(clamped, total_bytes);
            });
            let decoder = flate2::read::GzDecoder::new(reader);
            unpack_tar(decoder, dest_dir, token)?;
        }
        on_progress(total_bytes, total_bytes);
        return Ok(());
    }

    extract_zip_with_progress(token, archive_path, dest_dir, on_progress)
}

fn extract_zip_with_progress<F>(
    token: &CancellationToken,
    zip_path: &Path,
    dest_dir: &Path,
    mut on_progress: F,
) -> Result<(), String>
where
    F: FnMut(u64, u64),
{
    let file = fs::File::open(zip_path)
        .map_err(|e| format_fs_io_error("Failed to open zip", zip_path, &e))?;
    let mut archive =
        zip::ZipArchive::new(file).map_err(|e| format!("Invalid zip archive: {}", e))?;

    let mut total_bytes = 0u64;
    for i in 0..archive.len() {
        if let Ok(entry) = archive.by_index(i) {
            if !entry.is_dir() {
                total_bytes = total_bytes.saturating_add(entry.size());
            }
        }
    }

    on_progress(0, total_bytes);
    let mut extracted_bytes = 0u64;
    let mut last_emit = std::time::Instant::now();
    let mut buf = [0u8; 64 * 1024];

    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| e.to_string())?;
        let Some(enclosed) = entry.enclosed_name().map(|p| p.to_path_buf()) else {
            return Err("Invalid archive path".into());
        };
        let out_path = dest_dir.join(enclosed);
        if entry.is_dir() {
            fs::create_dir_all(&out_path).map_err(|e| e.to_string())?;
        } else {
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let mut out_file = fs::File::create(&out_path)
                .map_err(|e| format_fs_io_error("Failed to extract file", &out_path, &e))?;
            loop {
                if token.is_cancelled() {
                    return Err("Download cancelled".into());
                }
                let n = entry.read(&mut buf).map_err(|e| e.to_string())?;
                if n == 0 {
                    break;
                }
                out_file.write_all(&buf[..n]).map_err(|e| {
                    format_fs_io_error("Failed to write extracted file", &out_path, &e)
                })?;
                extracted_bytes = extracted_bytes.saturating_add(n as u64);
                if last_emit.elapsed().as_millis() >= 100 {
                    last_emit = std::time::Instant::now();
                    let clamped = if total_bytes > 0 {
                        extracted_bytes.min(total_bytes)
                    } else {
                        extracted_bytes
                    };
                    on_progress(clamped, total_bytes);
                }
            }
        }
    }
    on_progress(total_bytes, total_bytes);
    Ok(())
}
