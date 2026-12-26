use std::{collections::HashMap, path::Path, sync::Mutex, time::Duration};
use tokio_util::sync::CancellationToken;

#[derive(Default)]
pub struct Registry(Mutex<HashMap<String, (String, CancellationToken)>>);
pub struct Reservation<'a> {
    registry: &'a Registry,
    id: String,
    pub token: CancellationToken,
}
impl Registry {
    pub fn reserve(&self, id: &str, path: &Path) -> Result<Reservation<'_>, String> {
        let key = path.to_string_lossy().to_lowercase();
        let mut jobs = self.0.lock().map_err(|e| e.to_string())?;
        if jobs.contains_key(id) || jobs.values().any(|(p, _)| p == &key) {
            return Err("Destination is already in use".into());
        }
        let token = CancellationToken::new();
        jobs.insert(id.to_owned(), (key, token.clone()));
        Ok(Reservation {
            registry: self,
            id: id.to_owned(),
            token,
        })
    }
    pub fn cancel(&self, id: &str) {
        if let Some((_, token)) = self.0.lock().unwrap().get(id) {
            token.cancel()
        }
    }
    pub fn cancel_all(&self) {
        if let Ok(jobs) = self.0.lock() {
            for (_, token) in jobs.values() {
                token.cancel();
            }
        }
    }
}
impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        self.registry.0.lock().unwrap().remove(&self.id);
    }
}
pub async fn wait<T>(
    token: &CancellationToken,
    future: impl std::future::Future<Output = T>,
) -> Result<T, String> {
    tokio::select! {biased;
    _=token.cancelled()=>Err("Download cancelled".into()),
    result=tokio::time::timeout(Duration::from_secs(60),future)=>result.map_err(|_|"Download stalled for 60 seconds".into())
    }
}
pub fn check_size(bytes: u64, expected: u64) -> Result<(), String> {
    if bytes == 0 || (expected > 0 && expected != bytes) {
        return Err(format!(
            "Incomplete download: expected {expected} bytes, got {bytes}"
        ));
    }
    Ok(())
}
