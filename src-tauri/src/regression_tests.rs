use crate::{
    chat, downloads, models, persistence,
    state::{AppSettings, AppState, ModelOverride},
};
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};
use tempfile::{tempdir, TempDir};
fn fixture() -> (TempDir, AppState) {
    let dir = tempdir().unwrap();
    let settings = AppSettings {
        models_dir: dir.path().join("library").to_string_lossy().into(),
        backends_dir: dir.path().join("bin").to_string_lossy().into(),
        extra_model_dirs: Vec::new(),
        ..Default::default()
    };
    persistence::save_json(&dir.path().join("settings.json"), &settings).unwrap();
    let state = AppState::in_dir(dir.path().to_owned());
    (dir, state)
}

#[test]
fn shared_and_root_folders_survive_deletion() {
    let (dir, state) = fixture();
    let root = dir.path().join("library");
    for folder in [&root, &root.join("shared")] {
        fs::create_dir_all(folder).unwrap();
        fs::write(folder.join("tokens.txt"), "tokens").unwrap();
        fs::write(folder.join("encoder.onnx"), "weights").unwrap();
        fs::write(folder.join("unrelated.gguf"), "precious").unwrap();
    }
    let mut count = 0;
    for model in models::scan_local_models(&state) {
        if model.format.starts_with("ONNX") {
            count += 1;
            assert!(models::delete_local_model(&state, &model.id, &model.file_path).is_err());
            assert_eq!(
                fs::read(Path::new(&model.file_path).join("unrelated.gguf")).unwrap(),
                b"precious"
            );
        }
    }
    assert_eq!(count, 2);
}
#[test]
fn stale_model_path_is_rejected() {
    let (dir, state) = fixture();
    let p = dir.path().join("library/a.gguf");
    fs::write(&p, "x").unwrap();
    assert!(models::delete_local_model(&state, "wrong", &p.to_string_lossy()).is_err());
    assert!(p.exists())
}
#[test]
fn overrides_apply_without_rescanning_and_refresh_updates_inventory() {
    let (dir, state) = fixture();
    let root = dir.path().join("library");
    fs::write(root.join("a.gguf"), "weights").unwrap();
    assert_eq!(models::scan_local_models(&state).len(), 1);
    fs::write(root.join("b.gguf"), "weights").unwrap();
    models::save_model_override(
        &state,
        ModelOverride {
            id: "a".into(),
            favorite: true,
            ..Default::default()
        },
    )
    .unwrap();
    let cached = models::scan_local_models(&state);
    assert_eq!(cached.len(), 1);
    assert!(cached[0].favorite);
    models::invalidate(&state);
    assert_eq!(models::scan_local_models(&state).len(), 2);
}
#[test]
fn corrupt_json_recovers_last_valid_backup() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("test.json");
    persistence::save_json(&path, &1).unwrap();
    persistence::save_json(&path, &2).unwrap();
    fs::write(&path, "{").unwrap();
    let mut warnings = Vec::new();
    assert_eq!(persistence::load_json::<u32>(&path, &mut warnings), 1);
    assert!(!warnings.is_empty());
}
#[test]
fn failed_backup_keeps_original_and_in_memory_settings() {
    let (dir, state) = fixture();
    let before = state.settings.lock().unwrap().listen_port;
    fs::create_dir(dir.path().join("settings.json.bak")).unwrap();
    assert!(state
        .update(&state.settings, "settings.json", |s| s.listen_port = 1)
        .is_err());
    assert_eq!(state.settings.lock().unwrap().listen_port, before);
    assert_eq!(
        persistence::load_json::<AppSettings>(&dir.path().join("settings.json"), &mut vec![])
            .listen_port,
        before
    );
}
#[test]
fn failed_activation_and_metadata_commit_restore_old_installation() {
    let dir = tempdir().unwrap();
    let dest = dir.path().join("active");
    let stage = dir.path().join("stage");
    fs::create_dir(&dest).unwrap();
    fs::write(dest.join("binary"), "old").unwrap();
    assert!(persistence::activate(&stage, &dest, || Ok(())).is_err());
    fs::create_dir(&stage).unwrap();
    fs::write(stage.join("binary"), "new").unwrap();
    assert!(persistence::activate(&stage, &dest, || Err("disk full".into())).is_err());
    assert_eq!(fs::read(dest.join("binary")).unwrap(), b"old");
    persistence::activate(&stage, &dest, || Ok(())).unwrap();
    assert_eq!(fs::read(dest.join("binary")).unwrap(), b"new");
}
#[tokio::test]
async fn stalled_download_can_be_cancelled_and_retried() {
    let jobs = downloads::Registry::default();
    let job = jobs.reserve("a", Path::new("File")).unwrap();
    assert!(jobs.reserve("b", Path::new("file")).is_err());
    assert!(jobs.reserve("a", Path::new("other")).is_err());
    let wait = downloads::wait(&job.token, std::future::pending::<()>());
    let cancel = async {
        tokio::task::yield_now().await;
        jobs.cancel("a")
    };
    let (result, _) = tokio::join!(tokio::time::timeout(Duration::from_secs(1), wait), cancel);
    assert_eq!(result.unwrap().unwrap_err(), "Download cancelled");
    drop(job);
    assert!(jobs.reserve("a", Path::new("File")).is_ok());
    assert!(downloads::check_size(3, 5).is_err());
    assert!(downloads::check_size(0, 0).is_err());
    assert!(downloads::check_size(5, 5).is_ok());
}
fn conversation(id: String) -> chat::ChatConversation {
    chat::ChatConversation {
        id,
        title: "test".into(),
        params: Default::default(),
        model_id: None,
        messages: vec![],
        created_at: "1".into(),
        updated_at: "2".into(),
    }
}
#[test]
fn conversation_summaries_follow_save_and_delete() {
    let (_dir, state) = fixture();
    let mut c = conversation("chat".into());
    chat::save_conversation(&state, &c).unwrap();
    assert_eq!(chat::list_conversations(&state).unwrap()[0].title, "test");
    c.title = "edit".into();
    chat::save_conversation(&state, &c).unwrap();
    assert_eq!(chat::list_conversations(&state).unwrap()[0].title, "edit");
    chat::delete_conversation(&state, &c.id).unwrap();
    assert!(chat::list_conversations(&state).unwrap().is_empty());
}
#[test]
#[ignore = "Synthetic library and history timing, run with --ignored --nocapture"]
fn library_and_history_timing() {
    let (dir, state) = fixture();
    let root = dir.path().join("library");
    let chats = dir.path().join("chats");
    fs::create_dir_all(&chats).unwrap();
    for i in 0..1000 {
        fs::write(root.join(format!("model-{i}-Q4_K_M.gguf")), []).unwrap();
    }
    for i in 0..250 {
        let mut c = conversation(i.to_string());
        c.messages.push(serde_json::from_value(serde_json::json!({"id":"msg","role":"user","createdAt":"1","content":"a".repeat(128*1024)})).unwrap());
        fs::write(
            chats.join(format!("{i}.json")),
            serde_json::to_vec(&c).unwrap(),
        )
        .unwrap();
    }
    for label in ["cold", "warm", "warm"] {
        let start = Instant::now();
        assert_eq!(models::scan_local_models(&state).len(), 1000);
        let scan = start.elapsed();
        let start = Instant::now();
        assert_eq!(chat::list_conversations(&state).unwrap().len(), 250);
        println!(
            "{label}: 1000 models {scan:?}, 250 chats {:?}",
            start.elapsed()
        );
    }
}

#[tokio::test]
#[ignore = "Live hardware timing"]
async fn telemetry_timing() {
    let (_dir, state) = fixture();
    let start = Instant::now();
    let native = crate::nvidia::snapshot(true);
    println!(
        "NVML devices {:?}, init {:?}",
        native.as_ref().map(|(g, _)| g.len()),
        start.elapsed()
    );
    let start = Instant::now();
    let (a, b) = tokio::join!(
        crate::monitor::collect_system_snapshot(&state),
        crate::monitor::collect_system_snapshot(&state)
    );
    let first = a.unwrap();
    let second = b.unwrap();
    assert_eq!(first.ram_used_bytes, second.ram_used_bytes);
    println!(
        "Concurrent snapshots {:?}, GPU count {}",
        start.elapsed(),
        first.gpus.len()
    );
    let start = Instant::now();
    for _ in 0..10 {
        let _ = crate::nvidia::snapshot(true);
    }
    println!("10 warm NVML samples {:?}", start.elapsed());
}
#[tokio::test]
async fn concurrent_start_requests_share_one_launch() {
    let (_dir, state) = fixture();
    let started = std::sync::atomic::AtomicBool::new(false);
    let attempt = || {
        crate::llama_swap::serialized_start(
            &state,
            || async {
                if started.load(std::sync::atomic::Ordering::Acquire) {
                    Some(0)
                } else {
                    None
                }
            },
            || async {
                tokio::task::yield_now().await;
                started.store(true, std::sync::atomic::Ordering::Release);
                Ok(1)
            },
        )
    };
    let (a, b) = tokio::join!(attempt(), attempt());
    assert_eq!(a.unwrap() + b.unwrap(), 1);
}

#[test]
fn legacy_settings_json_defaults_updater_fields() {
    let legacy = r#"{
        "modelsDir": "C:\\models",
        "extraModelDirs": [],
        "backendsDir": "C:\\backends",
        "llamaSwapPath": "",
        "listenHost": "127.0.0.1",
        "listenPort": 8080,
        "defaultTtlSecs": 300,
        "autoStartRouter": false,
        "hfToken": "",
        "showTechnicalDetails": false
    }"#;
    let parsed: AppSettings = serde_json::from_str(legacy).unwrap();
    assert!(parsed.auto_check_updates);
    assert_eq!(parsed.skipped_update_version, None);
}

#[test]
fn updater_release_tag_url_and_error_formatting() {
    assert_eq!(crate::updater::format_release_tag("0.2.0"), "v0.2.0");
    assert_eq!(crate::updater::format_release_tag("v0.2.0"), "v0.2.0");
    assert_eq!(
        crate::updater::default_release_url("0.2.0"),
        "https://github.com/Zinkenite/tonic/releases/tag/v0.2.0"
    );
    assert!(crate::updater::humanize_updater_error("invalid pubkey")
        .contains("Auto-update signing key is not configured"));
    assert!(crate::updater::humanize_updater_error("HTTP 404 Not Found").contains("latest.json"));
}

#[test]
fn cancel_all_cancels_every_active_download() {
    let dir = tempdir().unwrap();
    let jobs = downloads::Registry::default();
    let a = jobs.reserve("a", &dir.path().join("a.bin")).unwrap();
    let b = jobs.reserve("b", &dir.path().join("b.bin")).unwrap();
    assert!(!a.token.is_cancelled());
    assert!(!b.token.is_cancelled());
    jobs.cancel_all();
    assert!(a.token.is_cancelled());
    assert!(b.token.is_cancelled());
}
#[test]
fn legacy_lifecycle_and_saved_parallelism() {
    let mut value = serde_json::to_value(AppSettings::default()).unwrap();
    value.as_object_mut().unwrap().remove("sessionOnly");
    value.as_object_mut().unwrap().remove("preferredVariants");
    value["startRouterOnWindowsStartup"] = true.into();
    let restored: AppSettings = serde_json::from_value(value).unwrap();
    assert!(restored.start_router_on_windows_startup && !restored.session_only);
    let (dir, state) = fixture();
    fs::write(dir.path().join("library/test.gguf"), []).unwrap();
    let binary = dir.path().join("bin/llama-server.exe");
    fs::write(&binary, []).unwrap();
    let record = crate::state::InstalledBackendRecord {
        backend_id: "llama.cpp".into(),
        variant_id: "cpu".into(),
        version: "test".into(),
        install_dir: binary.parent().unwrap().display().to_string(),
        executable_path: binary.display().to_string(),
        installed_at: chrono::Utc::now(),
    };
    state
        .installed_backends
        .lock()
        .unwrap()
        .insert(crate::backends::variant_key("llama.cpp", "cpu"), record);
    models::save_model_override(
        &state,
        ModelOverride {
            id: "test".into(),
            parallel_slots: Some(2),
            ctx_size: Some(8192),
            ..Default::default()
        },
    )
    .unwrap();
    let yaml = crate::llama_swap::build_config_yaml(&state).unwrap();
    assert!(yaml.contains("--parallel 2"));
    assert!(yaml.contains("-c 8192"));
    assert!(
        !crate::llama_swap::write_config_yaml_if_changed(&state)
            .unwrap()
            .1
    );
    assert!(crate::backends::find_installed_backend_binary_and_variant(
        &state,
        "llama.cpp",
        Some("missing")
    )
    .is_none());
}
#[tokio::test]
#[ignore = "Requires TONIC_TEST_ROUTER pointing at an installed llama-swap"]
async fn isolated_router_lifetime() {
    let (dir, state) = fixture();
    let addr = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let yaml = dir.path().join("test.yaml");
    fs::write(&yaml, "models:\n  smoke:\n    cmd: unused --port ${PORT}\n").unwrap();
    let child = crate::llama_swap::spawn_router(
        &std::env::var("TONIC_TEST_ROUTER").unwrap(),
        &yaml,
        &addr.to_string(),
    )
    .unwrap();
    *state.router_child.lock().await = Some(child);
    let url = format!("http://{addr}/running");
    let probe = || {
        state
            .http_client
            .get(&url)
            .timeout(Duration::from_secs(1))
            .send()
    };
    for _ in 0..50 {
        if probe().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    crate::llama_swap::stop_session_router(&state).await;
    let survived = probe().await.is_ok_and(|r| r.status().is_success());
    state.settings.lock().unwrap().session_only = true;
    crate::llama_swap::stop_session_router(&state).await;
    assert!(survived);
    assert!(state.router_child.lock().await.is_none());
    assert!(probe().await.is_err());
}
