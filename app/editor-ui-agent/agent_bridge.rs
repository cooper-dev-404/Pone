//! P一下 内置 Control Server 自动发现文件（`control.json`）、受限沙盒 workspace 授权与随包 AI 守护进程生命周期管理。

use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use serde_json::json;

/// 持有随应用拉起的守护进程与 `control.json` 路径，在应用退出时自动清理。
pub struct AgentLifecycle {
    control_file: Option<PathBuf>,
    daemon: Option<Child>,
}

impl Drop for AgentLifecycle {
    fn drop(&mut self) {
        if let Some(child) = self.daemon.as_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(path) = &self.control_file {
            let _ = std::fs::remove_file(path);
        }
    }
}

fn state_dir() -> Option<PathBuf> {
    if let Ok(override_dir) = std::env::var("LAYERLIGHT_HOME")
        && !override_dir.trim().is_empty()
    {
        return Some(PathBuf::from(override_dir));
    }
    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    if cfg!(target_os = "macos") {
        Some(home.join("Library").join("Application Support").join("Layerlight Workbench"))
    } else {
        Some(home.join(".local").join("share").join("layerlight-workbench"))
    }
}

fn agent_workspace_dir() -> Option<PathBuf> {
    let dir = state_dir()?.join("Agent").join("workspace");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

fn daemon_log_file() -> Option<std::fs::File> {
    let path = state_dir()?.join("Agent").join("daemon.log");
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        std::fs::OpenOptions::new().create(true).append(true).mode(0o600).open(path).ok()
    }
    #[cfg(not(unix))]
    {
        std::fs::OpenOptions::new().create(true).append(true).open(path).ok()
    }
}

fn control_info_path() -> Option<PathBuf> {
    if let Ok(override_path) = std::env::var("PYIXIA_CONTROL_INFO")
        && !override_path.trim().is_empty()
    {
        return Some(PathBuf::from(override_path));
    }
    state_dir().map(|d| d.join("control.json"))
}

fn write_private_file(path: &Path, content: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    #[cfg(unix)]
    {
        use std::io::Write as _;
        use std::os::unix::fs::OpenOptionsExt as _;
        let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&tmp)?;
        f.write_all(content.as_bytes())?;
    }
    #[cfg(not(unix))]
    {
        std::fs::write(&tmp, content)?;
    }
    std::fs::rename(tmp, path)
}

/// 若未显式开启 `--control` 且用户允许智能体控制，则自动绑定本机随机空闲端口，
/// 并授予仅限 `Agent/workspace` 沙盒目录的读写权限，让内置「AI 助手」与外部 MCP 智能体都能安全实时驱动当前画布。
pub fn ensure_control_listener(
    existing: Option<(TcpListener, String, photocraft_automation::workspace::AuthorizedWorkspace)>,
    allow_agent_control: bool,
) -> (Option<(TcpListener, String, photocraft_automation::workspace::AuthorizedWorkspace)>, Option<PathBuf>) {
    if !allow_agent_control || std::env::var("PYIXIA_DISABLE_AGENT").ok().as_deref() == Some("1") {
        return (existing, None);
    }
    let ws_dir = agent_workspace_dir();
    let (listener, token, workspace) = match existing {
        Some(ctrl) => ctrl,
        None => {
            let Ok(listener) = TcpListener::bind(("127.0.0.1", 0)) else {
                return (None, None);
            };
            let Ok(token) = photocraft_automation::security::generate_token() else {
                return (None, None);
            };
            let workspace = ws_dir
                .as_deref()
                .and_then(|dir| photocraft_automation::workspace::AuthorizedWorkspace::new(Some(dir), Some(dir)).ok())
                .unwrap_or_default();
            (listener, token, workspace)
        }
    };

    let mut written: Option<PathBuf> = None;
    if let Ok(addr) = listener.local_addr()
        && let Some(path) = control_info_path()
    {
        let payload = json!({
            "pid": std::process::id(),
            "host": "127.0.0.1",
            "port": addr.port(),
            "token": token,
            "workspace_dir": ws_dir.as_ref().map(|p| p.to_string_lossy().to_string()),
            "version": "0.23.1",
        });
        if let Ok(text) = serde_json::to_string_pretty(&payload)
            && write_private_file(&path, &(text + "\n")).is_ok()
        {
            written = Some(path);
        }
    }
    (Some((listener, token, workspace)), written)
}

fn find_agent_root() -> Option<PathBuf> {
    if let Ok(override_root) = std::env::var("PYIXIA_AGENT_ROOT") {
        let p = PathBuf::from(override_root);
        if p.join("agent").join("__main__.py").is_file() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(macos_dir) = exe.parent()
    {
        // macOS Bundle: P一下.app/Contents/MacOS/photocraft -> Contents/Resources/
        if let Some(contents) = macos_dir.parent() {
            let resources = contents.join("Resources");
            if resources.join("agent").join("__main__.py").is_file() {
                return Some(resources);
            }
        }
        // 开发环境：当前工作目录
        if let Ok(cwd) = std::env::current_dir()
            && cwd.join("agent").join("__main__.py").is_file()
        {
            return Some(cwd);
        }
    }
    None
}

fn bundled_cli_path() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let candidate = exe.parent()?.join("photocraft-cli");
    candidate.is_file().then_some(candidate)
}

fn daemon_already_running(port: u16) -> bool {
    TcpStream::connect_timeout(&std::net::SocketAddr::from(([127, 0, 0, 1], port)), Duration::from_millis(120)).is_ok()
}

fn find_python3() -> PathBuf {
    if let Ok(override_py) = std::env::var("PYIXIA_PYTHON")
        && !override_py.trim().is_empty()
    {
        return PathBuf::from(override_py);
    }
    let mut candidates = vec![
        PathBuf::from("/opt/homebrew/bin/python3"),
        PathBuf::from("/usr/local/bin/python3"),
        PathBuf::from("/opt/anaconda3/bin/python3"),
        PathBuf::from("/usr/bin/python3"),
    ];
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        candidates.insert(3, home.join("anaconda3").join("bin").join("python3"));
        candidates.insert(4, home.join("miniconda3").join("bin").join("python3"));
    }
    for cand in candidates {
        if cand.is_file() {
            return cand;
        }
    }
    PathBuf::from("python3")
}

/// 若本机助手服务尚未运行且能找到随包 `agent/` 模块，则在后台自动启动并将 stderr 落盘到 `Agent/daemon.log`。
pub fn start_bundled_daemon(control_file: Option<PathBuf>) -> AgentLifecycle {
    if std::env::var("PYIXIA_DISABLE_AGENT").ok().as_deref() == Some("1") {
        return AgentLifecycle { control_file, daemon: None };
    }
    let port = std::env::var("PYIXIA_AGENT_PORT")
        .ok()
        .and_then(|s| s.parse::<u16>().ok())
        .filter(|p| *p > 0)
        .unwrap_or(18421);

    if daemon_already_running(port) {
        return AgentLifecycle { control_file, daemon: None };
    }
    let Some(agent_root) = find_agent_root() else {
        return AgentLifecycle { control_file, daemon: None };
    };

    let stderr_io = daemon_log_file().map_or_else(Stdio::null, Stdio::from);
    let mut cmd = Command::new(find_python3());
    cmd.args(["-m", "agent", "serve", "--port", &port.to_string()])
        .current_dir(&agent_root)
        .env("PYTHONPATH", &agent_root)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(stderr_io);
    if let Some(ctrl) = &control_file {
        cmd.env("PYIXIA_CONTROL_INFO", ctrl);
    }
    if let Some(cli) = bundled_cli_path() {
        cmd.env("LAYERLIGHT_CLI", cli);
    }
    let child = cmd.spawn().ok();
    AgentLifecycle { control_file, daemon: child }
}
