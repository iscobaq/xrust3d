use serde_json::{json, Value};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn xr() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_xrust3d"));
    let root = std::env::temp_dir().join(format!("xr-test-{}-empty", std::process::id()));
    cmd.arg("--root").arg(root);
    cmd
}

fn example(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples")
        .join(name)
        .join("plan.json")
}

#[test]
fn executable_starts_and_prints_help_and_version() {
    for (flag, expected) in [
        ("--version", env!("CARGO_PKG_VERSION")),
        ("--help", "produce"),
    ] {
        let out = xr().arg(flag).output().unwrap();
        assert!(out.status.success(), "{out:?}");
        assert!(
            String::from_utf8_lossy(&out.stdout).contains(expected),
            "{out:?}"
        );
    }
}

#[test]
fn validate_from_a_clean_studio_agrees_with_mcp() {
    let good = example("academia_practica");
    let missing = example("ciudad_viva");
    let cli = xr()
        .args(["validate", "demo", "--plan"])
        .arg(&good)
        .output()
        .unwrap();
    assert!(cli.status.success(), "{cli:?}");
    let log = String::from_utf8_lossy(&cli.stdout);
    assert!(
        log.contains("31 tokens") && log.contains("6 eventos"),
        "{log}"
    );
    let failed = xr()
        .args(["validate", "demo", "--plan"])
        .arg(&missing)
        .output()
        .unwrap();
    assert!(
        !failed.status.success() && String::from_utf8_lossy(&failed.stderr).contains(".glb"),
        "{failed:?}"
    );
    let mut child = xr()
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    for (id, path) in [good, missing].iter().enumerate() {
        let req = json!({"jsonrpc":"2.0", "id":id, "method":"tools/call",
            "params":{"name":"validate_episode", "arguments":{"episode":"demo", "plan":path}}});
        writeln!(stdin, "{req}").unwrap();
    }
    drop(stdin);
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{out:?}");
    let replies: Vec<Value> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(replies.len(), 2);
    let data: Value =
        serde_json::from_str(replies[0]["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(data["valid"], true);
    assert_eq!(data["words_count"], 31);
    assert_eq!(data["overlay_events"], 6);
    assert_eq!(replies[1]["result"]["isError"], true);
    assert!(replies[1]["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains(".glb"));
}

#[test]
fn bad_ranges_stop_before_gpu_startup() {
    for (cmd, flags, expected) in [
        ("render3d", &["--frames", "oops"][..], "Lista de fotogramas"),
        ("render3d", &["--frames", "10-540"][..], "fuera del plan"),
        ("produce", &["--tramo", "555", "556"][..], "Tramo inválido"),
        (
            "produce",
            &["--plano", "No_existe"][..],
            "No existe el plano",
        ),
    ] {
        let out = xr()
            .args([cmd, "demo", "--plan"])
            .arg(example("academia_practica"))
            .args(flags)
            .output()
            .unwrap();
        assert!(
            !out.status.success() && String::from_utf8_lossy(&out.stderr).contains(expected),
            "{out:?}"
        );
    }
}
