//! Runs one script in a fresh `duckdb` CLI process, with the emeans build loaded, and splits its output by
//! markers. After hugr-lab/mssql-extension's test/ephyra/src/driver.rs.
//!
//! A section is `.print @@n` (stdout), the statement, then `SELECT error('@@n')` (stderr): rows land in the
//! section by the stdout marker, errors by the stderr marker that follows them. Setup errors land in `pre`.
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug, Default, Clone)]
pub struct Section {
    pub rows: Vec<String>,
    /// (exception_type, message)
    pub errs: Vec<(String, String)>,
}

impl Section {
    /// The section's one row as JSON; panics with the section's errors if there is none.
    pub fn row(&self) -> serde_json::Value {
        assert!(self.errs.is_empty(), "unexpected error: {:?}", self.errs);
        assert_eq!(self.rows.len(), 1, "expected one row, got {:?}", self.rows);
        serde_json::from_str(&self.rows[0]).expect("a JSON row")
    }
}

#[derive(Debug, PartialEq)]
pub enum Status {
    Exited,
    Signal(String),
    Timeout,
}

#[derive(Debug)]
pub struct Out {
    pub pre: Section,
    pub sections: Vec<Section>,
    pub status: Status,
    pub script: String,
}

pub fn env(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_string())
}

fn root() -> String {
    concat!(env!("CARGO_MANIFEST_DIR"), "/../..").to_string()
}

fn duckdb() -> String {
    env("EPH_DUCKDB", &format!("{}/build/release/duckdb", root()))
}

/// The extension under test: $EPH_EXT, else the release build.
pub fn extension() -> String {
    env("EPH_EXT", &format!("{}/build/release/extension/emeans/emeans.duckdb_extension", root()))
}

pub struct Script {
    body: String,
    sections: usize,
}

impl Default for Script {
    fn default() -> Self {
        Self::new()
    }
}

impl Script {
    pub fn new() -> Self {
        Script { body: format!(".bail off\n.mode jsonlines\nLOAD '{}';\n", extension()), sections: 0 }
    }
    /// A statement whose output is not compared (errors land in `pre` or the next section).
    pub fn stmt(&mut self, sql: &str) -> &mut Self {
        self.body += sql.trim_end().trim_end_matches(';');
        self.body += ";\n";
        self
    }
    /// A statement with its own section; returns the section's index.
    pub fn section(&mut self, sql: &str) -> usize {
        if self.sections == 0 {
            self.body += "SELECT error('@@pre');\n";
        }
        let n = self.sections;
        self.sections += 1;
        self.body += &format!(".print @@{n}\n");
        self.stmt(sql);
        self.body += &format!("SELECT error('@@{n}');\n");
        n
    }
    pub fn run(&self) -> Out {
        run(&self.body, self.sections)
    }
}

pub fn run(script: &str, nsections: usize) -> Out {
    let mut child = Command::new(duckdb())
        .arg("-unsigned")
        .env("AI_AGENT", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn duckdb");
    let mut stdin = child.stdin.take().unwrap();
    let text = script.to_string();
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(text.as_bytes());
    });
    let mut so = child.stdout.take().unwrap();
    let mut se = child.stderr.take().unwrap();
    let t_out = std::thread::spawn(move || {
        let mut s = Vec::new();
        let _ = so.read_to_end(&mut s);
        String::from_utf8_lossy(&s).into_owned()
    });
    let t_err = std::thread::spawn(move || {
        let mut s = Vec::new();
        let _ = se.read_to_end(&mut s);
        String::from_utf8_lossy(&s).into_owned()
    });
    let limit = Duration::from_secs(env("EPH_TIMEOUT_S", "60").parse().unwrap_or(60));
    let start = Instant::now();
    let status = loop {
        match child.try_wait().expect("wait") {
            Some(st) => {
                #[cfg(unix)]
                {
                    use std::os::unix::process::ExitStatusExt;
                    if let Some(sig) = st.signal() {
                        break Status::Signal(format!("signal {sig}"));
                    }
                }
                let _ = st;
                break Status::Exited;
            },
            None if start.elapsed() > limit => {
                let _ = child.kill();
                let _ = child.wait();
                break Status::Timeout;
            },
            None => std::thread::sleep(Duration::from_millis(2)),
        }
    };
    let _ = writer.join();
    let stdout = t_out.join().unwrap();
    let stderr = t_err.join().unwrap();

    let mut pre = Section::default();
    let mut sections = vec![Section::default(); nsections];
    let mut cur: Option<usize> = None;
    for line in stdout.lines() {
        if line.is_empty() {
            continue;
        }
        if let Some(n) = line.strip_prefix("@@").and_then(|n| n.parse::<usize>().ok()) {
            cur = Some(n);
            continue;
        }
        match cur {
            Some(n) if n < nsections => sections[n].rows.push(line.to_string()),
            _ => pre.rows.push(line.to_string()),
        }
    }
    let mut pending: Vec<(String, String)> = Vec::new();
    for line in stderr.lines() {
        let (ty, msg) = match serde_json::from_str::<serde_json::Value>(line) {
            Ok(v) if v.get("exception_type").is_some() => (
                v["exception_type"].as_str().unwrap_or("").to_string(),
                v["exception_message"].as_str().unwrap_or("").to_string(),
            ),
            _ if line.starts_with("duckdb agent mode") || line.trim().is_empty() => continue,
            _ => ("RAW".to_string(), line.to_string()),
        };
        if msg == "@@pre" {
            pre.errs.append(&mut pending);
            continue;
        }
        if let Some(n) = msg.strip_prefix("@@").and_then(|n| n.parse::<usize>().ok()) {
            let errs = std::mem::take(&mut pending);
            if n < nsections {
                sections[n].errs = errs;
            }
            continue;
        }
        pending.push((ty, msg));
    }
    pre.errs.extend(pending);
    Out { pre, sections, status, script: script.to_string() }
}

/// The first words of a message, without values: a stable signature.
pub fn words(msg: &str, n: usize) -> String {
    msg.split(|c: char| !c.is_ascii_alphabetic()).filter(|w| w.len() > 1).take(n).collect::<Vec<_>>().join("_").to_lowercase()
}

/// The crash oracle (P0): Some(signature) on an INTERNAL / FATAL error, a stray stderr line, a signal or a hang.
pub fn crash(out: &Out) -> Option<String> {
    match &out.status {
        Status::Signal(s) => return Some(format!("crash:{s}")),
        Status::Timeout => return Some("crash:hang".into()),
        Status::Exited => {},
    }
    for s in std::iter::once(&out.pre).chain(&out.sections) {
        for (ty, msg) in &s.errs {
            let t = ty.to_uppercase();
            if t == "INTERNAL" || t == "FATAL" || t == "RAW" {
                return Some(format!("crash:{}:{}", t.to_lowercase(), words(msg, 8)));
            }
        }
    }
    None
}

/// Writes a failure's detail to .ephyra/findings/<signature>.txt and panics with the signature alone.
pub fn fail(signature: &str, detail: &str) -> ! {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/.ephyra/findings");
    let _ = std::fs::create_dir_all(dir);
    let file = format!("{dir}/{}.txt", signature.replace(['/', ':', ' '], "_"));
    let _ = std::fs::write(&file, detail);
    ephyra::signature(signature);
    panic!("{signature} (detail in {file})");
}

/// Panics through `fail` when the run crashed.
pub fn check_crash(out: &Out) {
    if let Some(sig) = crash(out) {
        fail(&sig, &format!("{out:#?}"));
    }
}

/// Records an input the extension refused, as the property expected, in .ephyra/refusals/<kind>.txt (read
/// them: a wrongly refused valid input is a bug too).
pub fn refusal(kind: &str, input: &dyn std::fmt::Debug) {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/.ephyra/refusals");
    let _ = std::fs::create_dir_all(dir);
    use std::io::Write as _;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(format!("{dir}/{kind}.txt")) {
        let _ = writeln!(f, "{input:?}");
    }
}
