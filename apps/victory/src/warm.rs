//! `victory warm`: host pipelines made ahead of a run (`known_pipelines`), in
//! processes of their own: a compiler that crashes or hangs costs one pipeline.

use std::collections::HashSet;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use victory_hle::known_pipelines as known;

/// Default pipelines a process makes before another takes its place:
/// `VICTORY_WARM_BATCH` overrides (1..=4000, bounded by Windows' 32 KiB
/// command-line limit). Larger batches avoid repeated D3D12 init and
/// re-scanning the shader/pipeline books on high-RAM hosts.
const AT_ONCE: usize = 400;

fn batch_size() -> usize {
    std::env::var("VICTORY_WARM_BATCH")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(AT_ONCE, |n| n.clamp(1, 4000))
}
/// A pipeline that takes longer is taken for one the compiler hangs on.
const LONGEST: Duration = Duration::from_secs(180);

/// As the runs count one that takes long.
const SLOW_MS: f64 = 1000.0;
/// A book error requires both this exit code and an explicit worker report:
/// the MSVC runtime can also return 3 from a native compiler abort.
const BOOK_ERROR: i32 = 3;

fn folder() -> Result<PathBuf> {
    let cfg = victory_core::Config::load()?;
    Ok(cfg.cache_subdir("shaders")?.with_file_name("pipelines"))
}

/// Optimal shader/pipeline switches shared with `play-VIctory_sm86.ps1` and
/// `victory play`. Applied automatically when unset so `victory warm` /
/// `victory preload` produce DXIL and root signatures that match gameplay 100%
/// without requiring manual environment variables.
const OPTIMAL_PIPELINE_DEFAULTS: &[(&str, &str)] = &[
    ("VICTORY_DYNAMIC_SAMPLERS", "1"),
    ("VICTORY_EARLY_DEPTH", "1"),
    ("VICTORY_WRITE_TAG", "1"),
    ("VICTORY_VIRTUAL_BUF_SRV", "1"),
    ("VICTORY_LEAVE_OUT", "02384a60fda6f2d0,731a39171b568298"),
];

/// Applies [`OPTIMAL_PIPELINE_DEFAULTS`] for any switch not already set in the
/// current environment, before any shader translation or worker spawn begins.
pub(crate) fn apply_optimal_pipeline_defaults() {
    for &(name, value) in OPTIMAL_PIPELINE_DEFAULTS {
        if std::env::var_os(name).is_none() {
            // SAFETY: called on the main thread before worker threads/processes start.
            unsafe { std::env::set_var(name, value) };
        }
    }
}

fn log_active_pipeline_switches() {
    let flag = |name: &str, default: &str| {
        std::env::var(name).unwrap_or_else(|_| default.to_owned())
    };
    println!(
        "pipeline switches: VICTORY_DYNAMIC_SAMPLERS={} VICTORY_EARLY_DEPTH={} VICTORY_WRITE_TAG={} VICTORY_VIRTUAL_BUF_SRV={} VICTORY_FAST_FLOAT={}",
        flag("VICTORY_DYNAMIC_SAMPLERS", "1"),
        flag("VICTORY_EARLY_DEPTH", "1"),
        flag("VICTORY_WRITE_TAG", "1"),
        flag("VICTORY_VIRTUAL_BUF_SRV", "1"),
        victory_shader::emit::fast_float(),
    );
}

pub fn run(jobs: Option<usize>, limit: Option<usize>, again: bool, used: bool, these: Option<String>) -> Result<()> {
    let dir = folder()?;
    if let Some(these) = these {
        return make(&dir, &these);
    }
    apply_optimal_pipeline_defaults();
    log_active_pipeline_switches();
    let began = Instant::now();
    // (A first preload on a PC no run has written pipelines down on yet: none known.)
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let keys = known::keys(&dir);
    if !keys.is_empty() {
        known::check_shader_book(&dir).with_context(|| format!("cannot open known-shaders.bin in {}", dir.display()))?;
    }
    victory_hle::known_pipelines::use_translations(dir.with_file_name("shaders"));
    // The driver keeps what is made here by program path: made by another copy of
    // this program, a pipeline is not made for this one.
    let fingerprint = {
        let program = std::env::current_exe().map(|p| p.to_string_lossy().to_lowercase()).unwrap_or_default();
        let mut h = blake3::Hasher::new();
        h.update(known::fingerprint().as_bytes());
        h.update(program.as_bytes());
        h.finalize().to_hex()[..16].to_owned()
    };
    let done_file = dir.join("warm-done.txt");
    let bad_file = dir.join("warm-bad.txt");
    let listed = std::fs::read_to_string(&done_file).unwrap_or_default();
    let mut done: HashSet<&str> = HashSet::new();
    for line in listed.lines() {
        if let Some((of, key)) = line.split_once(' ')
            && of == fingerprint
        {
            done.insert(key);
        }
    }
    let bad = std::fs::read_to_string(&bad_file).unwrap_or_default();
    let bad: HashSet<&str> = bad.lines().filter_map(|l| l.split(' ').next()).collect();
    let early = std::fs::read_to_string(dir.join("early-pipelines.txt")).unwrap_or_default();
    let early: HashSet<&str> = early.lines().collect();
    // Those earlier runs drew with first, the others in no order (by key).
    let mut all: Vec<usize> = (0..keys.len())
        .filter(|&n| {
            let key = keys[n].as_str();
            (again || !done.contains(key)) && !bad.contains(key) && (!used || early.contains(key))
        })
        .collect();
    all.sort_by_key(|&n| (!early.contains(keys[n].as_str()), &keys[n]));
    all.truncate(limit.unwrap_or(usize::MAX));
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let jobs = jobs.unwrap_or(cores * 2 / 3).max(1);
    println!(
        "{} pipelines known, {} made before ({fingerprint}), {} bad; {} to make, {jobs} processes",
        keys.len(),
        done.len(),
        bad.len(),
        all.len()
    );
    let batch = batch_size();
    let chunks: Vec<&[usize]> = all.chunks(batch).collect();
    let next = AtomicUsize::new(0);
    let book_failed = AtomicBool::new(false);
    let state = Mutex::new((Vec::<f64>::new(), 0usize, 0usize, 0usize));
    let done_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&done_file)?);
    // (Read back by the runs: these are made beside the others, not before.)
    let slow_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(dir.join("slow-pipelines.txt"))?);
    let bad_out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&bad_file)?);
    std::thread::scope(|s| {
        for _ in 0..jobs.min(chunks.len()) {
            s.spawn(|| {
                while !book_failed.load(Ordering::Relaxed)
                    && let Some(&chunk) = chunks.get(next.fetch_add(1, Ordering::Relaxed))
                {
                    let mut rest = chunk;
                    while !rest.is_empty() && !book_failed.load(Ordering::Relaxed) {
                        let (made, ended) = child(rest, |n, ms, there| {
                            if ms >= SLOW_MS {
                                let _ = writeln!(lock(&slow_out), "\n{} {ms:.0}", keys[n]);
                            }
                            let mut state = lock(&state);
                            state.0.push(ms);
                            state.1 += usize::from(!there);
                            let count = state.0.len();
                            if count % 1000 == 0 {
                                println!("{count} of {}, {:.0} s", all.len(), began.elapsed().as_secs_f64());
                            }
                            drop(state);
                            let _ = writeln!(lock(&done_out), "{fingerprint} {}", keys[n]);
                        });
                        rest = &rest[made.min(rest.len())..];
                        match (ended, rest.split_first()) {
                            (Some(stop), Some((&n, after))) => {
                                match stop {
                                    WorkerStop::BookUnavailable => {
                                        book_failed.store(true, Ordering::Relaxed);
                                        return;
                                    }
                                    WorkerStop::UnreadableRecipe => {
                                        println!("pipeline {n} {}: missing or unreadable recipe", keys[n]);
                                        lock(&state).3 += 1;
                                    }
                                    WorkerStop::Failed(why) => {
                                        println!("pipeline {n} {}: {why}", keys[n]);
                                        let _ = writeln!(lock(&bad_out), "{} {why}", keys[n]);
                                        lock(&state).2 += 1;
                                    }
                                }
                                rest = after;
                            }
                            _ => break,
                        }
                    }
                }
            });
        }
    });
    if book_failed.load(Ordering::Relaxed) {
        anyhow::bail!("cannot open known-shaders.bin in {}", dir.display());
    }
    let (mut times, refused, crashed, unreadable) = state.into_inner().unwrap_or_else(|e| e.into_inner());
    times.sort_by(f64::total_cmp);
    let at = |q: f64| times.get((times.len() as f64 * q) as usize).copied().unwrap_or(0.0);
    println!(
        "{} made in {:.0} s ({refused} have no host pipeline, {crashed} ended their process, {unreadable} unreadable recipes); ms each: median {:.1}, p90 {:.1}, p99 {:.1}, most {:.0}, sum {:.0} s",
        times.len(),
        began.elapsed().as_secs_f64(),
        at(0.5),
        at(0.9),
        at(0.99),
        times.last().copied().unwrap_or(0.0),
        times.iter().sum::<f64>() / 1e3
    );
    Ok(())
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// `victory preload`'s last step: the pipelines a run makes while it loads
/// (the early list) and those that take a second or more, made again in this
/// process and stored in the host pipeline library the runs load at their
/// start. `run` made them in processes of their own first, so the driver has
/// them and they come quickly; those that ended a process are left out. Not
/// all the known ones: one process holding the compiler's memory for 88,000
/// pipelines is what `AT_ONCE` keeps `run` from.
pub fn into_library(jobs: Option<usize>, used_only: bool) -> Result<()> {
    let dir = folder()?;
    let cfg = victory_core::Config::load()?;
    apply_optimal_pipeline_defaults();
    log_active_pipeline_switches();
    known::use_library(cfg.cache_subdir("shaders")?);
    let keys = known::keys(&dir);
    let read = |file: &str| std::fs::read_to_string(dir.join(file)).unwrap_or_default();
    let (bad, early, slow) = (read("warm-bad.txt"), read("early-pipelines.txt"), read("slow-pipelines.txt"));
    let bad: HashSet<&str> = bad.lines().filter_map(|l| l.split(' ').next()).collect();
    let early: HashSet<&str> = early.lines().collect();
    let slow: HashSet<&str> = slow.lines().filter_map(|l| l.split(' ').next()).filter(|k| !k.is_empty()).collect();
    let mut all: Vec<usize> = (0..keys.len())
        .filter(|&n| {
            let key = keys[n].as_str();
            !bad.contains(key) && (early.contains(key) || (!used_only && slow.contains(key)))
        })
        .collect();
    all.sort_by_key(|&n| (!early.contains(keys[n].as_str()), &keys[n]));
    let threads = jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()) * 2 / 3).max(1);
    let scope = if used_only { "used only" } else { "loading and slow ones" };
    println!("into the pipeline library: {} pipelines ({scope}), {threads} threads", all.len());
    let began = Instant::now();
    let (count, made) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let saving = AtomicBool::new(false);
    std::thread::scope(|s| {
        for t in 0..threads {
            let these: Vec<usize> = all.iter().copied().skip(t).step_by(threads).collect();
            let (count, made, total, dir, saving) = (&count, &made, all.len(), &dir, &saving);
            s.spawn(move || {
                let _ = known::make(dir, &these, |_, came| {
                    let Some((_, there)) = came else { return };
                    made.fetch_add(usize::from(there), Ordering::Relaxed);
                    let n = count.fetch_add(1, Ordering::Relaxed) + 1;
                    // Checkpoint `host-pipelines.bin` every 250 pipelines so
                    // interrupting with Ctrl+C preserves progress and resumes
                    // immediately on the next invocation.
                    if n.is_multiple_of(250) && !saving.swap(true, Ordering::AcqRel) {
                        known::keep_library();
                        saving.store(false, Ordering::Release);
                    }
                    if n.is_multiple_of(500) {
                        println!("{n} of {total} in the library, {:.0} s", began.elapsed().as_secs_f64());
                    }
                });
            });
        }
    });
    known::keep_library();
    println!(
        "{} of {} in the pipeline library in {:.0} s",
        made.load(Ordering::Relaxed),
        all.len(),
        began.elapsed().as_secs_f64()
    );
    Ok(())
}

enum WorkerStop {
    BookUnavailable,
    UnreadableRecipe,
    Failed(String),
}

/// Has a process make `these`; how many it made, and how it ended if not well.
fn child(these: &[usize], mut each: impl FnMut(usize, f64, bool)) -> (usize, Option<WorkerStop>) {
    let list: Vec<String> = these.iter().map(usize::to_string).collect();
    let spawned = std::env::current_exe().and_then(|exe| {
        Command::new(exe)
            .args(["warm", "--these", &list.join(",")])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
    });
    let Ok(mut process) = spawned else { return (these.len(), None) };
    let Some(out) = process.stdout.take() else { return (these.len(), None) };
    let process = Mutex::new(process);
    let (heard, over) = (Mutex::new(Instant::now()), AtomicBool::new(false));
    let hung = AtomicBool::new(false);
    let mut made = 0;
    let mut book_error = None;
    std::thread::scope(|s| {
        s.spawn(|| {
            while !over.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(500));
                if lock(&heard).elapsed() > LONGEST {
                    hung.store(true, Ordering::Relaxed);
                    let _ = lock(&process).kill();
                    return;
                }
            }
        });
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            *lock(&heard) = Instant::now();
            let mut words = line.split(' ');
            match words.next() {
                Some("made")
                    if let (Some(n), Some(ms), Some(there)) = (words.next(), words.next(), words.next())
                        && let (Ok(n), Ok(ms)) = (n.parse(), ms.parse())
                        && these.get(made) == Some(&n) =>
                {
                    made += 1;
                    each(n, ms, there == "1");
                }
                Some("unreadable-recipe")
                    if let Some(n) = words.next().and_then(|n| n.parse::<usize>().ok())
                        && these.get(made) == Some(&n) =>
                {
                    book_error = Some(WorkerStop::UnreadableRecipe);
                }
                Some("book-unavailable") if made == 0 => book_error = Some(WorkerStop::BookUnavailable),
                _ => {}
            }
        }
        over.store(true, Ordering::Relaxed);
    });
    let status = lock(&process).wait();
    if status.as_ref().is_ok_and(|s| s.code() == Some(BOOK_ERROR))
        && let Some(error) = book_error
    {
        return (made, Some(error));
    }
    let well = status.as_ref().is_ok_and(|s| s.success());
    if well && made == these.len() {
        return (made, None);
    }
    if well {
        return (made, Some(WorkerStop::Failed("worker exited without reporting all requested pipelines".into())));
    }
    let why = if hung.load(Ordering::Relaxed) {
        format!("hung for {} s", LONGEST.as_secs())
    } else {
        status.map_or_else(|e| e.to_string(), |s| format!("{s}"))
    };
    (made, Some(WorkerStop::Failed(why)))
}

/// What such a process does.
fn make(dir: &Path, these: &str) -> Result<()> {
    let these: Vec<usize> = these.split(',').map(|n| n.parse().context("--these")).collect::<Result<_>>()?;
    let cfg = victory_core::Config::load()?;
    victory_hle::known_pipelines::use_translations(cfg.cache_subdir("shaders")?);
    let mut out = std::io::stdout();
    let mut completed = 0;
    let results = known::make(dir, &these, |n, came| {
        let told = match came {
            None => writeln!(out, "at {n}"),
            Some((ms, there)) => {
                completed += 1;
                writeln!(out, "made {n} {ms:.2} {}", u8::from(there))
            }
        };
        if told.and_then(|()| out.flush()).is_err() {
            // Whoever asked is gone.
            std::process::exit(1);
        }
    });
    // Skip normal run teardown: the title is not running, and worker
    // children can own driver threads even after the last recipe.
    if let Some(n) = these.get(completed) {
        let report = match results {
            Ok(()) => {
                eprintln!("warm: missing or unreadable pipeline recipe {n} in {}", dir.display());
                writeln!(out, "unreadable-recipe {n}")
            }
            Err(error) => {
                eprintln!("warm: cannot open known-shaders.bin for pipeline recipe {n} in {}: {error}", dir.display());
                writeln!(out, "book-unavailable")
            }
        };
        let published = report.and_then(|()| out.flush()).is_ok();
        std::process::exit(if published { BOOK_ERROR } else { 1 });
    }
    std::process::exit(0)
}
