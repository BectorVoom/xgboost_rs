//! Oracle (correctness) and speed benchmark for the CubeCL histogram kernels.
//!
//! Runs on whichever backend the build resolved to — CUDA with `--features
//! cuda` (e.g. a Kaggle GPU notebook), wgpu/Vulkan with `--features vulkan`,
//! and the CubeCL CPU runtime by default. The kernel source is the same in
//! every case, which is the point of running the oracle here at all.
//!
//! Environment overrides:
//!   BENCH_ROWS      rows in the benchmark matrix   (default 1048576)
//!   BENCH_FEATURES  features                       (default 32)
//!   BENCH_BINS      bins per feature               (default 256)
//!   BENCH_ITERS     timed iterations per case      (default 20)

use std::time::Instant;

use anyhow::{Context, bail};
use cubecl::prelude::ComputeClient;

use xgboost_cubecl::gpu::ellpack::EllpackLayout;
use xgboost_cubecl::gpu::histogram::{
    HistogramBuilder, supports_atomic_add_u32, supports_native_i64_atomics,
};
use xgboost_cubecl::gpu::quantiser::{GradientQuantiser, quantise, quantise_to_device};
use xgboost_cubecl::gpu::{BACKEND, DefaultRuntime as R, GradientPair, GradientPairInt64};
use xgboost_cubecl::reference::{cpu_histogram, random_gpairs, random_matrix};

fn sync(client: &ComputeClient<R>) -> anyhow::Result<()> {
    cubecl::future::block_on(client.sync())
        .map_err(|e| anyhow::anyhow!("device sync failed: {e:?}"))
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// GPU vs CPU oracle over every kernel path; exact i64 equality required.
fn run_oracle(client: &ComputeClient<R>) -> anyhow::Result<()> {
    println!("== oracle ({BACKEND} runtime) ==");

    // Quantiser.
    let gpairs = random_gpairs(4096, 7);
    let quantiser = GradientQuantiser::new(&gpairs, gpairs.len() as u64);
    let device = quantise::<R>(client, &gpairs, &quantiser);
    let host: Vec<GradientPairInt64> = gpairs
        .iter()
        .map(|g| quantiser.to_fixed_point(*g))
        .collect();
    if device != host {
        bail!("quantiser mismatch vs host oracle");
    }
    println!("quantise                          .. ok");

    // Histogram paths. `atomics`: None = auto-detect, Some(x) = forced.
    let native = supports_native_i64_atomics(client);
    println!(
        "native i64 atomics: {}",
        if native { "supported" } else { "not supported" }
    );

    let mut cases: Vec<(&str, EllpackLayout, f32, bool, Option<bool>)> = vec![
        ("hist dense/shared", EllpackLayout::Dense, 0.0, false, None),
        (
            "hist dense/global/u32-split",
            EllpackLayout::Dense,
            0.0,
            true,
            Some(false),
        ),
        (
            "hist dense-compressed/shared",
            EllpackLayout::DenseCompressed,
            0.3,
            false,
            None,
        ),
        (
            "hist sparse/shared",
            EllpackLayout::Sparse,
            0.5,
            false,
            None,
        ),
        (
            "hist sparse/global/u32-split",
            EllpackLayout::Sparse,
            0.5,
            true,
            Some(false),
        ),
    ];
    if native {
        cases.push((
            "hist dense/global/i64-native",
            EllpackLayout::Dense,
            0.0,
            true,
            Some(true),
        ));
        cases.push((
            "hist sparse/global/i64-native",
            EllpackLayout::Sparse,
            0.5,
            true,
            Some(true),
        ));
        cases.push((
            "hist sparse/shared/i64-flush",
            EllpackLayout::Sparse,
            0.5,
            false,
            Some(true),
        ));
    }
    // Global-memory accumulation is a backend capability, not a choice: a
    // runtime with no atomics has no such path to check. Drop those cases by
    // name rather than reporting a failure. (Only the *global* ones — the
    // privatised shared path runs everywhere, sparse layout included.)
    let atomics_ok = supports_atomic_add_u32(client);
    cases.retain(|&(name, ..)| {
        let keep = atomics_ok || !name.contains("global");
        if !keep {
            println!("{name:33} .. skipped (no atomics on this backend)");
        }
        keep
    });

    for &(name, layout, sparsity, force_global, atomics) in &cases {
        let (n_rows, n_features, bins) = (4096, 8, 24);
        let matrix = random_matrix(n_rows, n_features, bins, sparsity, layout, 42);
        let gpairs = random_gpairs(n_rows, 13);
        let quantiser = GradientQuantiser::new(&gpairs, n_rows as u64);
        let quantised = quantise::<R>(client, &gpairs, &quantiser);
        let ridx: Vec<u32> = (0..n_rows as u32).step_by(3).collect();

        let mut builder = HistogramBuilder::new(client).force_global(force_global);
        if let Some(native) = atomics {
            builder = builder.native_i64_atomics(native);
        }
        let engine = builder.build(&matrix)?;
        let gpu = engine.build(&quantised, &ridx)?;
        let cpu = cpu_histogram(&matrix, &quantised, &ridx);
        if gpu != cpu {
            bail!("{name}: GPU histogram differs from CPU oracle");
        }
        println!("{name:33} .. ok");
    }

    // Subtraction trick.
    let n_rows = 4096usize;
    let matrix = random_matrix(n_rows, 4, 16, 0.0, EllpackLayout::Dense, 9);
    let gpairs = random_gpairs(n_rows, 29);
    let quantiser = GradientQuantiser::new(&gpairs, n_rows as u64);
    let quantised = quantise::<R>(client, &gpairs, &quantiser);
    let all: Vec<u32> = (0..n_rows as u32).collect();
    let (left, right): (Vec<u32>, Vec<u32>) = all.iter().partition(|r| *r % 3 == 0);
    let engine = HistogramBuilder::new(client).build(&matrix)?;
    let parent = engine.build(&quantised, &all)?;
    let built = engine.build(&quantised, &left)?;
    let sibling = engine.subtract(&parent, &built)?;
    if sibling != cpu_histogram(&matrix, &quantised, &right) {
        bail!("subtraction trick differs from CPU oracle");
    }
    println!("subtraction trick                 .. ok");

    println!("oracle: ALL PASS\n");
    Ok(())
}

fn run_bench(client: &ComputeClient<R>) -> anyhow::Result<()> {
    let n_rows = env_usize("BENCH_ROWS", 1 << 20);
    let n_features = env_usize("BENCH_FEATURES", 32);
    let bins = env_usize("BENCH_BINS", 256) as u32;
    let iters = env_usize("BENCH_ITERS", 20);

    println!("== speed ({BACKEND} runtime) ==");
    println!(
        "rows={n_rows} features={n_features} bins/feature={bins} total-bins={} iters={iters}",
        n_features as u32 * bins
    );

    let native = supports_native_i64_atomics(client);
    println!(
        "native i64 atomics: {}",
        if native { "supported" } else { "not supported" }
    );

    // `atomics`: Some(x) forces the global-accumulation mode; the shared-path
    // cases use auto-detection (mode only affects the flush there).
    let mut cases: Vec<(&str, EllpackLayout, f32, bool, Option<bool>)> = vec![
        ("dense/shared", EllpackLayout::Dense, 0.0, false, None),
        (
            "dense/global/u32",
            EllpackLayout::Dense,
            0.0,
            true,
            Some(false),
        ),
        ("sparse0.5/shared", EllpackLayout::Sparse, 0.5, false, None),
        (
            "sparse0.5/global/u32",
            EllpackLayout::Sparse,
            0.5,
            true,
            Some(false),
        ),
    ];
    if native {
        cases.insert(
            2,
            (
                "dense/global/i64",
                EllpackLayout::Dense,
                0.0,
                true,
                Some(true),
            ),
        );
        cases.push((
            "sparse0.5/global/i64",
            EllpackLayout::Sparse,
            0.5,
            true,
            Some(true),
        ));
    }

    // Same capability filter as the oracle; see there.
    let atomics_ok = supports_atomic_add_u32(client);
    cases.retain(|&(name, ..)| {
        let keep = atomics_ok || !name.contains("global");
        if !keep {
            println!("{name:22} .. skipped (no atomics on this backend)");
        }
        keep
    });

    for &(name, layout, sparsity, force_global, atomics) in &cases {
        let matrix = random_matrix(n_rows, n_features, bins, sparsity, layout, 42);
        let gpairs: Vec<GradientPair> = random_gpairs(n_rows, 13);
        let quantiser = GradientQuantiser::new(&gpairs, n_rows as u64);

        let mut builder = HistogramBuilder::new(client).force_global(force_global);
        if let Some(native) = atomics {
            builder = builder.native_i64_atomics(native);
        }
        let engine = builder.build(&matrix)?;
        let gpairs_dev = quantise_to_device::<R>(client, &gpairs, &quantiser);
        let all_rows: Vec<u32> = (0..n_rows as u32).collect();
        let rows_dev = engine.upload_rows(&all_rows);

        // Warmup (includes kernel compilation).
        for _ in 0..3 {
            engine.build_to_device(&gpairs_dev, &rows_dev);
        }
        sync(client)?;

        let start = Instant::now();
        for _ in 0..iters {
            engine.build_to_device(&gpairs_dev, &rows_dev);
        }
        sync(client)?;
        let elapsed = start.elapsed();

        let ms = elapsed.as_secs_f64() * 1e3 / iters as f64;
        // Matrix entries visited per build.
        let entries = (n_rows * n_features) as f64;
        let geps = entries / (elapsed.as_secs_f64() / iters as f64) / 1e9;
        println!("{name:22} {ms:9.3} ms/build   {geps:7.2} Gentry/s");
    }
    Ok(())
}

/// What a transfer costs on this runtime, by route: the client's slice
/// upload, its owned-buffer upload, a bare allocation, and a readback, at a
/// per-round size and a whole-matrix size. On a cloud VM the slice route
/// measured 0.35 GB/s at 100 MB — two host copies and pageable staging — so
/// the choice of route is worth knowing before reading any other number.
fn run_transfers(client: &ComputeClient<R>) -> anyhow::Result<()> {
    println!("\n== transfers ({BACKEND} runtime) ==");
    for &mb in &[4usize, 100] {
        let n = mb << 20;
        let data = vec![1u8; n];
        let time = |label: &str, f: &dyn Fn() -> cubecl::server::Handle| -> anyhow::Result<()> {
            // Twice: the second sees whatever the pools kept from the first.
            for round in 0..2 {
                let start = Instant::now();
                let h = f();
                sync(client)?;
                let ms = start.elapsed().as_secs_f64() * 1e3;
                println!(
                    "{label:28} {mb:>4} MB  round {round}  {ms:8.2} ms  {:6.2} GB/s",
                    n as f64 / ms / 1e6
                );
                drop(h);
            }
            Ok(())
        };
        time("create_from_slice", &|| client.create_from_slice(&data))?;
        time("create(owned)", &|| {
            client.create(cubecl::bytes::Bytes::from_elems(data.clone()))
        })?;
        time("upload_vec", &|| {
            xgboost_cubecl::gpu::tables::upload_vec(client, data.clone())
        })?;
        time("empty", &|| client.empty(n))?;
        let h = client.create_from_slice(&data);
        sync(client)?;
        let start = Instant::now();
        let back = client.read_one_unchecked(h);
        let ms = start.elapsed().as_secs_f64() * 1e3;
        println!(
            "{:28} {mb:>4} MB           {ms:8.2} ms  {:6.2} GB/s",
            "read_one",
            back.len() as f64 / ms / 1e6
        );
    }
    Ok(())
}

/// What a process pays before its first kernel runs: the client (context,
/// pools, kernel-cache load) and a kernel's first launch against its
/// second — the module load, which is the driver's PTX-to-SASS compilation
/// unless its own cache holds it.
fn run_startup(client: &ComputeClient<R>, client_ms: f64) -> anyhow::Result<()> {
    println!("== startup ({BACKEND} runtime) ==");
    println!("client creation            {client_ms:8.2} ms");
    let engine = HistogramBuilder::new(client).build(&random_matrix(
        64,
        4,
        16,
        0.0,
        EllpackLayout::Dense,
        1,
    ))?;
    for round in 0..2 {
        let start = Instant::now();
        let h = engine.zeroed(1024);
        sync(client)?;
        println!(
            "zero kernel launch {round}       {:8.2} ms",
            start.elapsed().as_secs_f64() * 1e3
        );
        drop(h);
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    // The bare context first, so the client's own cost stands apart from
    // the driver's: the primary context is unique per device, so the client
    // then retains the one made here.
    #[cfg(feature = "cuda")]
    {
        let start = Instant::now();
        // SAFETY: device 0 exists on a machine this runs on; retaining the
        // primary context is what the runtime does next anyway.
        unsafe {
            cudarc::driver::result::init()?;
            let dev = cudarc::driver::result::device::get(0)?;
            let ctx = cudarc::driver::result::primary_ctx::retain(dev)?;
            cudarc::driver::result::ctx::set_current(ctx)?;
        }
        println!(
            "primary context            {:8.2} ms",
            start.elapsed().as_secs_f64() * 1e3
        );
    }
    let start = Instant::now();
    let client = xgboost_cubecl::gpu::default_client(0);
    let client_ms = start.elapsed().as_secs_f64() * 1e3;
    println!("runtime: {BACKEND}\n");
    run_startup(&client, client_ms).context("startup probe failed")?;

    // `BENCH_SKIP_ORACLE` is for the diagnostic histogram shapes
    // (`hist_probe`), which are wrong by design and only have a speed.
    if env_usize("BENCH_SKIP_ORACLE", 0) == 0 {
        run_oracle(&client).context("oracle failed")?;
    }
    run_transfers(&client).context("transfer benchmark failed")?;
    run_bench(&client).context("benchmark failed")?;
    Ok(())
}
