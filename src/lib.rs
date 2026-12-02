//! Rust port of XGBoost.
//!
//! # Training
//!
//! The CPU path trains every booster — `gbtree`, `dart` and `gblinear` — with
//! every tree method (`hist`, `approx`, `exact`), for every XGBoost objective
//! and every evaluation metric:
//!
//! ```no_run
//! use xgboost_cubecl::{DMatrix, api, parameters::TrainingParameters};
//!
//! let mut dtrain = DMatrix::from_dense(&[0.0, 1.0, 2.0, 3.0], 2, 2, f32::NAN)?;
//! dtrain.set_labels(&[0.5, 1.5])?;
//!
//! let params = TrainingParameters { num_boost_round: 10, ..Default::default() };
//! let (booster, history) = api::train(&params, &dtrain, &[(&dtrain, "train")])?;
//!
//! let preds = booster.predict(&dtrain);
//! let model = booster.save_model(); // XGBoost's JSON format
//! # Ok::<(), xgboost_cubecl::Error>(())
//! ```
//!
//! ## Layers
//!
//! ```text
//! api            train() / train_from() / Booster: predict, eval,
//!                importance, model IO
//!   learner      objective -> booster -> metrics for one run
//!     gbm        the booster, one boosting round, the updater pipeline,
//!                and DART dropout
//!       tree     RegTree, the split arithmetic, the hist/approx/exact
//!                updaters, refresh and prune, row and column sampling,
//!                the two constraint systems, TreeSHAP
//!       linear   the gblinear coordinate solvers and feature selectors
//!     objective  gradients, the base_score intercept, and the prediction
//!                transform, for every XGBoost objective
//!     metric     every XGBoost eval_metric
//!   context      threads, seed, and the session random engine
//!   rng          the C++ generators sampling decisions are drawn from
//!   data         DMatrix, quantile cuts, the binned feature matrix,
//!                the column-major transpose
//! ```
//!
//! ## What the fit reads
//!
//! **Tree booster** — `eta`, `gamma`, `max_depth`, `max_leaves`, `max_bin`,
//! `grow_policy`, `min_child_weight`, `lambda`, `alpha`, `max_delta_step`,
//! `subsample` with either `sampling_method`, all three `colsample_*` ratios
//! (weighted by the matrix's `feature_weights` when it carries them),
//! `num_parallel_tree`, `monotone_constraints`, `interaction_constraints` and
//! `max_cached_hist_node`.
//!
//! **Tree method** — all three, each its own algorithm rather than an alias:
//! `hist` (`grow_quantile_histmaker`), `approx` (`grow_histmaker`, which
//! re-sketches the quantiles from the current hessians every round), and
//! `exact` (`grow_colmaker,prune`, which enumerates every distinct value and
//! reads `default_direction` and `opt_dense_col`). `updater` may also name a
//! pipeline directly, including the two tree-modifying stages, `refresh`
//! (with `refresh_leaf`) and `prune`.
//!
//! **Continued training** — [`api::train_from`] takes a base model, which is
//! `xgboost.train`'s `xgb_model`. It is also what gives `process_type=update`
//! something to work on: a round then rewrites one round of the base ensemble
//! instead of growing a new one.
//!
//! **Linear booster** — `gblinear` with both solvers (`shotgun`,
//! `coord_descent`), all five `feature_selector` strategies, `top_k`,
//! `tolerance`, `max_row_perbatch`, and elastic-net `lambda`/`alpha`.
//!
//! **DART booster** — `sample_type`, `normalize_type`, `rate_drop`, `one_drop`
//! and `skip_drop`, with per-tree weights carried through prediction and model
//! IO.
//!
//! **Learning task** — every `objective` (all 21, from `reg:squarederror`
//! through `survival:aft` and the three `rank:*` losses) and every
//! `eval_metric`, including the parameterised spellings `error@t`,
//! `tweedie-nloglik@rho`, `ndcg@n-`, `map@n-`, `pre@n` and `ams@t`. Also
//! `base_score`, `boost_from_average`, `seed`, `seed_per_iteration`,
//! `scale_pos_weight`, `num_class`, `num_target` and the per-objective knobs
//! (`huber_slope`, `quantile_alpha`, `expectile_alpha`,
//! `tweedie_variance_power`, `aft_loss_distribution*`, the `lambdarank_*`
//! family).
//!
//! **General** — `device` (`cpu` and `cuda[:ordinal]`), `nthread`, `verbosity`,
//! `disable_default_eval_metric` and `validate_parameters`.
//!
//! **Prediction** — `predict_type` in all seven kinds (value, margin, leaf,
//! exact and approximate SHAP contributions and interactions),
//! `iteration_range`, `strict_shape` and `validate_features`.
//!
//! **Training loop** — `num_boost_round`, `early_stopping_rounds`,
//! `verbose_eval` and `maximize`.
//!
//! **Matrix metadata** — everything a `DMatrix` carries: `label` (single and
//! multi-target), `weight`, `base_margin`, `group`/`qid`, the two AFT label
//! bounds, `feature_types` (which is what marks a column categorical),
//! `feature_weights` and `feature_names`. Names and types are part of the
//! *model*, not just of the matrix: a fit takes both from `dtrain` and saves
//! them in the model file, names key [`Booster::get_score`] and are what
//! `validate_features` checks a prediction matrix against.
//! [`Booster::get_score`] reports all five importance types — `weight`, `gain`,
//! `total_gain`, `cover`, `total_cover`.
//!
//! ## What is rejected rather than ignored
//!
//! A parameter that selects an algorithm this crate does not have is an error
//! from [`train`], never a silent fallback: `multi_strategy =
//! multi_output_tree` (vector leaves) under any tree method but `hist`,
//! categorical feature types under `exact` or alongside a vector leaf, a `sycl`
//! device, and — in a build without the `gpu` feature — any non-CPU device at
//! all. Parameters that only steer one of those — `max_cat_to_onehot`,
//! `max_cat_threshold`, `use_rmm`, `fail_on_invalid_gpu_id` — are accepted but
//! inert, as are the ones whose stage this fit does not run
//! (`default_direction` and `opt_dense_col` outside `exact`, `refresh_leaf`
//! without `refresh`, `max_bin` under `exact`, `feature_weights` with every
//! `colsample_*` left at 1). Setting `validate_parameters` makes the fit say
//! so, naming each one.
//!
//! Two further modules stand beside them:
//!
//! * [`parameters`] — the full XGBoost training ("fit") and prediction
//!   parameter surface for both CPU and GPU: typed enums, consuming builders,
//!   validation, and XGBoost-compatible key/value + JSON config emission. Pure
//!   CPU code, no GPU toolchain required.
//! * [`gpu`] — XGBoost's `gpu_hist` rewritten with CubeCL: the quantiser,
//!   ELLPACK, histogram, split evaluator, row partitioner and the tree driver
//!   that `device=cuda` runs. Gated behind the default-on `gpu` feature; build
//!   with `--no-default-features` to skip it, as the training path above never
//!   needs it.
//!
//! # One kernel source, CPU and GPU
//!
//! The [`gpu`] kernels are runtime-generic, and "runtime" includes the host.
//! Every kernel is written once, over `R: Runtime`, and the backend is a cargo
//! feature:
//!
//! | build | runs on | needs | trains? |
//! | --- | --- | --- | --- |
//! | default (`gpu` + `cpu`) | CubeCL CPU runtime | nothing | yes |
//! | `--features metal` | wgpu with Metal Shading Language | nothing (macOS) | **no** — see below |
//! | `--features vulkan` | wgpu with SPIR-V passthrough | the Vulkan SDK | yes |
//! | `--features cuda` | CUDA | the CUDA toolkit | yes |
//!
//! The bottom row is what a real device fit wants; the top row is what makes
//! the device code *buildable and testable anywhere*. `cargo test` on a laptop
//! with no GPU toolchain at all now runs the same `gpu_hist` kernels a CUDA fit
//! runs, and `tests/gpu_training.rs` checks that a `device=cuda` fit on them
//! comes out bit-identical to the CPU fit — which is the whole point of
//! quantising the gradients before accumulating them.
//!
//! Two things about a host runtime reach into the kernels rather than staying
//! in the launcher, and [`gpu`]'s module docs give the detail: `SharedMemory` is
//! reused across cubes when cubes execute sequentially, so every kernel that
//! declares one ends with a `sync_cube`; and a "unit" is an OS thread when the
//! runtime has no SIMD planes, so [`gpu::launch`] sizes a workgroup from the
//! runtime's own properties rather than from a constant.
//!
//! What a host runtime cannot do, it refuses by name rather than mis-fitting:
//! CubeCL's CPU backend implements no atomics, so the histogram takes an
//! atomic-free accumulation path
//! ([`hist_atomic_free_kernel`](fn@gpu::histogram::hist_atomic_free_kernel))
//! and the global-memory path is an [`Error::NoGlobalHistogramPath`] instead of
//! a silent substitution.
//!
//! # Agreement with XGBoost
//!
//! Training is a port, not a re-derivation: quantile cuts, the order of
//! histogram accumulation, which child is built versus subtracted, the
//! float/double split arithmetic and the tie-breaking rule all follow
//! xgboost 3.0.5. `tests/oracle.rs`, `tests/oracle_train.rs` and
//! `tests/oracle_tree_methods.rs` assert this against committed fixtures from
//! that pinned version — cut points bit for bit, tree structure and leaf
//! assignment exactly (down to the node slots pruning retires), predictions
//! and metrics within `1e-5`, across `hist`, `approx`, `exact`, `gblinear`,
//! continued training and `process_type=update`.
//!
//! One area is deliberately **not** pinned that way: the parameters that
//! consume the random engine, `subsample` and the `colsample_*` family. Their
//! draw sequence runs through `std::shuffle` and
//! `std::uniform_int_distribution`, whose output the C++ standard is free to
//! leave to the implementation — so the reference's own answer changes with
//! the standard library it was built against, and there is no single sequence
//! to match. The samplers here are ports of the documented algorithms and are
//! reproducible from the seed; `tests/fit_parameters.rs` covers them by
//! behaviour instead.
//!
//! # Parallelism
//!
//! Training uses every core by default; set `nthread` on the parameters for a
//! single fit, or [`set_num_threads`] for the process. It is deterministic:
//! rows are cut into fixed-size blocks, blocks are dealt to a fixed number of
//! lanes, and partial results are reduced in lane order, none of which depends
//! on the thread count. Row sampling is deterministic the same way — row `i`'s
//! draw is a closed-form function of `i` and the seed. The same data and
//! parameters give a bit-identical model on one core or on many, which
//! `tests/determinism.rs` checks.

pub mod api;
pub mod context;
pub mod data;
pub mod error;
pub mod gbm;
// Inside `#[cube]` kernels, `.into()` on a literal and nested `if`s on a
// `#[comptime]` flag are what the CubeCL macro expands into device code;
// clippy sees them as plain Rust and asks for rewrites the macro cannot take.
#[cfg(feature = "gpu")]
#[allow(clippy::useless_conversion, clippy::collapsible_if)]
pub mod gpu;
pub mod learner;
pub mod linear;
pub mod metric;
pub mod model_io;
pub mod objective;
pub mod parameters;
pub mod phases;
pub mod predictor;
#[cfg(feature = "gpu")]
pub mod reference;
pub mod rng;
pub mod threading;
pub mod tree;

pub use api::{Booster, Prediction, train};
pub use context::Context;
pub use data::{DMatrix, FeatureType};
pub use error::{Error, Result};
pub use threading::{num_threads, set_num_threads};
