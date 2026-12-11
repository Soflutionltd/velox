//! Kernels whose rounding matches oMLX bit for bit.
//!
//! Qwen4 runs in BF16: one ULP in a norm, an activation or a projection is enough to
//! change a routed expert, then the greedy token. Every rounding site here follows the
//! reference implementation; see the notices in the `.metal` files.

use std::cell::RefCell;

use anyhow::{anyhow, ensure, Result};
use mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mlx_rs::{Array, Dtype};

use super::config::Qwen4TextConfig;

const HC: i32 = 4;
const HIDDEN: i32 = 2048;
const WIDTH: i32 = HC * HIDDEN;
const EPS: f32 = 1e-6;
/// Row ceiling of the decode kernels; longer passes use the prefill arithmetic.
pub(super) const MAX_DECODE_ROWS: i32 = 16;
/// Row ceiling of the one-launch router; longer passes compose the MLX ops.
pub(super) const MAX_ROUTER_ROWS: i32 = 8;

/// Rows from which the reference runs the recurrence with its pipelined kernel.
pub(super) const PIPELINED_MIN_ROWS: i32 = 64;

/// Rows from which the reference sums the experts in FP32.
pub(super) const SORTED_SUM_MIN_ROWS: i32 = 1024;

/// Rows from which the reference runs sparse attention with its own kernel.
pub(super) const QSA_KERNEL_MIN_ROWS: i32 = 24;

/// Rows from which the reference reads a prompt chunk through gathered sparse attention;
/// a narrower chunk runs the plain attention under a key mask.
pub(super) const QSA_GATHERED_MIN_ROWS: i32 = 16;

/// Refuse a checkpoint whose layout the fixed-size kernels would misread.
pub(super) fn check_layout(text: &Qwen4TextConfig) -> Result<()> {
    let layout = [
        ("hc_count", text.hc_count, HC as usize),
        ("hc_lowrank", text.hc_lowrank, 256),
        ("hidden_size", text.hidden_size, HIDDEN as usize),
        ("linear_num_key_heads", text.linear_num_key_heads, 16),
        ("linear_num_value_heads", text.linear_num_value_heads, 32),
        ("linear_key_head_dim", text.linear_key_head_dim, 128),
        ("linear_value_head_dim", text.linear_value_head_dim, 128),
        ("linear_conv_kernel_dim", text.linear_conv_kernel_dim, 4),
        ("num_attention_heads", text.num_attention_heads, 16),
        ("num_key_value_heads", text.num_key_value_heads, 2),
        ("head_dim", text.head_dim, 256),
        ("indexer_budget", text.indexer_budget, 2048),
        ("indexer_compress_ratio", text.indexer_compress_ratio, 4),
    ];
    for (name, found, expected) in layout {
        ensure!(
            found == expected,
            "unsupported Qwen4 layout: {name} is {found}, the Metal kernels need {expected}"
        );
    }
    ensure!(
        text.output_gate_type == "sigmoid",
        "unsupported Qwen4 output gate `{}`, the Metal kernels need `sigmoid`",
        text.output_gate_type
    );
    ensure!(
        (text.rms_norm_eps - EPS).abs() < 1e-9,
        "unsupported Qwen4 rms_norm_eps {}, the Metal kernels need {EPS}",
        text.rms_norm_eps
    );
    Ok(())
}

/// One affine-quantized weight as the kernels read it.
#[derive(Clone, Copy)]
pub(super) struct QuantRef<'a> {
    pub weight: &'a Array,
    pub scales: &'a Array,
    pub biases: &'a Array,
    pub bits: i32,
    pub group_size: i32,
}

/// Outputs of [`ExactKernels::gdn_step`].
pub(super) struct GdnStep {
    pub conv_state: Array,
    /// Recurrent state after every step, `[T, 32, 128, 128]`.
    pub states: Array,
    pub out: Array,
}

pub(super) struct ExactKernels {
    gdn_step: MetalKernel,
    gdn_prework: MetalKernel,
    gdn_gates: MetalKernel,
    gdn_pipelined: MetalKernel,
    gdn_norm_gate: MetalKernel,
    hc_norm: MetalKernel,
    hc_write_norm: MetalKernel,
    hc_tail_inject: MetalKernel,
    hc_norm_down: MetalKernel,
    hc_write_norm_down: MetalKernel,
    hc_up_mix: MetalKernel,
    router_gemv: MetalKernel,
    router_topk: MetalKernel,
    moe_combine: MetalKernel,
    moe_combine_sorted: MetalKernel,
    qsa_attention: MetalKernel,
    qsa_select_mask: MetalKernel,
    rope: MetalKernel,
    q_scale: Array,
    one: Array,
    eps: Array,
    eps_row: Array,
}

fn kernel(
    name: &str,
    inputs: &[&str],
    outputs: &[&str],
    header: &str,
    source: &str,
) -> Result<MetalKernel> {
    MetalKernel::new(
        name,
        inputs,
        outputs,
        source,
        MetalKernelOptions {
            header: header.to_owned(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )
    .map_err(|e| anyhow!("MetalKernel({name}): {e}"))
}

fn output(shape: &[i32], dtype: Dtype) -> MetalKernelOutput {
    MetalKernelOutput {
        shape: shape.to_vec(),
        dtype,
    }
}

fn template(ints: &[(&str, i32)]) -> MetalKernelApplyOptions {
    let mut template_args = vec![("T".to_owned(), TemplateArg::Dtype(Dtype::Bfloat16))];
    template_args.extend(
        ints.iter()
            .map(|&(name, value)| (name.to_owned(), TemplateArg::Int(value))),
    );
    MetalKernelApplyOptions {
        template_args,
        ..Default::default()
    }
}

/// Run `kernel` and return its outputs as a fixed-size array.
fn launch<const N: usize>(
    name: &str,
    kernel: &MetalKernel,
    inputs: &[&Array],
    outputs: [MetalKernelOutput; N],
    grid: (i32, i32, i32),
    thread_group: (i32, i32, i32),
    options: MetalKernelApplyOptions,
) -> Result<[Array; N]> {
    // SAFETY: every caller in this module passes the shapes and dtypes its kernel indexes.
    unsafe { kernel.apply(inputs, &outputs, grid, thread_group, options) }
        .map_err(|e| anyhow!("{name}: {e}"))?
        .try_into()
        .map_err(|_| anyhow!("{name}: unexpected output count"))
}

impl ExactKernels {
    pub(super) fn new() -> Result<Self> {
        let hc_header = include_str!("hc_header.metal");
        let gdn_header = include_str!("gdn_header.metal");
        let down = [
            "w", "eps", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b",
        ];
        let norm_down: Vec<&str> = ["x"].into_iter().chain(down).collect();
        let write_norm_down: Vec<&str> =
            ["x", "branch", "gate"].into_iter().chain(down).collect();
        Ok(Self {
            gdn_step: kernel(
                "qwen4_exact_gdn_step",
                &[
                    "proj", "conv_state", "conv_w", "q_scale", "A_log", "dt_bias", "state_in",
                    "norm_w", "eps",
                ],
                &["conv_out", "snaps", "out"],
                gdn_header,
                include_str!("gdn_step.metal"),
            )?,
            gdn_prework: kernel(
                "qwen4_exact_gdn_prework",
                &["qkv", "conv_state", "conv_w", "q_scale", "k_scale", "s_len"],
                &["q_out", "k_out", "v_out", "conv_out"],
                gdn_header,
                include_str!("gdn_prefill_prework.metal"),
            )?,
            gdn_gates: kernel(
                "qwen4_exact_gdn_gates",
                &["a", "b", "A_log", "dt_bias"],
                &["g", "beta"],
                gdn_header,
                include_str!("gdn_prefill_gates.metal"),
            )?,
            gdn_pipelined: kernel(
                "qwen4_exact_gdn_pipelined",
                &["q", "k", "v", "g", "beta", "state_in", "T"],
                &["y", "state_out"],
                "",
                include_str!("gdn_prefill_pipelined.metal"),
            )?,
            gdn_norm_gate: kernel(
                "qwen4_exact_gdn_norm_gate",
                &["y", "z", "norm_w", "eps"],
                &["out"],
                "",
                include_str!("gdn_prefill_norm_gate.metal"),
            )?,
            hc_norm: kernel(
                "qwen4_exact_hc_norm",
                &["x", "w", "eps"],
                &["xn"],
                "",
                include_str!("hc_norm.metal"),
            )?,
            hc_write_norm: kernel(
                "qwen4_exact_hc_write_norm",
                &["x", "branch", "gate", "w", "eps"],
                &["y_out", "xn"],
                "",
                include_str!("hc_write_norm.metal"),
            )?,
            hc_tail_inject: kernel(
                "qwen4_exact_hc_tail_inject",
                &["up", "xn", "inject_w", "inject_s", "inject_b"],
                &["mixed", "inj"],
                hc_header,
                include_str!("hc_tail_inject.metal"),
            )?,
            hc_norm_down: kernel(
                "qwen4_exact_hc_norm_down",
                &norm_down,
                &["xn", "parts"],
                hc_header,
                include_str!("hc_norm_down.metal"),
            )?,
            hc_write_norm_down: kernel(
                "qwen4_exact_hc_write_norm_down",
                &write_norm_down,
                &["y_out", "xn", "parts"],
                hc_header,
                include_str!("hc_write_norm_down.metal"),
            )?,
            hc_up_mix: kernel(
                "qwen4_exact_hc_up_mix",
                &["xn", "parts", "up_w", "up_s", "up_b"],
                &["mixed", "inj"],
                hc_header,
                include_str!("hc_up_mix.metal"),
            )?,
            router_gemv: kernel(
                "qwen4_exact_router_gemv",
                &["x", "w"],
                &["y"],
                include_str!("router_header.metal"),
                include_str!("router_gemv.metal"),
            )?,
            router_topk: kernel(
                "qwen4_exact_router_topk",
                &["logits"],
                &["indices", "scores"],
                include_str!("router_header.metal"),
                include_str!("router_topk.metal"),
            )?,
            rope: kernel(
                "qwen4_exact_rope",
                &["x", "span", "inv_freq"],
                &["out"],
                "",
                include_str!("rope.metal"),
            )?,
            qsa_select_mask: kernel(
                "qwen4_exact_qsa_select_mask",
                &["head_scores", "divisor"],
                &["mask"],
                include_str!("qsa_select_header.metal"),
                include_str!("qsa_select_mask.metal"),
            )?,
            qsa_attention: kernel(
                "qwen4_exact_qsa_attention",
                &["q", "k", "v", "blocks", "q_offset"],
                &["out"],
                include_str!("qsa_header.metal"),
                include_str!("qsa_attention.metal"),
            )?,
            moe_combine_sorted: kernel(
                "qwen4_exact_moe_combine_sorted",
                &["routed", "restore", "scores", "shared", "gate"],
                &["out"],
                "",
                include_str!("moe_combine_sorted.metal"),
            )?,
            moe_combine: kernel(
                "qwen4_exact_moe_combine",
                &["routed", "scores", "shared", "gate"],
                &["out"],
                "",
                include_str!("moe_combine.metal"),
            )?,
            q_scale: Array::from_f32((128f32).sqrt().recip()).as_dtype(Dtype::Bfloat16)?,
            one: Array::from_f32(1.0).as_dtype(Dtype::Bfloat16)?,
            eps: Array::from_f32(EPS),
            eps_row: Array::from_slice(&[EPS], &[1]),
        })
    }

    /// `T <= 16` chained Gated DeltaNet steps between the input and output projections.
    /// `proj` is `[1, T, 12352]`, laid out `[qkv | z | a | b]`.
    pub(super) fn gdn_step(
        &self,
        proj: &Array,
        conv_state: &Array,
        state: &Array,
        [conv_weight, a_log, dt_bias, norm_weight]: [&Array; 4],
    ) -> Result<GdnStep> {
        let steps = proj.shape()[1];
        let [conv_state, states, out] = launch(
            "gdn_step",
            &self.gdn_step,
            &[
                proj, conv_state, conv_weight, &self.q_scale, a_log, dt_bias, state, norm_weight,
                &self.eps,
            ],
            [
                output(&[1, 3, WIDTH], Dtype::Bfloat16),
                output(&[steps, 32, 128, 128], Dtype::Float32),
                output(&[1, steps, 4096], Dtype::Bfloat16),
            ],
            (32, 16, 32),
            (32, 16, 1),
            template(&[
                ("HK", 16), ("HV", 32), ("DK", 128), ("DV", 128), ("C", WIDTH), ("S", steps),
            ]),
        )?;
        Ok(GdnStep {
            conv_state,
            states,
            out,
        })
    }

    /// Prefill conv1d, SiLU and q/k L2 norms: `(q, k, v, next_conv_state)`.
    pub(super) fn gdn_prework(
        &self,
        qkv: &Array,
        conv_state: &Array,
        conv_weight: &Array,
    ) -> Result<[Array; 4]> {
        let steps = qkv.shape()[1];
        launch(
            "gdn_prework",
            &self.gdn_prework,
            &[
                qkv, conv_state, conv_weight, &self.q_scale, &self.one,
                &Array::from_slice(&[steps], &[]),
            ],
            [
                output(&[steps, 16, 128], Dtype::Bfloat16),
                output(&[steps, 16, 128], Dtype::Bfloat16),
                output(&[steps, 32, 128], Dtype::Bfloat16),
                output(&[1, 3, WIDTH], Dtype::Bfloat16),
            ],
            (32, steps, 64),
            (32, 1, 1),
            template(&[
                ("HK", 16), ("HV", 32), ("DK", 128), ("DV", 128), ("NKEEP", 3), ("C", WIDTH),
                ("L2", 1),
            ]),
        )
    }

    /// Prefill decay and write gates `(g, beta)`, `[T, 32]` each in FP32.
    pub(super) fn gdn_gates(
        &self,
        a: &Array,
        b: &Array,
        a_log: &Array,
        dt_bias: &Array,
    ) -> Result<[Array; 2]> {
        let steps = a.shape()[1];
        let spec = || output(&[steps, 32], Dtype::Float32);
        launch(
            "gdn_gates",
            &self.gdn_gates,
            &[a, b, a_log, dt_bias],
            [spec(), spec()],
            (32, steps, 1),
            (32, 1, 1),
            template(&[("HV", 32)]),
        )
    }

    /// Recurrence of a chunk of [`PIPELINED_MIN_ROWS`] rows or more: `(y, next_state)`.
    pub(super) fn gdn_pipelined(
        &self,
        [q, k, v]: [&Array; 3],
        [g, beta]: [&Array; 2],
        state: &Array,
    ) -> Result<[Array; 2]> {
        let steps = q.shape()[0];
        launch(
            "gdn_pipelined",
            &self.gdn_pipelined,
            &[q, k, v, g, beta, state, &Array::from_slice(&[steps], &[])],
            [
                output(&[steps, 32, 128], Dtype::Bfloat16),
                output(state.shape(), Dtype::Float32),
            ],
            (128 * 8, 32, 1),
            (128, 1, 1),
            MetalKernelApplyOptions::default(),
        )
    }

    /// Prefill output norm and sigmoid gate, `[1, T, 4096]`.
    pub(super) fn gdn_norm_gate(&self, y: &Array, z: &Array, norm_weight: &Array) -> Result<Array> {
        let steps = y.shape()[0];
        let [out] = launch(
            "gdn_norm_gate",
            &self.gdn_norm_gate,
            &[y, z, norm_weight, &self.eps],
            [output(&[1, steps, 4096], Dtype::Bfloat16)],
            (32, steps, 32),
            (32, 1, 1),
            template(&[("HV", 32), ("DV", 128)]),
        )?;
        Ok(out)
    }

    /// Prefill stream norm of `[1, T, 8192]`, after the pending `(branch, gate)` write.
    /// Returns `(written_stream, normed)`.
    pub(super) fn hc_prefill_norm(
        &self,
        stream: &Array,
        write: Option<(&Array, &Array)>,
        norm_weight: &Array,
    ) -> Result<(Array, Array)> {
        let rows = stream.shape()[1];
        let spec = || output(&[1, rows, WIDTH], Dtype::Bfloat16);
        let grid = (256, HC, rows);
        match write {
            None => {
                let [normed] = launch(
                    "hc_norm",
                    &self.hc_norm,
                    &[stream, norm_weight, &self.eps_row],
                    [spec()],
                    grid,
                    (256, 1, 1),
                    template(&[("K", WIDTH), ("H", HIDDEN)]),
                )?;
                Ok((stream.clone(), normed))
            }
            Some((branch, gate)) => {
                let [written, normed] = launch(
                    "hc_write_norm",
                    &self.hc_write_norm,
                    &[stream, branch, gate, norm_weight, &self.eps_row],
                    [spec(), spec()],
                    grid,
                    (256, 1, 1),
                    template(&[("K", WIDTH), ("H", HIDDEN), ("HC", HC)]),
                )?;
                Ok((written, normed))
            }
        }
    }

    /// Prefill stream mix and injection weights: `(mixed, inj_w)`.
    pub(super) fn hc_tail_inject(
        &self,
        up: &Array,
        normed: &Array,
        inject: QuantRef,
    ) -> Result<(Array, Array)> {
        let rows = normed.shape()[1];
        let [mixed, inj] = launch(
            "hc_tail_inject",
            &self.hc_tail_inject,
            &[up, normed, inject.weight, inject.scales, inject.biases],
            [
                output(&[1, rows, HIDDEN], Dtype::Bfloat16),
                output(&[1, rows, HC], Dtype::Bfloat16),
            ],
            (256, 1, rows),
            (256, 1, 1),
            template(&[
                ("BITS_I", inject.bits), ("GS_I", inject.group_size), ("K", WIDTH),
                ("H", HIDDEN), ("HC", HC),
            ]),
        )?;
        Ok((mixed, inj))
    }

    /// The whole hyper-connection of a decode or verify pass (`T <= 16`) in two launches.
    /// Returns `(written_stream, mixed, inj_w)`; `inj_w` is `None` without `inject`.
    pub(super) fn hc_decode(
        &self,
        stream: &Array,
        write: Option<(&Array, &Array)>,
        norm_weight: &Array,
        down: QuantRef,
        up: QuantRef,
        inject: Option<QuantRef>,
    ) -> Result<(Array, Array, Option<Array>)> {
        let rows = stream.shape()[1];
        let lowrank = down.weight.shape()[0];
        let has_inject = i32::from(inject.is_some());
        let second = inject.unwrap_or(down);
        // Launch geometry only: neither value changes an output bit.
        let rows_per_simd = match rows {
            1 => 1,
            2 | 3 => 2,
            _ => 4,
        };
        let outputs_per_group = if rows > 1 { 128 } else { 32 };
        let options = template(&[
            ("BITS_D", down.bits), ("BITS_I", second.bits), ("GS_D", down.group_size),
            ("GS_I", second.group_size), ("K", WIDTH), ("H", HIDDEN), ("R", lowrank),
            ("HC", HC), ("INJ", has_inject), ("RPS", rows_per_simd),
        ]);
        let grid = (
            256,
            HC * (lowrank / (8 * rows_per_simd) + has_inject),
            rows,
        );
        let tail = [
            norm_weight, &self.eps_row, down.weight, down.scales, down.biases, second.weight,
            second.scales, second.biases,
        ];
        let stream_spec = || output(&[1, rows, WIDTH], Dtype::Bfloat16);
        let parts_spec = output(&[rows, HC, lowrank + HC], Dtype::Float32);
        let (written, normed, parts) = match write {
            None => {
                let inputs: Vec<&Array> = [stream].into_iter().chain(tail).collect();
                let [normed, parts] = launch(
                    "hc_norm_down", &self.hc_norm_down, &inputs, [stream_spec(), parts_spec],
                    grid, (256, 1, 1), options,
                )?;
                (stream.clone(), normed, parts)
            }
            Some((branch, gate)) => {
                let inputs: Vec<&Array> =
                    [stream, branch, gate].into_iter().chain(tail).collect();
                let [written, normed, parts] = launch(
                    "hc_write_norm_down", &self.hc_write_norm_down, &inputs,
                    [stream_spec(), stream_spec(), parts_spec], grid, (256, 1, 1), options,
                )?;
                (written, normed, parts)
            }
        };
        let values_per_chunk = match up.bits {
            5 => 16,
            6 => 8,
            bits => 2 * (32 / bits),
        };
        let chunks = lowrank / values_per_chunk;
        let threads = chunks * (320 / chunks);
        let [mixed, inj] = launch(
            "hc_up_mix",
            &self.hc_up_mix,
            &[&normed, &parts, up.weight, up.scales, up.biases],
            [
                output(&[1, rows, HIDDEN], Dtype::Bfloat16),
                output(&[1, rows, HC], Dtype::Bfloat16),
            ],
            (threads, WIDTH / outputs_per_group, rows),
            (threads, 1, 1),
            template(&[
                ("BITS_U", up.bits), ("GS_U", up.group_size), ("K", WIDTH), ("R", lowrank),
                ("HC", HC), ("H", HIDDEN), ("INJ", has_inject), ("NO", outputs_per_group),
                ("TGS", threads),
            ]),
        )?;
        Ok((written, mixed, inject.map(|_| inj)))
    }

    /// `x @ w.T` for a dense BF16 router weight `[256, 2048]`: each row of `[1, T, 2048]`
    /// gets the bits of a one-row gemv.
    pub(super) fn router_gemv(&self, x: &Array, weight: &Array) -> Result<Array> {
        let rows = x.shape()[1];
        let (experts, width) = (weight.shape()[0], weight.shape()[1]);
        let [logits] = launch(
            "router_gemv",
            &self.router_gemv,
            &[x, weight],
            [output(&[1, rows, experts], Dtype::Bfloat16)],
            (32, experts * rows, 1),
            (32, 4, 1),
            template(&[("K", width), ("N", experts), ("M", rows), ("NSG", 4)]),
        )?;
        Ok(logits)
    }

    /// Softmax, top-k and renormalization of `[1, T, E]` gate logits: `(indices, scores)`.
    pub(super) fn router_topk(&self, logits: &Array, top_k: i32) -> Result<(Array, Array)> {
        let (rows, experts) = (logits.shape()[1], logits.shape()[2]);
        let [indices, scores] = launch(
            "router_topk",
            &self.router_topk,
            &[logits],
            [
                output(&[1, rows, top_k], Dtype::Uint32),
                output(&[1, rows, top_k], Dtype::Bfloat16),
            ],
            (32, rows, 1),
            (32, 1, 1),
            template(&[("NE", experts), ("K", top_k)]),
        )?;
        Ok((indices, scores))
    }

    /// `(routed * scores).sum(experts) + sigmoid(gate) * shared`, each row with the bits of
    /// the one-row reduction. `routed` holds `[T, top_k, 2048]` values.
    pub(super) fn moe_combine(
        &self,
        routed: &Array,
        scores: &Array,
        shared: &Array,
        gate: &Array,
    ) -> Result<Array> {
        let (rows, top_k) = (scores.shape()[1], scores.shape()[2]);
        let [out] = launch(
            "moe_combine",
            &self.moe_combine,
            &[routed, scores, shared, gate],
            [output(&[1, rows, HIDDEN], Dtype::Bfloat16)],
            (HIDDEN, rows, 1),
            (256, 1, 1),
            template(&[("K", top_k), ("H", HIDDEN)]),
        )?;
        Ok(out)
    }

    /// [`Self::moe_combine`] for a prompt chunk of [`SORTED_SUM_MIN_ROWS`] rows or more.
    /// `routed` keeps its route-sorted rows; `restore` (U32) finds each row's experts in it.
    pub(super) fn moe_combine_sorted(
        &self,
        routed: &Array,
        restore: &Array,
        scores: &Array,
        shared: &Array,
        gate: &Array,
    ) -> Result<Array> {
        let (rows, top_k) = (scores.shape()[1], scores.shape()[2]);
        let [out] = launch(
            "moe_combine_sorted",
            &self.moe_combine_sorted,
            &[routed, restore, scores, shared, gate],
            [output(&[1, rows, HIDDEN], Dtype::Bfloat16)],
            (HIDDEN, rows, 1),
            (256, 1, 1),
            template(&[("K", top_k), ("H", HIDDEN)]),
        )?;
        Ok(out)
    }

    /// Sparse attention of `q` `[1, 16, rows, 256]` over the caches `k` and `v`
    /// `[1, 2, keys, 256]`, at positions `offset..`. `blocks` (U32, `[1, rows, 512]`) lists
    /// each row's key blocks in order; the incomplete tail is added by the kernel.
    pub(super) fn qsa_attention(
        &self,
        q: &Array,
        k: &Array,
        v: &Array,
        blocks: &Array,
        offset: i32,
    ) -> Result<Array> {
        let (heads, rows, dim) = (q.shape()[1], q.shape()[2], q.shape()[3]);
        let kv_heads = k.shape()[1];
        let options = template(&[
            ("D", dim),
            ("GQA", heads / kv_heads),
            ("TOPK", blocks.shape()[2]),
            ("SQRT_D", dim.isqrt()),
        ]);
        let [out] = launch(
            "qsa_attention",
            &self.qsa_attention,
            &[q, k, v, blocks, &Array::from_int(offset)],
            [output(&[1, heads, rows, dim], Dtype::Bfloat16)],
            (rows * 32, kv_heads * 2, 1),
            (32, 2, 1),
            options,
        )?;
        Ok(out)
    }

    /// Key mask `[1, 1, 1, keys]` of one decode row: its `top_k` best blocks of `ratio` keys
    /// plus the incomplete tail. `head_scores` (FP32, `[1, heads, 1, blocks]`) covers every
    /// complete block of the `keys` visible ones. `None` past the bank the kernel can hold.
    pub(super) fn qsa_select_mask(
        &self,
        head_scores: &Array,
        head_dim: i32,
        keys: i32,
        ratio: i32,
        top_k: i32,
    ) -> Result<Option<Array>> {
        const THREADS: i32 = 1024;
        // Above this the pipeline needs too many registers to run 1024 threads per group
        // (an M2 Max stops at 832 for 16 blocks per thread).
        const MAX_PER_THREAD: i32 = 8;
        let (heads, blocks) = (head_scores.shape()[1], head_scores.shape()[3]);
        let mut per_thread = 1;
        while per_thread * THREADS < blocks {
            per_thread *= 2;
        }
        if per_thread > MAX_PER_THREAD {
            return Ok(None);
        }
        let divisor = Array::from_slice(&[(head_dim as f32).sqrt()], &[1]);
        let options = template(&[
            ("H", heads),
            ("K", top_k),
            ("R", ratio),
            ("TAIL", keys - blocks * ratio),
            ("PER", per_thread),
        ]);
        let [mask] = launch(
            "qsa_select_mask",
            &self.qsa_select_mask,
            &[head_scores, &divisor],
            [output(&[1, 1, 1, keys], Dtype::Bool)],
            (THREADS, 1, 1),
            (THREADS, 1, 1),
            options,
        )?;
        Ok(Some(mask))
    }

    /// Rotary embedding of `[T, heads, D]` rows as `[1, heads, T, D]`. Row `t` sits at
    /// position `start + t * step`; `inv_freq` holds the frequency of each rotated pair.
    pub(super) fn rope(
        &self,
        x: &Array,
        start: i32,
        step: i32,
        inv_freq: &Array,
    ) -> Result<Array> {
        let (rows, heads, dim) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let half = inv_freq.shape()[0];
        let span = Array::from_slice(&[start, step], &[2]);
        let [out] = launch(
            "rope",
            &self.rope,
            &[x, &span, inv_freq],
            [output(&[1, heads, rows, dim], Dtype::Bfloat16)],
            (dim - half, heads, rows),
            (dim - half, heads.min(4), 1),
            template(&[("ROT", 2 * half)]),
        )?;
        Ok(out)
    }
}

/// Whether this GPU is one of the M1/M2 generation, where MLX 0.32.5 runs wide 3 to 16
/// row products on its simdgroup-matrix kernel (`use_qmv_mma`), and its first such row count.
fn mma_min_rows() -> Option<i32> {
    thread_local! {
        static MIN_ROWS: Option<i32> = {
            let brand = std::process::Command::new("/usr/sbin/sysctl")
                .args(["-n", "machdep.cpu.brand_string"])
                .output()
                .map(|out| String::from_utf8_lossy(&out.stdout).into_owned())
                .unwrap_or_default();
            let early = brand.contains("Apple M1") || brand.contains("Apple M2");
            early.then_some(if brand.contains("Ultra") { 4 } else { 3 })
        };
    }
    MIN_ROWS.with(|rows| *rows)
}

thread_local! {
    static QMV_MMA: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
}

/// `x @ w.T` as MLX 0.32.5 computes it for 3 to 16 prefill rows over a wide weight, or
/// `None` where it keeps the per-row kernels (MLX 0.32.4 gives the same bits there).
pub(super) fn wide_rows_matmul(x: &Array, w: QuantRef) -> Result<Option<Array>> {
    let k = x.shape()[x.shape().len() - 1];
    let n = w.weight.shape()[0];
    let rows = x.size() as i32 / k;
    let eligible = x.dtype() == Dtype::Bfloat16
        && rows <= 16
        && k % 128 == 0
        && n % 16 == 0
        && n >= 512
        && k >= 512
        && i64::from(n) * i64::from(k) >= 1 << 21
        && mma_min_rows().is_some_and(|min| rows >= min);
    if !eligible {
        return Ok(None);
    }
    let row_tiles = if rows > 8 { 2 } else { 1 };
    let columns = if row_tiles == 1 && n % 32 == 0 { 32 } else { 16 };
    let product = QMV_MMA.with_borrow_mut(|slot| -> Result<Array> {
        if slot.is_none() {
            *slot = Some(kernel(
                "qwen4_exact_qmv_mma",
                &["w", "scales", "biases", "x"],
                &["y"],
                include_str!("qmv_mma_header.metal"),
                include_str!("qmv_mma.metal"),
            )?);
        }
        let kernel = slot.as_ref().ok_or_else(|| anyhow!("qmv_mma kernel"))?;
        let [product] = launch(
            "qmv_mma",
            kernel,
            &[w.weight, w.scales, w.biases, &x.reshape(&[rows, k])?],
            [output(&[rows, n], Dtype::Bfloat16)],
            (32 * (n / columns), 4, 1),
            (32, 4, 1),
            template(&[
                ("group_size", w.group_size), ("bits", w.bits), ("WK", 4), ("BN", columns),
                ("TM", row_tiles),
            ]),
        )?;
        Ok(product)
    })?;
    let mut shape = x.shape().to_vec();
    if let Some(last) = shape.last_mut() {
        *last = n;
    }
    Ok(Some(product.reshape(&shape)?))
}
