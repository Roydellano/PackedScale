# MXT V0.7.2–V0.7.7 — Adaptive Numerical Representations and Format Selection

## 1. Research objective

Build upon the V0.7.1 results to develop the final generation of numerical representations before native CUDA kernel optimization.

The primary objective is to achieve model quality approaching MXFP4 at approximately 2.60–3.00 effective bits per weight.

The secondary objective is to continue investigating vector-based representations near 2.00 BPW.

The development priorities are:

1. Improve vector codebook expressiveness.
2. Optimize numerical packing and decoding.
3. Develop adaptive mixed-precision microscaling.
4. Allocate precision according to model sensitivity.
5. Establish fair comparisons against existing low-bit formats.
6. Investigate quantization-aware adaptation with globally aligned objectives.
7. Select the final formats for native CUDA development.

Do not discard previously implemented formats or overwrite historical results.

Update `plan.md` to reflect the new roadmap.

## 2. Historical experimental baseline

Use the matched V0.7.1 evaluation as the primary reference.

| Format | Archive BPW | WikiText-2 PPL | C4 PPL | MMLU |
|---|---:|---:|---:|---:|
| BF16 | 16.040 | 10.05 | 13.31 | 76.97% |
| MXFP8 | 8.301 | 10.13 | 13.40 | — |
| NVFP4 | 4.545 | 10.70 | 14.01 | — |
| MXFP4 | 4.297 | 11.28 | 14.53 | 74.12% |
| MXT2-H2-CB Frequency | 2.049 | 73.61 | 69.28 | 31.91% |
| MXI2 G40 fitted | 2.251 | 72.57 | 95.41 | — |
| MXI2 G20 learned asymmetric | 2.447 | 31.65 | 38.64 | — |
| MXQ G80 | 2.560 | 21.45 | 26.05 | — |
| MXQ G45 | 2.567 | 19.58 | 23.55 | 55.26% |
| MXQ G36 | 2.627 | 18.48 | 22.99 | 52.85% |
| MXQ G24 | 2.636 | 16.78 | 20.40 | 60.75% |
| MXQ-2.6 V0.6 | 2.651 | 19.37 | 24.94 | 56.14% |
| MX6 G40 | 2.853 | 15.65 | 19.95 | — |
| MX6 G30 | 2.934 | 15.37 | 18.82 | 59.98% |
| MX7 G80 | 3.063 | 13.93 | 17.16 | 67.43% |
| INT3 G40 | 3.254 | 12.74 | 16.10 | 68.31% |
| MX7 G20 | 3.348 | 12.26 | 15.61 | 68.75% |

Important conclusions:

- Independent five-level representations outperform the tested four-level representations at comparable storage.
- Reducing scale group size improves quality in many cases, but local reconstruction improvements do not guarantee better model perplexity.
- Base-scale precision is generally not the primary bottleneck in the tested configurations.
- Fixed asymmetric alphabets can introduce systematic reconstruction bias and catastrophic model degradation.
- Learned asymmetric alphabets substantially reduce the observed signed reconstruction bias.
- MXQ G24 improves both quality and storage compared with the previous MXQ-2.6.
- MX7 G80 offers a strong quality/storage tradeoff near 3 BPW.
- INT3 G40 offers a promising combination of quality and simple decoding.
- Previous scale-only QAT and isolated layer reconstruction experiments have generally failed to improve global model quality.
- Model-wide QAT with assignment optimization has not been adequately evaluated.
- Native GEMV performance remains unmeasured.

## 3. Development environment

- GPU: NVIDIA RTX 5060 Ti 16 GB.
- Architecture: Blackwell SM120.
- Peak memory bandwidth: 448 GB/s.
- Model: Qwen3.5-4B-Base.
- Pinned revision: `1001bb4d826a52d1f399e183466143f4da7b741b`.
- Reference execution: Python and PyTorch with BF16 activations.
- Future optimized execution: CUDA C++.

Preserve the existing archive, calibration, serialization, and evaluation infrastructure.

Maintain equivalent source checkpoint inventories and quantization coverage wherever possible.

Count all format metadata, dictionaries, scale fields, tensor padding, selector bits, indexing structures, and higher-precision tensors.

# V0.7.2 — Advanced vector codebooks

## 4. Research objective

Determine whether vector quantization can produce a substantially better maximum-compression representation near 2 BPW.

The current frequency codebook remains the best tested representation near 2 BPW, but its absolute model quality is inadequate.

Investigate improved codebook expressiveness before deciding whether to continue the 2-bit research direction.

## 5. Required vector representations

Evaluate:

- Existing five-dimensional frequency codebook.
- Five-dimensional learned integer codebooks.
- Five-dimensional learned FP16 codebooks.
- Eight-dimensional integer codebooks.
- Eight-dimensional learned FP16 codebooks.
- Structured lattice-inspired codebooks.
- Sign-symmetric codebooks.
- Additive or residual vector codebooks.
- Factorized vector codebooks.

Include the following initial configurations.

| Vector dimension | Index bits | Entries | Weight BPW |
|---|---:|---:|---:|
| 4 | 7 | 128 | 1.750 |
| 5 | 9 | 512 | 1.800 |
| 6 | 11 | 2,048 | 1.833 |
| 8 | 14 | 16,384 | 1.750 |
| 8 | 15 | 32,768 | 1.875 |

Weight BPW excludes local scales and dictionary metadata.

Investigate multiple scale group sizes and scale widths to achieve approximately 2.00–2.30 effective BPW.

Prioritize structured representations that avoid extremely large dictionary lookups.

## 6. Additive vector quantization

Investigate whether multiple small codebooks can outperform a single large codebook at the same total index width.

For example:

`Q[i] = C1[k1] + C2[k2]`

An eight-dimensional vector could use:

- Two independent 7-bit indices.
- Two independent 8-bit indices.
- Three smaller indices when justified.

Compare exhaustive search, beam search, coordinate descent, residual clustering, and activation-aware codebook fitting.

Account for additional lookup and addition costs.

Compare against relevant ideas from AQLM, VPTQ, and QuIP# without claiming equivalence or novelty without evidence.

## 7. Codebook training objectives

Evaluate:

- Ordinary reconstruction MSE.
- Activation-weighted reconstruction.
- Signed reconstruction bias.
- Per-channel mean error.
- Residual error covariance.
- Codebook utilization.
- Assignment entropy.

Include an optional bias penalty:

`L = L_reconstruction + λ × L_bias`

Investigate whether constraining systematic signed error improves model quality.

Do not assume that globally zero-mean error is sufficient. Evaluate output-channel and projection-level bias independently.

Use disjoint fitting and validation samples.

## 8. Codebook decoding feasibility

Measure dictionary sizes and estimate:

- Lookup instructions.
- Memory access patterns.
- Cache residency.
- Shared-memory requirements.
- Constant-memory behavior.
- Register pressure.
- Integer versus floating-point reconstruction.
- Packed entry decoding.

For the largest dictionaries, investigate structured or factorized representations that reduce memory requirements.

Small CUDA decoding microbenchmarks are permitted.

Do not interpret CPU digit extraction throughput as GPU inference throughput.

## 9. V0.7.2 decision gate

Advance only candidates that offer a meaningful improvement over the existing frequency codebook.

Research targets near 2.00–2.15 effective BPW:

- WikiText-2 PPL ≤50.
- C4 PPL ≤55.
- MMLU ≥40%.

Strong result:

- WikiText-2 PPL ≤30.
- C4 PPL ≤35.
- MMLU ≥55%.

If no candidate produces meaningful gains, preserve the 2-bit formats as research baselines and prioritize the quinary and adaptive directions.

# V0.7.3 — Packing and microscaling optimization

## 10. Objective

Improve storage density and decoding efficiency without unnecessarily changing numerical representations.

Prioritize:

- MXQ G24.
- MXQ G45.
- MX7 G80.
- MX7 G20.
- INT3 G40.

Separate changes to the packed representation from changes to the numerical quantization algorithm.

## 11. General radix packing

For an alphabet containing N values, the minimum fixed-length code width for K weights is:

`B = ceil(K × log2(N))`

Implement a generalized radix-packing system that supports independently addressable fixed-size groups.

Evaluate density, extraction complexity, invalid codes, random access, and alignment.

## 12. Quinary packing candidates

Evaluate:

| Weights per word | Bits | Weight BPW |
|---|---:|---:|
| 3 | 7 | 2.3333 |
| 5 | 12 | 2.4000 |
| 6 | 14 | 2.3333 |
| 9 | 21 | 2.3333 |
| 12 | 28 | 2.3333 |
| 13 | 31 | 2.3846 |

Prioritize three-weight and six-weight words.

Investigate whether larger words can be efficiently decomposed into smaller base-5 subwords.

For example, a six-weight word can be decomposed into two three-weight groups using radix 125.

Compare:

- Arithmetic radix extraction.
- Constant-divisor multiplication and shifts.
- LUT decoding.
- Hierarchical LUT decoding.
- Packed integer coefficient outputs.
- Native CUDA microkernels.

## 13. Septenary packing candidates

Evaluate:

| Weights per word | Bits | Weight BPW |
|---|---:|---:|
| 2 | 6 | 3.0000 |
| 4 | 12 | 3.0000 |
| 5 | 15 | 3.0000 |
| 6 | 17 | 2.8333 |
| 8 | 23 | 2.8750 |
| 10 | 29 | 2.9000 |
| 16 | 45 | 2.8125 |

The six-weight representation is particularly promising:

`7^6 = 117649 < 2^17`

Investigate a 17-bit word containing six independent septenary weights.

Compare against the existing 29-bit ten-weight representation.

Investigate decomposing six weights into two groups of three using radix 343, allowing smaller lookup tables.

Do not assume that a denser encoding necessarily improves native decoding speed.

## 14. New MXQ scale configurations

Use MXQ G24/S6 as the primary reference.

| Weights per scale | Weight bits | Scale bits | Nominal BPW |
|---|---:|---:|---:|
| 12 | 28 | 4 | 2.6667 |
| 18 | 42 | 4 | 2.5556 |
| 24 | 56 | 4 | 2.5000 |
| 24 | 56 | 6 | 2.5833 |
| 30 | 70 | 6 | 2.5333 |
| 36 | 84 | 6 | 2.5000 |
| 36 | 84 | 8 | 2.5556 |
| 48 | 112 | 8 | 2.5000 |

Evaluate all promising configurations using actual serialized scale values.

Investigate hierarchical scale representations when smaller independent scale fields are insufficient.

For example, use a shared outer scale with small local modifiers.

Compare against independently stored scales at the same actual BPW.

## 15. New MX7 scale configurations

Using six weights per 17-bit word:

| Weights per scale | Weight bits | Scale bits | Nominal BPW |
|---|---:|---:|---:|
| 24 | 68 | 4 | 3.0000 |
| 24 | 68 | 6 | 3.0833 |
| 36 | 102 | 6 | 3.0000 |
| 48 | 136 | 6 | 2.9583 |
| 48 | 136 | 8 | 3.0000 |
| 60 | 170 | 8 | 2.9667 |
| 96 | 272 | 8 | 2.9167 |

Investigate whether denser septenary packing permits substantially more granular scaling at a comparable storage budget.

For example, MX7 G48/S8 achieves exactly 3.00 nominal BPW before alignment.

This is a primary candidate to compare against MX7 G80 and INT3 G40.

## 16. Lossless numerical repacking

Where applicable, convert existing checkpoints to alternative packed layouts without changing reconstructed weights.

Preserve:

- Exact numerical coefficients.
- Scale values.
- Learned alphabets.
- Global normalization.
- Tensor ordering.
- Higher-precision tensors.

When existing scale group sizes do not divide the new packing word width, preserve the original scale boundaries or explicitly account for any padding required.

Do not silently change the scaling granularity in a supposedly lossless conversion.

Verify:

- Exact reconstructed weights.
- Exact archive decoding.
- Equivalent logits.
- Equivalent perplexity.
- Actual storage reduction.

Report lossless packing improvements separately from new quantization results.

# V0.7.4 — MX-DA adaptive mixed-precision microscaling

## 17. Primary research objective

Develop MX-DA, a family of adaptive numerical representations that allocate precision according to model sensitivity rather than using one uniform alphabet throughout the model.

The initial representation pool is:

| Format family | Numerical levels | Approximate nominal BPW |
|---|---:|---:|
| MXT2-CB | Vector codebook | 2.00 |
| Learned MXI2 | 4 | 2.40 |
| MXQ | 5 | 2.50–2.70 |
| MX6 | 6 | 2.80–2.90 |
| MX7 | 7 | 2.90–3.30 |
| INT3 | 8 | 3.10–3.25 |
| MXFP4 | 15 numerical values including zero | 4.25 |
| MXFP8 | Higher precision | 8.25 |
| BF16 | Reference | 16.00 |

The main candidate should combine MXQ, MX7, and INT3.

Other formats are optional precision tiers.

Do not require every representation to appear in the final mixed checkpoint.

## 18. MX-DA profiles

Investigate the following target profiles.

### MX-DA2.6

Target effective archive BPW ≤2.65.

Prioritize quinary weights, with carefully budgeted lower- and higher-precision substitutions.

### MX-DA2.8

Target effective archive BPW ≤2.85.

Combine quinary and higher-precision weights in sensitive components.

### MX-DA3

Target effective archive BPW ≤3.05.

Use selective MX7, INT3, and potentially MXFP4 precision to approach MXFP4 model quality.

### MX-DA3.2

Target effective archive BPW ≤3.25.

Prioritize maximum model quality while retaining a significant storage advantage over MXFP4.

Treat the profile names as target budgets, not guarantees of actual serialized density.

## 19. Precision assignment granularity

Implement adaptive precision in the following order.

### Stage A — Model-family precision

Assign one representation to each projection family.

Examples:

- Full-attention projections.
- Linear-attention projections.
- MLP gate projections.
- MLP up projections.
- MLP down projections.
- Tied embedding and output head.
- Vision and MTP components.

### Stage B — Layer precision

Assign formats independently to decoder layers.

### Stage C — Tensor precision

Assign formats independently to individual tensors.

This should be the primary production-oriented candidate because tensor-level precision allows homogeneous kernel execution without per-block format divergence.

### Stage D — Row-group precision

Assign formats independently to contiguous groups of output channels.

Evaluate groups of:

- 16 rows.
- 32 rows.
- 64 rows.
- 128 rows.
- 256 rows.

### Stage E — Tile precision

Assign formats to fixed, independently addressable matrix tiles.

Investigate:

- 16 × 256.
- 32 × 128.
- 32 × 256.
- 64 × 128.
- 64 × 256.

Adapt tile shapes to the actual matrix dimensions and future execution strategy.

### Stage F — Superblock precision

Investigate variable precision within individual matrices only if coarser precision allocation leaves substantial quality improvements unexplored.

Report additional metadata, indexing, alignment, and decoding divergence.

Do not introduce fine-grained mixed precision automatically.

## 20. Sensitivity analysis

Start from existing sensitivity results, but do not assume that the sensitivity ordering measured for ternary formats transfers to quinary or septenary formats.

Recompute sensitivity for the new representations.

For each candidate tensor or group, measure:

- Activation-weighted reconstruction error.
- Signed reconstruction error.
- Output-channel bias.
- Layer output reconstruction.
- Residual reconstruction.
- Logit KL.
- Full-model negative log-likelihood.
- Storage cost.

Perform both forward and reverse interventions.

Forward intervention:

- Start with a higher-precision reference.
- Quantize one component.
- Measure the degradation.

Reverse intervention:

- Start with a lower-precision model.
- Upgrade one component.
- Measure quality recovery.

Prioritize reverse intervention because the final MX-DA model will operate primarily in quantized precision.

Use actual quantized upstream activations when practical.

## 21. Mixed-precision allocation objective

For component i and representation r, define:

- `B[i,r]`: actual storage cost in bytes.
- `D[i,r]`: estimated quality degradation.
- `C[i,r]`: estimated execution cost.

Optimize:

`min Σ D[i,r] + λ × Σ C[i,r]`

Subject to:

`Σ B[i,r] ≤ B_target`

Each component must select exactly one representation.

Investigate:

- Greedy precision upgrades.
- Multiple-choice knapsack optimization.
- Lagrangian budget optimization.
- Coordinate descent.
- Iterative precision reassignment.
- Beam search over high-impact components.

For greedy upgrades, use measured quality improvement per additional byte:

`Priority = (NLL_before − NLL_after) / additional_bytes`

Use NLL rather than direct perplexity differences when optimizing additive objectives.

Sensitivity estimates are not necessarily additive because model components interact.

Periodically evaluate the complete model and update the estimated precision priorities.

## 22. Allocation baselines

Compare every optimized mixed-precision model against:

1. Uniform MXQ.
2. Uniform MX7.
3. Uniform INT3.
4. Uniform MXFP4.
5. Random precision allocation at the same storage budget.
6. Equal precision allocation across layers.
7. Allocation based only on weight MSE.
8. Allocation based on activation-weighted NMSE.
9. Allocation based on full-model sensitivity.
10. Allocation based on both quality and estimated execution cost.

Use the same available representation pool.

Verify that mixed-precision improvements arise from intelligent allocation rather than simply increasing average storage.

## 23. Format metadata and storage layout

For tensor-level MX-DA:

- Store one format identifier per tensor.
- Store its dimensions, scale parameters, and payload offsets.
- Reuse independently implemented uniform format readers.
- Dispatch homogeneous kernels per tensor in future optimized inference.

For row-group and tile-level MX-DA:

- Store compact format selectors.
- Group homogeneous payloads where practical.
- Provide deterministic random access.
- Avoid large offset tables.
- Investigate prefix sums and periodic index checkpoints.

For superblock-level MX-DA:

Investigate a common 120-weight allocation unit.

Candidate payloads could include:

- MXQ: twenty 14-bit six-weight words.
- MX7: twenty 17-bit six-weight words.
- INT3: 360 raw weight bits.

Allow internal scale layouts to differ by representation.

Use a compact mode selector and explicitly account for its cost.

Investigate separate homogeneous payload streams with compact block maps instead of branch-heavy variable-length decoding.

The 120-weight layout is an experimental proposal, not a fixed final specification.

Do not force all representations to use identical internal scale group sizes.

## 24. Optional adaptive scale granularity

After establishing mixed numerical precision, investigate adaptive scale group sizes.

For example:

- MXQ with 12, 24, or 48 weights per scale.
- MX7 with 24, 48, or 96 weights per scale.
- INT3 with 16, 32, or 64 weights per scale.

Compare:

- Adaptive numerical levels only.
- Adaptive scaling only.
- Joint adaptive numerical levels and scaling.

Determine which mechanism provides greater quality improvement per additional bit.

Include every selector and scale field in effective BPW.

## 25. Bias-aware quantization

The fixed zero-containing MXI2 alphabet produced substantial systematic signed reconstruction error and severe model degradation.

Add signed-error diagnostics to all new quantizers.

Measure:

- Mean weight reconstruction error.
- Mean error normalized by original weight RMS.
- Output-channel mean error.
- Activation-weighted output bias.
- Accumulated residual-stream bias.

Investigate quantization objectives that penalize systematic bias:

`L = L_weighted_MSE + λ × L_output_bias`

Also investigate:

- Balanced rounding.
- Zero-mean residual constraints.
- Learned asymmetric coefficients.
- Coordinated code assignments.
- Activation-weighted bias correction.

Any separately stored correction values must be included in effective storage and execution cost.

Prefer solutions that fold bias correction directly into the quantized weights without adding inference-time parameters.

Evaluate matched interventions before making causal claims.

# V0.7.5 — Fair external format comparisons

## 26. Required external controls

Evaluate:

- IQ2_XXS.
- IQ2_XS.
- IQ2_S.
- Q2_K.
- IQ3_XXS.
- Q3_K_M.
- Additional relevant low-bit formats supported by the same source architecture.

The V0.7.1 measurements provide useful context but differ in parameter inventory, inactive MTP handling, and runtime.

Do not claim superiority based only on nominal format names.

## 27. Matched inventory experiments

Construct two comparison cohorts.

### Cohort A — Full source inventory

Include all eligible source checkpoint tensors, including vision and MTP components.

Report:

- Total source elements.
- Quantized elements.
- Retained elements.
- Actual archive bytes.
- Actual BPW.

### Cohort B — Text-only inventory

Match the GGUF text-only inventory as closely as possible.

Explicitly identify which tensors are absent, inactive, or retained in higher precision.

Where practical, retain MTP in BF16 for all compared candidates when the external format requires it.

Also report storage for the active text inference weights separately from complete archive storage.

## 28. Runtime comparability

Continue using the pinned source revision and matched token IDs.

Where supported, compare reconstruction in a common numerical runtime.

Otherwise, preserve the native runtime and report it separately.

Verify that the BF16 references produce equivalent perplexity before comparing quantized results.

For mixed-precision GGUF presets, report the actual distribution of tensor types and effective bits per parameter.

Do not describe Q2_K or IQ2 presets as uniformly two-bit models.

## 29. External quality metrics

For the leading external controls, evaluate:

- WikiText-2 perplexity.
- C4 perplexity.
- MMLU.
- ARC-Challenge.
- HellaSwag.
- GSM8K.
- HumanEval.
- Long-context quality.

Use identical prompts and tokenization wherever technically possible.

If a benchmark cannot be matched, explain the limitation and exclude it from direct comparisons.

# V0.7.6 — Globally aligned quantization-aware adaptation

## 30. Objective

Investigate model adaptation only after selecting promising MXQ, MX7, INT3, and MX-DA candidates.

Previous QAT experiments optimized a limited number of parameters, primarily scales, and often reduced local reconstruction loss while worsening global model quality.

Do not repeat scale-only training as the primary strategy.

## 31. Trainable representations

Evaluate:

- Trainable latent weights.
- Periodic weight-code reassignment.
- Soft-to-hard assignment annealing.
- Trainable numerical alphabets.
- Trainable serialized scale values.
- Learned vector codebooks where applicable.
- Joint updates across consecutive decoder layers.

For mixed precision, investigate both fixed precision assignments and periodic precision reassignment under a constant storage budget.

Always evaluate the exported hard-quantized checkpoint.

## 32. Globally aligned training objectives

Investigate objectives based on actual model outputs.

For example:

`L = α × CE + β × T² × KL_teacher + γ × L_hidden + δ × L_bias`

Where:

- CE is language-model cross-entropy.
- KL_teacher measures divergence from BF16 teacher logits.
- L_hidden measures selected hidden-state reconstruction.
- L_bias penalizes systematic reconstruction bias.

Normalize auxiliary losses to avoid one term dominating solely because of numerical scale.

Evaluate multiple loss configurations.

Do not accept improvements based only on local reconstruction metrics.

## 33. Memory-efficient training strategy

Respect the RTX 5060 Ti's 16 GB VRAM limit.

Investigate:

- Gradient checkpointing.
- Sequential teacher/student execution.
- Cached teacher logits.
- Cached hidden states.
- Optimizer offloading.
- Memory-efficient optimizers.
- Selective trainable layer groups.
- Progressive trainable parameter coverage.
- Latent-weight training with actual serialized forward constraints.

Measure actual memory requirements before attempting model-wide optimization.

Do not assume that conventional full-model AdamW will fit.

## 34. Training budgets

Use progressively larger budgets:

| Stage | Unique training tokens |
|---|---:|
| Initial smoke | 100K |
| Small adaptation | 500K |
| Intermediate adaptation | 1M |
| Extended adaptation | 5M |
| Large experiment | 10M+ |

Track repeated training positions separately from unique tokens.

Do not describe 100,000 repeated positions drawn from a small cache as 100,000 unique tokens.

Increase the budget only if disjoint held-out measurements demonstrate improvement.

Report exact trainable parameter coverage and represented quantized parameter coverage.

## 35. Training acceptance gate

A candidate must improve full-model held-out NLL without a meaningful regression on the other monitored corpus.

Also track:

- KL divergence.
- Token agreement.
- MMLU.
- Signed reconstruction bias.
- Actual archive BPW.

Use a separate development validation cohort for iterative acceptance decisions.

Reserve the final benchmark cohort for final candidate evaluation.

Do not repeatedly tune against the final evaluation dataset.

# V0.7.7 — Final selection and kernel readiness

## 36. Evaluation methodology

Reuse the historical 16,384-token perplexity protocol for continuity.

For final candidates, increase evaluation coverage.

Required evaluations:

- WikiText-2 perplexity.
- C4 perplexity.
- MMLU on the existing 912-question cohort.
- Expanded MMLU evaluation where practical.
- ARC-Challenge.
- HellaSwag.
- GSM8K.
- HumanEval.
- Long-context perplexity.
- KL divergence.
- Token agreement.
- Generation consistency.

Expand the 16-example task cohorts substantially before making strong claims regarding reasoning or programming capabilities.

Report confidence intervals and paired comparisons.

Track both raw and chance-adjusted multiple-choice accuracy retention.

## 37. Pareto frontiers

Produce the following frontiers:

1. Perplexity versus actual archive BPW.
2. MMLU versus actual archive BPW.
3. Chance-adjusted MMLU retention per bit.
4. Quality versus active inference weight bytes.
5. Quality versus quantization runtime.
6. Quality versus training GPU hours.
7. Quality versus estimated decoder complexity.
8. Quality versus measured decoding microbenchmark performance.

Distinguish model archive storage from runtime GPU memory.

Do not claim native GEMV throughput before measuring native kernels.

Identify dominated representations explicitly.

## 38. Quality targets

### Maximum-compression profile

Target effective BPW ≤2.15.

| Metric | Minimum progress | Strong result |
|---|---:|---:|
| WikiText-2 PPL | ≤50 | ≤30 |
| C4 PPL | ≤55 | ≤35 |
| MMLU | ≥40% | ≥55% |

### Balanced profile

Target effective BPW ≤2.70.

| Metric | Minimum progress | Strong result |
|---|---:|---:|
| WikiText-2 PPL | ≤16.78 | ≤14 |
| C4 PPL | ≤20.40 | ≤18 |
| MMLU | ≥60.75% | ≥68% |
| KL | ≤0.379 | ≤0.25 |

### MX-DA2.8 profile

Target effective BPW ≤2.85.

| Metric | Satisfactory | Excellent |
|---|---:|---:|
| WikiText-2 PPL | ≤14 | ≤12.5 |
| C4 PPL | ≤18 | ≤16 |
| MMLU | ≥68% | ≥72% |
| KL | ≤0.25 | ≤0.15 |

### MX-DA3 profile

Target effective BPW ≤3.05.

| Metric | Satisfactory | Excellent |
|---|---:|---:|
| WikiText-2 PPL | ≤12.5 | ≤11.5 |
| C4 PPL | ≤16 | ≤15 |
| MMLU | ≥72% | ≥74% |
| KL | ≤0.20 | ≤0.12 |

### High-quality profile

Target effective BPW ≤3.25.

Attempt to match MXFP4 quality within experimental uncertainty while retaining at least a 20% storage advantage.

These are research targets, not guaranteed outcomes.

## 39. Kernel feasibility screening

Before V0.8, implement small native CUDA microbenchmarks for the most promising decoders.

Prioritize:

- MXQ three-weight seven-bit words.
- MXQ six-weight fourteen-bit words.
- MX7 six-weight seventeen-bit words.
- MX7 ten-weight twenty-nine-bit words.
- INT3 direct extraction.
- Structured vector codebooks.
- Homogeneous tensor-level MX-DA execution.

Measure:

- Decoded weights per second.
- Registers per thread.
- Occupancy.
- Instruction count.
- Global memory throughput.
- Shared-memory throughput.
- Dictionary access cost.
- Scale extraction cost.
- Alignment penalties.

For mixed precision, separately estimate kernel launch and dispatch overhead.

Where feasible, implement small fused dot-product prototypes without full-model integration.

A standalone decoder benchmark does not establish end-to-end GEMV performance.

## 40. Future GEMV objectives

For V0.8 native GEMV development, compare against optimized BF16, MXFP8, MXFP4, NVFP4, and relevant GGUF kernels.

Test actual Qwen matrix dimensions and representative large matrices.

Prioritize batch size 1, followed by 2, 4, 8, and 16.

Performance goals relative to optimized MXFP4 GEMV:

| Profile | Target speedup |
|---|---:|
| Maximum compression near 2 BPW | ≥1.5× |
| Balanced MXQ near 2.6 BPW | ≥1.3× |
| MX-DA2.8 | ≥1.25× |
| MX-DA3 | ≥1.20× |
| High-quality profile | ≥1.10× |

These are future engineering targets.

Include activation quantization, scale application, payload decoding, synchronization, and dispatch costs.

Do not compare optimized kernels only against naive PyTorch reconstruction.

## 41. Final format selection

Select up to four candidates:

1. Maximum-compression research format.
2. Balanced production-oriented format.
3. High-quality adaptive format.
4. Simplest computationally efficient format.

Do not require all four candidates to advance if they lack a meaningful advantage.

The likely candidates entering this version are:

- MXT2-H2-CB Frequency or an improved vector successor.
- MXQ G24 or an improved compact quinary representation.
- MX7 with optimized packing.
- INT3 G40.
- MX-DA.

Do not assume any of these candidates will win.

## 42. Decision gates

### Outcome A — MX-DA reaches its quality target

Prioritize MX-DA as the main inference architecture.

Prefer tensor-level mixed precision unless finer granularity demonstrates substantial measured advantages.

### Outcome B — Uniform MXQ remains competitive

Retain MXQ as the primary low-memory format.

Optimize its native GEMV path first.

### Outcome C — MX7 or INT3 provides a stronger practical tradeoff

Prioritize the simpler or faster representation, based on measured results.

### Outcome D — Vector formats achieve major quality recovery

Continue their development as maximum-compression candidates.

### Outcome E — No candidate reaches the desired quality

Report the failed targets transparently.

Consider an explicitly scoped exploratory kernel milestone for promising formats, but do not describe them as production-ready.

Do not continue indefinite numerical representation experiments without measurable progress.

### Measured V0.7 outcome

- Uniform MXQ G24/S6 with 100K CE+KL QAT passed the balanced minimum targets on the original matched benchmarks. It beat its PTQ parent on expanded MMLU, where MX-DA2.6 gave the higher balanced score. The 500K repeat regressed on both locked development corpora and ended the training-budget sweep for this recipe.
- Compact MX7 G24/S4 improved on the higher-budget MX-DA profiles on both short-context perplexity cohorts and beat MX-DA3.2 on matched MMLU. It reduced archive bytes by 28.9% versus MXFP4, with higher perplexity on both corpora.
- D6 learned FP16 substantially improved the historical frequency codebook. Its expanded MMLU result of 38.21% keeps it in the maximum-compression research track.
- V0.7.7 measured standalone CUDA decoding, dispatch and a partial dot product. V0.8 covers representative full GEMV comparisons, with uniform MXQ and compact MX7 as initial candidates.

The per-version reports retain exact sizes, matched cohorts, paired intervals, and failure cases. [V0.7 evidence](results/V0.7.md) · [Final selection and kernel feasibility](results/V0.7.7.md)

# 43. Updated project roadmap

| Version | Objective |
|---|---|
| V0.7.1 | Intermediate numerical representations — completed |
| V0.7.2 | Advanced vector codebooks |
| V0.7.3 | Compact packing and microscaling optimization |
| V0.7.4 | MX-DA adaptive mixed precision |
| V0.7.5 | Matched external format comparisons |
| V0.7.6 | Globally aligned QAT |
| V0.7.7 | Final selection and CUDA feasibility |
| V0.8 | Native CUDA projections on five Qwen shapes — measured in the [V0.8 report](results/V0.8.md) |
| V0.9 | Kernel optimization and inference integration |
| V1.0 | Reproducible research release |

# 44. Reporting requirements

Create:

- `V0.7.2.md`
- `V0.7.3.md`
- `V0.7.4.md`
- `V0.7.5.md`
- `V0.7.6.md`
- `V0.7.7.md`
- `V0.7.md`
- `SPECIFICATION_MXDA.md`
- Updated numerical format specifications.
- Updated `plan.md`.

Save machine-readable raw results and reproducible commands.

Every report must include:

- Exact binary specifications.
- Numerical alphabets.
- Actual archive BPW.
- Active inference weight storage.
- Quantization coverage.
- Calibration methodology.
- Model quality.
- Statistical uncertainty.
- Quantization runtime.
- Training GPU hours.
- Peak VRAM.
- Failed experiments.
- Computational limitations.
- Reproduction commands.
- Recommended next steps.

Preserve previous reports and checkpoint compatibility.

Do not fabricate results or present engineering targets as achieved measurements.

# 45. Immediate execution order

1. Read the existing repository and all previous version reports.
2. Update `plan.md`.
3. Evaluate improved vector codebooks under a bounded experimental budget.
4. Implement improved quinary and septenary packing.
5. Verify lossless numerical conversions where possible.
6. Evaluate new compact microscaling configurations.
7. Implement tensor-level MX-DA.
8. Perform sensitivity-aware precision allocation.
9. Compare MX-DA against uniform and random allocation controls.
10. Investigate row-group and tile-level precision if justified.
11. Complete matched external comparisons.
12. Perform targeted QAT with weight reassignment.
13. Construct the final quality/storage Pareto frontier.
14. Measure CUDA decoder feasibility.
15. Select the candidates for V0.8.

The central research question is:

**Can sensitivity-aware adaptive numerical representations achieve model quality comparable to FP4 using approximately three bits per weight, while preserving a sufficiently simple execution path to outperform FP4 in memory-bound inference?**

The secondary research question is:

**Can improved vector codebooks make approximately two-bit microscaling practically usable without excessive dictionary and decoding overhead?**

---

# MXT V0.7.1 — Intermediate Numerical Representations

## 1. Research objective

Implement and evaluate intermediate numerical representations between ternary quantization, quinary quantization, and FP4.

The primary objective is to identify the optimal balance between:

- Independent weight-level expressiveness.
- Microscaling granularity.
- Effective bits per weight.
- Model quality.
- Decoding simplicity.
- Future GEMV performance.

Prioritize the 2.00–3.00 BPW range, particularly representations between 2.10 and 2.70 BPW.

Do not begin full CUDA kernel development or extended QAT during this version. First determine which numerical representations deserve further investment.

Update the existing `plan.md` and preserve all V0.6 implementations and experimental results.

## 2. Existing experimental baseline

Use the matched V0.6 results as the historical reference.

| Format | Archive BPW | WikiText-2 PPL | C4 PPL | MMLU |
|---|---:|---:|---:|---:|
| BF16 | 16.040 | 10.05 | 13.31 | 77.0% |
| MXFP8 | 8.301 | 10.13 | 13.40 | — |
| NVFP4 | 4.545 | 10.70 | 14.01 | — |
| MXFP4 | 4.297 | 11.28 | 14.53 | 74.1% |
| MXT-H2 | 2.049 | 101.97 | 95.31 | — |
| MXT2-H2 | 2.049 | 94.33 | 90.99 | — |
| MXT2-DA2 | 2.049 | 87.19 | 85.12 | — |
| MXT2-H2-CB Frequency | 2.049 | 73.61 | 69.28 | 31.9% |
| MXT-H2.3 | 2.350 | 41.69 | 45.50 | — |
| MXQ-2.5 | 2.559 | 27.26 | 30.28 | — |
| MXQ-2.6 Converted | 2.651 | 24.14 | 27.09 | — |
| MXQ-2.6 Direct √8 | 2.651 | 19.37 | 24.94 | 56.1% |

The previous experiments suggest that increasing independent weight expressiveness is more beneficial than increasing base-scale precision.

However, this hypothesis must be tested under equivalent storage budgets and quantization algorithms.

## 3. Development environment

- GPU: NVIDIA RTX 5060 Ti 16 GB.
- Architecture: Blackwell SM120.
- Memory bandwidth: 448 GB/s.
- Model: Qwen/Qwen3.5-4B-Base.
- Preserve the exact pinned checkpoint revision from V0.6.
- Reference implementation: Python and PyTorch.
- Future optimized implementation: CUDA C++.

Reuse the existing serialization, calibration, evaluation, and archive infrastructure.

Maintain the same quantization coverage of approximately 99.9889% for the primary matched comparison.

# V0.7.1a — Four-level independent weights

## 4. MXI2 representation

Implement MXI2, a family of four-level microscaling formats.

Unlike MXT-H2, every weight independently selects one of four numerical values using exactly two bits.

The primary symmetric representation is:

`W[i] = G × S × Q[i]`

Where:

`Q[i] ∈ {-R, -1, +1, +R}`

G is an optional external normalization factor, S is the local quantized scale, and R is the shared magnitude ratio.

The initial encoding is:

| Bits | Value |
|---|---:|
| 00 | -R |
| 01 | -1 |
| 10 | +1 |
| 11 | +R |

The absence of an exact zero is intentional. Determine whether independent magnitude selection compensates for losing the zero level.

## 5. MXI2 block configurations

Use an 8-bit shared scale initially.

| Format | Group size | Weight bits | Scale bits | Nominal BPW |
|---|---:|---:|---:|---:|
| MXI2-2.0625 | 128 | 256 | 8 | 2.0625 |
| MXI2-2.125 | 64 | 128 | 8 | 2.125 |
| MXI2-2.2 | 40 | 80 | 8 | 2.200 |
| MXI2-2.25 | 32 | 64 | 8 | 2.250 |
| MXI2-2.4 | 20 | 40 | 8 | 2.400 |
| MXI2-2.5 | 16 | 32 | 8 | 2.500 |
| MXI2-2.8 | 10 | 20 | 8 | 2.800 |
| MXI2-3.0 | 8 | 16 | 8 | 3.000 |

Prioritize group sizes 16, 32, 40, 64, and 128.

Account for byte alignment, tensor padding, scale metadata, and archive headers.

Also implement an exact 2.00 BPW weight-body control using external tensor-level or channel-level scales. Report its real storage separately.

## 6. Symmetric four-level alphabets

Evaluate magnitude ratios:

`1.25, 1.5, sqrt(2), 2, 2.5, sqrt(8), 3, 3.25, 3.5, 4, 5, 6, 8`

Include the following configurations:

- `{-2, -1, +1, +2}`
- `{-3, -1, +1, +3}`
- `{-4, -1, +1, +4}`
- `{-sqrt(8), -1, +1, +sqrt(8)}`
- Optimized symmetric levels.
- Learned symmetric levels.

Select the optimal ratios using real model weights and calibration activations rather than assuming ratio 2 is optimal.

Power-of-two ratios should remain separate computationally efficient candidates.

## 7. Asymmetric four-level alphabets

Investigate whether preserving zero improves quality.

Evaluate:

- `{-2, -1, 0, +1}`
- `{-1, 0, +1, +2}`
- `{-3, -1, 0, +2}`
- `{-2, 0, +1, +3}`
- Uniform asymmetric INT2.
- Learned asymmetric four-level codebooks.

Evaluate both mirrored variants of asymmetric alphabets.

Allow alphabet selection per tensor or output-channel group.

Any per-block alphabet selector must be included in the storage budget.

Do not introduce hidden metadata that invalidates the reported BPW.

## 8. Learned scalar codebooks

Implement an NF2-style experimental representation using four learned numerical levels.

Investigate:

- Lloyd-Max quantization.
- Weight-distribution-aware levels.
- Activation-weighted scalar clustering.
- Symmetric learned levels.
- Asymmetric learned levels.
- Zero-constrained learned levels.

Compare:

- One codebook per model.
- One codebook per projection family.
- One codebook per tensor.
- Grouped output-channel codebooks.

Normalize the codebook to remove redundant scaling degrees of freedom.

Initially store learned levels in FP16 or BF16.

Report dictionary storage and future execution overhead.

Separate integer-compatible codebooks from arbitrary floating-point codebooks.

# V0.7.1b — Improved quinary representations

## 9. MXQ numerical optimization

Preserve the five-level representation:

`Q[i] ∈ {-R, -1, 0, +1, +R}`

Use the V0.6 direct MXQ-2.6 at ratio √8 as the primary reference.

Investigate:

- Additional scale ratios.
- Learned symmetric five-level alphabets.
- Asymmetric five-level alphabets.
- Per-tensor ratio selection.
- Grouped per-channel ratio selection.
- Finer microscaling.
- Alternative scale payload sizes.
- Joint optimization of alphabet and local scales.

Do not repeat the previous scale-only QAT experiments without introducing assignment optimization or a substantially different objective.

## 10. Quinary packing configurations

Use base-5 packing, initially encoding five weights in 12 bits.

| Format | Group size | Weight payload | Scale payload | Nominal BPW |
|---|---:|---:|---:|---:|
| MXQ-2.45 | 160 | 384 | 8 | 2.45 |
| MXQ-2.5 | 80 | 192 | 8 | 2.50 |
| MXQ-2.6 | 40 | 96 | 8 | 2.60 |
| MXQ-2.8 | 20 | 48 | 8 | 2.80 |
| MXQ-3.2 | 10 | 24 | 8 | 3.20 |

MXQ-3.2 is a diagnostic upper-quality control.

Also investigate denser base-5 packing when it provides a measurable storage advantage without introducing excessive decoding complexity.

For example:

- Three weights in 7 bits.
- Six weights in 14 bits.
- Larger independently addressable packed groups.

Evaluate a 36-weight block using six 14-bit words and an 8-bit scale, achieving 92/36 ≈ 2.556 nominal BPW before alignment.

Report actual serialized density rather than theoretical entropy alone.

# V0.7.1c — Six-level and seven-level representations

## 11. MX6

Implement a six-level symmetric representation:

`Q[i] ∈ {-B, -A, -1, +1, +A, +B}`

Initial alphabets:

- `{-3, -2, -1, +1, +2, +3}`
- `{-4, -2, -1, +1, +2, +4}`
- `{-6, -3, -1, +1, +3, +6}`
- Optimized symmetric six-level alphabets.
- Learned six-level alphabets.

The theoretical weight-code density is:

`log2(6) ≈ 2.585 BPW`

Three six-level weights can be packed into eight bits because:

`6^3 = 216 < 256`

Evaluate:

| Group size | Weight payload | Scale payload | Nominal BPW |
|---|---:|---:|---:|
| 120 | 320 | 8 | 2.733 |
| 60 | 160 | 8 | 2.800 |
| 30 | 80 | 8 | 2.933 |
| 15 | 40 | 8 | 3.200 |

Also investigate denser packing configurations.

Evaluate a zero-containing asymmetric six-level alphabet as a diagnostic control.

## 12. MX7

Implement a seven-level symmetric representation:

`Q[i] ∈ {-B, -A, -1, 0, +1, +A, +B}`

Initial alphabets:

- `{-3, -2, -1, 0, +1, +2, +3}`
- `{-4, -2, -1, 0, +1, +2, +4}`
- `{-6, -3, -1, 0, +1, +3, +6}`
- Learned seven-level alphabets.

The theoretical weight-code density is:

`log2(7) ≈ 2.807 BPW`

Initially use direct three-bit encoding, with one unused representation.

Additionally investigate dense base-7 packing.

Ten seven-level weights can be packed into 29 bits because:

`7^10 < 2^29`

| Group size | Weight payload | Scale payload | Nominal BPW |
|---|---:|---:|---:|
| 80 | 232 | 8 | 3.000 |
| 40 | 116 | 8 | 3.100 |
| 20 | 58 | 8 | 3.300 |

These figures exclude alignment and external metadata.

MX7 primarily serves as an upper-quality reference to determine whether adding additional numerical levels continues to provide meaningful improvements.

## 13. Eight-level INT3 control

Include ordinary three-bit quantization with eight levels and shared scales.

Evaluate symmetric and asymmetric representations, including learned scalar codebooks.

This control is necessary to determine whether non-power-of-two alphabets provide sufficient benefits to justify more complex packing.

# V0.7.1d — Microscaling optimization

## 14. Scale representation

Compare the existing scale implementations:

- E8M0.
- E4M4.
- E5M3.
- Log8.
- Learned UINT8 codebooks.

Additionally investigate four-bit and six-bit local scale representations using external normalization.

For MXI2, these permit especially interesting configurations:

| Weight group | Scale bits | Nominal BPW |
|---|---:|---:|
| 16 | 4 | 2.250 |
| 20 | 4 | 2.200 |
| 32 | 4 | 2.125 |
| 40 | 4 | 2.100 |
| 64 | 4 | 2.0625 |
| 16 | 6 | 2.375 |
| 32 | 6 | 2.1875 |
| 40 | 6 | 2.150 |

The previously observed limited benefit of higher scale precision motivates reallocating bits toward smaller scale groups.

However, repeat the scale-precision oracle experiment for each new alphabet.

The optimal scale precision for ternary weights may differ from that of four-level or quinary weights.

## 15. Equal-budget comparison

This is a mandatory experimental requirement.

Compare different representations at approximately equal effective storage.

For example:

- MXI2 with groups of 16 and 8-bit scales: 2.50 BPW.
- MXQ with groups of 80 and 8-bit scales: 2.50 BPW.
- MXI2 with groups of 20 and 4-bit scales: 2.20 BPW.
- MXI2 with groups of 40 and 8-bit scales: 2.20 BPW.
- MXT2-H2-CB: 2.00 BPW plus metadata.

Determine whether additional weight levels or finer microscaling provide greater quality improvements per additional bit.

Use actual archive BPW in the final comparison.

# V0.7.1e — Quantization algorithms

## 16. Reference quantizer

Implement a common scalar quantization framework supporting arbitrary numerical alphabets.

For each group:

1. Enumerate candidate serialized scales.
2. Assign every weight to its optimal representable value.
3. Evaluate reconstruction error.
4. Select the optimal scale and assignments.
5. Serialize the resulting group.
6. Reconstruct from stored bytes.
7. Verify numerical equivalence.

Support exhaustive scale search as a correctness reference.

Implement faster search strategies afterward.

Measure the accuracy loss introduced by approximate search.

## 17. Reconstruction objectives

Evaluate:

### Weight-only reconstruction

`D = ||W - Wq||²`

### Activation-diagonal reconstruction

`D = Σ h[i] × (W[i] - Wq[i])²`

### Optional second-order reconstruction

`D = (W - Wq) H (W - Wq)^T`

Prioritize activation-diagonal optimization for initial comparisons because previous experiments demonstrated its importance.

Do not apply expensive second-order optimization exclusively to a favored representation.

Reuse identical calibration statistics across all primary candidates.

## 18. Scale and alphabet optimization

Investigate joint optimization of:

- Numerical alphabet.
- Shared magnitude ratios.
- Local scale values.
- Weight assignments.
- Output-channel normalization.

For learned alphabets, alternate between assignment updates and coefficient optimization.

Normalize the resulting alphabet and serialize all required parameters.

Avoid calibration overfitting by separating fitting rows or samples from reconstruction validation.

Do not use the final evaluation datasets to select alphabet parameters.

# V0.7.1f — Numerical experiments

## 19. Synthetic benchmarks

Generate reproducible distributions:

- Gaussian.
- Laplace.
- Uniform.
- Student-t.
- Locally heterogeneous magnitudes.
- Outliers.
- Near-ternary distributions.

Use at least one million weights per distribution where practical.

Measure:

- MSE.
- NMSE.
- Activation-weighted NMSE.
- MAE.
- SQNR.
- Cosine similarity.
- Maximum reconstruction error.
- Code utilization.
- Assignment entropy.
- Sparsity.
- Scale saturation.
- Quantization runtime.
- Actual serialized BPW.

Synthetic experiments are screening tools, not evidence of downstream model quality.

## 20. Real Qwen weight analysis

Evaluate representative held-out rows from all relevant matrix families.

Include:

- Full attention.
- Linear attention.
- MLP gate projections.
- MLP up projections.
- MLP down projections.
- Tied embeddings and output head.
- Other eligible matrices.

Measure both ordinary and activation-weighted reconstruction error.

Identify which representations perform best for each projection family.

Construct a local reconstruction-versus-storage Pareto frontier.

Do not assume that the best local NMSE candidate will necessarily produce the best full-model perplexity.

# V0.7.1g — Full-model evaluation

## 21. Candidate selection

Advance at least the following candidates to full-model evaluation:

- Best symmetric MXI2 near 2.10–2.20 BPW.
- Best symmetric MXI2 near 2.25–2.50 BPW.
- Best zero-containing MXI2.
- Best learned four-level codebook.
- Best improved MXQ near 2.50 BPW.
- Best improved MXQ near 2.60 BPW.
- Best six-level representation.
- Best seven-level representation.
- Standard INT3 control.

Retain multiple candidates if they occupy different positions on the quality/storage frontier.

Do not select candidates exclusively according to local reconstruction error.

## 22. Required baselines

Compare against:

- BF16.
- MXFP8.
- MXFP4.
- NVFP4.
- Optimized T1.58.
- MXT-H2.
- MXT2-H2.
- MXT2-DA2.
- MXT2-H2-CB Frequency.
- MXT-H2.3.
- MXQ-2.5.
- MXQ-2.6 Direct √8.

Additionally prioritize matched external comparisons with:

- IQ2_XXS.
- IQ2_XS.
- IQ2_S.
- Q2_K.
- IQ3_XXS.
- Q3_K.

Use the exact same source checkpoint wherever possible.

Report unavailable or incompatible external formats explicitly.

Do not compare unrelated pretrained checkpoints as though they were equivalent quantizations.

Account for differences in tensor coverage, storage, runtime, and any excluded components.

## 23. Model quality metrics

Reuse the V0.6 matched evaluation protocol:

- 16,384 scored tokens per perplexity corpus.
- Identical held-out windows.
- Identical tokenizer and checkpoint.
- BF16 activations.
- Identical reference execution.

Measure:

- WikiText-2 perplexity.
- C4 perplexity.
- KL divergence.
- Top-1 token agreement.
- Top-5 token overlap.
- Layer output reconstruction error.
- Actual archive BPW.
- Quantization coverage.
- Peak VRAM.

For promising candidates, evaluate at least the same 912-question MMLU cohort from V0.6.

Expand downstream evaluations when practical:

- ARC-Challenge.
- HellaSwag.
- GSM8K.
- HumanEval.
- Long-context perplexity.
- Generation consistency.

Report confidence intervals and paired differences.

Clearly distinguish small integration samples from statistically meaningful evaluations.

Report both raw benchmark retention and chance-adjusted retention for multiple-choice tasks.

# V0.7.1h — Computational feasibility

## 24. MXI2 execution

For the symmetric four-level alphabet:

`Q[i] ∈ {-R, -1, +1, +R}`

Interpret each weight as an independently encoded sign and magnitude selector.

Investigate the following computation:

`y = S × (A + R × B)`

Where A accumulates signed activations associated with magnitude 1, and B accumulates signed activations associated with magnitude R.

For power-of-two ratios and compatible integer activation scales:

`y = S × (A + (B << e))`

This may enable efficient execution without general multiplication for every weight.

Evaluate:

- Two-bit extraction.
- Sign and magnitude masks.
- Packed SIMD operations.
- Branchless accumulation.
- INT8 activation compatibility.
- BF16 activation compatibility.
- Accumulator range.
- Scale application.
- Vectorized memory loading.

Arbitrary floating-point ratios should use separate partial accumulations where practical.

Account for the additional ratio multiplication.

## 25. Other representation costs

For MXQ, MX6, and MX7, investigate:

- Base-N arithmetic decoding.
- LUT decoding.
- Packed codebook entries.
- Memory alignment.
- Random access.
- Integer coefficient arithmetic.
- Shift-and-add execution.
- Multiple magnitude accumulators.
- Register pressure.
- Scale decoding overhead.

Compare the estimated execution complexity against direct two-bit MXI2 and direct three-bit INT3.

Small CUDA feasibility microbenchmarks are permitted.

Do not claim theoretical bandwidth ratios as measured GEMV speedups.

Do not develop full native kernels until a representation passes the quality gate.

# 26. Success criteria

The following are research targets, not guaranteed results.

## Four-level formats below 2.25 nominal BPW

| Metric | Minimum progress | Satisfactory | Excellent |
|---|---:|---:|---:|
| WikiText-2 PPL | ≤50 | ≤30 | ≤20 |
| C4 PPL | ≤55 | ≤35 | ≤25 |
| MMLU | ≥40% | ≥55% | ≥65% |
| KL divergence | ≤1.25 | ≤0.75 | ≤0.40 |
| Archive BPW | ≤2.35 | ≤2.30 | ≤2.25 |

## Formats between 2.25 and 2.70 nominal BPW

| Metric | Minimum progress | Satisfactory | Excellent |
|---|---:|---:|---:|
| WikiText-2 PPL | ≤19.37 | ≤15 | ≤13 |
| C4 PPL | ≤24.94 | ≤20 | ≤17 |
| MMLU | ≥56.1% | ≥65% | ≥70% |
| KL divergence | ≤0.517 | ≤0.30 | ≤0.20 |

A candidate should outperform the existing MXQ-2.6 frontier or offer a meaningful storage or computational advantage at comparable quality.

## Formats between 2.70 and 3.30 nominal BPW

Target:

- WikiText-2 PPL ≤13.
- C4 PPL ≤17.
- MMLU ≥70%.
- KL divergence ≤0.20.

Determine whether these higher-density formats can approach MXFP4 quality while preserving a meaningful memory advantage.

# 27. Final selection criteria

Construct a complete Pareto frontier covering:

- Quality versus actual BPW.
- Quality versus numerical alphabet size.
- Quality versus microscaling group size.
- Quality versus quantization runtime.
- Quality versus estimated computational complexity.

Explicitly identify dominated configurations.

Select:

1. The best maximum-compression representation near 2 BPW.
2. The best balanced representation near 2.3–2.6 BPW.
3. The best high-quality representation near 3 BPW.
4. The most computationally efficient promising representation.

These selections may correspond to different numerical formats.

Do not force MXI2 to win.

Do not discard MXQ if it remains superior.

If established external formats outperform all proposed representations, report that result and determine why.

# 28. Reporting requirements

Create:

- `V0.7.1.md`
- `SPECIFICATION_MXI2.md`
- `SPECIFICATION_MX6.md`
- `SPECIFICATION_MX7.md`
- `results/v071/`
- Updated `plan.md`

Include:

- Exact binary layouts.
- Numerical alphabets.
- Scale encodings.
- Actual archive sizes.
- Quantization coverage.
- Synthetic and real-weight results.
- Full-model quality results.
- Statistical uncertainty.
- Quantization runtime.
- GPU wall hours.
- Peak VRAM.
- Failed experiments.
- Computational complexity estimates.
- Reproduction commands.
- Recommended candidates for V0.7.2.

Preserve all previous formats and experimental data.

# 29. Immediate execution order

1. Implement the common arbitrary-alphabet scalar quantizer.
2. Implement symmetric and asymmetric MXI2.
3. Optimize four-level alphabets and scale configurations.
4. Expand the existing MXQ implementation.
5. Implement six-level and seven-level representations.
6. Implement standard INT3 controls.
7. Run binary correctness tests.
8. Run synthetic benchmarks.
9. Run real Qwen reconstruction experiments.
10. Select promising candidates.
11. Quantize complete Qwen checkpoints.
12. Run matched perplexity evaluations.
13. Evaluate downstream quality for Pareto-optimal candidates.
14. Complete external low-bit baseline comparisons where possible.
15. Analyze computational feasibility.
16. Publish the V0.7.1 report.

Do not begin extended QAT, mixed-precision representations, or full CUDA kernel development in this version.

The central research question is:

**Can independently selectable four-, five-, six-, or seven-level weight representations with microscaling preserve substantially more model intelligence than ternary quantization at comparable storage budgets, while maintaining an execution path suitable for efficient low-bit GEMV?**

See [implementation and results](results/V0.7.1.md), [MXI2](SPECIFICATION_MXI2.md), [MX6](SPECIFICATION_MX6.md), and [MX7](SPECIFICATION_MX7.md).

The V0.7.1 evaluation is complete. Dense MXQ G24 clears the minimum 2.25–2.70 nominal BPW targets at 2.636 archive BPW. MX7 G20 and INT3 G40 meet the higher-band perplexity and KL targets and score 68.75% and 68.31% MMLU against the 70% target. The frequency CB remains the near-2-BPW reference. Full native kernel development remains deferred. [Final evaluation and candidate selection](results/V0.7.1.md#research-candidates)

---

# MXT V0.6 — Second-Generation Microscaling and Numerical Representation

## 1. Project objective

Update the existing project roadmap to introduce V0.6 as a comprehensive investigation of second-generation low-bit numerical representations.

The V0.5.1–V0.5.4 experiments demonstrated that the original MXT-H2 format significantly outperforms conventional ternary PTQ but remains unsuitable for practical Qwen3.5-4B inference at 2.00 nominal bits per weight.

The results suggest that the primary bottleneck is the limited representational freedom of individual weights, rather than insufficient base-scale precision.

V0.6 must investigate whether this limitation can be overcome through:

- Improved hierarchical microscaling.
- Adaptive block sizes and scale representations.
- Vector codebooks containing mixed weight magnitudes.
- Compact quinary representations.
- Activation-aware and sequential reconstruction.
- More effective quantization-aware training.

The primary research objective remains achieving usable model quality at exactly 2.00 nominal BPW.

Higher-density representations between 2.00 and 3.00 BPW are permitted as independent research formats and fallback candidates.

Do not proceed with full native CUDA optimization until a suitable representation passes the model quality gate.

## 2. Existing experimental results

Use the matched evaluation from V0.5.1–V0.5.4 as the historical baseline.

| Format | Archive BPW | WikiText-2 PPL | C4 PPL |
|---|---:|---:|---:|
| BF16 | 16.040 | 10.05 | 13.31 |
| MXFP8 | 8.301 | 10.13 | 13.40 |
| NVFP4 | 4.545 | 10.70 | 14.01 |
| MXFP4 | 4.297 | 11.28 | 14.53 |
| T1.58 AbsMean | 1.867 | 37653.59 | 28509.75 |
| T1.58 optimized | 1.867 | 11302.78 | 12430.86 |
| MXT-10 | 2.044 | 523.73 | 571.95 |
| MXT-H1.8 | 1.854 | 424.61 | 391.23 |
| MXT-H1.9 | 1.949 | 309.97 | 264.45 |
| MXT-H2 MSE | 2.049 | 474.79 | 542.50 |
| MXT-H2 activation diagonal | 2.049 | 101.97 | 95.31 |
| MXT-H2 partial QAT | 2.049 | 99.89 | 93.81 |
| MXT-H2.05 | 2.099 | 81.35 | 75.15 |
| MXT-H2.3 | 2.350 | 41.69 | 45.50 |
| MXT-H2.8 | 2.851 | 24.14 | 27.09 |

These measurements used the pinned Qwen3.5-4B-Base checkpoint and 16,384 held-out tokens per corpus.

Preserve these results without overwriting them.

### Important conclusions from previous versions

1. Activation-aware quantization provides substantial improvements over weight MSE.
2. Increasing base-scale precision beyond the current 8-bit representation provides negligible reconstruction improvements in the sampled oracle experiments.
3. Increasing modifier granularity consistently improves model quality.
4. The tested blockwise Hessian replacements improved local reconstruction but worsened full-model perplexity.
5. Orthogonal transformations and Hadamard rotations failed to improve the sampled projection.
6. Limited row-level QAT achieved only minor recovery.
7. The distillation smoke experiment worsened model quality.
8. Full-model QAT has not yet been evaluated.
9. MXT-H2.8 provides substantially better quality through five effective weight levels.
10. The original MXT-H2 does not pass the quality gate.

Do not repeat unsuccessful experiments without introducing a meaningful methodological change.

## 3. Development constraints

- GPU: NVIDIA RTX 5060 Ti 16 GB.
- Architecture: Blackwell SM120.
- Memory bandwidth: 448 GB/s.
- Model: pinned Qwen3.5-4B-Base checkpoint.
- Reference implementation: Python and PyTorch.
- Optimized implementation: CUDA C++ in later versions.
- Preserve backward compatibility with existing archives and format identifiers.
- Preserve reproducible evaluation infrastructure.
- Account for every scale, codebook, header, padding byte, and higher-precision tensor.

Use memory-efficient implementations throughout.

Do not assume that two complete BF16 models or full-model AdamW training fit simultaneously in GPU memory.

Do not introduce changes related to unrelated hardware projects.

# V0.6.1 — Second-generation hierarchical and dual adaptive formats

## 4. MXT2-H2

Implement MXT2-H2 as the optimized successor to MXT-H2.

Preserve the original 80-bit superblock:

| Component | Bits |
|---|---:|
| 40 packed ternary weights | 64 |
| Shared base scale | 8 |
| Eight binary scale modifiers | 8 |
| Total | 80 |

Nominal storage: 2.00 BPW.

Each superblock contains eight groups of five weights.

The reconstructed weight is:

`W[i,j] = G × S × R^b[i] × T[i,j]`

Where:

- G is an optional external normalization factor.
- S is the quantized positive base scale.
- R is the shared scale ratio.
- b is a binary modifier.
- T belongs to {-1, 0, +1}.

Improve the quantization algorithm rather than simply renaming the existing MXT-H2 implementation.

Investigate:

- Exhaustive serialized scale search.
- Activation-weighted ternary assignment.
- Student-input calibration.
- Joint optimization across adjacent superblocks.
- Learned scale ratios.
- Grouped per-channel ratio selection.
- Iterative modifier reassignment.
- Quantization error compensation.

Retain the original MXT-H2 as an independent baseline.

## 5. MXT2-DA2

Implement the second-generation dual adaptive format.

| Component | Bits |
|---|---:|
| 40 packed ternary weights | 64 |
| Adaptive mode selector | 2 |
| Scale payload | 14 |
| Total | 80 |

Nominal storage: 2.00 BPW.

Initial adaptive modes:

| Mode | Group size | Scale representation |
|---|---:|---|
| 00 | 40 | One positive 14-bit scale |
| 01 | 20 | Two positive 7-bit scales |
| 10 | 10 | Shared 2-bit selector and four 3-bit indices |
| 11 | 5 | Shared 6-bit base and eight UINT1 modifiers |

These allocations are the initial reference design.

Given the limited benefit of higher base-scale precision observed in V0.5.1, investigate alternative allocations that prioritize representational flexibility and additional local scale choices.

For every proposed allocation:

- Specify the exact binary encoding.
- Preserve the 80-bit superblock.
- Define numerical ranges and codebooks.
- Implement deterministic serialization.
- Verify numerical reconstruction from stored bytes.
- Account for all external metadata.

Evaluate all four modes during quantization.

Use activation-aware distortion as the primary mode-selection objective.

Optionally introduce computational regularization:

`J = D + λ × C`

Where D is reconstruction distortion and C estimates execution complexity.

Investigate superblock-level and tile-level homogeneous mode selection.

## 6. V0.6.1 evaluation

Compare:

- Original MXT-H2.
- MXT2-H2.
- MXT2-DA2.
- MXT-10.
- MXT-H2.3.
- MXT-H2.8.
- MXFP4.

Measure synthetic and real-weight reconstruction, full-model perplexity, effective BPW, mode distribution, quantization runtime, and estimated computational complexity.

Both second-generation formats must receive equivalent calibration and optimization budgets.

# V0.6.2 — Vector codebook microscaling

## 7. MXT2-H2-CB

Implement a new vector-quantized representation named MXT2-H2-CB.

The existing H2 format uses nine bits per five-weight group:

- Eight bits for five ternary weights.
- One bit selecting between two shared magnitudes.

This allows only 485 distinct numerical vectors, assuming a positive base scale and a ratio greater than one:

`2 × 3^5 − 1 = 485`

However, nine bits can represent 512 indices.

Instead of restricting each five-weight vector to one shared nonzero magnitude, use the nine bits as an index into a codebook of 512 five-dimensional vectors.

The initial candidate alphabet is:

`{-R, -1, 0, +1, +R}`

Initially use R = 2.

There are 3,125 possible vectors:

`5^5 = 3125`

Select 512 useful vectors from this space.

Examples of newly representable vectors include:

- `[-1, 0, 2, -1, 1]`
- `[-2, 1, 0, -1, 2]`
- `[1, -2, 1, 0, 2]`

This introduces mixed magnitudes within each five-weight group without increasing the nominal storage budget.

## 8. Binary specification

| Component | Bits |
|---|---:|
| Eight 9-bit vector indices | 72 |
| Shared 8-bit base scale | 8 |
| Total | 80 |

Each superblock reconstructs 40 weights.

Nominal storage: exactly 2.00 BPW.

The reconstruction is:

`W[i,j] = G × S × C[k[i],j]`

Where:

- C is the shared 512-entry codebook.
- Each codebook entry contains five coefficients.
- k is the stored 9-bit index.
- S is the local base scale.
- G is an optional normalization factor.

The codebook is external metadata and must be included in actual archive BPW.

## 9. Codebook construction strategies

Implement and compare the following approaches.

### A. Legacy-compatible codebook

Include all 485 unique vectors representable by the original H2 format.

Use the remaining 27 entries for mixed-magnitude vectors.

This provides a representational superset of original H2 for identical scale and ratio settings.

Use it as a correctness and quality-control experiment.

Do not assume that the expanded codebook will necessarily improve downstream model quality.

### B. Frequency-optimized codebook

Quantize representative real Qwen weight vectors into the unrestricted five-level alphabet.

Measure vector frequency.

Select the most useful vectors based on frequency and reconstruction benefit.

Do not select vectors based only on synthetic distributions.

### C. Distortion-optimized discrete codebook

Optimize the selection of 512 vectors directly against reconstruction error.

Investigate:

- Greedy codebook construction.
- Discrete k-medoids.
- Iterative codebook replacement.
- Residual error statistics.
- Activation-weighted vector selection.

### D. Structured codebook

Investigate codebooks with mathematical structure that simplifies decoding:

- Sign-symmetric vector pairs.
- Magnitude masks.
- Sparse vectors.
- Permutation-based patterns.
- Factorized codebooks.
- Integer-only coefficients.

Evaluate whether the structured representation provides sufficient quality while reducing GPU lookup and decoding overhead.

### E. Learned floating-point codebook

As a separate experimental variant, permit learned FP16 or BF16 vector coefficients.

Use k-means or activation-aware vector quantization.

This variant may improve quality but sacrifices the integer shift-and-add arithmetic advantage.

Report it independently from the primary integer codebook format.

## 10. Codebook granularity

Evaluate:

- One codebook per model.
- One codebook per projection family.
- One codebook per tensor.
- Multiple codebooks for groups of channels, if justified.

Report:

- Codebook size.
- Metadata overhead.
- Codebook utilization.
- Assignment entropy.
- Unused entries.
- Reconstruction quality.
- Expected lookup cost.
- Cache and shared-memory requirements.

Include symmetric and asymmetric codebook experiments.

Compare the same codebook sizes and calibration budgets fairly.

## 11. Vector quantizer

For a given superblock, jointly optimize the base scale and eight vector assignments.

For a fixed base scale, select the best codebook entry for each five-dimensional group.

Use exhaustive search as the initial correctness reference.

Implement memory-efficient alternatives afterward:

- Candidate shortlists.
- Batched matrix multiplication.
- Hierarchical search.
- Coordinate descent.
- Iterative scale refinement.

Do not materialize excessively large candidate tensors that exceed the 16 GB VRAM budget.

When using a full Hessian objective, account for correlations between groups rather than assuming independent vector assignments always minimize the complete objective.

## 12. Additional vector dimensions

Investigate alternative vector dimensions at comparable storage budgets:

| Vector dimension | Index bits | Raw BPW |
|---|---:|---:|
| 2 | 3 | 1.50 |
| 3 | 5 | 1.67 |
| 4 | 7 | 1.75 |
| 5 | 9 | 1.80 |
| 8 | 14 | 1.75 |

Raw BPW excludes scales and metadata.

These are candidate configurations, not mandatory final formats.

Evaluate whether shorter vectors offer easier decoding or whether larger vectors capture meaningful correlations.

Preserve MXT2-H2-CB with five-dimensional vectors as the primary 2.00 BPW reference.

Avoid exhaustive enumeration of extremely large codebooks when a structured or learned search is more practical.

# V0.6.3 — Compact quinary microscaling

## 13. MXQ-2.6

Implement a compact quinary representation that preserves the exact effective values of MXT-H2.8.

The current H2.8 representation uses:

- 64 bits for 40 ternary weights.
- 40 individual binary modifiers.
- 8 bits for the base scale.

Total: 112 bits, or 2.80 BPW.

However, the combined ternary weight and binary modifier produce only five distinct numerical values:

`{-R×S, -S, 0, S, R×S}`

Five quinary values can be stored in 12 bits:

`5^5 = 3125 < 4096`

Implement the following representation:

| Component | Bits |
|---|---:|
| 40 quinary weights | 96 |
| Shared base scale | 8 |
| Total | 104 |

Nominal storage: 2.60 BPW.

Each superblock occupies exactly 13 bytes before external metadata or alignment.

Use deterministic base-5 encoding.

Define invalid packed-code handling and canonical zero representation.

## 14. Lossless numerical conversion

Implement a conversion utility from existing MXT-H2.8 archives to MXQ-2.6.

The conversion must:

- Preserve the original base scales.
- Preserve global normalization factors.
- Preserve the scale ratios.
- Preserve all reconstructed numerical weights exactly.
- Preserve tensor ordering.
- Preserve higher-precision tensors.

This is a lossless conversion of reconstructed weight values, not necessarily of the original redundant ternary-plus-modifier bit patterns.

Verify:

- Exact reconstructed weight equivalence.
- Identical logits under the same deterministic reference execution.
- Identical perplexity within numerical reproducibility limits.
- Reduced actual archive size.
- Correct random access and padding.

The historical H2.8 results provide the expected reference:

- WikiText-2 PPL: 24.14.
- C4 PPL: 27.09.
- Archive BPW: 2.851.

Do not claim identical measured quality until the conversion has been verified.

## 15. Improved quinary quantization

After validating lossless conversion, investigate direct quinary quantization.

Optimize:

`W[i] = G × S × Q[i]`

Where Q belongs to a five-value symmetric alphabet.

Evaluate ratios:

`1.25, sqrt(2), 1.5, 2, sqrt(8), 3, 4, 6, 8`

Investigate:

- Activation-aware scale optimization.
- Per-tensor ratios.
- Per-channel ratios.
- Learned nonuniform five-level alphabets.
- Sequential reconstruction.
- QAT.

For the primary computationally efficient variant, prioritize integer coefficients and power-of-two ratios.

## 16. Alternative quinary layouts

Evaluate fixed-size base-5 packing configurations:

| Variant | Weights | Weight payload | Scale payload | Nominal BPW |
|---|---:|---:|---:|---:|
| MXQ-2.7 | 40 | 96 bits | 12 bits | 2.70 |
| MXQ-2.6 | 40 | 96 bits | 8 bits | 2.60 |
| MXQ-2.5 | 80 | 192 bits | 8 bits | 2.50 |
| MXQ-2.4 | 10 | 24 bits | External scale | 2.40 plus scales |

Investigate packing larger groups more efficiently when practical.

Do not sacrifice random access or execution efficiency solely to approach the theoretical entropy limit of log2(5).

# V0.6.4 — Advanced PTQ and sequential reconstruction

## 17. Unified quantization pipeline

Develop a shared quantization pipeline supporting:

- MXT2-H2.
- MXT2-DA2.
- MXT2-H2-CB.
- MXQ-2.6.
- Higher-density experimental variants.

Use identical calibration data and coverage for comparable experiments.

The previous results demonstrated that local reconstruction quality does not necessarily predict full-model perplexity.

Therefore, prioritize objectives based on actual student execution.

## 18. Student-aware sequential reconstruction

For each decoder layer:

1. Collect BF16 teacher inputs and outputs.
2. Collect inputs produced by the already-quantized student prefix.
3. Quantize the current layer using student-aware statistics.
4. Optimize its representation against teacher outputs.
5. Evaluate held-out reconstruction error.
6. Evaluate full-model perplexity before accepting substantial changes.
7. Continue to the next layer.

Investigate:

- Quantized-prefix calibration.
- Coordinated projection reconstruction.
- Joint attention projection optimization.
- Joint MLP gate/up/down optimization.
- Residual stream matching.
- Multi-layer reconstruction.
- Student-aware Hessian estimation.

Do not repeat the previous two-projection Hessian refit using unchanged BF16 calibration inputs.

Introduce acceptance criteria that prevent locally improved projections from silently degrading full-model quality.

## 19. Reconstruction objectives

Evaluate normalized combinations of:

- Weight reconstruction error.
- Activation-weighted distortion.
- Layer output reconstruction.
- Residual stream reconstruction.
- Cosine similarity.
- Logit divergence.

Use:

`L = αL_weight + βL_output + γL_residual + δL_KL`

Select the loss weights using held-out calibration data, not the final evaluation set.

Compare algorithmic improvements independently of representation improvements.

# V0.6.5 — Comprehensive quality and storage comparison

## 20. Required formats

Evaluate the following candidates:

| Format | Nominal BPW |
|---|---:|
| BF16 | 16 |
| MXFP8 | 8.25 |
| NVFP4 | 4.50 |
| MXFP4 | 4.25 |
| T1.58 optimized | Approximately 1.6 plus scales |
| MXT-10 | 2.00 |
| Original MXT-H2 | 2.00 |
| MXT2-H2 | 2.00 |
| MXT2-DA2 | 2.00 |
| MXT2-H2-CB legacy-compatible | 2.00 |
| MXT2-H2-CB optimized | 2.00 |
| MXT-H2.05 | 2.05 |
| MXT-H2.3 | 2.30 |
| MXQ-2.5 | 2.50 |
| MXQ-2.6 | 2.60 |
| MXT-H2.8 | 2.80 |

Additionally compare established low-bit formats where compatible with the pinned model architecture:

- IQ2_XXS.
- IQ2_XS.
- IQ2_S.
- IQ3_XXS.
- Q2_K.
- Q3_K.
- Relevant vector-quantization approaches.

Do not silently substitute another model architecture when a baseline is unavailable.

Report incompatible or unavailable baselines explicitly.

## 21. Evaluation methodology

Evaluate:

- WikiText-2 perplexity.
- C4 perplexity.
- MMLU.
- ARC-Challenge.
- HellaSwag.
- GSM8K.
- HumanEval.
- KL divergence against BF16 logits.
- Top-1 token agreement.
- Top-5 overlap.
- Long-context perplexity.
- Generation consistency.
- Layer-wise output reconstruction.
- Actual model storage.
- Quantization runtime.
- Peak VRAM.

Use the existing 16,384-token matched protocol for initial comparisons.

Use larger held-out samples or complete benchmark splits for promising candidates.

Increase the number of downstream evaluation examples substantially beyond the previous smoke tests.

Maintain identical:

- Model checkpoint revision.
- Tokenization.
- Prompts.
- Context lengths.
- Evaluation datasets.
- Decoding settings.
- Quantization coverage.

Report paired confidence intervals where applicable.

## 22. Pareto frontier

Construct quality-versus-storage Pareto frontiers.

Plot:

- WikiText-2 PPL versus archive BPW.
- C4 PPL versus archive BPW.
- MMLU accuracy versus archive BPW.
- KL divergence versus archive BPW.
- Quality improvement versus quantization runtime.
- Quality versus estimated computational complexity.

Include previous formats and new candidates under matched protocols.

Explicitly identify dominated formats.

Do not assume that all proposed variants deserve continued development.

# V0.6.6 — Targeted QAT and format selection

## 23. Training strategy

Only perform extended QAT on the most promising candidates from V0.6.5.

The previous row-level experiments do not establish the effectiveness or ineffectiveness of model-wide QAT.

Investigate:

- Whole-layer reconstruction.
- Multiple consecutive layer adaptation.
- Trainable latent weights.
- Learnable vector codebooks.
- Trainable base scales.
- Periodic codebook reassignment.
- Periodic ternary or quinary reassignment.
- Progressive quantization.
- Straight-through estimators.
- Soft assignment annealing.
- Teacher-student distillation.

Review relevant research on:

- BitNet.
- CAT-Q.
- GPTQ.
- QuIP and QuIP#.
- AQLM.
- VPTQ.
- Other low-bit vector quantization approaches.

Use related work to identify meaningful improvements and establish appropriate baselines.

Do not claim novelty without reviewing existing methods.

## 24. Memory-efficient training

Respect the 16 GB VRAM limitation.

Investigate:

- Sequential teacher/student execution.
- Teacher activation caching.
- Selective teacher-logit caching.
- Gradient checkpointing.
- Layer-wise optimization.
- Optimizer state offloading.
- Memory-efficient optimizers.
- Progressive trainable parameter coverage.

Unlike previous experiments that optimized only a few selected rows, increase parameter coverage when technically feasible.

Report the exact number and percentage of trainable parameters.

Distinguish repeated training positions from unique training tokens.

## 25. Training budgets

Use progressive budgets:

| Stage | Training tokens |
|---|---:|
| Smoke test | 100K |
| Initial adaptation | 500K |
| Intermediate adaptation | 1M |
| Extended adaptation | 5M |
| Larger experiment | 10M+ |

Increase budgets only when held-out results justify additional GPU time.

Compare candidates under both equal token budgets and equal GPU-hour budgets.

Track:

- Perplexity improvement.
- KL improvement.
- Downstream benchmark recovery.
- Training loss.
- Unique tokens.
- Repeated training positions.
- GPU hours.
- Peak VRAM.
- Trainable parameter coverage.
- Actual serialized BPW.

Always evaluate exported and serialized checkpoints rather than only fake-quantized training states.

# V0.6 success criteria

## 26. Primary 2-bit formats

Evaluate MXT2-H2, MXT2-DA2, and MXT2-H2-CB against the following research targets.

| Metric | V0.5 baseline | Minimum progress | Satisfactory | Excellent |
|---|---:|---:|---:|---:|
| WikiText-2 PPL | 101.97 | ≤50 | ≤30 | ≤15 |
| C4 PPL | 95.31 | ≤55 | ≤35 | ≤20 |
| MMLU | 23.7% | ≥40% | ≥55% | ≥70% |
| KL divergence | 1.943 | ≤1.25 | ≤0.65 | ≤0.20 |
| Nominal BPW | 2.00 | 2.00 | 2.00 | 2.00 |
| Archive BPW | 2.049 | ≤2.15 | ≤2.10 | ≤2.06 |

The historical MMLU baseline is from a 228-question sample. Re-evaluate all relevant candidates under the same larger protocol before judging these targets.

Minimum progress is not sufficient to pass the production quality gate.

These are research objectives, not predicted outcomes.

## 27. Quinary formats

Evaluate MXQ-2.6 against:

| Metric | Minimum target | Satisfactory | Excellent |
|---|---:|---:|---:|
| WikiText-2 PPL | ≤24.14 | ≤18 | ≤13 |
| C4 PPL | ≤27.09 | ≤22 | ≤17 |
| MMLU | ≥50.9% | ≥65% | ≥75% |
| Archive BPW | ≤2.70 | ≤2.67 | ≤2.65 |

The minimum perplexity target corresponds to preserving the previously measured H2.8 quality through lossless numerical repacking.

Satisfactory and excellent results require additional quantization or training improvements.

## 28. Relative representation improvements

For MXT2-DA2 to justify its additional execution complexity, target at least:

- 5% lower perplexity than MXT2-H2.
- 10% lower activation-weighted reconstruction error.
- Comparable actual storage.

For MXT2-H2-CB to justify vector decoding, target:

- At least 20% lower perplexity than MXT2-H2.
- Meaningful downstream benchmark recovery.
- Competitive quality against MXT2-DA2.
- Manageable codebook metadata and decoding complexity.

Evaluate the practical significance of improvements and their uncertainty, not just percentage differences.

# 29. Computational feasibility

Before selecting a final format, analyze its expected inference cost.

Evaluate:

- Weight decoding instructions.
- Scale decoding.
- Codebook lookup overhead.
- Integer shifts and additions.
- General multiplications.
- Activation quantization.
- Memory alignment.
- Register pressure.
- Potential warp divergence.
- Shared-memory requirements.
- Codebook cache residency.
- Random access.
- Vectorized memory loading.
- Accumulator precision.

For MXT2-H2-CB, compare:

- Direct lookup of five signed integer coefficients.
- Packed codebook entries.
- Sign and magnitude decomposition.
- Constant-memory lookup.
- Shared-memory lookup.
- Register-resident structured decoding.

For MXQ-2.6, compare:

- Arithmetic base-5 decoding.
- LUT decoding.
- Packed integer arithmetic.
- Tiled storage layouts.

Small CUDA feasibility microbenchmarks are permitted.

Do not spend significant resources on complete kernel optimization before selecting a format with adequate quality.

# 30. Final decision gates

### Outcome A — MXT2-H2 succeeds

Prioritize its fixed-size, simple hierarchical execution path.

### Outcome B — MXT2-DA2 succeeds

Select the adaptive representation if its quality gains justify additional decoding complexity.

### Outcome C — MXT2-H2-CB succeeds

Prioritize vector codebook microscaling if it delivers substantially better model quality at the same 2-bit storage budget.

Investigate structured decoding before full CUDA implementation.

### Outcome D — Quinary formats dominate

Select MXQ-2.6 or another competitive quinary format as the practical inference candidate.

Retain the 2-bit formats as independent research directions.

### Outcome E — No format reaches acceptable quality

Do not proceed to full native kernel optimization.

Reassess:

- Weight representation.
- Codebook expressiveness.
- Calibration objectives.
- Model adaptation requirements.
- Whether larger models are more tolerant of the format.

Do not automatically move to a larger model without evidence or a separate resource budget.

# 31. Updated roadmap

| Version | Objective |
|---|---|
| V0.5.1 | Audit, sensitivity analysis, advanced PTQ — completed |
| V0.5.2 | Representation ablations — completed |
| V0.5.3 | Bounded QAT and distillation — completed |
| V0.5.4 | Quality validation and decision — completed |
| V0.6.1 | MXT2-H2 and MXT2-DA2 |
| V0.6.2 | MXT2-H2-CB vector codebooks |
| V0.6.3 | MXQ-2.6 compact quinary representation |
| V0.6.4 | Advanced PTQ and student-aware reconstruction |
| V0.6.5 | Comprehensive quality/storage comparison |
| V0.6.6 | Targeted QAT and final format selection |
| V0.7 | Native CUDA GEMV for selected formats |
| V0.8 | Kernel and memory layout optimization |
| V0.9 | End-to-end inference integration |
| V1.0 | Reproducible research release |

# 32. Future GEMV targets

The following targets apply to later native kernel development on the RTX 5060 Ti.

| Format | Nominal BPW | Ideal bandwidth speedup vs MXFP4 |
|---|---:|---:|
| MXT2-H2 | 2.00 | 2.125× |
| MXT2-DA2 | 2.00 | 2.125× |
| MXT2-H2-CB | 2.00 | 2.125× |
| MXQ-2.5 | 2.50 | 1.700× |
| MXQ-2.6 | 2.60 | 1.635× |
| MXT-H2.8 | 2.80 | 1.518× |

These are ideal storage-bandwidth ratios, not measured GPU speedups.

The practical performance target is to outperform optimized MXFP4 and NVFP4 GEMV while preserving competitive model quality.

Include actual metadata, alignment, decoding, activation processing, and kernel launch costs in later measurements.

# 33. Reporting requirements

Create:

- `V0.6.1.md`
- `V0.6.2.md`
- `V0.6.3.md`
- `V0.6.4.md`
- `V0.6.5.md`
- `V0.6.6.md`
- `V0.6.md`
- `SPECIFICATION_MXT2.md`
- `SPECIFICATION_MXQ.md`

Update `plan.md`.

Every report must contain:

- Implementation changes.
- Exact binary representation.
- Experimental methodology.
- Measured results.
- Comparisons with previous versions.
- GPU hours.
- Peak VRAM.
- Effective BPW.
- Quantization coverage.
- Statistical uncertainty.
- Failed experiments.
- Identified limitations.
- Reproduction commands.
- Recommendations.

Preserve all historical results.

Save raw machine-readable data and checkpoints where practical.

Do not fabricate measurements, omit unfavorable comparisons, or report proposed targets as achieved results.

# 34. Immediate implementation instructions

Begin by reading the entire repository and previous version reports.

Update `plan.md` to reflect V0.6.

Then:

1. Implement MXT2-H2 and MXT2-DA2.
2. Implement the legacy-compatible MXT2-H2-CB codebook.
3. Implement optimized integer vector codebooks.
4. Implement lossless H2.8-to-MXQ-2.6 conversion.
5. Verify binary correctness.
6. Run real-weight reconstruction benchmarks.
7. Run matched model perplexity evaluations.
8. Identify promising candidates before expensive QAT.
9. Apply student-aware sequential reconstruction.
10. Construct the final quality/storage Pareto frontier.
11. Select candidates for native CUDA development.

The central research question for V0.6 is:

**Can increasing the representational freedom of individual weights, through adaptive microscaling or vector codebooks, overcome the limitations of conventional ternary quantization while maintaining a 2-bit storage budget?**

The secondary research question is:

**Can compact quinary microscaling provide a practical alternative to FP4 inference at approximately 2.6 bits per weight, with significantly lower memory consumption and competitive GEMV performance?**

## V0.6 results

The [V0.6 report index](results/V0.6.md) links the measured results, raw records, and reproduction commands. Binary formats are defined in [SPECIFICATION_MXT2.md](SPECIFICATION_MXT2.md) and [SPECIFICATION_MXQ.md](SPECIFICATION_MXQ.md). Use the [matched quality comparison](results/V0.6.5.md) and [format decision](results/V0.6.6.md) before advancing the kernel roadmap.
