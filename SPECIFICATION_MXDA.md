# MX-DA archive profile

MX-DA version 1 uses the existing MXW1 directory and part readers. An archive selects one uniform encoding for each complete tensor from matching revisions and inventories of the same source checkpoint. Individual part encodings are inherited unchanged from their chosen tiers.

## Manifest and numerical layout

- The manifest stores `version=1`, `format="mx-da"`, `granularity="tensor"`, the source and revision, parameter counts and quantized coverage, the total and active-text payload bytes, total dictionary bytes, and the ordered tensor inventory.
- Each tensor entry stores its source name, shape and dtype, local encoding, `tier` provenance label, byte offset and byte length in `weights.bin`. For a quantized tensor, `parts` is the ordered list of complete MXW1 part lengths. The parts cover consecutive rows with the original shape, scale layout and normalization. Raw tensors use the original byte representation.
- Tensor-local scale and alphabet parameters remain in the format-specific MXW1 metadata. A dictionary referenced by `scalar_table` or `vector_table` resides in `scalar-codebooks.bin` or `codebooks.bin`. The reference stores a byte offset and length. Byte-identical tables can share a range in the same sidecar.
- There is one dispatch per tensor. A reader uses the tensor's encoding to select its decoder. The archive uses the model configuration and tokenizer assets for the pinned revision. The tied input embedding and output head reference the same source tensor.

A composer checks the exact source inventory, source revision and model configuration. It copies each chosen payload into a new staging directory, writes relocated sidecar references and counts the serialized manifest and all shipped assets before publication. Raw weights, scale padding, part headers and dictionaries count toward the archive budget. The archive path is published only after the physical byte total matches the calculated total.

## Allocation and accounting

The reference profiles are labeled 2.6, 2.8, 3.0 and 3.2 with full archive budgets of 2.65, 2.85, 3.05 and 3.25 BPW respectively. These labels denote budget profiles. Exact BPW is eight times the archived bytes divided by all source elements. Text-only inventory includes inactive MTP tensors if retained. Active-text figures include the ranges and dictionaries used by the language path.

The experimental allocator supports family, layer and tensor constraints. Its solver uses a Lagrangian size penalty followed by feasible upgrades ordered by estimated loss reduction per byte. Format decode cost is a separate optional objective. Row-group, tile and superblock selectors are proposals for future experiments.

See [MXQ](SPECIFICATION_MXQ.md), [MX7 and INT3](SPECIFICATION_MX7.md), [MXT2 vector formats](SPECIFICATION_MXT2.md), and the [V0.7.4 report](results/V0.7.4.md).
