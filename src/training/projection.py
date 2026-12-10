"""Quantization-aware optimization over a bounded set of projection rows."""

import math

import numpy as np

from src.formats.codec import Encoded, _hierarchical_fields, dequantize, quantize
from src.formats.packing import pack_ternary, unpack_ternary
from src.formats.scales import fit_codebook, scale_table


def reconstruction_loss(weight, original, estimated, target, coefficients):
    import torch.nn.functional as F

    eps = 1e-12
    a, b, c = coefficients
    weight_error = (weight - original).square().mean() / original.square().mean().clamp_min(eps)
    output_error = (estimated - target).square().mean() / target.square().mean().clamp_min(eps)
    cosine_error = (1 - F.cosine_similarity(estimated, target, dim=-1)).mean()
    return a * weight_error + b * output_error + c * cosine_error


def distillation_loss(logits, teacher_logits, labels, hidden, teacher_hidden, temperature, coefficients):
    import torch.nn.functional as F

    a, b, c = coefficients
    ce = F.cross_entropy(logits, labels)
    student = F.log_softmax(logits / temperature, dim=-1)
    teacher = F.log_softmax(teacher_logits / temperature, dim=-1)
    kl = F.kl_div(student, teacher, reduction="batchmean", log_target=True) * temperature**2
    hidden_error = (hidden - teacher_hidden).square().mean() / teacher_hidden.square().mean().clamp_min(1e-12)
    return a * ce + b * kl + c * hidden_error


class H2Scales:
    """Fake-quantize codebook scales while keeping the serialized trits fixed."""

    def __init__(self, initial, device, *, train_global=False, train_ratio=False, train_codebook=False):
        import torch

        rows, cols = initial.shape
        self.shape = initial.shape
        self.format = initial.scale
        blocks = rows * math.ceil(cols / 40)
        packed, codes, bits, _ = _hierarchical_fields(initial, blocks, rows)
        table = scale_table(initial.scale, initial.learned)
        self.table = torch.as_tensor(table, dtype=torch.float32, device=device)
        self.learned = initial.learned
        if train_codebook and not self.learned:
            raise ValueError("training a codebook requires the learned scale representation")
        self.log_codebook = (torch.nn.Parameter(self.table.log()) if train_codebook else None)
        self.log_ratio = torch.nn.Parameter(torch.tensor(math.log(initial.ratio), device=device), requires_grad=train_ratio)
        self.trits = torch.as_tensor(unpack_ternary(packed).reshape(-1, 8, 5), dtype=torch.float32, device=device)
        self.bits = torch.as_tensor(bits.astype(bool), device=device)
        levels = table[codes].clip(min=table[table > 0].min() / 2)
        self.log_scale = torch.nn.Parameter(torch.as_tensor(np.log(levels), dtype=torch.float32, device=device))
        self.log_global = torch.nn.Parameter(torch.tensor(math.log(initial.global_scale), device=device), requires_grad=train_global)

    def ratio(self):
        return self.log_ratio.clamp(min=0., max=math.log(8.)).exp()

    def current_table(self):
        return self.log_codebook.exp().sort().values if self.log_codebook is not None else self.table

    def levels(self):
        import torch

        table = self.current_table()
        values = self.log_scale.exp()
        upper = torch.searchsorted(table.detach(), values.detach()).clamp(max=len(table) - 1)
        lower = (upper - 1).clamp_min(0)
        codes = upper.where(values.detach() - table[lower] > table[upper] - values.detach(), lower)
        stored = table[codes]
        return codes, stored + (values - values.detach())

    def weight(self):
        import torch

        _, levels = self.levels()
        factor = torch.where(self.bits, self.ratio(), 1.)
        values = self.trits * (self.log_global.exp() * levels[:, None] * factor)[..., None]
        return values.reshape(self.shape[0], -1)[:, :self.shape[1]]

    def reassign(self, original, importance):
        import torch
        import torch.nn.functional as F

        with torch.no_grad():
            padded = F.pad(original, (0, -original.shape[-1] % 40)).reshape(-1, 8, 5)
            weights = F.pad(importance.expand_as(original), (0, -original.shape[-1] % 40)).reshape_as(padded)
            basis = self.trits * (self.levels()[1] * self.log_global.exp())[:, None, None]
            self.bits = (((padded - basis * self.ratio()).square() - (padded - basis).square()) * weights).sum(-1) < 0

    def export(self):
        codes, _ = self.levels()
        trits = self.trits.detach().cpu().numpy().reshape(-1, 40)
        bits = np.packbits(self.bits.cpu().numpy(), axis=1, bitorder="little")
        payload = np.column_stack((pack_ternary(trits), codes.detach().cpu().numpy().astype(np.uint8), bits))
        learned = tuple(self.current_table().detach().cpu().tolist()) if self.learned else ()
        return Encoded(self.shape, "mxt-h2", payload.tobytes(), self.format, float(self.ratio().detach()),
                       float(self.log_global.detach().exp()), learned=learned)


def train_rows(weight, teacher_inputs, student_inputs, *, codec, stage, device, steps, batch, lr,
               refresh, mix, seed, coefficients, initial=None, scale="e4m4", ratio=2., train_ratio=False,
               target_values=None):
    import torch

    original = weight.to(device, dtype=torch.float32)
    importance = student_inputs.float().square().mean(dim=0).to(device)
    rng = np.random.default_rng(seed)
    source = original.cpu().numpy()
    if initial is not None:
        scale, ratio = initial.scale, initial.ratio
    learned = (initial.learned if initial is not None else fit_codebook(source)) if scale == "learned" else None

    def encode(matrix):
        return quantize(matrix, codec, method="fast", importance=importance.cpu().numpy(),
                        scale=scale, ratio=ratio, learned=learned)

    initial = initial or encode(source)
    if stage == "scale":
        state = H2Scales(initial, device, train_global=True, train_ratio=train_ratio, train_codebook=scale == "learned")
        parameters = [state.log_scale, state.log_global, state.log_ratio]
        if state.log_codebook is not None:
            parameters.append(state.log_codebook)
    else:
        latent = torch.nn.Parameter(torch.as_tensor(dequantize(initial, dtype=np.float32), device=device))
        parameters = [latent]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.)
    fake = None
    history = []
    visited = np.zeros(len(student_inputs), dtype=bool)
    for i in range(steps):
        rows = rng.integers(len(student_inputs), size=batch)
        visited[rows] = True
        x = student_inputs[rows].to(device, dtype=torch.float32)
        target = (teacher_inputs[rows].to(device, dtype=torch.float32) @ original.T if target_values is None
                  else target_values[rows].to(device, dtype=torch.float32))
        if stage == "scale":
            if i % refresh == 0:
                state.reassign(original, importance)
            effective = state.weight()
        else:
            if i % refresh == 0:
                packet = encode(latent.detach().cpu().numpy())
                fake = torch.as_tensor(dequantize(packet, dtype=np.float32), device=device)
            progress = mix + (1 - mix) * (i + 1) / steps
            effective = latent + (progress * (fake - latent)).detach()
        loss = reconstruction_loss(effective, original, x @ effective.T, target, coefficients)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if i in {0, steps - 1}:
            history.append(float(loss.detach()))
    if stage == "scale":
        state.reassign(original, importance)
        result = state.export()
    else:
        result = encode(latent.detach().cpu().numpy())
    return result, {"tokens": steps * batch, "unique_cached_tokens_seen": int(visited.sum()), "loss_endpoints": history,
                    "optimizer": "AdamW", "learning_rate": lr, "weight_decay": 0.}
