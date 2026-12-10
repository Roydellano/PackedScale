"""Train serialized microscaling scales with fixed integer weight assignments."""

from dataclasses import replace
import math

import numpy as np
import torch

from src.formats.quinary import canonicalize_zero_scales, quinary_fields
from src.formats.scales import scale_table
from src.formats.second_gen import vector_fields, vector_table


class FixedBlockScales(torch.nn.Module):
    def __init__(self, packets, device):
        super().__init__()
        if not packets:
            raise ValueError("scale training requires archived packets")
        first = packets[0]
        if (first.format not in {"mxq-2.6", "mxt2-h2-cb"} or first.vector_dtype != "i1"
                or any(p.per_channel or p.shape[1] != first.shape[1]
                       or (p.format, p.scale, p.learned, p.ratio, p.global_scale, p.vectors, p.vector_dtype) !=
                       (first.format, first.scale, first.learned, first.ratio, first.global_scale,
                        first.vectors, first.vector_dtype) for p in packets)):
            raise ValueError("training requires integer MXQ-2.6 or H2-CB packets with common tensor metadata")
        self.packets = packets
        self.cols = first.shape[1]
        self.rows = sum(packet.shape[0] for packet in packets)
        self.blocks_per_row = math.ceil(self.cols / 40)
        if first.format == "mxq-2.6":
            self.stride = 13
            fields = [quinary_fields(packet, packet.shape[0] * self.blocks_per_row) for packet in packets]
            digits, codes = [np.concatenate(pieces) for pieces in zip(*fields)]
            symbols = digits.astype(np.int8) - 2
        else:
            self.stride = 10
            fields = [vector_fields(packet.payload, packet.shape[0] * self.blocks_per_row) for packet in packets]
            indices, codes = [np.concatenate(pieces) for pieces in zip(*fields)]
            symbols = vector_table(first)[indices].reshape(-1, 40)
        table = scale_table(first.scale, first.learned)
        self.register_buffer("signs", torch.from_numpy(np.sign(symbols)).to(device))
        self.register_buffer("high", torch.from_numpy(np.abs(symbols) == 2).to(device))
        self.register_buffer("table", torch.from_numpy(table.astype(np.float32)).to(device))
        self.ratio = first.ratio
        self.global_scale = first.global_scale
        # An additive offset keeps the stored zero scale differentiable.
        self.offset = float(table[table > 0].min())
        self.maximum = math.log1p(float(table[-1]) / self.offset)
        log_scales = np.log1p(table[codes] / self.offset)
        self.scales = torch.nn.Parameter(torch.as_tensor(log_scales, dtype=torch.float32, device=device))

    def levels(self):
        proposed = torch.expm1(self.scales.clamp(min=0., max=self.maximum)) * self.offset
        upper = torch.searchsorted(self.table, proposed.detach()).clamp(max=len(self.table)-1)
        lower = (upper-1).clamp_min(0)
        selected = torch.where(proposed.detach()-self.table[lower] > self.table[upper]-proposed.detach(), upper, lower)
        return selected, self.table[selected] + (proposed-proposed.detach())

    def weight(self):
        amps = self.levels()[1][:, None]
        amplitudes = amps * torch.where(self.high, self.ratio, 1.) * self.global_scale
        return (self.signs * amplitudes).view(self.rows, -1)[:, :self.cols]

    @torch.no_grad()
    def export(self):
        codes = self.levels()[0].cpu().numpy().astype(np.uint8)
        output = []
        start = 0
        for packet in self.packets:
            count = packet.shape[0] * self.blocks_per_row
            rows = np.frombuffer(packet.payload, dtype=np.uint8).reshape(count, self.stride).copy()
            rows[:, -1] = codes[start:start+count]
            updated = replace(packet, payload=rows.tobytes())
            if packet.format == "mxq-2.6":
                updated, _ = canonicalize_zero_scales(updated)
            output.append(updated)
            start += count
        return output


def apply_mlp(states, formats, activation):
    gate, up, down = formats
    return torch.nn.functional.linear(
        activation(torch.nn.functional.linear(states, gate.weight())) * torch.nn.functional.linear(states, up.weight()),
        down.weight())
