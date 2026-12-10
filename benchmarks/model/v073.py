"""Screen compact quinary and septenary microscaling layouts."""

from dataclasses import replace

from . import v071


def presets():
    old = v071.variants()
    configurations = {key: old[key] for key in (
        "q5-3x7-g45-s8", "q5-6x14-g24-s6", "q5-6x14-g36-s8", "mx7-g20-learned", "mx7-g80-learned", "int3-g40")}
    for width, bits in ((12, 4), (18, 4), (24, 4), (24, 6), (30, 6), (36, 6), (36, 8), (48, 8)):
        base = old["q5-6x14-g24-s6"]
        layout = replace(base.layout, group=width, scale_bits=bits, scale="e4m4" if bits == 8 else "log-relative")
        configurations[f"mxq-g{width}-s{bits}"] = replace(base, layout=layout)
    for width, bits in ((24, 4), (24, 6), (36, 6), (48, 6), (48, 8), (60, 8), (96, 8)):
        base = old["mx7-g80-learned"]
        layout = replace(base.layout, group=width, packing="6x17", scale_bits=bits,
                         scale="e4m4" if bits == 8 else "log-relative")
        configurations[f"mx7-g{width}-s{bits}"] = replace(base, layout=layout)
    return configurations


if __name__ == "__main__":
    v071.main(presets(), prefix="v073")
