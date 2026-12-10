"""Accumulate empirical activation second moments without storing activations."""

from contextlib import ExitStack


def decoder(model):
    base = model.base_model
    return getattr(base, "language_model", base)


def diagonal_statistics(model, windows, *, prefix=None, stop_at=None, output_head=True):
    import torch

    sums = {}
    counts = {}

    def add(name, x):
        x = x.detach().reshape(-1, x.shape[-1]).float()
        second_moment = x.square().sum(dim=0)
        if name in sums:
            sums[name].add_(second_moment)
            counts[name] += len(x)
        else:
            sums[name] = second_moment
            counts[name] = len(x)

    def hook(name):
        def collect(module, inputs):
            add(name, inputs[0])
        return collect

    base = decoder(model)
    output = model.get_output_embeddings()
    inputs = model.get_input_embeddings()
    output_name = next((name for name, module in model.named_modules() if module is output), None)
    input_name = next((name for name, module in model.named_modules() if module is inputs), None)
    used = 0

    class CalibrationPrefixComplete(Exception):
        pass

    def stop(module, inputs):
        raise CalibrationPrefixComplete

    with ExitStack() as handles, torch.inference_mode():
        if stop_at is not None:
            handles.callback(stop_at.register_forward_pre_hook(stop, prepend=True).remove)
        for name, module in model.named_modules():
            if (isinstance(module, torch.nn.Linear) and module is not output
                    and (prefix is None or name.startswith(prefix + "."))):
                handles.callback(module.register_forward_pre_hook(hook(name + ".weight")).remove)
        for ids in windows:
            tokens = torch.as_tensor(ids, device=model.device, dtype=torch.long)[None]
            try:
                result = base(input_ids=tokens, use_cache=False, return_dict=True)
            except CalibrationPrefixComplete:
                pass
            else:
                if output_head and output_name:
                    add(output_name + ".weight", result.last_hidden_state)
            used += 1
    if output_head and output_name and input_name and output.weight is inputs.weight:
        name = output_name + ".weight"
        sums[input_name + ".weight"] = sums[name]
        counts[input_name + ".weight"] = counts[name]
    return {name: (value / counts[name]).cpu().numpy() for name, value in sums.items()}, used
