"""Weighted vector assignment, residual fitting, and bounded scale search."""

import numpy as np


def scores(x, w, book):
    return 2 * ((x * w) @ book.T) - w @ (book.square().T)


def assign(x, w, books, mode, *, search="beam"):
    import torch

    if mode == "product":
        width = books[0].shape[1]
        indices = [scores(x[:, i:i + width], w[:, i:i + width], book).argmax(1)
                   for i, book in zip(range(0, x.shape[1], width), books, strict=True)]
        return indices, torch.cat([book[index] for book, index in zip(books, indices, strict=True)], dim=1)
    if mode == "flat":
        index = scores(x, w, books[0]).argmax(1)
        return [index], books[0][index]
    if search == "exact":
        if len(books) != 2 or len(books[0]) * len(books[1]) > 65536:
            raise ValueError("exhaustive additive search requires two books and at most 65,536 pairs")
        pairs = (books[0][:, None] + books[1][None]).flatten(0, 1)
        batch = max(1, 2_000_000 // len(pairs))
        index = torch.cat([scores(x[i:i+batch], w[i:i+batch], pairs).argmax(1)
                           for i in range(0, len(x), batch)])
        return [index // len(books[1]), index % len(books[1])], pairs[index]
    if search not in ("beam", "coordinate", "residual"):
        raise ValueError("invalid additive search")
    indices = []
    residual = x
    if search == "beam" and len(books) == 2:
        left, right = books
        index = scores(x, w, left).topk(min(4, len(left)), dim=1).indices
        remaining = (x[:, None] - left[index]).reshape(-1, x.shape[1])
        importance = w.repeat_interleave(index.shape[1], dim=0)
        second = scores(remaining, importance, right).argmax(1).reshape_as(index)
        error = ((x[:, None] - left[index] - right[second]).square() * w[:, None]).sum(2)
        best = error.argmin(1, keepdim=True)
        indices = [index.gather(1, best).ravel(), second.gather(1, best).ravel()]
        return indices, left[indices[0]] + right[indices[1]]
    for book in books:
        index = scores(residual, w, book).argmax(1)
        indices.append(index)
        residual = residual - book[index]
    if search == "coordinate":
        for _ in range(2):
            for j, book in enumerate(books):
                residual = residual + book[indices[j]]
                indices[j] = scores(residual, w, book).argmax(1)
                residual = residual - book[indices[j]]
    return indices, x - residual


def fit_book(values, importance, entries, *, device="cpu", seed=1729, iterations=4, symmetric=False,
             integer=False, bias=0., populations=None):
    import torch

    x = torch.as_tensor(values, device=device, dtype=torch.float32)
    w = torch.as_tensor(importance, device=device, dtype=torch.float32)
    rng = np.random.default_rng(seed)
    half = entries // 2 if symmetric else entries
    book = x[rng.choice(len(x), half, replace=len(x) < half)].clone()
    if populations is not None:
        groups = torch.as_tensor(populations, device=device, dtype=torch.long)
        size = int(np.max(populations)) + 1
    target = x
    for _ in range(iterations + 1):
        if integer:
            book = (book * 16.).round().clamp(-127, 127) / 16.
        else:
            book = book.to(torch.float16).float()
        full = torch.cat((book, -book)) if symmetric else book
        batch = max(1, min(8192, 2_000_000 // entries))
        index = torch.cat([scores(target[i:i+batch], w[i:i+batch], full).argmax(1)
                           for i in range(0, len(x), batch)])
        if _ == iterations:
            return full.cpu().numpy()
        if bias and populations is not None:
            # Aggregate all coordinates of each sampled output row into one signed mean.
            residual = (full[index] - x).mean(1)
            signed = torch.zeros(size, device=device).index_add_(0, groups, residual)
            counts = torch.bincount(groups, minlength=size).clamp_min(1)
            target = x - (bias * signed / counts)[groups, None]
        direction = torch.where(index < half, 1., -1.)[:, None] if symmetric else 1.
        category = index % half
        mass = torch.zeros_like(book).index_add_(0, category, w)
        total = torch.zeros_like(book).index_add_(0, category, target * w * direction)
        book = torch.where(mass > 0, total / mass.clamp_min(1e-20), book)


def quantize_vectors(x, w, layout, books, grid, *, device, method):
    import torch

    vectors = layout.group // layout.dimension
    books = [torch.as_tensor(book, device=device) for book in books]
    grid = torch.as_tensor(grid, dtype=torch.float32, device=device)
    pairs = (len(books[0]) * len(books[1]) if layout.mode == "additive" and method == "exact"
             else max(map(len, books)) * (4 if layout.mode == "additive" else 1))
    chunk = max(1, 2_500_000 // (vectors * pairs))
    all_codes = []
    all_indices = [[] for _ in books]
    for start in range(0, len(x), chunk):
        a = torch.as_tensor(x[start:start+chunk], dtype=torch.float32, device=device)
        weight = torch.as_tensor(w[start:start+chunk], dtype=torch.float32, device=device)
        norm = ((a.square() * weight).sum(1) / weight.sum(1).clamp_min(1e-20)).sqrt()
        best_error = torch.full_like(norm, torch.inf)
        best_code = torch.zeros_like(norm, dtype=torch.long)
        best_indices = [torch.zeros((len(a), vectors), device=device, dtype=torch.long) for _ in books]

        def consider(code):
            nonlocal best_error, best_code, best_indices
            scale = grid[code, None]
            normalized = (a / scale.clamp_min(1e-20)).reshape(-1, layout.dimension)
            search = "beam" if method == "fast" else method
            index, q = assign(normalized, weight.reshape_as(normalized), books, layout.mode, search=search)
            q = q.reshape_as(a)
            error = ((a - q * scale).square() * weight).sum(1)
            better = error < best_error
            best_error = torch.where(better, error, best_error)
            best_code = torch.where(better, code, best_code)
            best_indices = [torch.where(better[:, None], i.reshape(len(a), vectors), old)
                            for i, old in zip(index, best_indices, strict=True)]
            numerator = (q * a * weight).sum(1).clamp_min(0.)
            return numerator / (q.square() * weight).sum(1).clamp_min(1e-20)

        if method == "exact":
            for code in range(len(grid)):
                consider(torch.full_like(best_code, code))
        else:
            def nearest_scale(value):
                right = torch.searchsorted(grid, value.contiguous()).clamp(0, len(grid)-1)
                left = (right - 1).clamp_min(0)
                return torch.where(value - grid[left] <= grid[right] - value, left, right)

            for multiplier in (.75, 1., 1.28):
                adjusted = consider(nearest_scale(norm * multiplier))
                consider(nearest_scale(adjusted))
        all_codes.append(best_code.cpu().numpy().astype(np.uint8))
        for index, result in zip(best_indices, all_indices, strict=True):
            result.append(index.cpu().numpy().ravel().astype(np.uint16))
    return np.concatenate(all_codes), [np.concatenate(indices) for indices in all_indices]
