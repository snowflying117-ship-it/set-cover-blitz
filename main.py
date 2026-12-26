#!/usr/bin/env python3
"""Exact minimum set cover, least CPU wins (make.fun set-cover-blitz).

Reads a batch from /input/<id>.in and writes one answer per instance to
/output/<id>.out (the minimum number of subsets covering {0..U-1}, or -1).
With no /input file it falls back to stdin/stdout, for the public sample.

Method, per instance (U <= 40, M <= 64, subsets as Python int bitmasks):
  * drop empty/duplicate/dominated subsets (a subset of another never helps);
  * force essential subsets (an element in exactly one subset) and repeat;
  * lower bound: max of ceil(|uncovered| / largest subset) and a packing
    bound (elements pairwise sharing no subset each need their own subset);
  * upper bound: the greedy cover;
  * IDA*: depth-first decision search "cover in k subsets?" for
    k = lower bound, lower bound + 1, ... branching on the uncovered
    element contained in the fewest subsets, best-gain branch first,
    dominated branches dropped, failed uncovered masks memoised;
  * if that search passes a small node budget, first compute dual-feasible
    element weights (maximise sum of weights subject to every subset's
    total weight <= 1, by momentum penalty gradient), which give a much
    stronger bound at every node: the weights of the still-uncovered
    elements, summed through precomputed chunk tables, must fit in k.
"""

import os
import sys

NODE_BUDGET = 120  # cheap-search nodes before computing dual weights


class _Budget(Exception):
    pass


def solve(U, masks):
    full = (1 << U) - 1
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1

    forced = 0
    uncovered = full
    masks = [m for m in set(masks) if m]
    if full in masks:
        return 1

    # Essential-subset reduction: an element in one subset forces that subset.
    while uncovered:
        masks = [m & uncovered for m in masks]
        masks = [m for m in set(masks) if m]
        # Dominance: sorted by size descending, drop subsets of a kept set.
        masks.sort(key=int.bit_count, reverse=True)
        kept = []
        for m in masks:
            for k in kept:
                if m | k == k:
                    break
            else:
                kept.append(m)
        masks = kept
        if uncovered in masks:
            return forced + 1
        freq = [0] * U
        owner = [0] * U
        for m in masks:
            x = m
            while x:
                b = x & -x
                e = b.bit_length() - 1
                freq[e] += 1
                owner[e] = m
                x ^= b
        pick = 0
        x = uncovered
        while x:
            b = x & -x
            e = b.bit_length() - 1
            if freq[e] == 1:
                pick = owner[e]
                break
            x ^= b
        if not pick:
            break
        forced += 1
        uncovered &= ~pick
        masks.remove(pick)
    if not uncovered:
        return forced

    bits = uncovered.bit_count()
    max_size = 0
    by_elem = [[] for _ in range(U)]
    conflict = [0] * U  # elements sharing a subset with e (incl. e itself)
    set_elems = []
    for m in masks:
        s = m.bit_count()
        if s > max_size:
            max_size = s
        els = []
        x = m
        while x:
            b = x & -x
            e = b.bit_length() - 1
            els.append(e)
            by_elem[e].append(m)
            conflict[e] |= m
            x ^= b
        set_elems.append(els)
    for lst in by_elem:
        lst.sort(key=int.bit_count, reverse=True)
    elems = [e for e in range(U) if uncovered >> e & 1]
    freq_len = [len(by_elem[e]) for e in range(U)]
    conflict_size = [(conflict[e] & uncovered).bit_count() for e in range(U)]
    freq_order = sorted(elems, key=freq_len.__getitem__)
    pack_order = sorted(elems, key=conflict_size.__getitem__)

    def packing(unc, cap):
        """Greedy maximal packing; returns > cap early once exceeded."""
        blocked = 0
        cnt = 0
        for e in pack_order:
            b = 1 << e
            if unc & b and not blocked & b:
                cnt += 1
                if cnt > cap:
                    return cnt
                blocked |= conflict[e]
        return cnt

    lower = -(-bits // max_size)
    p = packing(uncovered, bits)
    if p > lower:
        lower = p

    # Greedy upper bound.
    upper = 0
    unc = uncovered
    while unc:
        best_gain = -1
        best = 0
        for m in masks:
            g = (m & unc).bit_count()
            if g > best_gain:
                best_gain = g
                best = m
        unc &= ~best
        upper += 1
    if lower >= upper:
        return forced + upper

    failed = {}  # uncovered mask -> largest k proven impossible
    nodes = [0]
    tables_box = [None]  # dual-weight chunk tables, once computed

    def wsum(unc):
        t0, t1, t2, t3 = tables_box[0]
        return (t0[unc & 1023] + t1[(unc >> 10) & 1023]
                + t2[(unc >> 20) & 1023] + t3[unc >> 30])

    def can(unc, k):
        if not unc:
            return True
        if k == 1:
            for m in masks:
                if m & unc == unc:
                    return True
            return False
        if failed.get(unc, -1) >= k:
            return False
        nodes[0] += 1
        tables = tables_box[0]
        if tables is None:
            if nodes[0] > NODE_BUDGET:
                raise _Budget
            if -(-unc.bit_count() // max_size) > k:
                return False
            if packing(unc, k) > k:
                return False
        else:
            if wsum(unc) > k + 1e-9:
                return False
            if packing(unc, k) > k:
                return False
        # Branch on the uncovered element in the fewest subsets.
        for e in freq_order:
            if unc >> e & 1:
                break
        branches = []
        rs = []
        for m in by_elem[e]:
            r = m & unc
            for r2 in rs:
                if r | r2 == r2:
                    break
            else:
                # Rank branches by what they newly cover: element count in
                # the cheap search, dual weight once weights exist.
                gain = r.bit_count() if tables is None else wsum(r)
                branches.append((gain, m))
                rs.append(r)
        branches.sort(reverse=True)
        for _, m in branches:
            if can(unc & ~m, k - 1):
                return True
        if failed.get(unc, -1) < k:
            failed[unc] = k
        return False

    proven = lower - 1  # largest k already proven impossible
    try:
        for k in range(lower, upper):
            if can(uncovered, k):
                return forced + k
            proven = k
        return forced + upper
    except _Budget:
        pass

    # Dual-feasible element weights by momentum penalty gradient on
    # max sum(w) subject to every subset's weight load <= 1 and w >= 0.
    avg = sum(len(s) for s in set_elems) / len(set_elems)
    w = [0.0] * U
    base_grad = [0.0] * U
    for e in elems:
        w[e] = 1.0 / avg
        base_grad[e] = 1.0
    vel = [0.0] * U
    for it in range(40):
        grad = base_grad[:]
        for els in set_elems:
            s = 0.0
            for e in els:
                s += w[e]
            excess = s - 1.0
            if excess > 0:
                g = 10.0 * excess
                for e in els:
                    grad[e] -= g
        step = 0.015 / (1 + it * 0.03)
        for e in elems:
            vel[e] = 0.85 * vel[e] + step * grad[e]
            v = w[e] + vel[e]
            w[e] = v if v > 0 else 0.0
    scale = 1.0
    for els in set_elems:
        s = 0.0
        for e in els:
            s += w[e]
        if s > scale:
            scale = s
    if scale > 1.0:
        w = [x / scale for x in w]

    # Chunk tables of weight sums, 10 element bits per chunk, so the bound
    # at a search node is four table lookups.
    tables = []
    for c in range(4):
        base = c * 10
        tab = [0.0] * 1024
        for sub in range(1, 1024):
            b = sub & -sub
            e = base + b.bit_length() - 1
            tab[sub] = tab[sub ^ b] + (w[e] if e < U else 0.0)
        tables.append(tab)
    tables_box[0] = tuple(tables)

    root_w = wsum(uncovered)
    lb2 = int(root_w - 1e-9)
    if root_w - 1e-9 > lb2:
        lb2 += 1
    if lb2 > lower:
        lower = lb2
    if proven + 1 > lower:
        lower = proven + 1
    if lower >= upper:
        return forced + upper
    for k in range(lower, upper):
        if can(uncovered, k):
            return forced + k
    return forced + upper


def run(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 1
    out = []
    for _ in range(nums[0]):
        U, M = nums[pos], nums[pos + 1]
        pos += 2
        masks = []
        for _ in range(M):
            k = nums[pos]
            pos += 1
            m = 0
            for e in nums[pos:pos + k]:
                m |= 1 << e
            pos += k
            masks.append(m)
        out.append(str(solve(U, masks)))
    return "\n".join(out) + "\n"


def main():
    in_dir = "/input"
    names = []
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if names:
        os.makedirs("/output", exist_ok=True)
        for name in names:
            with open(os.path.join(in_dir, name), "rb") as f:
                answer = run(f.read())
            with open(os.path.join("/output", name[:-3] + ".out"), "w") as f:
                f.write(answer)
    else:
        sys.stdout.write(run(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
