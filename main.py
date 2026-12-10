#!/usr/bin/env python3
"""Shortest Path Blitz: fastest solver (make.fun).

Reads the single case file in /input/<id>.in and writes one answer per
query to /output/<id>.out. Python 3.13, standard library only.

Method: group the queries by source and run Dijkstra (heapq) once per
distinct source, stopping as soon as every target of that source has been
settled (popped from the heap with its final distance). Parallel edges are
deduplicated keeping the minimum weight per (u, v) pair. All weights are
exact Python integers -- never floats, so answers past 2**53 stay exact.
"""

import os
from heapq import heappop, heappush


def solve(nums):
    n = nums[0]
    m = nums[1]
    q = nums[2]

    # Queries first (they sit after the edges): parse them while reading.
    # Layout: 3 header ints, then 3 ints per edge, then 2 ints per query.
    ans = [-1] * q
    by_src = {}
    if m == 0:
        # No edges at all: only s == t can be answered.
        base = 3
        for qi in range(q):
            s = nums[base]
            t = nums[base + 1]
            base += 2
            if s == t:
                ans[qi] = 0
        return ans

    # Deduplicate parallel edges, keeping the minimum weight per (u, v).
    # Key u * n + v is unique for 0 <= v < n.
    best = {}
    idx = 3
    for _ in range(m):
        u = nums[idx]
        v = nums[idx + 1]
        w = nums[idx + 2]
        idx += 3
        k = u * n + v
        prev = best.get(k)
        if prev is None or w < prev:
            best[k] = w

    adj = [[] for _ in range(n)]
    for k, w in best.items():
        u, v = divmod(k, n)
        adj[u].append((v, w))

    for qi in range(q):
        s = nums[idx]
        t = nums[idx + 1]
        idx += 2
        if s == t:
            ans[qi] = 0
        else:
            lst = by_src.get(s)
            if lst is None:
                by_src[s] = [(qi, t)]
            else:
                lst.append((qi, t))

    if not by_src:
        return ans

    # Versioned distance arrays: no O(N) reset per source. dist[v] is only
    # meaningful while seen[v] == mark for the current source.
    dist = [0] * n
    seen = [0] * n
    mark = 0

    for s, qlist in by_src.items():
        mark += 1
        targets = {}
        for qi, t in qlist:
            lst = targets.get(t)
            if lst is None:
                targets[t] = [qi]
            else:
                lst.append(qi)
        remaining = len(targets)

        dist[s] = 0
        seen[s] = mark
        heap = [(0, s)]
        push = heappush
        pop = heappop
        while heap and remaining:
            d, u = pop(heap)
            # Stale-entry check: a node may be pushed several times, and
            # only the pop matching its current best distance is real.
            # (No seen[] check is needed here: every heap entry is pushed
            # only after seen[v] is set to this source's mark, and the heap
            # is fresh per source, so seen[u] is always the current mark.)
            if d != dist[u]:
                continue
            tgt = targets.get(u)
            if tgt is not None:
                for qi in tgt:
                    ans[qi] = d
                remaining -= 1
                if remaining == 0:
                    break
            for v, w in adj[u]:
                nd = d + w
                if seen[v] != mark or nd < dist[v]:
                    seen[v] = mark
                    dist[v] = nd
                    push(heap, (nd, v))

    return ans


def main(input_dir="/input", output_dir="/output"):
    names = os.listdir(input_dir)
    in_name = None
    for name in names:
        if name.endswith(".in"):
            in_name = name
            break
    if in_name is None:
        in_name = names[0]
    in_path = os.path.join(input_dir, in_name)
    with open(in_path, "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    ans = solve(nums)
    os.makedirs(output_dir, exist_ok=True)
    out_name = in_name[:-3] + ".out" if in_name.endswith(".in") else in_name + ".out"
    out_path = os.path.join(output_dir, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(map(str, ans)))
        f.write("\n")


if __name__ == "__main__":
    main()
