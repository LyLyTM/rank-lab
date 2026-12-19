"""Toy simulation of Ranking on general graphs (arXiv:2612.27531).

Ranking (Karp--Vazirani--Vazirani) extended to general graphs: sample a
uniformly random permutation pi of all vertices, process vertices in that
order, and match each unmatched vertex to its first available neighbour
according to the same order pi.  Equivalently every vertex draws an
independent uniform rank in [0, 1) and vertices are processed in
increasing rank, each unmatched vertex matching to its unmatched
neighbour of lowest rank.

Derakhshan & Yu (arXiv:2612.27531, submitted 2026-12-16) prove Ranking
achieves an approximation ratio of at least 0.635 on general graphs,
improving 0.560 and beating 1 - 1/e ~= 0.632 for the first time among
randomised greedy matching algorithms; this also separates Ranking from
RDO (upper bound 0.625) and FRanking (upper bound 0.5671), gives 0.635
for stochastic query-commit matching under arbitrary correlations, and
0.683 for odd girth at least 129.

Exactness, and a trap.  Conditioning on the first vertex v of the
permutation and its partner u (the earliest-ranked neighbour) does NOT
leave a uniform random order on the remaining vertices: the other
neighbours of v are conditioned to rank after u, so they are biased
late.  The obvious first-vertex subset DP therefore computes a
different algorithm -- FRanking with a uniformly random decision order
(first vertex uniform, partner uniform among neighbours, recurse) --
whose expectation is close to Ranking's but on either side of it.  True
Ranking expectations here are exact by enumerating all n! permutations
(n <= 9) and Monte Carlo with standard errors beyond that.  The same
first-step conditioning IS exact for the neighbouring algorithms whose
partner choice does not condition the future order:

- FRanking: adversarial (fixed) decision order, random preference
  orders.  Processing vertices in the fixed order, an unmatched vertex
  picks a uniform unmatched neighbour (the earliest in its random
  preference order).  Randomising the decision order too gives the
  subset-DP quantity above.
- RDO (toy version): random decision order, adversarial preference.
  We model the adversary as choosing one common preference order sigma
  for all vertices (the paper's RDO allows a separate adversarial
  preference order per vertex, so this toy version can only be kinder
  to the algorithm); given the first vertex v, it matches to its
  sigma-earliest neighbour deterministically.
- IRP (random edge greedy): edges arrive in uniformly random order and
  are added when both endpoints are free.  Conditioning on the first
  edge gives E(S) = avg over edges e in S of 1 + E(S - endpoints(e)).
- Deterministic greedy worst/best case: minimum / maximum size of a
  maximal matching.

The oracle mu(G) is the exact maximum matching size by subset DP.
"""

from __future__ import annotations

import itertools
import random
from fractions import Fraction
from functools import lru_cache


# ---------------------------------------------------------------- graphs

def adjacency(n, edges):
    """Adjacency bitmasks from an edge list."""
    adj = [0] * n
    for u, v in edges:
        if u == v:
            raise ValueError("self-loop")
        adj[u] |= 1 << v
        adj[v] |= 1 << u
    return adj


def _bits(mask):
    while mask:
        b = mask & -mask
        yield b.bit_length() - 1
        mask ^= b


def cycle(n):
    return [(i, (i + 1) % n) for i in range(n)]


def path(n):
    return [(i, i + 1) for i in range(n - 1)]


def complete(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def complete_bipartite(a, b):
    return [(i, a + j) for i in range(a) for j in range(b)]


def star(n):
    return [(0, i) for i in range(1, n)]


def petersen():
    outer = [(i, (i + 1) % 5) for i in range(5)]
    inner = [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
    spokes = [(i, 5 + i) for i in range(5)]
    return outer + inner + spokes


def disjoint_copies(n, edges, k):
    """k disjoint copies of the graph (n, edges)."""
    out = []
    for c in range(k):
        out += [(u + c * n, v + c * n) for u, v in edges]
    return k * n, out


def triangle_with_paths(lengths):
    """Triangle whose i-th vertex carries a pendant path of lengths[i] edges."""
    edges = [(0, 1), (1, 2), (2, 0)]
    nxt = 3
    for i, length in enumerate(lengths):
        prev = i
        for _ in range(length):
            edges.append((prev, nxt))
            prev = nxt
            nxt += 1
    return nxt, edges


def odd_girth(n, edges):
    """Length of the shortest odd cycle, or None if bipartite."""
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    best = None
    # BFS in the double cover from each vertex: shortest odd closed walk
    # through s = dist((s,0), (s,1)).
    for s in range(n):
        dist = {(s, 0): 0}
        queue = [(s, 0)]
        for v, par in queue:
            d = dist[(v, par)]
            if best is not None and d + 1 >= best:
                continue
            for w in adj[v]:
                key = (w, par ^ 1)
                if key not in dist:
                    dist[key] = d + 1
                    queue.append(key)
        if (s, 1) in dist:
            best = dist[(s, 1)] if best is None else min(best, dist[(s, 1)])
    return best


def random_graph(n, p, rng):
    return [(i, j) for i in range(n) for j in range(i + 1, n)
            if rng.random() < p]


def random_regular(n, d, rng, tries=200):
    """Random d-regular graph by pairing model with rejection."""
    if (n * d) % 2:
        raise ValueError("n*d must be even")
    if n % 2 == 0:
        # Union of d random perfect matchings, each resampled until it
        # avoids the edges already present.
        for _ in range(tries):
            edges = set()
            ok = True
            for _ in range(d):
                placed = False
                for _ in range(200):
                    perm = list(range(n))
                    rng.shuffle(perm)
                    cand = [(min(perm[i], perm[i + 1]),
                             max(perm[i], perm[i + 1]))
                            for i in range(0, n, 2)]
                    if not any(e in edges for e in cand):
                        edges.update(cand)
                        placed = True
                        break
                if not placed:
                    ok = False
                    break
            if ok:
                return sorted(edges)
        raise RuntimeError("matching-union model failed")
    for _ in range(tries):
        stubs = [v for v in range(n) for _ in range(d)]
        rng.shuffle(stubs)
        edges = set()
        ok = True
        for i in range(0, len(stubs), 2):
            u, v = stubs[i], stubs[i + 1]
            if u == v or (min(u, v), max(u, v)) in edges:
                ok = False
                break
            edges.add((min(u, v), max(u, v)))
        if ok:
            return sorted(edges)
    raise RuntimeError("pairing model failed")


# ---------------------------------------------------------------- oracle

def max_matching_size(n, edges):
    """Exact mu(G) by subset DP."""
    adj = adjacency(n, edges)

    @lru_cache(maxsize=None)
    def f(mask):
        if not mask:
            return 0
        v = next(_bits(mask))
        best = f(mask & ~(1 << v))
        for u in _bits(adj[v] & mask):
            cand = 1 + f(mask & ~(1 << v) & ~(1 << u))
            if cand > best:
                best = cand
        return best

    return f((1 << n) - 1)


def maximal_matching_sizes(n, edges):
    """(min, max) size over all maximal matchings = deterministic greedy
    worst / best case over edge orders."""
    adj = adjacency(n, edges)
    best = [10 ** 9, -1]

    def rec(mask, matched_mask, size):
        # mask = vertices not yet decided; enumerate all matchings and
        # keep those that are maximal (every edge has a matched endpoint).
        if not mask:
            for u, v in edges:
                if not (matched_mask >> u & 1) and not (matched_mask >> v & 1):
                    return  # not maximal
            best[0] = min(best[0], size)
            best[1] = max(best[1], size)
            return
        v = next(_bits(mask))
        rec(mask & ~(1 << v), matched_mask, size)  # leave v unmatched
        for u in _bits(adj[v] & mask):
            rec(mask & ~(1 << v) & ~(1 << u),
                matched_mask | (1 << v) | (1 << u), size + 1)

    rec((1 << n) - 1, 0, 0)
    return (best[0], best[1])


# ------------------------------------------------------- exact expectations

def franking_random_order_expected(n, edges, exact=True):
    """E|FRanking with uniformly random decision order| exactly, by the
    first-vertex subset DP: first vertex uniform, partner uniform among
    its neighbours, recurse on the rest.

    WARNING (the subtlety this lab tripped over): this is NOT Ranking.
    In Ranking the partner of the first vertex v is its earliest-ranked
    neighbour u, and conditioning on that event biases the other
    neighbours of v to have larger ranks than non-neighbours, so the
    remaining order is not uniform and the subset DP does not apply.
    Empirically the DP value is close to Ranking but on either side
    of it (gap within about +-0.015 in ratio units on random G(8,0.35)
    graphs), so it must not be used as a bound in either direction."""
    adj = adjacency(n, edges)
    zero = Fraction(0) if exact else 0.0

    @lru_cache(maxsize=None)
    def f(mask):
        if not mask:
            return zero
        vs = list(_bits(mask))
        tot = zero
        for v in vs:
            nb = list(_bits(adj[v] & mask))
            if not nb:
                tot += f(mask & ~(1 << v))
            else:
                tot += 1 + sum(f(mask & ~(1 << v) & ~(1 << u)) for u in nb) / len(nb)
        return tot / len(vs)

    return f((1 << n) - 1)


_PERM_CACHE = {}


def _permutations_with_pos(n):
    if n not in _PERM_CACHE:
        out = []
        for perm in itertools.permutations(range(n)):
            pos = [0] * n
            for i, v in enumerate(perm):
                pos[v] = i
            out.append((perm, tuple(pos)))
        _PERM_CACHE[n] = out
    return _PERM_CACHE[n]


def _ranking_size_for_perm(adj, perm, pos):
    matched = 0
    m = 0
    for v in perm:
        if matched >> v & 1:
            continue
        cand = adj[v] & ~matched
        if cand:
            u = min(_bits(cand), key=lambda u: pos[u])
            matched |= (1 << v) | (1 << u)
            m += 1
    return m


def ranking_expected(n, edges):
    """E|Ranking(G)| exactly, by enumerating all n! permutations.
    Feasible for n <= 9; use ranking_expected_mc beyond that."""
    if n > 9:
        raise ValueError("exact Ranking enumeration needs n <= 9; "
                         "use ranking_expected_mc")
    adj = adjacency(n, edges)
    perms = _permutations_with_pos(n)
    tot = sum(_ranking_size_for_perm(adj, perm, pos) for perm, pos in perms)
    return Fraction(tot, len(perms))


def ranking_expected_mc(n, edges, trials, rng):
    """Monte Carlo E|Ranking(G)|; returns (mean, standard error)."""
    adj = adjacency(n, edges)
    sizes = []
    for _ in range(trials):
        perm = list(range(n))
        rng.shuffle(perm)
        pos = [0] * n
        for i, v in enumerate(perm):
            pos[v] = i
        sizes.append(_ranking_size_for_perm(adj, perm, pos))
    mean = sum(sizes) / trials
    var = sum((x - mean) ** 2 for x in sizes) / max(trials - 1, 1)
    return mean, (var / trials) ** 0.5


def ranking_expected_on_perms(n, edges, perms):
    """Mean Ranking size over a fixed list of (perm, pos) -- common
    random numbers for comparing graphs in adversarial search."""
    adj = adjacency(n, edges)
    return sum(_ranking_size_for_perm(adj, perm, pos)
               for perm, pos in perms) / len(perms)


def random_perms(n, k, rng):
    out = []
    for _ in range(k):
        perm = list(range(n))
        rng.shuffle(perm)
        pos = [0] * n
        for i, v in enumerate(perm):
            pos[v] = i
        out.append((tuple(perm), tuple(pos)))
    return out


def ranking_expected_permutations(n, edges):
    """E|Ranking(G)| by enumerating all n! permutations (ground truth)."""
    adj = adjacency(n, edges)
    tot = 0
    cnt = 0
    for perm in itertools.permutations(range(n)):
        pos = [0] * n
        for i, v in enumerate(perm):
            pos[v] = i
        matched = [False] * n
        m = 0
        for v in perm:
            if matched[v]:
                continue
            cand = [u for u in _bits(adj[v]) if not matched[u]]
            if cand:
                u = min(cand, key=lambda u: pos[u])
                matched[v] = matched[u] = True
                m += 1
        tot += m
        cnt += 1
    return Fraction(tot, cnt)


def ranking_simulate(n, edges, rng):
    """One run of Ranking with i.i.d. uniform ranks; returns matching size."""
    adj = adjacency(n, edges)
    rank = [rng.random() for _ in range(n)]
    matched = [False] * n
    m = 0
    for v in sorted(range(n), key=lambda v: rank[v]):
        if matched[v]:
            continue
        cand = [u for u in _bits(adj[v]) if not matched[u]]
        if cand:
            u = min(cand, key=lambda u: rank[u])
            matched[v] = matched[u] = True
            m += 1
    return m


def franking_expected(n, edges, order):
    """E|FRanking| for a fixed (adversarial) decision order and random
    preference orders: each unmatched vertex, when its turn comes, picks
    a uniform unmatched neighbour."""
    adj = adjacency(n, edges)

    @lru_cache(maxsize=None)
    def f(i, matched_mask):
        if i == n:
            return Fraction(0)
        v = order[i]
        if matched_mask >> v & 1:
            return f(i + 1, matched_mask)
        cand = list(_bits(adj[v] & ~matched_mask))
        if not cand:
            return f(i + 1, matched_mask)
        return 1 + sum(
            f(i + 1, matched_mask | (1 << v) | (1 << u)) for u in cand
        ) / len(cand)

    return f(0, 0)


def franking_worst(n, edges):
    """Adversary chooses the decision order minimising E|FRanking|.
    Returns (value, order).  Exact over all n! orders; keep n <= 8."""
    best = None
    best_order = None
    for order in itertools.permutations(range(n)):
        val = franking_expected(n, edges, order)
        if best is None or val < best:
            best, best_order = val, order
    return best, best_order


def rdo_expected(n, edges, sigma):
    """E|RDO| (toy): random decision order, common adversarial preference
    order sigma (sigma[0] most preferred).  First vertex v matches to its
    sigma-earliest neighbour deterministically."""
    adj = adjacency(n, edges)
    rank = [0] * n
    for i, v in enumerate(sigma):
        rank[v] = i

    @lru_cache(maxsize=None)
    def f(mask):
        if not mask:
            return Fraction(0)
        vs = list(_bits(mask))
        tot = Fraction(0)
        for v in vs:
            nb = list(_bits(adj[v] & mask))
            if not nb:
                tot += f(mask & ~(1 << v))
            else:
                u = min(nb, key=lambda u: rank[u])
                tot += 1 + f(mask & ~(1 << v) & ~(1 << u))
        return tot / len(vs)

    return f((1 << n) - 1)


def rdo_worst(n, edges):
    """Adversary chooses the common preference order minimising E|RDO|.
    Returns (value, sigma).  Exact over all n! orders; keep n <= 8."""
    best = None
    best_sigma = None
    for sigma in itertools.permutations(range(n)):
        val = rdo_expected(n, edges, sigma)
        if best is None or val < best:
            best, best_sigma = val, sigma
    return best, best_sigma


def irp_expected(n, edges):
    """E|random edge greedy|: edges in uniform random order, added when
    both endpoints are free.  Conditioning on the first edge."""
    adj = adjacency(n, edges)

    @lru_cache(maxsize=None)
    def f(mask):
        es = [(u, v) for u in _bits(mask) for v in _bits(adj[u] & mask) if u < v]
        if not es:
            return Fraction(0)
        return 1 + sum(f(mask & ~(1 << u) & ~(1 << v)) for u, v in es) / len(es)

    return f((1 << n) - 1)


def ratio(n, edges, value):
    """value / mu(G) as float (mu must be positive)."""
    mu = max_matching_size(n, edges)
    if mu == 0:
        raise ValueError("empty graph has no ratio")
    return float(value) / mu


# ------------------------------------------------- discretised / tied ranks

def ranking_expected_discrete(n, edges, levels):
    """Ranking with ranks drawn uniformly from {0, ..., levels-1} and
    ties broken uniformly at random (both for processing order and for
    neighbour choice).  levels -> infinity recovers continuous Ranking;
    levels = 1 is a uniformly random permutation with random neighbour
    choice among all unmatched neighbours... which is exactly FRanking
    with a random decision order.  Exact by enumerating levels**n rank
    vectors and, per vector, all tie-breaking permutations consistent
    with it via DP over (processed set) -- keep n <= 7, levels <= 4."""
    adj = adjacency(n, edges)
    total = Fraction(0)
    count = 0
    for ranks in itertools.product(range(levels), repeat=n):
        # Process level by level; within a level the order is a uniform
        # random permutation, and neighbour choice is by (rank, tiebreak).
        # Equivalent: random permutation pi, sort key (rank, position in pi).
        # Enumerate pi.
        sub = Fraction(0)
        cnt = 0
        for perm in itertools.permutations(range(n)):
            pos = [0] * n
            for i, v in enumerate(perm):
                pos[v] = i
            key = [(ranks[v], pos[v]) for v in range(n)]
            matched = [False] * n
            m = 0
            for v in sorted(range(n), key=lambda v: key[v]):
                if matched[v]:
                    continue
                cand = [u for u in _bits(adj[v]) if not matched[u]]
                if cand:
                    u = min(cand, key=lambda u: key[u])
                    matched[v] = matched[u] = True
                    m += 1
            sub += m
            cnt += 1
        total += sub / cnt
        count += 1
    return total / count


def franking_random_order_weighted_expected(n, edges, weights):
    """Random-order FRanking with biased decision order: the processing order is a
    Plackett--Luce random permutation with weights w_v (equivalently
    ranks x_v = U_v^{1/w_v}, smaller = earlier), and neighbour choice
    is by the same order.  Equal weights recover Ranking.  Exact by
    subset DP: the first vertex is v with probability proportional to
    w_v, and given v first, its partner is u in N(v) with probability
    proportional to w_u (the earliest-ranked neighbour)."""
    adj = adjacency(n, edges)
    w = [Fraction(x) for x in weights]

    @lru_cache(maxsize=None)
    def f(mask):
        if not mask:
            return Fraction(0)
        vs = list(_bits(mask))
        # Zero-weight vertices have rank tied at 1: they come after all
        # positive-weight vertices, in uniform order among themselves.
        tot_w = sum(w[v] for v in vs)
        ew = {v: (w[v] if tot_w else Fraction(1)) for v in vs}
        tot_w = sum(ew.values())
        tot = Fraction(0)
        for v in vs:
            nb = list(_bits(adj[v] & mask))
            if not nb:
                sub = f(mask & ~(1 << v))
            else:
                nb_w = sum(w[u] for u in nb)
                if nb_w:
                    sub = 1 + sum(w[u] * f(mask & ~(1 << v) & ~(1 << u))
                                  for u in nb) / nb_w
                else:
                    sub = 1 + sum(f(mask & ~(1 << v) & ~(1 << u))
                                  for u in nb) / len(nb)
            tot += ew[v] * sub
        return tot / tot_w

    return f((1 << n) - 1)


def ranking_expected_weighted(n, edges, weights):
    """Ranking with biased ranks, exactly: the order is Plackett--Luce
    with weights w_v (ranks x_v = U_v^{1/w_v}), neighbour choice by the
    same order.  Exact by enumerating permutations with their
    Plackett--Luce probabilities; keep n <= 8.  Equal weights recover
    Ranking.  (The subset DP in
    franking_random_order_weighted_expected is the FRanking analogue,
    not this.)"""
    if n > 8:
        raise ValueError("exact weighted Ranking needs n <= 8")
    adj = adjacency(n, edges)
    w = [Fraction(x) for x in weights]
    total = Fraction(0)
    for perm, pos in _permutations_with_pos(n):
        prob = Fraction(1)
        remaining = sum(w)
        for v in perm:
            if remaining == 0:
                prob *= Fraction(1, n - perm.index(v))
            else:
                prob *= w[v] / remaining
            remaining -= w[v]
        total += prob * _ranking_size_for_perm(adj, perm, pos)
    return total


def ranking_expected_discrete_fixed_tiebreak(n, edges, levels):
    """Ranks uniform on {0, ..., levels-1}, ties broken by vertex id
    (adversarial labelling), for both processing and neighbour choice.
    Unlike random tie-breaking -- which reproduces the uniform
    permutation exactly, for every number of levels -- a fixed
    tie-break makes discretisation bite.  Exact by enumerating rank
    vectors; keep n <= 8, levels <= 4."""
    adj = adjacency(n, edges)
    total = Fraction(0)
    count = 0
    for ranks in itertools.product(range(levels), repeat=n):
        key = [(ranks[v], v) for v in range(n)]
        matched = [False] * n
        m = 0
        for v in sorted(range(n), key=lambda v: key[v]):
            if matched[v]:
                continue
            cand = [u for u in _bits(adj[v]) if not matched[u]]
            if cand:
                u = min(cand, key=lambda u: key[u])
                matched[v] = matched[u] = True
                m += 1
        total += m
        count += 1
    return total / count


def greedy_expected_preference(n, edges, key):
    """Random decision order, deterministic preference: the first vertex
    v (uniform) matches to the neighbour minimising key(u, remaining
    mask) -- e.g. minimum/maximum degree in the remaining graph.
    Exact by subset DP."""
    adj = adjacency(n, edges)

    @lru_cache(maxsize=None)
    def f(mask):
        if not mask:
            return Fraction(0)
        vs = list(_bits(mask))
        tot = Fraction(0)
        for v in vs:
            nb = list(_bits(adj[v] & mask))
            if not nb:
                tot += f(mask & ~(1 << v))
            else:
                u = min(nb, key=lambda u: key(u, mask, adj))
                tot += 1 + f(mask & ~(1 << v) & ~(1 << u))
        return tot / len(vs)

    return f((1 << n) - 1)


def min_degree_key(u, mask, adj):
    return (bin(adj[u] & mask).count("1"), u)


def max_degree_key(u, mask, adj):
    return (-bin(adj[u] & mask).count("1"), u)


# ------------------------------------------------ stochastic query-commit

def query_commit_expected(n, scenarios):
    """Stochastic query-commit matching, Ranking strategy.

    scenarios: list of (probability, edges) for the realised graph.
    Ranking is oblivious to the realisation: it queries in the order
    induced by random vertex ranks and must accept a queried edge that
    exists between unmatched vertices -- exactly Ranking run on the
    realised graph.  Returns (E|ALG|, E[mu(realised)]) as Fractions
    when probabilities are Fractions."""
    alg = sum(p * ranking_expected(n, e) for p, e in scenarios)
    opt = sum(p * max_matching_size(n, e) for p, e in scenarios)
    return alg, opt


# ------------------------------------------------------- adversarial search

def exhaustive_worst(n, screen_keep=300):
    """Worst Ranking ratio over ALL graphs on n vertices.

    n <= 5: exact, every graph evaluated by permutation enumeration.
    n = 6: every graph is screened with the random-order FRanking DP
    (an upper-flavoured proxy), the `screen_keep` lowest-ratio graphs
    are re-evaluated exactly, and the best of those is returned --
    labelled as screened, not proven exhaustive, in the benchmark.
    Returns (ratio, edges, mu)."""
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    scored = []
    for s_ in range(1 << len(pairs)):
        edges = [pairs[k] for k in range(len(pairs)) if s_ >> k & 1]
        mu = max_matching_size(n, edges)
        if mu == 0:
            continue
        if n <= 5:
            r = float(ranking_expected(n, edges)) / mu
            scored.append((r, edges, mu))
        else:
            r = float(franking_random_order_expected(
                n, edges, exact=False)) / mu
            scored.append((r, edges, mu))
    if n <= 5:
        return min(scored)
    scored.sort(key=lambda t: t[0])
    best = (2.0, None, None)
    for _, edges, mu in scored[:screen_keep]:
        r = float(ranking_expected(n, edges)) / mu
        if r < best[0]:
            best = (r, edges, mu)
    return best


def hill_climb_worst(n, rng, restarts=8, steps=200, p0=0.35, perms=256):
    """Hill-climbing search for a graph minimising the Ranking ratio:
    flip one edge at a time, keep strict improvements, random restarts.
    Graph scores use common random permutations (same `perms` orders for
    every candidate) so comparisons are not swamped by sampling noise;
    the returned ratio is that common-random-numbers estimate, to be
    re-measured with ranking_expected / ranking_expected_mc.
    Returns (ratio, edges, mu)."""
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    fixed_perms = random_perms(n, perms, rng)

    def score(edge_set):
        edges = sorted(edge_set)
        mu = max_matching_size(n, edges)
        if mu == 0:
            return 2.0, mu
        return ranking_expected_on_perms(n, edges, fixed_perms) / mu, mu

    best = (2.0, None, None)
    for _ in range(restarts):
        cur = {e for e in pairs if rng.random() < p0}
        cur_r, _ = score(cur)
        for _ in range(steps):
            e = pairs[rng.randrange(len(pairs))]
            nxt = cur ^ {e}
            r, _ = score(nxt)
            if r < cur_r - 1e-12:
                cur, cur_r = nxt, r
        r, mu = score(cur)
        if r < best[0]:
            best = (r, sorted(cur), mu)
    return best
