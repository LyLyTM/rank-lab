"""Benchmarks for rank-lab: Ranking on general graphs (arXiv:2612.27531).

Exact Ranking expectations by permutation enumeration for n <= 9;
Monte Carlo (labelled, with standard errors) beyond that.  The
random-order FRanking subset DP is shown alongside where the gap
between the two algorithms is the point.
"""

import random
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rank_lab.core import (
    adjacency,
    complete,
    complete_bipartite,
    cycle,
    disjoint_copies,
    exhaustive_worst,
    franking_expected,
    franking_random_order_expected,
    franking_worst,
    greedy_expected_preference,
    hill_climb_worst,
    irp_expected,
    max_degree_key,
    max_matching_size,
    maximal_matching_sizes,
    min_degree_key,
    odd_girth,
    path,
    petersen,
    query_commit_expected,
    random_graph,
    random_regular,
    ranking_expected,
    ranking_expected_discrete,
    ranking_expected_discrete_fixed_tiebreak,
    ranking_expected_mc,
    ranking_expected_weighted,
    ratio,
    rdo_worst,
    star,
    triangle_with_paths,
)

WORST5 = [(0, 1), (0, 2), (0, 3), (1, 2)]


def R(n, e):
    return ratio(n, e, ranking_expected(n, e))


def clique_pendants(k, leaf=1):
    e = complete(k)
    n = k
    for i in range(k):
        for _ in range(leaf):
            e.append((i, n))
            n += 1
    return n, e


def split(c, i):
    return c + i, complete(c) + [(u, c + v) for u in range(c) for v in range(i)]


def book(t):
    e = [(0, 1)]
    for i in range(t):
        e += [(0, 2 + i), (1, 2 + i)]
    return 2 + t, e


def windmill(t):
    e = []
    for i in range(t):
        e += [(0, 1 + 2 * i), (0, 2 + 2 * i), (1 + 2 * i, 2 + 2 * i)]
    return 1 + 2 * t, e


def kvv(n):
    """Triangular bipartite graph: left i joined to right i..n-1."""
    return 2 * n, [(i, n + j) for i in range(n) for j in range(i, n)]


def main():
    t0 = time.time()

    print("== 1. Families (exact n<=9; Petersen MC 20000) ==")
    fams = [("C3", 3, cycle(3)), ("C5", 5, cycle(5)), ("C7", 7, cycle(7)),
            ("C9", 9, cycle(9)), ("P4", 4, path(4)), ("P6", 6, path(6)),
            ("P8", 8, path(8)), ("K5", 5, complete(5)),
            ("K4,4", 8, complete_bipartite(4, 4)), ("star8", 8, star(8)),
            ("worst5", 5, WORST5),
            ("tri+pendants",) + triangle_with_paths((1, 1, 1))]
    for name, n, e in fams:
        mu = max_matching_size(n, e)
        print(f"{name:14s} mu={mu} E={float(ranking_expected(n, e)):.4f} "
              f"ratio={R(n, e):.4f} maximal={maximal_matching_sizes(n, e)} "
              f"odd_girth={odd_girth(n, e)}")
    mean, se = ranking_expected_mc(10, petersen(), 20000, random.Random(1))
    print(f"{'Petersen':14s} mu=5 E={mean:.4f}+-{se:.4f} ratio={mean/5:.4f} "
          f"maximal={maximal_matching_sizes(10, petersen())} odd_girth=5")

    print("\n== 2. Cycles and paths: odd girth is not the whole story ==")
    print("odd cycles ", [(n, round(R(n, cycle(n)), 4)) for n in range(3, 10, 2)])
    print("even cycles", [(n, round(R(n, cycle(n)), 4)) for n in range(4, 10, 2)])
    print("paths      ", [(n, round(R(n, path(n)), 4)) for n in range(2, 10)])

    print("\n== 3. Dense / structured families ==")
    print("clique+1 pendant each", [(k, round(R(*clique_pendants(k)), 4))
                                      for k in range(2, 5)])
    print("split (c,i) c=i      ", [(c, round(R(*split(c, c)), 4))
                                      for c in range(2, 5)])
    print("book t               ", [(t, round(R(*book(t)), 4))
                                      for t in range(1, 8)])
    print("windmill t           ", [(t, round(R(*windmill(t)), 4))
                                      for t in range(1, 5)])
    print("KVV triangular bip   ", [(n, round(R(*kvv(n)), 4))
                                      for n in range(2, 5)])
    print("triangle+paths       ",
          [(L, round(R(*triangle_with_paths(L)), 4))
           for L in [(1, 1, 1), (2, 2, 2), (0, 1, 2), (1, 2, 3)]])

    print("\n== 4. Worst-case search (paper guarantee 0.635, upper 0.727) ==")
    for n in (4, 5):
        r, e, mu = exhaustive_worst(n)
        print(f"exhaustive n={n}: worst ratio={r:.4f} mu={mu} edges={e}")
    r, e, mu = exhaustive_worst(6)
    print(f"n=6 DP-screened+exact re-eval: ratio={r:.4f} mu={mu} edges={e}")
    for n in (8, 10, 12):
        r, e, mu = hill_climb_worst(n, random.Random(1),
                                    restarts=8, steps=200)
        if n <= 9:
            exact_r = float(ranking_expected(n, e)) / mu
            print(f"hill-climb n={n}: search={r:.4f} exact={exact_r:.4f} "
                  f"mu={mu} |E|={len(e)}")
        else:
            mean, se = ranking_expected_mc(n, e, 20000, random.Random(2))
            print(f"hill-climb n={n}: search={r:.4f} MC={mean/mu:.4f}"
                  f"+-{se/mu:.4f} mu={mu} |E|={len(e)}")

    print("\n== 5. Algorithm variants on the same graphs (ratios) ==")
    graphs = [("worst5", 5, WORST5), ("P8", 8, path(8)),
              ("C9", 9, cycle(9)),
              ("tri+pendants",) + triangle_with_paths((1, 1, 1)),
              ("clique4+pend",) + clique_pendants(4)]
    for name, n, e in graphs:
        mu = max_matching_size(n, e)
        line = (f"{name:14s} Ranking={R(n, e):.4f} "
                f"FRank-randord={float(franking_random_order_expected(n, e))/mu:.4f} "
                f"IRP={float(irp_expected(n, e))/mu:.4f} "
                f"det-greedy-worst={maximal_matching_sizes(n, e)[0]/mu:.4f} "
                f"mindeg-pref={float(greedy_expected_preference(n, e, min_degree_key))/mu:.4f} "
                f"maxdeg-pref={float(greedy_expected_preference(n, e, max_degree_key))/mu:.4f}")
        if n <= 8:
            line += (f" FRank-worst-order={float(franking_worst(n, e)[0])/mu:.4f}"
                     f" RDO-toy-worst={float(rdo_worst(n, e)[0])/mu:.4f}")
        print(line)

    print("\n== 6. The subset-DP trap: DP value minus true Ranking ==")
    rng = random.Random(4)
    gaps = []
    for _ in range(25):
        e = random_graph(8, 0.35, rng)
        mu = max_matching_size(8, e)
        if mu:
            gaps.append(float(franking_random_order_expected(8, e)
                              - ranking_expected(8, e)) / mu)
    print(f"random G(8,0.35): DP-Ranking gap in ratio units "
          f"min={min(gaps):.4f} mean={sum(gaps)/len(gaps):.4f} "
          f"max={max(gaps):.4f} (DP always above: {all(g > 0 for g in gaps)})")

    print("\n== 7. Random graphs G(8,p), exact, 25 graphs per p ==")
    for p in (0.15, 0.25, 0.4, 0.6):
        rs = []
        for s in range(25):
            e = random_graph(8, p, random.Random(1000 + s))
            if max_matching_size(8, e):
                rs.append(R(8, e))
        print(f"p={p}: min={min(rs):.4f} mean={sum(rs)/len(rs):.4f} "
              f"max={max(rs):.4f}")

    print("\n== 8. Regular graphs and random trees, n=12, MC 4000 each ==")
    for d in (3, 4, 5):
        rs = []
        for s in range(20):
            e = random_regular(12, d, random.Random(50 + s))
            mean, _ = ranking_expected_mc(12, e, 4000, random.Random(s))
            rs.append(mean / max_matching_size(12, e))
        print(f"{d}-regular: min={min(rs):.4f} mean={sum(rs)/len(rs):.4f}")
    rs = []
    for s in range(20):
        r = random.Random(70 + s)
        prufer = [r.randrange(12) for _ in range(10)]
        deg = [1] * 12
        for x in prufer:
            deg[x] += 1
        import heapq
        leaves = [i for i in range(12) if deg[i] == 1]
        heapq.heapify(leaves)
        e = []
        for x in prufer:
            leaf = heapq.heappop(leaves)
            e.append((leaf, x))
            deg[leaf] -= 1
            deg[x] -= 1
            if deg[x] == 1:
                heapq.heappush(leaves, x)
        e.append(tuple(sorted([heapq.heappop(leaves),
                               heapq.heappop(leaves)])))
        mean, _ = ranking_expected_mc(12, e, 4000, random.Random(s))
        rs.append(mean / max_matching_size(12, e))
    print(f"random trees: min={min(rs):.4f} mean={sum(rs)/len(rs):.4f}")

    print("\n== 9. Biased ranks (Plackett-Luce weights, exact) ==")
    for name, n, e in [graphs[0], graphs[1], graphs[3], graphs[4]]:
        adj = adjacency(n, e)
        deg = [bin(a).count("1") for a in adj]
        mu = max_matching_size(n, e)
        print(f"{name:14s} uniform={R(n, e):.4f} "
              f"w=deg={float(ranking_expected_weighted(n, e, deg))/mu:.4f} "
              f"w=1/(deg+1)={float(ranking_expected_weighted(n, e, [Fraction(1, d + 1) for d in deg]))/mu:.4f}")

    print("\n== 10. Discretised ranks: tie-breaking decides ==")
    for name, n, e in [graphs[0], graphs[3]]:
        mu = max_matching_size(n, e)
        rand_tb = [round(float(ranking_expected_discrete(n, e, L)) / mu, 4)
                   for L in (1, 2, 3)]
        fixed_tb = [round(float(ranking_expected_discrete_fixed_tiebreak(n, e, L)) / mu, 4)
                    for L in (1, 2, 3, 4)]
        print(f"{name:14s} continuous={R(n, e):.4f} "
              f"random-tiebreak L=1,2,3: {rand_tb} "
              f"fixed-id-tiebreak L=1..4: {fixed_tb}")

    print("\n== 11. Stochastic query-commit: correlation at fixed marginals ==")
    n, e = triangle_with_paths((1, 1, 1))
    for p_num in (1, 2, 3):
        p = Fraction(p_num, 4)
        indep = []
        for s in range(1 << len(e)):
            chosen = [e[k] for k in range(len(e)) if s >> k & 1]
            prob = p ** len(chosen) * (1 - p) ** (len(e) - len(chosen))
            indep.append((prob, chosen))
        alg, opt = query_commit_expected(n, indep)
        alg_c, opt_c = query_commit_expected(n, [(p, e), (1 - p, [])])
        print(f"p={float(p):.2f}: independent ratio={float(alg/opt):.4f} "
              f"(Ealg={float(alg):.4f} Eopt={float(opt):.4f}) | "
              f"all-or-nothing ratio={float(alg_c/opt_c):.4f} "
              f"(Ealg={float(alg_c):.4f} Eopt={float(opt_c):.4f})")

    print("\n== 12. Bipartite vs general random graphs, n=8 exact ==")
    for label, gen in [
            ("bipartite K4,4 p=0.4",
             lambda r: [(i, 4 + j) for i in range(4) for j in range(4)
                        if r.random() < 0.4]),
            ("general G(8,0.2) same E|E|",
             lambda r: random_graph(8, 0.2, r))]:
        rs = []
        for s in range(25):
            e = gen(random.Random(2000 + s))
            if max_matching_size(8, e):
                rs.append(R(8, e))
        print(f"{label}: min={min(rs):.4f} mean={sum(rs)/len(rs):.4f}")

    print("\n== 13. FRanking decision-order distribution (worst5, P8) ==")
    import itertools
    for name, n, e in [("worst5", 5, WORST5), ("P8", 8, path(8))]:
        mu = max_matching_size(n, e)
        vals = [float(franking_expected(n, e, order)) / mu
                for order in itertools.permutations(range(n))]
        print(f"{name}: min={min(vals):.4f} mean={sum(vals)/len(vals):.4f} "
              f"max={max(vals):.4f} Ranking={R(n, e):.4f}")

    print("\n== 14. Disjoint copies: ratio invariant, MC check at scale ==")
    for k in (1, 2, 4):
        n, e = disjoint_copies(5, WORST5, k)
        if n <= 9:
            print(f"worst5 x{k}: exact ratio={R(n, e):.4f}")
        else:
            mean, se = ranking_expected_mc(n, e, 20000, random.Random(3))
            print(f"worst5 x{k}: MC ratio={mean/(2*k):.4f}+-{se/(2*k):.4f}")

    print("\n== 15. Runtime: exact enumeration vs MC vs DP ==")
    for n in (7, 8, 9):
        e = random_graph(n, 0.4, random.Random(9))
        t = time.time()
        ranking_expected(n, e)
        t_exact = time.time() - t
        t = time.time()
        mean, se = ranking_expected_mc(n, e, 20000, random.Random(9))
        t_mc = time.time() - t
        t = time.time()
        franking_random_order_expected(n, e, exact=False)
        t_dp = time.time() - t
        print(f"n={n}: exact={t_exact:.2f}s MC20k={t_mc:.2f}s (se={se:.4f}) "
              f"DP(float)={t_dp*1000:.1f}ms")

    print(f"\ntotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
