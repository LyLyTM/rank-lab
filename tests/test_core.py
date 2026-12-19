import random
import unittest
from fractions import Fraction

from rank_lab.core import (
    adjacency,
    complete,
    complete_bipartite,
    cycle,
    disjoint_copies,
    exhaustive_worst,
    franking_expected,
    franking_random_order_expected,
    franking_random_order_weighted_expected,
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
    ranking_expected_permutations,
    ranking_expected_mc,
    ranking_expected_weighted,
    ranking_simulate,
    ratio,
    rdo_expected,
    rdo_worst,
    star,
    triangle_with_paths,
)

WORST5 = [(0, 1), (0, 2), (0, 3), (1, 2)]  # triangle + pendant + isolated


class TestOracle(unittest.TestCase):
    def test_max_matching(self):
        self.assertEqual(max_matching_size(10, petersen()), 5)
        self.assertEqual(max_matching_size(9, cycle(9)), 4)
        self.assertEqual(max_matching_size(5, WORST5), 2)
        self.assertEqual(max_matching_size(4, []), 0)

    def test_maximal_sizes(self):
        self.assertEqual(maximal_matching_sizes(4, path(4)), (1, 2))
        self.assertEqual(maximal_matching_sizes(9, cycle(9)), (3, 4))
        self.assertEqual(maximal_matching_sizes(10, petersen()), (3, 5))
        self.assertEqual(maximal_matching_sizes(5, WORST5), (1, 2))

    def test_odd_girth(self):
        self.assertEqual(odd_girth(5, cycle(5)), 5)
        self.assertEqual(odd_girth(10, petersen()), 5)
        self.assertIsNone(odd_girth(6, complete_bipartite(3, 3)))
        n, e = triangle_with_paths((1, 1, 1))
        self.assertEqual(odd_girth(n, e), 3)


class TestRankingExact(unittest.TestCase):
    def test_subset_dp_is_franking_not_ranking(self):
        # The first-vertex subset DP computes random-order FRanking,
        # NOT Ranking: conditioning on the partner biases the other
        # neighbours of the first vertex late.  On P6 they differ.
        self.assertEqual(ranking_expected(6, path(6)), Fraction(91, 36))
        self.assertEqual(franking_random_order_expected(6, path(6)),
                         Fraction(61, 24))
        self.assertLess(ranking_expected(6, path(6)),
                        franking_random_order_expected(6, path(6)))

    def test_ranking_matches_permutation_enumeration(self):
        rng = random.Random(7)
        for _ in range(3):
            e = random_graph(7, 0.4, rng)
            self.assertEqual(ranking_expected(7, e),
                             ranking_expected_permutations(7, e))

    def test_perfect_families(self):
        # Ranking is always optimal on these toy families.
        for n, e in [(3, cycle(3)), (5, cycle(5)), (7, cycle(7)),
                     (6, complete(6)), (5, complete(5)),
                     (8, complete_bipartite(4, 4)), (8, star(8))]:
            self.assertEqual(ranking_expected(n, e), max_matching_size(n, e))

    def test_known_values(self):
        self.assertEqual(ranking_expected(4, path(4)), Fraction(7, 4))
        self.assertEqual(ranking_expected(5, WORST5), Fraction(19, 12))
        mean, se = ranking_expected_mc(10, petersen(), 20000,
                                       random.Random(1))
        self.assertAlmostEqual(mean / 5, 0.8406, delta=0.01)
        self.assertLess(se, 0.01)

    def test_ratio_above_paper_bound_on_toys(self):
        # The paper guarantees >= 0.635 on every graph; every toy graph
        # here must respect it (exact check, not Monte Carlo).
        rng = random.Random(11)
        for _ in range(12):
            e = random_graph(8, 0.35, rng)
            if max_matching_size(8, e):
                self.assertGreaterEqual(ratio(8, e, ranking_expected(8, e)),
                                        0.635)

    def test_simulation_matches_exact(self):
        rng = random.Random(3)
        n, e = 8, path(8)
        exact = float(ranking_expected(n, e))
        trials = 4000
        mean = sum(ranking_simulate(n, e, rng) for _ in range(trials)) / trials
        self.assertAlmostEqual(mean, exact, delta=0.05)

    def test_disjoint_copies_ratio_invariant(self):
        r1 = ratio(4, path(4), ranking_expected(4, path(4)))
        n, e = disjoint_copies(4, path(4), 2)
        self.assertAlmostEqual(ratio(n, e, ranking_expected(n, e)), r1)

    def test_float_dp_matches_fraction(self):
        n, e = 10, petersen()
        self.assertAlmostEqual(
            franking_random_order_expected(n, e, exact=False),
            float(franking_random_order_expected(n, e)), places=12)


class TestVariants(unittest.TestCase):
    def test_franking_and_rdo_below_ranking_on_worst5(self):
        mu = max_matching_size(5, WORST5)
        ranking = ranking_expected(5, WORST5)
        self.assertLess(franking_worst(5, WORST5)[0], ranking)
        self.assertLess(rdo_worst(5, WORST5)[0], ranking)
        self.assertEqual(franking_worst(5, WORST5)[0], Fraction(4, 3))
        self.assertEqual(rdo_worst(5, WORST5)[0], Fraction(5, 4))
        self.assertEqual(mu, 2)

    def test_irp_below_ranking(self):
        for n, e in [(5, WORST5), (8, path(8))]:
            self.assertLess(irp_expected(n, e), ranking_expected(n, e))

    def test_franking_fixed_order(self):
        # Decision order = identity on a path: first vertex takes its
        # only neighbour, etc. -- deterministic perfect matching.
        self.assertEqual(franking_expected(4, path(4), (0, 1, 2, 3)), 2)

    def test_rdo_identity_sigma(self):
        val = rdo_expected(5, WORST5, (0, 1, 2, 3, 4))
        self.assertLessEqual(val, ranking_expected(5, WORST5))

    def test_min_degree_preference_helps(self):
        for n, e in [(5, WORST5), (8, path(8))]:
            self.assertGreater(
                greedy_expected_preference(n, e, min_degree_key),
                ranking_expected(n, e))
            self.assertLess(
                greedy_expected_preference(n, e, max_degree_key),
                ranking_expected(n, e))


class TestRankDistributions(unittest.TestCase):
    def test_discrete_random_tiebreak_invariant(self):
        # I.i.d. discrete ranks + uniform tie-breaking induce a uniform
        # permutation for ANY number of levels, and Ranking depends only
        # on the total order -- so the expectation is unchanged.
        for levels in (1, 2, 3):
            self.assertEqual(
                ranking_expected_discrete(6, path(6), levels),
                ranking_expected(6, path(6)))

    def test_discrete_fixed_tiebreak_hurts(self):
        cont = ranking_expected(5, WORST5)
        self.assertEqual(
            ranking_expected_discrete_fixed_tiebreak(5, WORST5, 1), 1)
        self.assertLess(
            ranking_expected_discrete_fixed_tiebreak(5, WORST5, 2), cont)
        self.assertLess(
            ranking_expected_discrete_fixed_tiebreak(5, WORST5, 2),
            ranking_expected_discrete_fixed_tiebreak(5, WORST5, 4))

    def test_weighted_equal_weights_recover_ranking(self):
        self.assertEqual(ranking_expected_weighted(8, path(8), [3] * 8),
                         ranking_expected(8, path(8)))

    def test_weighted_low_degree_bias_helps(self):
        n, e = triangle_with_paths((1, 1, 1))
        adj = adjacency(n, e)
        deg = [bin(a).count("1") for a in adj]
        low = ranking_expected_weighted(
            n, e, [Fraction(1, d + 1) for d in deg])
        high = ranking_expected_weighted(n, e, deg)
        self.assertGreater(low, ranking_expected(n, e))
        self.assertLess(high, ranking_expected(n, e))


class TestQueryCommit(unittest.TestCase):
    def test_correlation_hurts(self):
        n, e = triangle_with_paths((1, 1, 1))
        indep = [(Fraction(1, 2 ** len(e)),
                  [e[k] for k in range(len(e)) if s >> k & 1])
                 for s in range(1 << len(e))]
        alg_i, opt_i = query_commit_expected(n, indep)
        alg_c, opt_c = query_commit_expected(
            n, [(Fraction(1, 2), e), (Fraction(1, 2), [])])
        # Same edge marginals (1/2), but perfect correlation is worse.
        self.assertGreater(alg_i / opt_i, alg_c / opt_c)
        self.assertEqual(alg_c / opt_c, Fraction(151, 180))


class TestSearch(unittest.TestCase):
    def test_exhaustive_worst_small(self):
        r5, _, mu5 = exhaustive_worst(5)
        self.assertAlmostEqual(r5, 19 / 24, places=9)
        self.assertEqual(mu5, 2)

    def test_hill_climb_finds_hard_graph(self):
        r, e, mu = hill_climb_worst(8, random.Random(1),
                                    restarts=6, steps=150)
        self.assertLess(float(ranking_expected(8, e)) / mu, 0.82)
        self.assertGreaterEqual(r, 0.635)  # paper bound still respected
        self.assertEqual(max_matching_size(8, e), mu)

    def test_random_regular(self):
        e = random_regular(12, 4, random.Random(5))
        adj = adjacency(12, e)
        self.assertTrue(all(bin(a).count("1") == 4 for a in adj))


if __name__ == "__main__":
    unittest.main()
