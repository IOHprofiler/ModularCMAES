import unittest
import numpy as np
from modcma.c_maes import Modules, es, options, sampling, set_seed


def sphere(x: np.ndarray) -> float:
    return np.linalg.norm(x)


class TestES(unittest.TestCase):
    def test_1p1(self):
        d = 2
        set_seed(1)
        x0 = np.ones(d)

        alg = es.OnePlusOneES(d, x0, sphere(x0))
        alg(sphere)
        self.assertLessEqual(alg.f, 1e-8)
        self.assertLessEqual(alg.t, 500)

    def test_mu_comma_lamb(self):
        d = 2
        x0 = np.ones(d)
        set_seed(1)
        alg = es.MuCommaLambdaES(
            d,
            x0,
        )
        alg(sphere)
        self.assertLessEqual(alg.f_min, 1e-8)
        self.assertLessEqual(alg.e, 1000)

    def test_mirrored(self):
        # #202: since #162 sampling.get no longer mirrors, and the baselines ignored
        # Modules.mirrored; with orthogonal the blocks still had the size for mirrored pairs.
        # Every second sample is again the negation of the one before, as before #162
        for mirror in ("MIRRORED", "PAIRWISE"):
            modules = Modules()
            modules.mirrored = getattr(options.Mirror, mirror)
            set_seed(2)
            one = es.OnePlusOneES(4, np.zeros(4), 0.0, 0.5, modules=modules)
            many = es.MuCommaLambdaES(4, np.ones(4), modules=modules)
            self.assertIsInstance(one.sampler, sampling.Mirrored)
            for _ in range(3):
                a, b = one.sample(), one.sample()
                np.testing.assert_allclose((a - one.x) / one.sigma, -(b - one.x) / one.sigma)
                si = np.full(4, 0.3)
                a, b = many.sample(si), many.sample(si)
                np.testing.assert_allclose(a - many.m, -(b - many.m))
        # With orthogonal: the first samples of the pairs, ceil(lambda / 2) per generation, are
        # orthogonal in blocks of d
        modules = Modules()
        modules.mirrored = options.Mirror.MIRRORED
        modules.orthogonal = True
        many = es.MuCommaLambdaES(4, np.zeros(4), modules=modules)
        Z = np.array([many.sampler() for _ in range(8)])
        np.testing.assert_allclose(Z[1::2], -Z[0::2])
        G = Z[0::2] @ Z[0::2].T
        np.testing.assert_allclose(G - np.diag(np.diag(G)), 0.0, atol=1e-10)
        # Without mirrored nothing changes: no pairs
        alg = es.MuCommaLambdaES(4, np.zeros(4))
        self.assertNotIsInstance(alg.sampler, sampling.Mirrored)


if __name__ == "__main__":
    unittest.main()
