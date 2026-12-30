"""A tiny feedforward neural net for evolved agents.

Genomes are flat numpy arrays so mutation / crossover / the "delta" trick
are one-liners. Hidden layers use tanh, the output layer is linear.
"""
import numpy as np


class MLP:
    def __init__(self, sizes, rng=None, params=None):
        self.sizes = list(sizes)
        if rng is None:
            rng = np.random.default_rng()
        self.rng = rng
        if params is None:
            self.params = self._random_params()
        else:
            self.params = np.asarray(params, dtype=float).copy()
            self._check_len()

    # ---- structure -------------------------------------------------------
    def _shape(self):
        out = []
        for i in range(len(self.sizes) - 1):
            n_in, n_out = self.sizes[i], self.sizes[i + 1]
            out.append((n_in, n_out))
        return out

    def _check_len(self):
        need = sum(n_in * n_out + n_out for n_in, n_out in self._shape())
        if len(self.params) != need:
            raise ValueError(f"params length {len(self.params)} != {need}")

    def _random_params(self):
        rng = self.rng
        parts = []
        for n_in, n_out in self._shape():
            W = rng.normal(0.0, np.sqrt(1.0 / n_in), size=(n_out, n_in))
            b = np.zeros(n_out)
            parts += [W.ravel(), b]
        return np.concatenate(parts)

    def _split(self):
        layers = []
        idx = 0
        for n_in, n_out in self._shape():
            W = self.params[idx:idx + n_in * n_out].reshape(n_out, n_in)
            idx += n_in * n_out
            b = self.params[idx:idx + n_out]
            idx += n_out
            layers.append((W, b))
        return layers

    @property
    def size(self):
        return len(self.params)

    # ---- inference -------------------------------------------------------
    def forward(self, x):
        x = np.asarray(x, dtype=float)
        layers = self._split()
        for i, (W, b) in enumerate(layers):
            x = W @ x + b
            if i < len(layers) - 1:
                x = np.tanh(x)
        return x

    # ---- evolution ops ---------------------------------------------------
    def clone(self):
        return MLP(self.sizes, rng=self.rng, params=self.params)

    def mutate(self, sigma=0.1, rate=0.25, rng=None):
        """Return a new genome: each weight flipped with prob `rate`, then
        gaussian noise of std `sigma` added to everything."""
        rng = rng or self.rng
        p = self.params.copy()
        flip = rng.random(len(p)) < rate
        p[flip] += rng.normal(0.0, sigma, size=int(flip.sum()))
        return MLP(self.sizes, rng=rng, params=p)

    # ---- persistence -----------------------------------------------------
    def save(self, path):
        np.savez(path, sizes=np.array(self.sizes), params=self.params)

    @staticmethod
    def load(path):
        z = np.load(path)
        return MLP(list(z["sizes"]), params=z["params"])