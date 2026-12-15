"""One Euro Filter: penghalus sinyal adaptif (pengganti/pelengkap EMA).

Gerakan pelan -> sangat halus (jitter hilang).
Gerakan cepat -> tetap responsif (lag kecil).
Parameter:
  min_cutoff : makin kecil makin halus saat diam (jitter berkurang)
  beta       : makin besar makin responsif saat bergerak cepat
"""
import math


def _alpha(cutoff, dt):
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(self, min_cutoff=1.0, beta=0.05, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def __call__(self, x, t):
        """x: nilai terukur, t: waktu dalam detik (mis. time.time())."""
        if self.x_prev is None:
            self.x_prev, self.t_prev = x, t
            return x
        dt = max(t - self.t_prev, 1e-6)
        dx = (x - self.x_prev) / dt
        a_d = _alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat

    def reset(self):
        """Panggil saat tangan hilang agar tidak 'melompat' saat muncul lagi."""
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None


class OneEuroFilter3D:
    """Filter untuk titik [x, y, z]."""
    def __init__(self, **kw):
        self.f = [OneEuroFilter(**kw) for _ in range(3)]

    def __call__(self, p, t):
        return [f(v, t) for f, v in zip(self.f, p)]

    def reset(self):
        for f in self.f:
            f.reset()
