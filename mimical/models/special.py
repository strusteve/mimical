""" The differentiable Sersic b_n. torch's incomplete gamma function has no
gradient with respect to its first argument, so b_n's is found here. """

import torch


def sersic_bn(n):
    """ Differentiable exact Sersic b_n, defined so that r_eff is the
    half-light radius for any n > 0. """
    return _SersicBn.apply(n)


def _gamma_pdf(a, x):
    """ x^(a-1) exp(-x) / Gamma(a), the derivative of P(a, x) with respect
    to x; zero at x = 0. """
    xs = x.clamp_min(torch.finfo(x.dtype).tiny)
    pdf = torch.exp((a - 1) * torch.log(xs) - xs - torch.lgamma(a))
    return torch.where(x > 0, pdf, torch.zeros_like(pdf))


class _SersicBn(torch.autograd.Function):
    """ b_n solves P(2n, b_n) = 1/2. It is found on the CPU in float64 and
    returned on n's device and dtype (cast on the CPU, as some devices,
    e.g. MPS, have no float64). Differentiating P(2n, b_n) = 1/2 gives
    db_n/dn = -2 (dP/da) / (dP/dx), with dP/da a central difference. """

    @staticmethod
    def forward(ctx, n):
        n64 = n.detach().cpu().double()
        b64 = _solve_bn(n64)
        ctx.save_for_backward(n64, b64)
        return b64.to(n.dtype).to(n.device)

    @staticmethod
    def backward(ctx, grad):
        n, b = ctx.saved_tensors
        a = 2 * n
        h = 1e-5 * a.clamp_min(1.0)
        dp_da = (torch.special.gammainc(a + h, b)
                 - torch.special.gammainc(a - h, b)) / (2 * h)
        dbn_dn = -2 * dp_da / _gamma_pdf(a, b)
        return grad * dbn_dn.to(grad.dtype).to(grad.device)


def _solve_bn(n, iterations=8):
    """ Solve P(2n, b_n) = 1/2 by Newton's method in log(b_n), for a
    float64 tensor n. """

    a = 2 * n

    # Starting guesses: small-x series of P for small n, Ciotti & Bertin
    # (1999) expansion otherwise
    small_n = (0.5 * torch.exp(torch.lgamma(a + 1))) ** (1 / a)
    large_n = a - 1 / 3 + 4 / (405 * n) + 46 / (25515 * n**2)
    log_b = torch.log(torch.where(n < 0.36, small_n, large_n))

    for _ in range(iterations):
        b = torch.exp(log_b)
        f = torch.special.gammainc(a, b) - 0.5
        df = b * _gamma_pdf(a, b)   # dP/dlog(b)
        log_b = log_b - f / df

    return torch.exp(log_b)
