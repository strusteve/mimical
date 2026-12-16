import torch


class Kernels:
    """ Correlation kernels: each takes pixel coordinates xi and a width w
    (torch tensors) and returns the correlation matrix, differentiable in
    w. A custom kernel must follow the same form.

    triang has exact zeros in its spectrum, so its matrix is nearly
    singular at integer widths: the likelihood has deep walls there and
    separate optima between them. sqexp becomes numerically singular for
    w above about 1.2 px. matern32 and matern52 are smooth in w and stay
    well conditioned. Widths are not comparable between kernels: a
    triang width w correlates neighbours by 1 - 1/w, a matern width w is
    a correlation length. independent ignores w and assumes uncorrelated
    noise; fix correlation_width to any value when using it. """

    @staticmethod
    def independent(xi, w):
        return torch.eye(len(xi), dtype=xi.dtype, device=xi.device)

    @staticmethod
    def triang(xi, w):
        diff = (xi[:, None] - xi[None, :]).abs()
        return torch.clamp(1.0 - diff / w, min=0.0)

    @staticmethod
    def sqexp(xi, w):
        diff = (xi[:, None] - xi[None, :]).abs()
        r = torch.exp(-0.5 * (diff / w)**2)
        return r

    @staticmethod
    def matern32(xi, w):
        d = (xi[:, None] - xi[None, :]).abs() * (3 ** 0.5) / w
        return (1.0 + d) * torch.exp(-d)

    @staticmethod
    def matern52(xi, w):
        d = (xi[:, None] - xi[None, :]).abs() * (5 ** 0.5) / w
        return (1.0 + d + d**2 / 3.0) * torch.exp(-d)
