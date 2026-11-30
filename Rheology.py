from firedrake import *


class Rheology:
    def __init__(self, A, eps):
        self.A = A
        self.eps = eps

    def viscosity(self, u, n=3, E=1.0):
        eps_e2 = u.dx(0)**2 + 0.25 * u.dx(1)**2
        mu = 0.5 * (E * self.A)**(-1.0 / n) * (eps_e2 + self.eps**2)**((1.0 - n) / (2.0 * n))
        return mu

    def stokes_viscosity(self, strain, n=3, E=1.0):
        eps_e2 = 0.5 * inner(strain, strain)
        return 0.5 * (E * self.A)**(-1.0 / n) * (eps_e2 + self.eps**2)**((1.0 - n) / (2.0 * n))

    def eps_BPA_2D(self, u):
        u1 = u
        return as_tensor([[u1.dx(0), 0.0, 0.5 * u1.dx(1)],
                         [0.0, 0.0, 0.0],
                         [0.5 * u1.dx(1), 0.0, -u1.dx(0)]])

    def eps_BPA_3D(self, u):
        ux, uy = u[0], u[1]
        shear_xy = 0.5 * (ux.dx(1) + uy.dx(0))
        shear_xz = 0.5 * ux.dx(2)
        shear_yz = 0.5 * uy.dx(2)
        return as_tensor([
            [ux.dx(0), shear_xy, shear_xz],
            [shear_xy, uy.dx(1), shear_yz],
            [shear_xz, shear_yz, -(ux.dx(0) + uy.dx(1))],
        ])

    def bpa_strain(self, u, dimension):
        if dimension == 2:
            return self.eps_BPA_2D(u)
        return self.eps_BPA_3D(u)

    def bpa_viscosity(self, u, n, dimension, E=1.0):
        if dimension == 2:
            return self.viscosity(u, n, E)
        return self.stokes_viscosity(self.eps_BPA_3D(u), n, E)

    def tau_RSS_2(self, eps, a2, a4, n):
        eps_2 = dot(eps, eps)
        eps_eff_sq = inner(eps, eps_2) + self.eps**2
        strain_scale = eps_eff_sq**((1.0 - n) / n)
        t1 = self.A**(-2/n) * strain_scale * inner(eps_2, a2)
        i, j, k, l = indices(4)
        a4_contract_eps = as_tensor(a4[i, j, k, l] * eps[k, l], (i, j))
        t2 = self.A**(-2/n) * strain_scale * inner(eps, a4_contract_eps)
        return t1 + t2

    def deformation(self, eps, a2, n):
        i, j, k, l = indices(4)
        a2_iso = as_tensor([[1/3, 0, 0],
                            [0, 1/3, 0],
                            [0, 0, 1/3]])
        I = Identity(3)
        a4_iso = as_tensor(
            (
                I[i, j] * I[k, l]
                + I[i, k] * I[j, l]
                + I[i, l] * I[j, k]
            ) / 15,
            (i, j, k, l)
        )
        a4 = as_tensor(a2[i, j] * a2[k, l], (i, j, k, l))
        a4_contract_eps = as_tensor(a4[i, j, k, l] * eps[k, l], (i, j))
        a4_iso_contract_eps = as_tensor(a4_iso[i, j, k, l] * eps[k, l], (i, j))
        return (
            self.tau_RSS_2(eps, a2, a4, n)
            / self.tau_RSS_2(eps, a2_iso, a4_iso, n)
        )

    def Enhancement(self, D, Ec, Es):
        D_safe = max_value(D, 1.0e-12)
        gamma = - (8/21) * ((Es - 1) / (Ec - 1))
        low_branch = (1.0 - Ec) * D_safe**gamma + Ec
        high_branch = ((Es - 1.0) * D**2 + (5.0/2.0)**2 - Es) / ((5.0/2.0)**2 - 1.0)
        return conditional(le(D, 1.0), low_branch, high_branch)

    def fabric_viscosity(self, u, a2, n, Ec, Es, dimension=2):
        eps = self.bpa_strain(u, dimension)
        deformation_factor = self.deformation(eps, a2, n)
        E = self.Enhancement(deformation_factor, Ec, Es)
        return self.bpa_viscosity(u, n, dimension, E)

    def stokes_fabric_viscosity(self, strain, a2, n, Ec, Es):
        if strain.ufl_shape == (2, 2):
            eps = as_tensor([
                [strain[0, 0], 0.0, strain[0, 1]],
                [0.0, 0.0, 0.0],
                [strain[1, 0], 0.0, strain[1, 1]],
            ])
        else:
            eps = strain
        deformation_factor = self.deformation(eps, a2, n)
        E = self.Enhancement(deformation_factor, Ec, Es)
        return self.stokes_viscosity(strain, n, E)
