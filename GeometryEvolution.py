from math import sqrt

from firedrake import *
import numpy as np


class GeometryEvolution:
    def __init__(self, Vbar, mesh, xref, sigmaref, dt, time_stepping, a_s, dimension=2, yref=None):
        self.Vbar = Vbar
        self.mesh = mesh
        self.xref = xref
        self.yref = yref
        self.sigmaref = sigmaref
        self.dt = dt
        self.time_stepping = time_stepping
        self.a_s = a_s
        self.dimension = dimension
        if self.dimension == 3:
            self.Vhorizontal = VectorFunctionSpace(
                mesh, "CG", 1, dim=2, vfamily="R", vdegree=0,
            )
        else:
            self.Vhorizontal = Vbar

    def solve_thickness(self, u_out, thick, zb, zs):
        ubar = Function(self.Vhorizontal, name="u_bar")
        ubar.project(u_out)

        if self.dimension == 2:
            speed = sqrt(ubar**2 + 1e-10)
        else:
            speed = sqrt(ubar[0]**2 + ubar[1]**2 + 1e-10)
        h = CellDiameter(self.mesh)
        mu_art = 0.1 * h * speed

        phi = TestFunction(self.Vbar)
        thick_new = TrialFunction(self.Vbar)
        H = Function(self.Vbar)

        if self.dimension == 2:
            def div_flux(thickness):
                return (ubar * thickness).dx(0)

            def diffusion(thickness):
                return mu_art * thickness.dx(0) * phi.dx(0)
        else:
            def div_flux(thickness):
                return (ubar[0] * thickness).dx(0) + (ubar[1] * thickness).dx(1)

            def diffusion(thickness):
                return mu_art * (
                    thickness.dx(0) * phi.dx(0)
                    + thickness.dx(1) * phi.dx(1)
                )

        if self.time_stepping == "im":
            F = (
                thick_new * phi * dx
                - thick * phi * dx
                + self.dt * div_flux(thick_new) * phi * dx
                + self.dt * diffusion(thick_new) * dx
            )
        elif self.time_stepping == "im_mi":
            H_mid = 0.5 * (thick_new + thick)
            F = (
                thick_new * phi * dx
                - thick * phi * dx
                + self.dt * div_flux(H_mid) * phi * dx
                + self.dt * diffusion(H_mid) * dx
            )
        else:
            raise ValueError(f"Unknown time stepping option: {self.time_stepping}")

        solve(lhs(F) == rhs(F), H)
        thick.assign(H)
        thick.dat.data[:] = np.maximum(thick.dat.data, 10.0)
        zs.assign(zb + thick)
        self.update_mesh(thick, zb)

    def solve_surface(self, velocity, thick, zb, zs):
        phi = TestFunction(self.Vbar)
        surface_new = TrialFunction(self.Vbar)
        surface = Function(self.Vbar, name="surface")

        if self.time_stepping == "im":
            surface_adv = surface_new
        elif self.time_stepping == "im_mi":
            surface_adv = 0.5 * (surface_new + zs)
        else:
            raise ValueError(f"Unknown time stepping option: {self.time_stepping}")

        if self.dimension == 2:
            surface_advection = velocity[0] * surface_adv.dx(0)
            vertical_velocity = velocity[1]
        else:
            surface_advection = (
                velocity[0] * surface_adv.dx(0)
                + velocity[1] * surface_adv.dx(1)
            )
            vertical_velocity = velocity[2]

        F = (
            (surface_new - zs) * phi * ds_t
            + self.dt * surface_advection * phi * ds_t
            - self.dt * (vertical_velocity + self.a_s) * phi * ds_t
        )

        solve(lhs(F) == rhs(F), surface)
        thick.assign(surface - zb)
        thick.dat.data[:] = np.maximum(thick.dat.data, 10.0)
        zs.assign(zb + thick)
        self.update_mesh(thick, zb)

    def update_mesh(self, thick, zb):
        if self.dimension == 2:
            coordinates = as_vector([self.xref, zb + self.sigmaref * thick])
        else:
            coordinates = as_vector([self.xref, self.yref, zb + self.sigmaref * thick])
        self.mesh.coordinates.interpolate(coordinates)
