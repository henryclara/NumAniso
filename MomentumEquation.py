from math import sqrt

from firedrake import *

from Rheology import Rheology


class MomentumEquation:
    def __init__(self, U, W, beta2, A, eps, a_s, a_b, g, rhoi, psi, fabric_enabled=False, Ec=0.1, Es=10.0, mesh=None, model="blatter_pattyn", fssa_enabled=False, dimension=2):
        self.U = U
        self.W = W
        self.beta2 = beta2
        self.a_s = a_s
        self.a_b = a_b
        self.g = g
        self.rhoi = rhoi
        self.psi = psi
        self.rheology = Rheology(A, eps)
        self.fabric_enabled = fabric_enabled
        self.Ec = Ec
        self.Es = Es
        self.model = model
        self.mesh = mesh
        self.fssa_enabled = fssa_enabled
        self.dimension = dimension
        self.state = None
        self.velocity = None

        if self.model == "stokes":
            horizontal_cell = interval if self.dimension == 2 else quadrilateral
            horiz_v = FiniteElement("CG", horizontal_cell, 2)
            vert_v = FiniteElement("CG", interval, 2)
            velocity_elt = VectorElement(TensorProductElement(horiz_v, vert_v), dim=self.dimension)
            horiz_p = FiniteElement("CG", horizontal_cell, 1)
            vert_p = FiniteElement("CG", interval, 1)
            pressure_elt = TensorProductElement(horiz_p, vert_p)

            velocity_space = FunctionSpace(mesh, velocity_elt)
            pressure_space = FunctionSpace(mesh, pressure_elt)
            self.stokes_W = velocity_space * pressure_space
            self.state = Function(self.stokes_W, name="stokes_state")
            self.velocity = Function(velocity_space, name="velocity")
        elif self.model != "blatter_pattyn":
            raise ValueError(f"Unknown momentum model: {self.model}")
        else:
            self.velocity = Function(self.U, name="velocity")

    def initialize_velocity(self, w, xref, thick, Lx, yref=None):
        u_init = 10.0 * (1.0 + 0.01 * sin(2.0*pi*xref/Lx))
        if self.model == "stokes":
            if self.dimension == 2:
                initial_velocity = as_vector([u_init, 0.0])
            else:
                initial_velocity = as_vector([u_init, 0.0, 0.0])
            self.state.sub(0).interpolate(initial_velocity)
            self.state.sub(1).assign(0.0)
            self.velocity.assign(self.state.sub(0))
        else:
            self.state = w
            if self.dimension == 2:
                w.sub(0).interpolate(u_init)
                horizontal_divergence = w.sub(0).dx(0)
            else:
                w.sub(0).interpolate(as_vector([u_init, 0.0]))
                u, v = split(w.sub(0))
                horizontal_divergence = u.dx(0) + v.dx(1)
            w.sub(1).project(thick * horizontal_divergence)

    def solve(self, w, u_out, thick, zs, zb, theta, theta_out, dt, n, a2=None):
        if self.model == "stokes":
            return self._solve_stokes(dt, n, a2)

        if theta_out == 0:
            u_solve = Function(self.U)
            u_solve.interpolate(w.sub(0))

            du = TrialFunction(self.U)
            v = TestFunction(self.U)

            u_for_form = u_solve

        else:
            u, q = split(w)

            dw = TrialFunction(self.W)
            v, r = TestFunctions(self.W)

            u_for_form = u

        if self.dimension == 2:
            div_h_u = u_for_form.dx(0)
            div_h_v = v.dx(0)
            basal_velocity = u_for_form * v
            surface_test_slope = v * zs.dx(0)
            bed_test_slope = v * zb.dx(0)
            downslope_test = v
        else:
            div_h_u = u_for_form[0].dx(0) + u_for_form[1].dx(1)
            div_h_v = v[0].dx(0) + v[1].dx(1)
            basal_velocity = u_for_form[0] * v[0] + u_for_form[1] * v[1]
            surface_test_slope = v[0] * zs.dx(0) + v[1] * zs.dx(1)
            bed_test_slope = v[0] * zb.dx(0) + v[1] * zb.dx(1)
            downslope_test = v[0]

        if self.fabric_enabled:
            mu = self.rheology.fabric_viscosity(
                u_for_form, a2, n, self.Ec, self.Es, self.dimension,
            )
        else:
            mu = self.rheology.bpa_viscosity(u_for_form, n, self.dimension)

        if self.dimension == 2:
            F = (
                4 * mu * u_for_form.dx(0) * v.dx(0) * dx
                + mu * u_for_form.dx(1) * v.dx(1) * dx
                + self.beta2 * basal_velocity * ds_b
            )
        else:
            strain = self.rheology.eps_BPA_3D(u_for_form)
            test_strain = self.rheology.eps_BPA_3D(v)
            F = 2.0 * mu * inner(strain, test_strain) * dx + self.beta2 * basal_velocity * ds_b

        if self.dimension == 2:
            nz_s = 1.0 / sqrt(1.0 + zs.dx(0)**2)
            nz_b = 1.0 / sqrt(1.0 + zb.dx(0)**2)
        else:
            nz_s = 1.0 / sqrt(1.0 + zs.dx(0)**2 + zs.dx(1)**2)
            nz_b = 1.0 / sqrt(1.0 + zb.dx(0)**2 + zb.dx(1)**2)

        if theta_out != 0:
            F += theta * self.rhoi * self.g * cos(self.psi) * dt * q * div_h_v * dx
            F -= theta * self.rhoi * self.g * cos(self.psi) * dt * self.a_s * div_h_v * dx

            F += theta * self.rhoi * self.g * cos(self.psi) * dt * nz_s * q * surface_test_slope * ds_t
            F -= theta * self.rhoi * self.g * cos(self.psi) * dt * nz_s * self.a_s * surface_test_slope * ds_t

            F += theta * self.rhoi * self.g * cos(self.psi) * dt * nz_b * q * bed_test_slope * ds_b
            F -= theta * self.rhoi * self.g * cos(self.psi) * dt * nz_b * self.a_s * bed_test_slope * ds_b

            F += r * q * dx - r * thick * div_h_u * dx

        F -= self.rhoi * self.g * cos(self.psi) * zs * div_h_v * dx
        F += self.rhoi * self.g * sin(self.psi) * downslope_test * dx

        F -= self.rhoi * self.g * cos(self.psi) * nz_s * zs * surface_test_slope * ds_t
        F -= self.rhoi * self.g * cos(self.psi) * nz_b * zs * bed_test_slope * ds_b

        if theta_out == 0:
            J = derivative(F, u_solve, du)
            bcs = [DirichletBC(self.U, 0.0, "bottom")]
            problem = NonlinearVariationalProblem(F, u_solve, J=J, bcs=bcs)
        else:
            J = derivative(F, w, dw)
            bcs = [DirichletBC(self.W.sub(0), 0.0, "bottom")]
            problem = NonlinearVariationalProblem(F, w, J=J, bcs=bcs)

        solver = NonlinearVariationalSolver(
            problem,
            solver_parameters={
                "snes_type": "newtonls",
                "snes_linesearch_type": "bt",
                "snes_rtol": 1.0e-8,
                "snes_atol": 1.0e-10,
                "snes_max_it": 100,

                "mat_type": "aij",
                "ksp_type": "preonly",
                "pc_type": "lu",
                "pc_factor_mat_solver_type": "mumps",

                "snes_monitor": None,
                "ksp_monitor_true_residual": None,
                "ksp_error_if_not_converged": None,
            },
        )

        solver.solve()
        if theta_out == 0:
            u_out.assign(u_solve)
            w.sub(0).assign(u_out)
        else:
            u_out.assign(w.sub(0))
        self.velocity = u_out

        return u_out

    def _solve_stokes(self, dt, n, a2):
        velocity, pressure = split(self.state)
        test_velocity, test_pressure = TestFunctions(self.stokes_W)
        trial_state = TrialFunction(self.stokes_W)
        strain = sym(grad(velocity))
        test_strain = sym(grad(test_velocity))

        if self.fabric_enabled:
            mu = self.rheology.stokes_fabric_viscosity(strain, a2, n, self.Ec, self.Es)
        else:
            mu = self.rheology.stokes_viscosity(strain, n)

        normal = FacetNormal(self.mesh)
        velocity_normal = dot(velocity, normal)
        test_normal = dot(test_velocity, normal)
        velocity_tangent = velocity - velocity_normal * normal
        test_tangent = test_velocity - test_normal * normal
        identity = Identity(self.dimension)
        stress = 2.0 * mu * strain - pressure * identity
        test_stress = 2.0 * mu * test_strain - test_pressure * identity
        penalty = 100.0 * mu / CellDiameter(self.mesh)
        if self.dimension == 2:
            gravity = as_vector([sin(self.psi), -cos(self.psi)])
        else:
            gravity = as_vector([sin(self.psi), 0.0, -cos(self.psi)])

        F = (
            2.0 * mu * inner(strain, test_strain) * dx
            - pressure * div(test_velocity) * dx
            - test_pressure * div(velocity) * dx
            - self.rhoi * self.g * dot(gravity, test_velocity) * dx
            + self.beta2 * dot(velocity_tangent, test_tangent) * ds_b
            - dot(dot(stress, normal), normal) * test_normal * ds_b
            - dot(dot(test_stress, normal), normal) * velocity_normal * ds_b
            + penalty * velocity_normal * test_normal * ds_b
        )

        if self.fssa_enabled:
            vertical = self.dimension - 1
            F += (
                self.rhoi * self.g * cos(self.psi) * dt
                * test_velocity[vertical]
                * (velocity_normal + self.a_s * normal[vertical])
                * ds_t
            )

        J = derivative(F, self.state, trial_state)
        bcs = [DirichletBC(self.stokes_W.sub(0), 0.0, "bottom")]
        problem = NonlinearVariationalProblem(F, self.state, J=J, bcs=bcs)
        solver = NonlinearVariationalSolver(
            problem,
            solver_parameters={
                "snes_type": "newtonls",
                "snes_linesearch_type": "bt",
                "snes_rtol": 1.0e-8,
                "snes_atol": 1.0e-10,
                "snes_max_it": 100,
                "mat_type": "aij",
                "ksp_type": "preonly",
                "pc_type": "lu",
                "pc_factor_mat_solver_type": "mumps",
                "snes_monitor": None,
                "ksp_monitor_true_residual": None,
                "ksp_error_if_not_converged": None,
            },
        )
        solver.solve()
        self.velocity.assign(self.state.sub(0))
        return self.velocity
