from firedrake import *


class FabricEvolution:
    def __init__(self, mesh, iota, dimension=2):
        self.TT = TensorFunctionSpace(mesh, "CG", 1, shape=(3, 3))
        self.a2 = Function(self.TT, name="a2")
        self.a2.interpolate(Identity(3) / 3.0)
        self.iota = iota
        self.dimension = dimension

    def eps_BPA_2D(self, u):
        u1 = u
        return as_tensor([[u1.dx(0), 0.0, 0.5 * u1.dx(1)],
                          [0.0, 0.0, 0.0],
                          [0.5 * u1.dx(1), 0.0, -u1.dx(0)]])

    def spin_BPA_2D(self, u):
        du_dz = u.dx(1)
        return as_tensor([
            [0.0, 0.0, 0.5 * du_dz],
            [0.0, 0.0, 0.0],
            [-0.5 * du_dz, 0.0, 0.0],
        ])

    def a4_D(self, D):
        return inner(D, self.a2) * self.a2

    def initialize(self):
        self.a2.interpolate(Identity(3) / 3.0)

    def solve(self, u_out, dt):
        if u_out.ufl_shape == ():
            D = self.eps_BPA_2D(u_out)
            spin = self.spin_BPA_2D(u_out)
            advection = u_out * self.a2.dx(0)
        elif self.dimension == 2:
            ux, uz = u_out[0], u_out[1]
            D = as_tensor([
                [ux.dx(0), 0.0, 0.5 * (ux.dx(1) + uz.dx(0))],
                [0.0, 0.0, 0.0],
                [0.5 * (ux.dx(1) + uz.dx(0)), 0.0, uz.dx(1)],
            ])
            spin_xz = 0.5 * (ux.dx(1) - uz.dx(0))
            spin = as_tensor([
                [0.0, 0.0, spin_xz],
                [0.0, 0.0, 0.0],
                [-spin_xz, 0.0, 0.0],
            ])
            advection = ux * self.a2.dx(0)
        elif u_out.ufl_shape == (2,):
            ux, uy = u_out[0], u_out[1]
            D = as_tensor([
                [ux.dx(0), 0.5 * (ux.dx(1) + uy.dx(0)), 0.5 * ux.dx(2)],
                [0.5 * (ux.dx(1) + uy.dx(0)), uy.dx(1), 0.5 * uy.dx(2)],
                [0.5 * ux.dx(2), 0.5 * uy.dx(2), -(ux.dx(0) + uy.dx(1))],
            ])
            spin_xy = 0.5 * (ux.dx(1) - uy.dx(0))
            spin_xz = 0.5 * ux.dx(2)
            spin_yz = 0.5 * uy.dx(2)
            spin = as_tensor([
                [0.0, spin_xy, spin_xz],
                [-spin_xy, 0.0, spin_yz],
                [-spin_xz, -spin_yz, 0.0],
            ])
            advection = ux * self.a2.dx(0) + uy * self.a2.dx(1)
        else:
            ux, uy, uz = u_out[0], u_out[1], u_out[2]
            velocity_gradient = grad(u_out)
            D = sym(velocity_gradient)
            spin = 0.5 * (velocity_gradient - transpose(velocity_gradient))
            advection = ux * self.a2.dx(0) + uy * self.a2.dx(1)
        a2_old = Function(self.TT, name="a2_old").assign(self.a2)
        b2 = TestFunction(self.TT)

        rotation = dot(spin, self.a2) - dot(self.a2, spin)
        stretching = (
            dot(D, self.a2)
            + dot(self.a2, D)
            - 2.0 * inner(D, self.a2) * self.a2
        )

        F = inner(
            self.a2 - a2_old
            + dt * advection
            - dt * (rotation + self.iota * stretching),
            b2,
        ) * dx

        J = derivative(F, self.a2)
        problem = NonlinearVariationalProblem(F, self.a2, J=J)
        solver = NonlinearVariationalSolver(
            problem,
            solver_parameters={
                "snes_type": "newtonls",
                "snes_rtol": 1.0e-8,
                "snes_atol": 1.0e-10,
                "snes_max_it": 30,
                "ksp_type": "preonly",
                "pc_type": "lu",
            },
        )
        solver.solve()
