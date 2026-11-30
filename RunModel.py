from firedrake import *
from firedrake import CheckpointFile
import numpy as np
import os

from GeometryInitialConditions import GeometryInitialConditions
from MomentumEquation import MomentumEquation
from GeometryEvolution import GeometryEvolution
from FabricEvolution import FabricEvolution
from Parameters import Parameters


class RunModel:
    def __init__(self):
        self.dimension = Parameters.dimension
        self.Lx = Parameters.Lx
        nx = Parameters.nx
        ny = Parameters.ny
        nz = Parameters.nz

        if self.dimension == 2:
            base = PeriodicIntervalMesh(nx, self.Lx)
        elif self.dimension == 3:
            base = PeriodicRectangleMesh(
                nx, ny, self.Lx, Parameters.Ly,
                direction="both", quadrilateral=True,
            )
        else:
            raise ValueError(f"Unsupported model dimension: {self.dimension}")
        self.mesh = ExtrudedMesh(base, layers=nz, layer_height=1.0 / nz)

        Xref = Function(self.mesh.coordinates.function_space(), name="Xref")
        Xref.interpolate(SpatialCoordinate(self.mesh))
        if self.dimension == 2:
            self.xref, self.sigmaref = split(Xref)
            self.yref = None
            horizontal_cell = interval
        else:
            self.xref, self.yref, self.sigmaref = split(Xref)
            horizontal_cell = quadrilateral

        horiz = FiniteElement("CG", horizontal_cell, 1)
        vert = FiniteElement("CG", interval, 1)
        scalar_elt = TensorProductElement(horiz, vert)

        if self.dimension == 2:
            self.U = FunctionSpace(self.mesh, scalar_elt)
        else:
            self.U = FunctionSpace(self.mesh, VectorElement(scalar_elt, dim=2))

        self.Vbar = FunctionSpace(self.mesh, "CG", 1, vfamily="R", vdegree=0)

        self.W = self.U * self.Vbar
        self.w = Function(self.W)

        u, q = split(self.w)
        v, r = TestFunctions(self.W)

        self.u_out = Function(self.U, name="u")

        self.u_prev = Function(self.U)
        self.u_prev_ts = Function(self.U)

        self.A = Constant(Parameters.A)
        self.omega = 2.0*np.pi / self.Lx
        self.psi = np.deg2rad(Parameters.psi_deg)
        g = Parameters.g
        rhoi = Parameters.rhoi
        rhow = Parameters.rhow

        eps = Constant(Parameters.eps)
        self.ns = Parameters.ns

        self.beta2 = Function(self.Vbar, name="beta2")
        self.beta2.interpolate(Parameters.beta2 * (1.0 + sin(2.0*pi*self.xref/self.Lx)))

        self.a_s = Constant(Parameters.a_s)
        a_b = Constant(Parameters.a_b)

        self.dts = Parameters.dts
        self.theta_outs = Parameters.theta_outs

        zeta = Constant(Parameters.zeta)
        self.T = Parameters.T
        self.time_stepping = Parameters.time_stepping

        self.g = g
        self.rhoi = rhoi
        self.eps = eps
        self.a_b = a_b
        self.fabric_enabled = Parameters.fabric_enabled
        self.fabric = FabricEvolution(self.mesh, Constant(Parameters.iota), self.dimension) if self.fabric_enabled else None
        self.Ec = Parameters.Ec
        self.Es = Parameters.Es
        self.momentum_model = Parameters.momentum_model
        self.stokes_fssa = Parameters.stokes_fssa

    def run(self):
        for dt in self.dts:
            theta_values = self.theta_outs if self.momentum_model == "blatter_pattyn" else [None]
            for theta_out in theta_values:
                if dt == 0.01 and theta_out == 1:
                    continue

                geometry_ic = GeometryInitialConditions(
                    self.mesh, self.Vbar, self.xref, self.sigmaref,
                    self.omega, self.yref,
                )
                momentum = MomentumEquation(
                    self.U, self.W, self.beta2, self.A, self.eps,
                    self.a_s, self.a_b, self.g, self.rhoi, self.psi,
                    self.fabric_enabled, self.Ec, self.Es,
                    self.mesh, self.momentum_model, self.stokes_fssa,
                    self.dimension,
                )
                geometry_evolution = GeometryEvolution(
                    self.Vbar, self.mesh, self.xref, self.sigmaref,
                    dt, self.time_stepping, self.a_s,
                    self.dimension, self.yref,
                )

                print("=" * 80)
                theta_label = f", theta_out={theta_out:g}" if theta_out is not None else ""
                print(f"Starting run with dt={dt:g}{theta_label}, model={self.momentum_model}, dimension={self.dimension}D")
                print("=" * 80)

                theta = Constant(theta_out) if theta_out is not None else None
                num_TS = int(self.T / dt)

                zs, zb, thick = geometry_ic.create()
                momentum.initialize_velocity(
                    self.w, self.xref, thick, self.Lx, self.yref,
                )
                velocity = momentum.velocity if self.momentum_model == "stokes" else self.u_out
                if self.fabric_enabled:
                    self.fabric.initialize()

                self.u_prev.assign(0.0)
                self.u_prev_ts.assign(0.0)

                run_label = (
                    f"{self.dimension}D_{self.momentum_model}_dt{dt:g}_"
                    f"{'theta' + format(theta_out, 'g') if theta_out is not None else 'stokes'}"
                )
                checkpoint_dir = f"checkpoints/{run_label}"
                os.makedirs(checkpoint_dir, exist_ok=True)
                checkpoint_name = f"{checkpoint_dir}/state.h5"
                with CheckpointFile(checkpoint_name, "w") as checkpoint:
                    checkpoint.save_mesh(self.mesh)

                    checkpoint.save_function(momentum.state, name="momentum_state", idx=0)
                    checkpoint.save_function(velocity, name="velocity", idx=0)
                    checkpoint.save_function(thick, name="thickness", idx=0)
                    checkpoint.save_function(zs, name="surface", idx=0)
                    checkpoint.save_function(zb, name="bed", idx=0)
                    if self.fabric_enabled:
                        checkpoint.save_function(self.fabric.a2, name="a2", idx=0)

                    for i in range(num_TS):
                        for j, n in enumerate(self.ns):
                            print("Solving with n = ", n)
                            a2 = self.fabric.a2 if self.fabric_enabled else None
                            velocity = momentum.solve(
                                self.w, self.u_out, thick, zs, zb,
                                theta, theta_out, dt, n, a2,
                            )
                            if self.momentum_model == "blatter_pattyn":
                                self.u_prev.assign(velocity)

                        if self.fabric_enabled:
                            print("Solving fabric evolution now...")
                            self.fabric.solve(velocity, dt)

                        if self.momentum_model == "stokes":
                            print("Solving free-surface evolution now...")
                            geometry_evolution.solve_surface(velocity, thick, zb, zs)
                        else:
                            print("Solving thickness evolution now...")
                            geometry_evolution.solve_thickness(velocity, thick, zb, zs)

                        print("Finished geometry evolution...")
                        print("Year: ", (i+1)*dt)

                        t = (i + 1) * dt
                        idx = i + 1

                        checkpoint.save_function(momentum.state, name="momentum_state", idx=idx)
                        checkpoint.save_function(velocity, name="velocity", idx=idx)
                        checkpoint.save_function(thick, name="thickness", idx=idx)
                        checkpoint.save_function(zs, name="surface", idx=idx)
                        checkpoint.save_function(zb, name="bed", idx=idx)
                        if self.fabric_enabled:
                            checkpoint.save_function(self.fabric.a2, name="a2", idx=idx)
