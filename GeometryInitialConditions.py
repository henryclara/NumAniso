from firedrake import *


class GeometryInitialConditions:
    def __init__(self, mesh, Vbar, xref, sigmaref, omega, yref=None):
        self.mesh = mesh
        self.Vbar = Vbar
        self.xref = xref
        self.yref = yref
        self.sigmaref = sigmaref
        self.omega = omega

    def create(self):
        zs = Function(self.Vbar, name="zs").interpolate(500.0 * sin(self.omega * self.xref))
        zb = Function(self.Vbar, name="zb").interpolate(-1000.0 + 500.0 * sin(self.omega * self.xref))
        thick = Function(self.Vbar, name="thick").interpolate(zs - zb)
        if self.yref is None:
            coordinates = as_vector([self.xref, zb + self.sigmaref * thick])
        else:
            coordinates = as_vector([self.xref, self.yref, zb + self.sigmaref * thick])
        self.mesh.coordinates.interpolate(coordinates)
        return zs, zb, thick
