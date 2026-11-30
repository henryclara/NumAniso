class Parameters:
    dimension = 2
    Lx = 80000.0
    Ly = Lx
    nx = 100
    ny = 10
    nz = 10

    yearinsec = 365.25 * 24 * 60 * 60
    A = 2.0e-25 * yearinsec * 1.0e18
    psi_deg = 1.0
    g = 9.8*yearinsec**2
    rhoi = 917.0/(1.0e6*yearinsec**2)
    rhow = 1028.0/(1.0e6*yearinsec**2)
    eps = 1e-6

    beta2 = 1000.0
    a_s = 0.0
    a_b = 0.0
    zeta = 0.0

    dts = [0.1]
    theta_outs = [1, 0]
    ns = [3]
    T = 100
    time_stepping = "im"

    fabric_enabled = False
    iota = 1.0
    Ec = 0.1
    Es = 10.0

    momentum_model = "blatter_pattyn"
    stokes_fssa = False
    stokes_fssa = False
