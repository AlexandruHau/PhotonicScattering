# Program for designing the scattering environment
# where the Total Field / Scattered Field analysis occurs
import numpy as np
import matplotlib.pyplot as plt 
from scipy.sparse import diags

class Crystal():
    def __init__(self):

        # Start with some units
        self.m = 1
        self.cm = 1e-2 * self.m

        # Continue with the relattive permittivity values
        self.eps_1 = 1.0
        
        # Unit cell parameters
        self.n_res = 300
        self.Nx = self.n_res
        self.Ny = self.n_res 
        self.a = 2 * self.cm
        self.dx = self.a / self.n_res 
        self.dy = self.a / self.n_res
        self.xa = np.arange(self.Nx) * self.dx 
        self.ya = np.arange(self.Ny) * self.dy
        self.xa = self.xa - np.mean(self.xa)
        self.ya = self.ya - np.mean(self.ya)
        self.Y, self.X = np.meshgrid(self.ya, self.xa)

        # x2 resolution parameters
        self.Nx2 = 2 * self.Nx 
        self.Ny2 = 2 * self.Ny 
        self.dx2 = self.dx / 2 
        self.dy2 = self.dy / 2
        self.xa2 = np.arange(self.Nx2) * self.dx2
        self.xa2 = self.xa2 - np.mean(self.xa2)
        self.ya2 = np.arange(self.Ny2) * self.dy2
        self.ya2 = self.ya2 - np.mean(self.ya2) 
        self.Y2, self.X2 = np.meshgrid(self.ya2, self.xa2)
        self.ER2 = np.ones((self.Ny2, self.Nx2))
        self.UR2 = np.ones((self.Ny2, self.Nx2))   

        # Extract now the material tensors - see the UPML2D design
        self.ERxx = self.ER2[1:int(self.Ny2):2, 0:int(self.Nx2):2]
        self.ERyy = self.ER2[0:int(self.Ny2):2, 1:int(self.Nx2):2]
        self.ERzz = self.ER2[0:int(self.Ny2):2, 0:int(self.Nx2):2]

        self.URxx = self.UR2[0:self.Ny2:2, 1:self.Nx2:2]
        self.URyy = self.UR2[1:self.Ny2:2, 0:self.Nx2:2]
        self.URzz = self.UR2[1:self.Ny2:2, 1:self.Nx2:2]

    # Separate function for applying the PML layers
    def ApplyPML(self, upml2d):
        print(self.ERxx.shape)
        print(upml2d.ERxx.shape)
        self.ERxx = self.ERxx.astype(complex) * upml2d.ERxx
        self.ERyy = self.ERyy.astype(complex) * upml2d.ERyy
        self.ERzz = self.ERzz.astype(complex) * upml2d.ERzz
        self.URxx = self.URxx.astype(complex) * upml2d.URxx
        self.URyy = self.URyy.astype(complex) * upml2d.URyy 
        self.URzz = self.URzz.astype(complex) * upml2d.URzz

    def Diagonalize(self):
        self.ERxx = diags(self.ERxx.flatten())
        self.ERyy = diags(self.ERyy.flatten())
        self.ERzz = diags(self.ERzz.flatten())
        self.URxx = diags(self.URxx.flatten())
        self.URyy = diags(self.URyy.flatten())
        self.URzz = diags(self.URzz.flatten())

class Background(Crystal):
    def __init__(self):
        super().__init__()

class Sphere(Crystal):
    def __init__(self, er_hole):
        super().__init__()
        self.r = 0.3 * self.a
        self.er_fill = 1.0
        self.er_hole = er_hole
        self.ER2 = (self.X2**2 + self.Y2**2) <= self.r**2
        self.ER2 = self.ER2 * self.er_hole
        self.ER2[self.ER2 == 0] = self.er_fill
        self.UR2 = np.ones((self.Nx2, self.Ny2))

class TwoMedia(Crystal):
    def __init__(self, er):
        super().__init__()
        self.ER2 = np.ones((self.Nx2, self.Ny2))
        self.ER2[(self.X2 < 0.005) & (self.X2 > -0.005) & (self.Y2 < 0.01) & (self.Y2 > -0.01)] = er
        self.UR2 = np.ones((self.Nx2, self.Ny2))

        print(np.min(self.xa))
        print(np.max(self.xa))

class Wave():
    def __init__(self):
        self.m = 1
        self.s = 1
        self.Hz = 1 / self.s
        self.GHz = 1e9 * self.Hz
        self.deg = np.pi / 180
        
        # Speed of light constants
        self.e0 = 8.85418782e-12 * 1 / self.m
        self.u0 = 1.25663706e-6 * 1 / self.m 
        self.N0 = np.sqrt(self.u0 / self.e0)
        self.c0 = 299792458 * self.m / self.s

        # Dashboard wave source parameters
        self.f0 = 40 * self.GHz
        self.theta = 45 * self.deg
        self.lam0 = self.c0 / self.f0 
        self.k0 = 2 * np.pi / self.lam0 