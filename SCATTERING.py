# Main program for calculating the EM field 
# spatial distribution in the crystal setups
import numpy as np
from scipy.sparse import diags
import scipy.sparse.linalg as lna

import matplotlib.pyplot as plt
from MEDIUM import Crystal 
from UPML2D import UPML2D 
from YEEDER2D import YEEDER2D

# Need both the PML and original permittivity tensors 
# Initialize the crystal and upml2d objects and then apply
# the PML layers
crystal = Crystal()
upml2d = UPML2D(crystal.Nx, crystal.Ny)
crystal.ApplyPML(upml2d)

# Retrieve the incident wave vector parameters
# Work with a continuous sine wave
n_src = np.sqrt(crystal.ER2[0, 0] * crystal.UR2[0, 0])
kx_inc = crystal.k0 * n_src * np.sin(crystal.theta)
ky_inc = crystal.k0 * n_src * np.cos(crystal.theta)

# Retireve the differential operators
yeeder2d = YEEDER2D(crystal.Nx, crystal.Ny, crystal.dx, crystal.dy, kx_inc, ky_inc)
DEX, DEY, DHX, DHY = yeeder2d.Operators()
inv_ERxx = diags(1 / crystal.ERxx.diagonal())
inv_ERyy = diags(1 / crystal.ERyy.diagonal())
URzz = crystal.URzz

# Build wave matrix
A = -DHX * inv_ERyy * DEX - DHY * inv_ERxx * DEY + URzz

# Calculate the source field
f_src = np.exp(-1j * (kx_inc * crystal.X + ky_inc * crystal.Y))

# Solve the eigenvalue equation
b = f_src.ravel()
f = lna.spsolve(A, b)
f = f.reshape((crystal.Nx, crystal.Ny))
plt.imshow(np.abs(f))
plt.colorbar()
plt.show()

