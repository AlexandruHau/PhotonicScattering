# Main program for calculating the EM field 
# spatial distribution in the crystal setups
import numpy as np
from scipy.sparse import diags
import scipy.sparse.linalg as lna
import sys
from os import getcwd

sys.path.append(getcwd)

import matplotlib.pyplot as plt
from MEDIUM import *
from UPML2D import UPML2D 
from YEEDER2D import YEEDER2D

# Need both the PML and original permittivity tensors 
# Initialize the crystal and upml2d objects and then apply
# the PML layers
crystal = TwoMedia(8)
wave = Wave()
upml2d = UPML2D(crystal.Nx, crystal.Ny)
crystal.ApplyPML(upml2d)
crystal.Diagonalize()

# Retrieve the incident wave vector parameters
# Work with a continuous sine wave
n_src = np.sqrt(crystal.ER2[21, 21] * crystal.UR2[21, 21])
kx_inc = wave.k0 * n_src * np.sin(wave.theta)
ky_inc = wave.k0 * n_src * np.cos(wave.theta)

# Retireve the differential operators
yeeder2d = YEEDER2D(crystal.Nx, crystal.Ny, crystal.dx, crystal.dy, kx_inc, ky_inc)
DEX, DEY, DHX, DHY = yeeder2d.Operators()
inv_ERxx = diags(1 / crystal.ERxx.diagonal())
inv_ERyy = diags(1 / crystal.ERyy.diagonal())
URzz = crystal.URzz

# Build wave matrix
A = -DHX @ inv_ERyy @ DEX - DHY @ inv_ERxx @ DEY + URzz

# Calculate the source field
f_src = np.exp(-1j * (kx_inc * crystal.X + ky_inc * crystal.Y))

# Q matrix
Q = np.zeros((crystal.Ny, crystal.Nx))
Q[10:, :] = 1
Q = diags(Q.flatten())

# Solve the eigenvalue equation
b = (Q @ A - A @ Q) @ f_src.flatten()
f = lna.spsolve(A, b)
f = f.reshape((crystal.Ny, crystal.Nx))
plt.imshow(np.real(f))
plt.colorbar()
plt.show()