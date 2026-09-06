import numpy as np
from scipy.sparse import diags
import matplotlib.pyplot as plt 

# INPUT - sizes Nx & Ny of the 2D grid
#       - resolution parameters dx & dy of the 2D grid
#       - Incident wavevector values kx and ky
# OUTPUT - The DEX, DEY, DHX & DHY operators

# Implement the derivatives as a matrix operator
class YEEDER2D:
    def __init__(self, Nx, Ny, dx, dy, kx, ky):

        # Create the new value M = Nx * Ny
        M = Nx * Ny

        # Implement the phase factors on x and y
        self.x_phase = np.exp(-1j * kx * Nx * dx)
        self.y_phase = np.exp(-1j * ky * Ny * dy)

        # Begin with the diagonals for the x operators - 
        # the main diagonal and the adjacent one
        self.main_diags = np.ones(M) * (-1)
        self.second_diags_x = np.ones(M - 1)
        self.second_diags_x[(Nx - 1)::Nx] = 0
        
        # Now implement the diagonals for the y operators - 
        # the main diagonal and the one at distance N
        self.second_diags_y = np.ones(M - Nx)

        # Work on the diagonals containing the phase x-factor
        self.phase_diags_x = np.zeros(M)
        self.phase_diags_x[0::Nx] = self.x_phase 

        # Work on the diagonals containing the phase y-factor
        self.phase_diags_y = np.ones(M) * self.y_phase

        # Create the required lists and differential operators for Ex
        self.diagonals_e_x = [self.main_diags, self.second_diags_x, self.phase_diags_x]
        self.Diff_e_x = diags(self.diagonals_e_x, [0, 1, -(Nx - 1)]) / dx

        # Create the required lists and differential operators for Ey
        self.diagonals_e_y = [self.main_diags, self.second_diags_y, self.phase_diags_y]
        self.Diff_e_y = diags(self.diagonals_e_y, [0, Nx, -(M - Nx)]) / dy

        # Create the required arrays and diff operators for Hx 
        self.Diff_h_x = (-1) * self.Diff_e_x.conj().T

        # Create the required arrays and diff operators for Hy
        self.Diff_h_y = (-1) * self.Diff_e_y.conj().T

    # Method for returning the differential operators
    def Operators(self):
        return self.Diff_e_x, self.Diff_e_y, self.Diff_h_x, self.Diff_h_y