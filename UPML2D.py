import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags

# INPUT - Size N of the 2D grid. Initial dielectric arrays will be declared as 2 * N
# OUTPUT - The permittivity & permeability tensors with UPML included
class UPML2D:
    def __init__(self, Ny, Nx, N_PML = 20):

        # Declare the arrays of relative permittivity and permeability
        # and use the 2x resolution to account for the fully staggered grid
        self.ER2 = np.ones((2 * Ny, 2 * Nx))
        self.UR2 = np.ones((2 * Ny, 2 * Nx))
        self.Sx = np.ones((2 * Ny, 2 * Nx), dtype = complex)
        self.Sy = np.ones((2 * Ny, 2 * Nx), dtype = complex)

        # Create the UPML boundaries
        # Begin by setting the limits for the UPML limits and
        # declaring the UPML parameters
        self.N_PML = N_PML
        self.a_max = 4
        self.exp = 3
        self.sigma_max = 1

        # Update the edge rows and columns - the PML layers
        for i in range(self.N_PML):

            # Update the a and sigma coefficients
            self.a = 1 + (self.a_max - 1) * ((i + 1) / self.N_PML)**(self.exp)
            self.sigma = self.sigma_max * (np.sin(np.pi * i / (2 * self.N_PML)))**2

            # Update the rows of the S-tensor
            self.Sy[(self.N_PML - i - 1), :] = self.a * (1 - 1j * 60 * self.sigma)
            self.Sy[(2 * Ny - self.N_PML + i - 1), :] = self.a * (1 - 1j * 60 * self.sigma)

            # Update the columns of the S-tensor
            self.Sx[:, (self.N_PML - i - 1)] = self.a * (1 - 1j * 60 * self.sigma)
            self.Sx[:, (2 * Nx - self.N_PML + i)] = self.a * (1 - 1j * 60 * self.sigma)

        # Calculate the tensor elements 
        self.ERxx = self.ER2 * self.Sy / self.Sx
        self.ERyy = self.ER2 * self.Sx / self.Sy
        self.ERzz = self.ER2 * self.Sx * self.Sy 

        self.URxx = self.UR2 * self.Sy / self.Sx
        self.URyy = self.UR2 * self.Sx / self.Sy   
        self.URzz = self.UR2 * self.Sx * self.Sy

        # Select now the permittivity and permeability tensors
        # so that the staggered grid method remains valid
        # NOTE: Only the elements on the main diagonal are non-zero
        self.ERxx = self.ERxx[1:(2 * Ny):2, 0:(2 * Nx):2]
        self.ERyy = self.ERyy[0:(2 * Ny):2, 1:(2 * Nx):2]
        self.ERzz = self.ERzz[0:(2 * Ny):2, 0:(2 * Nx):2]

        self.URxx = self.URxx[0:(2 * Ny):2, 1:(2 * Nx):2]
        self.URyy = self.URyy[1:(2 * Ny):2, 0:(2 * Nx):2]
        self.URzz = self.URzz[1:(2 * Ny):2, 1:(2 * Nx):2]

        # Diagonalize now the tensors and represent them using sparse data
        self.ERxx = diags(self.ERxx.flatten())
        self.ERyy = diags(self.ERyy.flatten())
        self.ERzz = diags(self.ERzz.flatten())
        self.URxx = diags(self.URxx.flatten())
        self.URyy = diags(self.URyy.flatten())
        self.URzz = diags(self.URzz.flatten())
