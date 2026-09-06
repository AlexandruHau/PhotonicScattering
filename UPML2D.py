import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags

# INPUT - Size N of the 2D grid. Initial dielectric arrays will be declared as 2 * N
# OUTPUT - The permittivity & permeability tensors with UPML included
class UPML2D:
    def __init__(self, Ny, Nx, N_PML = 8):

        # Declare the arrays of relative permittivity and permeability
        # and use the 2x resolution to account for the fully staggered grid
        self.ER2 = np.ones((Ny, Nx))
        self.UR2 = np.ones((Ny, Nx))
        self.Sx = np.ones((Ny, Nx), dtype = complex)
        self.Sy = np.ones((Ny, Nx), dtype = complex)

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
            self.sigma = self.sigma_max * (np.sin(np.pi * i / (self.N_PML)))**2

            # Update the rows of the S-tensor
            self.Sy[(self.N_PML - i - 1), :] = self.a * (1 - 1j * 60 * self.sigma)
            self.Sy[(Ny - self.N_PML + i - 1), :] = self.a * (1 - 1j * 60 * self.sigma)

            # Update the columns of the S-tensor
            self.Sx[:, (self.N_PML - i - 1)] = self.a * (1 - 1j * 60 * self.sigma)
            self.Sx[:, (Nx - self.N_PML + i)] = self.a * (1 - 1j * 60 * self.sigma)

        # Calculate the tensor elements 
        self.ERxx = self.ER2 * self.Sy / self.Sx
        self.ERyy = self.ER2 * self.Sx / self.Sy
        self.ERzz = self.ER2 * self.Sx * self.Sy 

        self.URxx = self.UR2 * self.Sy / self.Sx
        self.URyy = self.UR2 * self.Sx / self.Sy   
        self.URzz = self.UR2 * self.Sx * self.Sy

pml2d = UPML2D(50, 50, 10)
plt.imshow(np.abs(pml2d.Sy))
plt.colorbar()
plt.show()
