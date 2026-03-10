import numpy as np
from .. import util
from . import Source

class fixedMogi(Source):
    """
    A class used to represent a point source at a pre-defined location.
    
    attributes : 
    xcen, ycen, d

    parameters : 
    dV: volume change
    """

    def __init__(self, data, xcen=None, ycen=None, d=None):
        self.data = data
        self.offsets = False
        self.parameters = None
        self.x0 = None
        self.low_bounds = []
        self.high_bounds = []
        self.xcen = 0 if xcen is None else xcen
        self.ycen = 0 if ycen is None else ycen
        self.d = 1 if d is None else d

        super().__init__(data)

    def time_dependent(self):
        return False
    
    def get_source_id(self):
        return "fixedMogi"
    
    def bayesian_steps(self):
        steps = 1010000  
        burnin = 10000   
        thin = 1000      
        return steps, burnin, thin
        
    def time_dependent(self):
        return False
    
    def set_parnames(self):
        """
        Function defining the names for the parameters in the model.
        """
        self.parameters = ("dV",)  
    
    def model(self, x, y, dV, nu=0.25):
        """
        3d displacement field on surface from point source (Mogi, 1958)

        Parameters:
            x: x-coordinate for displacement (m)
            y: y-coordinate for displacement (m)
            dV: change in volume (m^3)
            dP: change in pressure (Pa)
            nu: poisson's ratio for medium (default 0.25)
            mu: shear modulus for medium (Pa) (default 4e9)
        
        Returns:
            ux (array) : displacements in east in meters.
            uy (array) : displacements in north in meters.
            uz (array) : displacements in vertical in meters.
        """
        nans=np.array([x*0+1e6,x*0+1e6,x*0+1e6])
        if self.d<=0:
            return nans
        # Center coordinate grid on point source
        x = x - self.xcen
        y = y - self.ycen

        # Convert to surface cylindrical coordinates
        th, rho = util.cart2pol(x,y) # surface angle and radial distance
        R = np.sqrt(self.d**2+rho**2)     # radial distance from source

        # Mogi displacement calculation
        C = ((1-nu) / np.pi) * dV
        ur = C * rho / R**3    # horizontal displacement, m
        uz = C * self.d / R**3      # vertical displacement, m

        ux, uy = util.pol2cart(th, ur)
        
        return ux, uy, uz #returns tuple
        #return np.array([ux,uy,uz])
    
