# -*- coding: utf-8 -*-
# @Author  : Weihang Zhang
# @Email   : zhang.17371@osu.edu
# @File    : StaticGravity.py
# @Create  : 12/10/26 13:52
# @Project : SAGEA-fluid
# @Software: PyCharm
"""
Description:
"""

import os
import xarray as xr
import numpy as np
import pyshtools as pysh
from tqdm import tqdm
from pysrc.SWOT.Settings.SettingSWOT import GravityModel,ReferenceEllipsoid

def ref_ell(RefEll=ReferenceEllipsoid.WGS84):
    if RefEll == ReferenceEllipsoid.WGS84:
        ell = pysh.constants.Earth.wgs84
    return ell

def geoid_model(gravity_model=GravityModel.EGM2008):
    model_name = None
    if gravity_model == GravityModel.EGM2008:
        model_name = "EGM2008.gfc"
    elif gravity_model == GravityModel.EIGEN:
        model_name = "EIGEN-6C4.gfc"
    elif gravity_model == GravityModel.SGG:
        model_name = "SGG-UGM-2.gfc"
    elif gravity_model == GravityModel.XGM2019e:
        model_name = "XGM2019e.gfc"
    elif gravity_model == GravityModel.XGM2019e_2159:
        model_name = "XGM2019e_2159.gfc"
    return model_name

class LoadGravity:
    def __init__(self,InputPath="/Users/zhang.17371/Documents/Datasets/StaticModels/"):
        self.gravity_path = InputPath
        self.gravity_name = geoid_model(gravity_model=GravityModel.EGM2008)
        self.gravity_file = os.path.join(self.gravity_path, self.gravity_name)
        self.ellpsoid = ref_ell(RefEll=ReferenceEllipsoid.WGS84)
        self.maxDegree = 2190
        self.OutputPath = "../../../result/SWOT/Results/Geoid/"

    def set_model(self,gravity_model):
        self.gravity_name = geoid_model(gravity_model=gravity_model)
        self.gravity_file = os.path.join(self.gravity_path, self.gravity_name)
        return self

    def set_ellpsoid(self,ellipsoid):
        self.ellpsoid = ellipsoid
        return self

    def set_maxDegree(self,maxDegree):
        self.maxDegree = maxDegree
        return self

    def set_OutputPath(self,OutputPath="../../../result/SWOT/Results/Geoid/"):
        self.OutputPath = OutputPath
        if not os.path.exists(self.OutputPath):
            os.makedirs(self.OutputPath)
        return self

    def get_shc(self):
        shc = pysh.SHGravCoeffs.from_file(
            self.gravity_file,
            format="icgem",
            lmax=self.maxDegree)
        # print(shc.coeffs.shape)
        return shc

    def get_grid(self):
       pass

    def shc_to_grid(self,isSave=False):
        shc = self.get_shc()
        grd = shc.geoid(
            potref=self.ellpsoid.u0.value, a=self.ellpsoid.a.value,
            f=self.ellpsoid.f.value, omega=self.ellpsoid.omega.value,
            order=3,
            lmax=self.maxDegree, lmax_calc=self.maxDegree,
            grid="DH2",
            extend=False)
        geoid = grd.geoid.data
        lat = grd.geoid.lats()
        lon = grd.geoid.lons()

        print(geoid.shape)
        print(lat.shape)
        print(lon.shape)
        print(f"dlat,dlon:{lat[1] - lat[0]},{lon[1] - lon[0]}")
        print(f"range of lat/lon:{np.min(lat)}~{np.max(lat)} | {np.min(lon)}~{np.max(lon)}")

        if isSave:
            ds = xr.Dataset(
                data_vars={
                    "z": (("lat", "lon"), geoid)
                },
                coords={
                    "lat": ("lat", lat),
                    "lon": ("lon", lon)
                })
            ds.to_netcdf(f"{self.OutputPath}/grid_{self.gravity_name}")

    def grid_to_shc(self):
        pass

    def regional_geoid(self,lat,lon,potref=62636851.7146,isSave=False):

        shc = self.get_shc()
        # 1. WGS84 reference ellipsoid
        a = 6378137.0
        f = 1 / 298.257223563
        omega = 7.292115e-5

        e2 = 2 * f - f ** 2

        gamma_e = 9.7803253359
        k = 0.001931852652458

        # 2. Gravity model parameters
        L = shc.lmax
        GM = shc.gm
        R = shc.r0
        print(f"L/GM/R:{L}/{GM}/{R}")

        lat = np.asarray(lat)
        lon = np.asarray(lon)

        # 3. Degree and order indices
        n, m = np.tril_indices(L + 1)

        C = shc.coeffs[0, n, m]
        S = shc.coeffs[1, n, m]

        # 4. Longitude-dependent functions
        orders = np.arange(L + 1)

        mlon = np.outer(orders, np.deg2rad(lon))

        cos_mlon = np.cos(mlon)
        sin_mlon = np.sin(mlon)

        # 5. Allocate output array
        geoid = np.zeros((len(lat), len(lon)))

        # 6. Calculate each latitude band
        for i, latitude in tqdm(enumerate(lat)):
            phi = np.deg2rad(latitude)

            # Geodetic to geocentric coordinates
            v = a / np.sqrt(1 - e2 * np.sin(phi) ** 2)

            x = v * np.cos(phi)
            z = v * (1 - e2) * np.sin(phi)

            r = np.hypot(x, z)
            phi_gc = np.arctan2(z, x)

            # Fully normalized Legendre functions
            P = pysh.legendre.PlmBar(
                L,
                np.sin(phi_gc),
                csphase=1,
                cnorm=0
            )

            # Radial scaling
            radial = (R / r) ** np.arange(L + 1)

            weight = P * radial[n]

            # Sum over spherical harmonic degree
            A = np.bincount(
                m,
                weights=weight * C,
                minlength=L + 1
            )

            B = np.bincount(
                m,
                weights=weight * S,
                minlength=L + 1
            )

            # Gravitational potential
            V = GM / r * (
                    A @ cos_mlon +
                    B @ sin_mlon
            )

            # Centrifugal potential
            centrifugal = 0.5 * omega ** 2 * x ** 2

            # Total gravity potential
            W = V + centrifugal

            # Somigliana normal gravity formula
            gamma = gamma_e * (
                    1 + k * np.sin(phi) ** 2
            ) / np.sqrt(
                1 - e2 * np.sin(phi) ** 2
            )

            # First-order Bruns formula
            geoid[i, :] = (W - potref) / gamma

        if isSave:
            gd = xr.DataArray(
                geoid,
                coords={"lat": lat,"lon": lon},
                dims=["lat", "lon"],
                name="geoid",
                attrs={
                    "units": "m",
                    "model": f"{self.gravity_name}",
                    "lmax": L,
                    "reference_ellipsoid": "WGS84",
                    "potref": potref,
                    "tide_system": "tide_free",
                    "method": "First-order Bruns formula"})

            gd.to_netcdf(f"{self.OutputPath}/Regional_Geoid_{self.gravity_name}")

        return geoid






def demo_plot():
    from pysrc.SWOT.Plots.Plots import quick_map
    ds = xr.open_dataset("../../../result/SWOT/Results/Geoid/grid_XGM2019e_2159.gfc")
    quick_map(data=ds['z'].values,lat=ds['lat'].values,lon=ds['lon'].values)

def other():
    # WGS84 四个定义常数
    a = 6378137.0
    f = 1 / 298.257223563
    print(f"f:{f}")
    GM = 3.986004418e14
    omega = 7.292115e-5
    # 计算椭球短半轴
    b = a * (1 - f)
    # 计算线偏心距
    E = np.sqrt(a**2 - b**2)
    # 计算椭球表面正常重力位
    U0 = GM / E * np.arctan(E / b) \
         + omega**2 * a**2 / 3
    print(U0)
    U0 = pysh.constants.Earth.wgs84.u0.value
    print(U0)
    print(Ellipsoid_WGS84().a.value)
    print(Ellipsoid_WGS84().f.value)
    print(Ellipsoid_WGS84().omega.value)

def demoLiu():
    from lib.SaGEA.auxiliary.aux_tool.FileTool import FileTool
    from lib.SaGEA.auxiliary.load_file.LoadL2SH import load_SHC
    from pysrc.KITs.LoadFunc.Harmonic import Harmonic
    import lib.SaGEA.auxiliary.preference.EnumClasses as Enums

    lmax = 180
    file_SH = FileTool.get_project_dir("/Users/zhang.17371/Documents/Datasets/StaticModels/XGM2019e.gfc")
    shc = load_SHC(file_SH, key='gfc', lmax=lmax)  # load basin mask (in SHC)
    C20 = shc.value[0,6]
    print(f"C20:{C20}")
    # shc.convert_type(from_type=Enums.PhysicalDimensions.Dimensionless,to_type=Enums.PhysicalDimensions.Geoid)
    # clm,slm = shc.get_cs2d()
    # # lats = np.linspace(-80,80,9600)
    # # lons = np.linspace(-180,180,21600)
    # lats = np.arange(-90,90,0.5)
    # lons = np.arange(-180,180,0.5)
    # print(f"dif:{lats[1]-lats[0]},{lons[1]-lons[0]}")
    # Har = Harmonic(lat=lats,lon=lons,lmax=lmax,option=1)
    # grid = Har.synthesis(cqlm=clm,sqlm=slm)     #(1,n,m)
    # print(grid.shape)
    # quick_map(data=grid[0]-6378137.0, lat=lats, lon=lons)
    # # print(f"clm/slm:{clm}")
    # # grid = shc.to_GRD(grid_space=0.5)

def demo_main():
    a = LoadGravity()
    a.set_model(gravity_model=GravityModel.XGM2019e_2159)
    a.set_maxDegree(maxDegree=2190)
    a.set_OutputPath()
    a.shc_to_grid(isSave=True)
def demo_region():
    region = [60,90,-60,60]
    lon = np.linspace(region[0],region[1],2000)
    lat = np.linspace(region[2],region[3],2000)
    a = LoadGravity().set_model(gravity_model=GravityModel.XGM2019e_2159)
    r_geoid = a.regional_geoid(lat=lat,lon=lon)
    print(f"region_geoid:{r_geoid.shape}")
    from pysrc.SWOT.Plots.Plots import quick_map
    quick_map(data=r_geoid, lat=lat, lon=lon)


if __name__ == "__main__":
    # demo_plot()
    # demo_main()
    demo_region()

