import time
import os
import cv2
import io 
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm
import tempfile
import matplotlib
from numba import njit
import make_graphs as mg
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import colormaps as cmaps
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch
from scipy.optimize import curve_fit
import numpy as np
from statistics import mean
from scipy import constants
from functools import wraps
import mc_simulation as ms

DIRECTORY = "/home/emanuele/Magistrale/LAB_COMP_I/Path_integrals"
VIDEO_FPS = 8
VIDEO_TARGET_FRAMES = 200  # video completo di circa 25 secondi

# For quantum harmonic oscillator in 1D
XMAX=4
M=200
B=10



def main():
    path = ms.random_path(XMAX, M)
    mc_length=ms.taratura(
        XMAX,
        M,
        B,
        nmcs=2000,
        nmcs_eq=200,
        n_lengths=100,
        ordered=False,
        obc=False,
    )

    path=ms.energy_mag_vs_step(
        XMAX,
        M,
        B,
        mc_length,
        nmcs=10000,
        nmcs_eq=200, # unbounded loop!
        ordered=False,
        obc=False,
        n_seeds=1,
        max_lag=21,
    )

    # mg.video_from_path(
    #     total_path_sampled=path
    #     color="viridis"    
    # )

    # energy_mag_vs_T(
    #     L=30,
    #     J=1.0,
    #     nmcs=1000,
    #     T_i = 1, #1.0
    #     T_f = 4, #4.0
    #     delta_T = 0.05,
    #     nmcs_eq = 200,
    #     video=False,
    #     viridis=False,
    #     ordered=False,
    #     obc=False,
    #     n_seeds=30
    # )

if __name__ == "__main__":
    main()