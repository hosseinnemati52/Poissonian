# -*- coding: utf-8 -*-
"""
Created on Wed Sep 10 16:38:47 2025

@author: Nemat002
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os
import ast
import matplotlib.animation as animation
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import linregress
import json


def save_object(obj, filename):
    """
    Save an object's attributes to a text file in JSON format.
    Only JSON-compatible attributes (numbers, strings, lists, dicts) will be saved.
    """
    with open(filename, "w") as f:
        json.dump(obj.__dict__, f, indent=4)

def load_object(cls, filename):
    """
    Load attributes from a JSON file and recreate the object
    by passing them to the class constructor.
    """
    with open(filename, "r") as f:
        data = json.load(f)
    return cls(**data)

class paramsClass:
  l_w_0 = 0 # how far the effect ON wt cells can reach
  l_c_0 = 0 # how far the effect ON ca cells can reach
  
class initClass:
  n_w_init = 0
  n_c_init = 0

def params_func():
    params = paramsClass()
    params.char_cell_size = 10 #micron 
    params.l_w_0 = 0.0 * params.char_cell_size # how far the effect ON wt cells can reach
    params.l_c_0 = 1 * params.char_cell_size # how far the effect ON ca cells can reach
    
    params.beta_w_unaff = 0.0284
    params.beta_c_unaff = 0.0398
    
    params.beta_w_aff = 0.01
    params.beta_c_aff = 0.0398
    
    return params

def init_func(params):
    
    init = initClass()
    
    init.n_w_init = 30
    init.n_c_init = 20
    
    init.A_w_init = init.n_w_init * params.char_cell_size**2
    init.A_c_init = init.n_c_init * params.char_cell_size**2
    
    total_A = init.A_w_init + init.A_c_init
    
    init.r = np.sqrt(total_A/(4*np.pi))
    
    # A = 2*\pi*(r^2)*(1 - cos \theta)
    init.theta_2 = np.arccos( 1 - init.A_c_init / (2 * np.pi * init.r**2) ) # border of wt and c
    
    # split of c
    init.theta_1 = init.theta_2 - params.l_c_0/init.r
    if init.theta_1>0:
        init.A_c_unaff = 2 * np.pi * (init.r**2) * (1-np.cos(init.theta_1))
        init.A_c_aff   = init.A_c_init - init.A_c_unaff
    elif init.theta_1 <= 0:
        init.theta_1 = 0
        init.A_c_unaff = 0
        init.A_c_aff   = init.A_c_init
    # split of c

    # split of wt    
    init.theta_3 = init.theta_2 + params.l_w_0/init.r
    if init.theta_3 < np.pi:
        init.A_w_unaff = 2 * np.pi * (init.r**2) * (1-np.cos(np.pi - init.theta_3))
        init.A_w_aff   = init.A_w_init - init.A_w_unaff
    elif init.theta_3 >= np.pi:
        init.theta_3 = np.pi
        init.A_w_unaff = 0
        init.A_w_aff   = init.A_w_init
    # split of wt
    
    return init

def frame_plotter(theta_1, theta_2, theta_3, r, t, file_name=None):
    """
    Plot a circle of radius r (side view) and show a spherical cap defined by polar angle theta.
    The cap is separated along the x-direction.
    """
    
    # x_min = -2 * r
    # x_max =  2 * r
    
    x_min = -70
    x_max =  70
    
    fig, ax = plt.subplots(figsize=(6,6))
    ax.scatter([0],[0], color='k', s=10, zorder=10)
    ax.scatter([x_min, x_max],[0, 0], color='b', s=10, marker='*')
    
    # Circle outline
    phi_up = np.linspace(0, np.pi, 400)
    phi_dn = np.linspace(np.pi, 2*np.pi,  400)
    
    x_circle_up = r * np.cos(phi_up)
    y_circle_up = r * np.sin(phi_up)
    
    x_circle_dn = r * np.cos(phi_dn)
    y_circle_dn = r * np.sin(phi_dn)
    
    ax.plot(x_circle_up, y_circle_up, 'k', linewidth=1)
    ax.plot(x_circle_dn, y_circle_dn, 'k', linewidth=1)
    
    ax.plot([x_min, x_max], [0,0], 'k', linestyle='dashed', alpha=0.3, linewidth=1)
    ax.set_aspect('equal')
    
    
    x_theta_1 = r * np.cos(theta_1) # border of c touched and c untouched
    y_theta_1_up =   r * np.sin(theta_1) # border of c touched and c untouched
    y_theta_1_dn = - r * np.sin(theta_1) # border of c touched and c untouched
    
    x_theta_2 = r * np.cos(theta_2) # border of wt and c
    y_theta_2_up =   r * np.sin(theta_2) # border of wt and c
    y_theta_2_dn = - r * np.sin(theta_2) # border of wt and c
    
    x_theta_3 = r * np.cos(theta_3) # border of wt touvhed and untouched
    y_theta_3_up =   r * np.sin(theta_3) # border of wt touched and untouched
    y_theta_3_dn = - r * np.sin(theta_3) # border of wt touched and untouched
    
    
    ax.plot([x_theta_1, x_theta_1], [y_theta_1_dn, y_theta_1_up], 'k', linestyle='dashed', linewidth=1)
    ax.plot([x_theta_2, x_theta_2], [y_theta_2_dn, y_theta_2_up], 'k', linewidth=1)
    ax.plot([x_theta_3, x_theta_3], [y_theta_3_dn, y_theta_3_up], 'k', linestyle='dashed', linewidth=1)
    
    # X range for the cap region
        
    
    # untouched wt
    x_cap = np.linspace(-r, x_theta_3, 100)
    y_cap_up = np.sqrt(r**2- x_cap**2)
    y_cap_dn = - y_cap_up
    ax.fill_between(x_cap, y_cap_up, y_cap_dn, color='m' , alpha=0.5)
    # untouched wt
    
    # touched wt
    x_cap = np.linspace(x_theta_3,x_theta_2, 100)
    y_cap_up = np.sqrt(r**2- x_cap**2)
    y_cap_dn = - y_cap_up
    ax.fill_between(x_cap, y_cap_up, y_cap_dn, color='m' , alpha=0.2)
    # touched wt
    
    # touched c
    x_cap = np.linspace(x_theta_2,x_theta_1, 100)
    y_cap_up = np.sqrt(r**2- x_cap**2)
    y_cap_dn = - y_cap_up
    ax.fill_between(x_cap, y_cap_up, y_cap_dn, color='darkgreen')
    # touched c
    
    # c
    x_cap = np.linspace(x_theta_1,r, 100)
    y_cap_up = np.sqrt(r**2- x_cap**2)
    y_cap_dn = - y_cap_up
    ax.fill_between(x_cap, y_cap_up, y_cap_dn, color='g' , alpha=0.5)
    # c


    ax.set_xlim([x_min, x_max])
    ax.set_ylim([x_min, x_max])
    
    plt.title("t = "+str(round(t,2))+" h")
    if file_name:  # Save only if name is provided
        plt.savefig("frames/"+file_name+".PNG", dpi=100)
        
    # ax.set_title(f"Circle with spherical cap (r={r}, θ={np.degrees(theta):.1f}°)")
    # plt.show()
    plt.close()
    
    return


# frame_plotter(0.6,1.4, 2.1,20)

params = params_func()
save_object(params, "params.txt")

# sim params
dt = 0.1
n_time_steps = 700
time = dt * np.linspace(0,n_time_steps,n_time_steps+1)
# sim params

init = init_func(params)
save_object(init, "init.txt")

A_w       = np.zeros(n_time_steps+1)
A_w_aff   = np.zeros(n_time_steps+1)
A_w_unaff = np.zeros(n_time_steps+1)

A_c       = np.zeros(n_time_steps+1)
A_c_aff   = np.zeros(n_time_steps+1)
A_c_unaff = np.zeros(n_time_steps+1)

r    = np.zeros(n_time_steps+1)
th_1 = np.zeros(n_time_steps+1)
th_2 = np.zeros(n_time_steps+1)
th_3 = np.zeros(n_time_steps+1)

A_w[0] = init.A_w_init
A_w_aff[0] = init.A_w_aff
A_w_unaff[0] = init.A_w_unaff

A_c[0] = init.A_c_init
A_c_aff[0] = init.A_c_aff
A_c_unaff[0] = init.A_c_unaff

r[0]    = init.r
th_1[0] = init.theta_1
th_2[0] = init.theta_2
th_3[0] = init.theta_3


os.makedirs("frames", exist_ok=True)
frame_plotter(init.theta_1, init.theta_2, init.theta_3, init.r, 0, 'frame_0')




# solve
beta_w_unaff = params.beta_w_unaff
beta_c_unaff = params.beta_c_unaff
beta_w_aff = params.beta_w_aff
beta_c_aff = params.beta_c_aff
l_w = params.l_w_0
l_c = params.l_c_0
# v_l_w = 10 / 20
for dt_c in range(1, n_time_steps+1):
    
    t = time[dt_c]
    
    # derivs 
    A_w_a_deriv = beta_w_aff * A_w_aff[dt_c-1]
    A_c_a_deriv = beta_c_aff * A_c_aff[dt_c-1]
    A_w_u_deriv = beta_w_unaff * A_w_unaff[dt_c-1]
    A_c_u_deriv = beta_c_unaff * A_c_unaff[dt_c-1]
    # derivs 
    
    # first attempt
    A_w_unaff[dt_c] = A_w_unaff[dt_c-1] + A_w_u_deriv * dt
    A_c_unaff[dt_c] = A_c_unaff[dt_c-1] + A_c_u_deriv * dt
    A_w_aff[dt_c]   = A_w_aff[dt_c-1] +   A_w_a_deriv * dt
    A_c_aff[dt_c]   = A_c_aff[dt_c-1] +   A_c_a_deriv * dt
    # first attempt
    
    
    A_w[dt_c] = A_w_unaff[dt_c] + A_w_aff[dt_c]
    A_c[dt_c] = A_c_unaff[dt_c] + A_c_aff[dt_c]
    
    r[dt_c]    = ((A_w[dt_c]+A_c[dt_c]) / (4*np.pi))**0.5
    th_2[dt_c] = np.arccos( (A_w[dt_c]-A_c[dt_c]) / (A_w[dt_c]+A_c[dt_c]) )
    
    # l_w += v_l_w * dt
    
    l_w = max(l_w_0,  )
    l_c = max(l_c_0, )
    
    th_1[dt_c] = max( 0.0  , th_2[dt_c] - l_c/r[dt_c])
    th_3[dt_c] = min( np.pi, th_2[dt_c] + l_w/r[dt_c])
    
    
    
    
    frame_plotter(th_1[dt_c], th_2[dt_c], th_3[dt_c], r[dt_c], t,  'frame_'+str(dt_c))
# solve


os.makedirs("data", exist_ok=True)
np.savetxt("data/"+'time.txt', time, fmt='%.4f', delimiter=',')
np.savetxt("data/"+'r.txt', r, fmt='%.4f', delimiter=',')
np.savetxt("data/"+'th_1.txt', th_1, fmt='%.4f', delimiter=',')
np.savetxt("data/"+'th_2.txt', th_2, fmt='%.4f', delimiter=',')
np.savetxt("data/"+'th_3.txt', th_3, fmt='%.4f', delimiter=',')
np.savetxt("data/"+'A_w.txt', A_w, fmt='%.4f', delimiter=',')
np.savetxt("data/"+'A_c.txt', A_c, fmt='%.4f', delimiter=',')

with open("pp_plotter.py") as f:
    code = f.read()
exec(code)

with open("gif_maker.py") as f:
    code = f.read()
exec(code)



