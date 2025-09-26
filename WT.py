# -*- coding: utf-8 -*-
"""
This is for pure WT organoids
@author: Nemat002
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import beta



class org_class:
    n0 = 0

def org_simulator(n_vec, lamb, gam, zeta, beta, t_max, dt):
    org_data = org_class()
    
    org_data.n0_vec = n_vec.copy()
    org_data.n0 = np.sum(n_vec)
    org_data.t_max = t_max
    org_data.dt = dt
    org_data.lamb = lamb
    org_data.gam = gam
    org_data.zeta = zeta
    org_data.beta = beta
    
    # States: (-1: null); (0: G0); (1: G1); (2: S/G2/M)
    # org_data.states = -1 * np.ones(N_cells_upper_limit, dtype=int)
    
    
    org_data.states = -1 * np.ones(20 * org_data.n0 , dtype=int)
    
    #initialization:
    index = 0
    while index<org_data.n0_vec[0]:
        org_data.states[index] = 0
        index += 1
    while index<org_data.n0_vec[0]+org_data.n0_vec[1]:
        org_data.states[index] = 1
        index += 1
    while index<org_data.n0:
        org_data.states[index] = 2
        index += 1
        
        
    
    N_cells = org_data.n0
    
    t = 0
    while t<t_max:
        t = t+ dt
        
        for cell_c in range(N_cells):
            
            # already in G0
            if org_data.states[cell_c] == 0:
                continue
            
            # already in G1
            elif org_data.states[cell_c] == 1:
                u_rand = np.random.uniform(0,1,1)
                if u_rand < zeta*dt: # Go to G0
                    org_data.states[cell_c] = 0
                    continue
                elif u_rand < (zeta+lamb)*dt: # Go to S
                    org_data.states[cell_c] = 2
                    continue
                else: # Stays in G1
                    continue
            
            # already in S
            elif org_data.states[cell_c] == 2:
                u_rand = np.random.uniform(0,1,1)
                
                if u_rand > gam*dt: # Stays in S
                    continue
                else: # devide, and go to G1
                    org_data.states[cell_c] = 1 # daughter 1
                    org_data.states[N_cells] = 1 # daughter 2
                    
                    N_cells += 1
                    
                    continue

    org_data.states = org_data.states[:N_cells]
    
    return org_data

def plot_bar_scatter(data_lists, labels=None, ylabel='Value', title=None):
    """
    Plots a bar chart with individual data points overlaid.

    Parameters:
    - data_lists: List of lists, where each sublist contains numerical values.
    - labels: Optional list of labels for each bar.
    - ylabel: Label for the y-axis.
    - title: Optional title for the plot.
    """
    num_groups = len(data_lists)
    if labels is None:
        labels = [f'Group {i+1}' for i in range(num_groups)]

    means = [np.mean(group) for group in data_lists]
    sems = [np.std(group, ddof=1)/np.sqrt(len(group)) for group in data_lists]

    fig, ax = plt.subplots(figsize=(8, 6))

    bar_positions = np.arange(num_groups)
    
    # Plot bars
    ax.bar(bar_positions, means, yerr=sems, capsize=10, 
           color='white', edgecolor='black', linewidth=2, zorder=1)

    # Overlay scatter points
    for i, group in enumerate(data_lists):
        x_vals = np.random.normal(bar_positions[i], 0.08, size=len(group))  # jitter
        ax.scatter(x_vals, group, color='olive', edgecolor='black', zorder=2)

    # Customization
    ax.set_ylabel(ylabel, fontsize=20)
    ax.tick_params(axis='y', labelsize=20)
    ax.set_xticks(bar_positions)
    ax.set_xticklabels(labels, fontsize=20)
    if title:
        ax.set_title(title, fontsize=20)

    # Optional: Significance marker (example: comparing first two groups)
    if num_groups >= 2:
        y_max = max(max(group) for group in data_lists) + 0.1
        # ax.plot([0, 1], [y_max, y_max], color='black', linewidth=2)
        # ax.text(0.5, y_max + .05, '****', ha='center', fontsize=16)
        
    plt.grid()
    sns.despine()
    plt.tight_layout()
    plt.show()

def pp_analysis(org_list):
    n_org = len(org_list)
    
    n_tot_list = np.zeros(n_org)
    n_0_list = np.zeros(n_org)
    r0_list = np.zeros(n_org)
    r1_list = np.zeros(n_org)
    r2_list = np.zeros(n_org)
    
    for org_c in range(n_org):
        n_g0 = np.sum(org_list[org_c].states==0)
        n_g1 = np.sum(org_list[org_c].states==1)
        n_s  = np.sum(org_list[org_c].states==2)
        n_tot = n_g0 + n_g1 + n_s
        
        n_tot_list[org_c] = n_tot
        n_0_list[org_c] = org_list[org_c].n0
        
        r0_list[org_c] = n_g0 / n_tot
        r1_list[org_c] = n_g1 / n_tot
        r2_list[org_c] = n_s  / n_tot
        
    return n_0_list, n_tot_list, r0_list, r1_list, r2_list

def syn_dist_plotter(samples):
    
    plt.figure()
    plt.hist(g0_data, density=1, bins=10, color='blue', alpha=0.5)
    plt.hist(samples[:,0], density=1, bins=20, color='red', alpha=0.5)
    mean_exp = round(np.mean(g0_data),3)
    std_exp  = round(np.std(g0_data),3)
    mean_syn = round(np.mean(samples[:,0]),3)
    std_syn  = round(np.std(samples[:,0]),3)
    title  = 'G0 exp: '+str(mean_exp)+r' $\pm$ '+str(std_exp) + '\n'
    title += 'G0 syn: '+str(mean_syn)+r' $\pm$ '+str(std_syn)
    plt.title(title)

    plt.figure()
    plt.hist(g1_data, density=1, bins=10, color='blue', alpha=0.5)
    plt.hist(samples[:,1], density=1, bins=20, color='red', alpha=0.5)
    mean_exp = round(np.mean(g1_data),3)
    std_exp  = round(np.std(g1_data),3)
    mean_syn = round(np.mean(samples[:,1]),3)
    std_syn  = round(np.std(samples[:,1]),3)
    title  = 'G1 exp: '+str(mean_exp)+r' $\pm$ '+str(std_exp) + '\n'
    title += 'G1 syn: '+str(mean_syn)+r' $\pm$ '+str(std_syn)
    plt.title(title)

    plt.figure()
    plt.hist(g2_data, density=1, bins=10, color='blue', alpha=0.5)
    plt.hist(samples[:,2], density=1, bins=20, color='red', alpha=0.5)
    mean_exp = round(np.mean(g2_data),3)
    std_exp  = round(np.std(g2_data),3)
    mean_syn = round(np.mean(samples[:,2]),3)
    std_syn  = round(np.std(samples[:,2]),3)
    title  = 'G2 exp: '+str(mean_exp)+r' $\pm$ '+str(std_exp) + '\n'
    title += 'G2 syn: '+str(mean_syn)+r' $\pm$ '+str(std_syn)
    plt.title(title)
    
    return

def samples_cleaner(raw_samples):
    i = 0
    samples_list = []
    while len(samples_list)<N_org:
        condition = np.max(raw_samples[i,:])<=1.0 and np.min(raw_samples[i,:])>=0.0
        if condition:
            singla_sample = raw_samples[i,:] / np.sum(raw_samples[i,:])
            samples_list.append(singla_sample)
        i = i + 1

    samples = np.zeros((N_org, 3))
    for i in range(N_org):
        samples[i,:] = samples_list[i].copy()
        
    return samples

def point_line_distance_3d(P, A, v):
    """
    P: point (x0,y0,z0)
    A: point on the line (x1,y1,z1)
    v: direction vector of the line (a,b,c)
    """
    P, A, v = np.array(P), np.array(A), np.array(v)
    AP = P - A
    return np.linalg.norm(np.cross(AP, v)) / np.linalg.norm(v)

def projected_plotter(g0_data, g1_data, g2_data):

    x_bar_list = []
    y_bar_list = []
    for i in range(len(g0_data)):
        g0_val = g0_data[i]
        g1_val = g1_data[i]
        g2_val = g2_data[i]
        
        d = point_line_distance_3d((g0_val, g1_val, g2_val), (1,0,0), (-1,1,0))
        y_bar_list.append(d)
        
        d = point_line_distance_3d((g0_val, g1_val, g2_val), (0,0,1), (-0.5,-0.5,1))
        x_bar_list.append(-d*(g0_val>g1_val) + d*(g0_val<g1_val))
    
    plt.figure()
    plt.scatter(x_bar_list, y_bar_list, s=2)
    plt.plot([0, np.sqrt(2)/2], [np.sqrt(7/4),0])
    plt.plot([0,-np.sqrt(2)/2], [np.sqrt(7/4),0])
    plt.errorbar(np.mean(x_bar_list), np.mean(y_bar_list), xerr=np.std(x_bar_list), yerr=np.std(y_bar_list), fmt='o', 
                 ecolor='gray', capsize=3, label="data with error bars")
    
    return x_bar_list, y_bar_list

def drop_iqr_outlier_rows(X, k, ignore_nan=True, return_mask=False):
    """
    Remove rows from an N×3 array if any column value in that row is an IQR outlier.
    Outlier rule per column j: x < Q1_j - k*IQR_j  or  x > Q3_j + k*IQR_j.

    Parameters
    ----------
    X : array-like, shape (N, 3)
        Data matrix (rows = samples).
    k : float, optional (default=1.5)
        Tukey fence multiplier (use 3.0 for 'far' outliers).
    ignore_nan : bool, optional (default=True)
        If True, compute quartiles with np.nanpercentile and treat NaNs as missing.
        If False, NaNs will propagate and may mark the row as outlier.
    return_mask : bool, optional (default=False)
        If True, also return a boolean mask of kept rows (length N).

    Returns
    -------
    X_clean : ndarray, shape (M, 3)
        Rows that are not flagged as outliers in any column.
    keep_mask : ndarray, shape (N,), optional
        Boolean mask of rows kept (only if return_mask=True).
    """
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError("X must be a 2D array with shape (N, 3).")

    pct = np.nanpercentile if ignore_nan else np.percentile
    Q1 = pct(X, 25, axis=0)
    Q3 = pct(X, 75, axis=0)
    IQR = Q3 - Q1

    # Handle zero IQR columns safely (no spread) -> no outliers in that column
    with np.errstate(invalid="ignore"):
        lower = Q1 - k * IQR
        upper = Q3 + k * IQR

        # Broadcast bounds per column, compare elementwise
        out_low  = X < lower
        out_high = X > upper
        out_elem = np.logical_or(out_low, out_high)

        if ignore_nan:
            # NaNs are not flagged as outliers here; they just don't contribute
            out_elem = np.where(np.isnan(X), False, out_elem)

    # Row is outlier if ANY column is outlier
    row_is_outlier = out_elem.any(axis=1)

    keep_mask = ~row_is_outlier
    X_clean = X[keep_mask]

    return (X_clean, keep_mask) if return_mask else X_clean

N_cells_upper_limit = 4000

N_org = 500

beta = 0.0284

df = pd.read_csv('exp_data/FIG_3IJK_WT_pure.txt', delim_whitespace=True)
data_orig = np.array(df.iloc[:, 0:3]) # columns: g1; g2; g0
# cov_matrix_pd = (df.iloc[:, 0:3]).cov()

g1_data_orig = data_orig[:,0].copy()
g2_data_orig = data_orig[:,1].copy()
g0_data_orig = data_orig[:,2].copy()

# plt.figure()
# plt.scatter(g1_data, g2_data)
# plt.plot([0,1], [1,0])



data = 0.0 * data_orig.copy()

data[:,0] = g0_data_orig.copy()  # columns: g0; g1; g2;
data[:,1] = g1_data_orig.copy()
data[:,2] = g2_data_orig.copy()


data_clean, keep = drop_iqr_outlier_rows(data, k=1.5, return_mask=True)
data = data_clean.copy()


g0_data = data[:,0].copy()
g1_data = data[:,1].copy()
g2_data = data[:,2].copy()

cov_matrix = np.cov(data, rowvar=False)

# x_bar_list, y_bar_list = projected_plotter(g0_data, g1_data, g2_data)



# r0_std = 0.1
# r1_std = 0.15
# r2_std = 0.1


r1_mean = np.mean(g1_data) # preferred ratio in G1
r2_mean = np.mean(g2_data) # preferred ratio in S/G2/M
r0_mean = np.mean(g0_data) # preferred ratio in G0

mu = np.array([r0_mean, r1_mean, r2_mean]) # all the mean values

Sigma = 10*cov_matrix.copy() 

# A = np.array([[1., 1., 1.]])
# b = np.array([1.])
# mu_cond = mu + Sigma @ A.T @ np.linalg.inv(A @ Sigma @ A.T) @ (b - A @ mu)
# # Conditional covariance
# Sigma_cond = Sigma - Sigma @ A.T @ np.linalg.inv(A @ Sigma @ A.T) @ A @ Sigma
# Generate samples
# samples = np.random.multivariate_normal(mu_cond, Sigma_cond, size=N_org)

raw_samples = np.random.multivariate_normal(mu, Sigma, size= 2 * N_org)
# some of these are negative, and some of them do not sum up to 1;
# The 2 is there to make sure we have at least N_org number of samnples that are totally positive
samples = samples_cleaner(raw_samples)
syn_dist_plotter(samples)



x_bar_list_exp, y_bar_list_exp = projected_plotter(data[:,0], data[:,1], data[:,2])
x_bar_list_syn, y_bar_list_syn = projected_plotter(samples[:,0], samples[:,1], samples[:,2])




# jdshkjfds

# INJAAAAAAAA

lamb = (1+r2_mean)*beta/r1_mean
gam = beta / r2_mean
zeta = r0_mean * beta / r1_mean

mean_r0_list = [np.mean(samples[:,0])]
mean_r1_list = [np.mean(samples[:,1])]
mean_r2_list = [np.mean(samples[:,2])]

std_r0_list = [np.std(samples[:,0])]
std_r1_list = [np.std(samples[:,1])]
std_r2_list = [np.std(samples[:,2])]


# t_max_list = [10, 20, 30, 40, 50, 60]
t_max_list = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
for t_max in t_max_list:

    org_list = []
    
    init_r0 = np.zeros(N_org)
    init_r1 = np.zeros(N_org)
    init_r2 = np.zeros(N_org)
    
    for org_c in range(N_org):
    
        # n_vec = np.array([20,60,20])
        # n0 = int(np.random.randint(10,60, 1))
        # n_vec = np.random.randint(3,35, 3)
        
        r1_init  =  -1
        r2_init  =  -1
        r0_init  =  -1
        condition = np.abs(r0_init-0.5)<=0.5 and np.abs(r1_init-0.5)<=0.5 and np.abs(r2_init-0.5)<=0.5
        while (not condition):
            # r1_init  =  r1_mean + (2 * np.random.uniform() - 1.0) * r1_std
            # r2_init  =  r2_mean + (2 * np.random.uniform() - 1.0) * r2_std
            
            # r1_init  =  r1_mean + r1_std * np.random.normal()
            # r2_init  =  r2_mean + r2_std * np.random.normal()
            # r0_init  =  1 - r1_init - r2_init
            
            r0_init  =  samples[org_c,0]
            r1_init  =  samples[org_c,1]
            r2_init  =  samples[org_c,2]
            condition = np.abs(r0_init-0.5)<=0.5 and np.abs(r1_init-0.5)<=0.5 and np.abs(r2_init-0.5)<=0.5
        
        
        n0_try = round(np.random.default_rng().exponential(scale=41.47, size=1)[0] + 8.0)
        n_g0   = round(r0_init * n0_try)
        n_g1   = round(r1_init * n0_try)
        n_g2   = round(r2_init * n0_try)
        n0     =  n_g0 + n_g1 + n_g2
        
        # if n_g0<0:
        #     n_g0 = 0
        #     n0 = n_g1 + n_g2
        
        if n0_try-n0:
            print(str(n0_try-n0) + ', ' + str(org_c))
            
        init_r0[org_c] = n_g0 / n0
        init_r1[org_c] = n_g1 / n0
        init_r2[org_c] = n_g2 / n0
        
        
        # t_max = 10
        dt = 0.1
        
        n_vec = np.array([n_g0, n_g1, n_g2])
        org_data = org_simulator(n_vec, lamb, gam, zeta, beta, t_max, dt)
        
        org_list.append(org_data)
    
    n_0_list, n_tot_list , r0_list, r1_list, r2_list = pp_analysis(org_list)
    
    plot_bar_scatter([r1_list, r2_list, r0_list], labels=['G1', 'S', 'G0'], ylabel='fractions')
    plot_bar_scatter([n_tot_list/n_0_list], labels=['normalized_pop'], ylabel='n/n0')
    
    x_bar_list, y_bar_list = projected_plotter(r0_list, r1_list, r2_list)
    
    print("std(x_bar_list)/std(x_bar_list_init) = " +str(np.std(x_bar_list)/np.std(x_bar_list_syn)))
    print("std(y_bar_list)/std(y_bar_list_init) = " +str(np.std(y_bar_list)/np.std(y_bar_list_syn)))
    
    mean_r0_list.append(np.mean(r0_list))
    mean_r1_list.append(np.mean(r1_list))
    mean_r2_list.append(np.mean(r2_list))
    
    std_r0_list.append(np.std(r0_list))
    std_r1_list.append(np.std(r1_list))
    std_r2_list.append(np.std(r2_list))

plt.figure()
t_plot = [0] + t_max_list
plt.errorbar(t_plot, mean_r0_list, xerr=None, yerr=std_r0_list, fmt='o', 
             color='gray', ecolor='gray', capsize=3, label="G0")
plt.errorbar(t_plot, mean_r1_list, xerr=None, yerr=std_r1_list, fmt='o', 
             color='m',ecolor='m', capsize=3, label="G1")
plt.errorbar(t_plot, mean_r2_list, xerr=None, yerr=std_r2_list, fmt='o', 
             color='y',ecolor='y', capsize=3, label="S/G2/M")
plt.legend()

plt.figure()
plt.plot(t_plot, std_r0_list, label='std G0')
plt.plot(t_plot, std_r1_list, label='std G1')
plt.plot(t_plot, std_r2_list, label='std S/G2/M')
plt.legend()
