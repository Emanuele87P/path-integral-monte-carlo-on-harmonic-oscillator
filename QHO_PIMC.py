import contextlib
import io
import os
import time
from functools import wraps
from math import factorial, pi
import numpy as np
from numba import njit, prange
from numpy.polynomial.hermite import hermval
from scipy.linalg import eigh
import make_graphs as mg

# Path integral Monte Carlo for the quantum harmonic oscillator (1D, units m = omega = hbar = 1)
#
# STRUCTURE
#   parameters -> wrappers -> Metropolis -> measurements -> analysis of the excited states -> studies -> main()
# Each study is an independent function that runs its simulation, prints the results and calls the plots.
# All the plot functions are in make_graphs.py. All the figures are saved in the folder PLOTS.
#
# NAMES (the same everywhere)
#   M  = number of time slices of the path          B       = beta, the inverse temperature
#   eps = B/M, time step                            nmcs    = production sweeps of ONE seed (or block)
#   tau = separation in imaginary time              tau_int = decay time of the autocorrelation, in sweeps

# >> PARAMETERS

# Physical system
B=10
M=100                                # reference number of slices, used for the single-M studies
M_VALUES=np.arange(20,101,20)        # values of M for the continuum extrapolation

# Histograms
XMAX=5
N_BINS=101
DX=2*XMAX/N_BINS
CENTERS=-XMAX+DX*(np.arange(N_BINS)+0.5)

# Excited states
D_POW=6                              # highest power of x in the correlation matrix
N_MAX=6                              # highest energy level we extract (not more than 6)
TAU=0.5                              # separation used by the 2D histogram
TAU_1,TAU_2=0.,0.5                   # separations used by the GEVP
# OBS. k=TAU*M/B must be an integer: with TAU=0.5 and B=10 we need M multiple of 20.

# Statistics
MODE='seeds'                         # 'seeds': independent paths, in parallel. 'binning': one path cut in blocks
NBLOCKS=50                           # number of seeds or blocks for the jackknife
NMCS_TOT=50_000_000                  # total production sweeps for each M, shared among the blocks
# OBS. For a faster run reduce NMCS_TOT here and nmcs in main(): errors grow as 1/sqrt(nmcs).
# With NMCS_TOT of a few millions the levels n=5,6 are very noisy and their jackknife errors are underestimated.
NMCS_EQ=10_000                       # equilibration sweeps
SEED=42

# Output
PLOTS="plots"                        # folder of the figures
METHODS=['Histogram','GEVP']
os.makedirs(PLOTS, exist_ok=True)

# ATTENTION! Numba copies the value of a global variable when it compiles a function, and ignores later changes.
# For this reason every parameter used in a @njit function is passed as an argument.

# All plot outputs are of the form:
# nome_output=f"E0vsB__eps{eps}_B{B_i}-{B_f}_dB{delta_B}_MCstep{nmcs_eq}-{nmcs}"

# >> WRAPPERS

def timeit(func):
    @wraps(func)
    def _func(*args, **kwargs):
        ti = time.time()
        res = func(*args, **kwargs)
        tf = time.time()
        dt = tf - ti
        print(f"Wall time: {dt:.2f} s")
        return res
    return _func

def separa_stampa(func):
    @wraps(func)
    def _wrapper(*args, **kwargs):
        print("-"*60)
        print(f">> {func.__name__}", flush=True)
        res = func(*args, **kwargs)
        print("-"*60 + "\n")
        return res
    return _wrapper

# >> METROPOLIS

# Seed of the random number generator used by the njit functions.
# ATTENTION: compiled functions do not share the random state with numpy. Calling np.random.seed() from plain Python
# does not change the Numba sequence, and vice versa. All our random numbers are generated inside njit functions,
# so this is the only seed we need. In parallel runs each thread has its own generator.
@njit
def seed_rng(seed):
    np.random.seed(seed)

# Start from random positions between -x_max and x_max
@njit
def random_path(x_max, M_value):
    path=np.empty(M_value)
    for t in range(M_value):
        path[t]=np.random.random()*2*x_max-x_max
    return path

# One Monte Carlo step: one proposal for each time slice. It returns the number of accepted shifts.
# The path has periodic boundary conditions, and only three terms of the action contain path[t].
# Their variation, written explicitly in the two original codes, simplifies to
#     dS = step*[ (step + 2x - left - right)/eps + eps*(x + step/2) ]
@njit
def metropolis_sweep(path, mc_length, B_value):
    M_value=len(path)
    eps=B_value/M_value
    a=0
    left=path[M_value-1]
    for t in range(M_value):
        x=path[t]
        right=path[t+1] if t+1<M_value else path[0]
        step=np.random.random()*mc_length*2-mc_length
        dS=step*((step+2*x-left-right)/eps+eps*(x+step/2))
        test=np.random.random()
        # if dS<=0 the shift is always accepted and we don't need the exponential
        if dS<=0 or test<np.exp(-dS):
            x+=step
            path[t]=x
            a+=1
        left=x
    return a

# >> MEASUREMENTS

# Virial estimator: for the harmonic oscillator <T>=<V>, so <H>=<x^2>
@njit
def E_vir(path):
    s=0.
    for x in path:
        s+=x**2
    return s/len(path)

# Powers of x from 0 to d. We include the constant so the first row of each matrix contains the moments.
@njit
def basis(x, d, g):
    g[0]=1.
    for i in range(1,d+1):
        g[i]=g[i-1]*x

# Main simulation, shared by ALL the studies. Measurements are taken once every "stride" sweeps.
# With calcola_eccitati=False only the energy and the 1D histogram are computed, which is much faster.
@njit
def run_simulation(path, B_value, nmcs, mc_length, nmcs_eq, stride, k, k1, k2, n_bins, x_max, d, calcola_eccitati):

    # PARAMETERS
    M_value=len(path)
    dx=2*x_max/n_bins
    acc_counter=0
    n_mis=0                                  # number of measurements

    # OBSERVABLES
    energy_history=np.empty((nmcs+stride-1)//stride)
    rho0=np.zeros(n_bins)                    # 1D histogram of x(t)
    mat=np.zeros((n_bins,n_bins))            # 2D histogram of the pairs x(t), x(t+k)
    G1=np.zeros((d+1,d+1))                   # <x(t)^i x(t+k1)^j>
    G2=np.zeros((d+1,d+1))                   # <x(t)^i x(t+k2)^j>
    g=np.empty((M_value,d+1))

    # Equilibration: only the path evolves, nothing is measured
    for mc_step in range(nmcs_eq):
        metropolis_sweep(path, mc_length, B_value)

    for mc_step in range(nmcs):
        acc_counter+=metropolis_sweep(path, mc_length, B_value)
        if mc_step%stride!=0:
            continue
        energy_history[n_mis]=E_vir(path)
        n_mis+=1

        # Histograms
        for t in range(M_value):
            if abs(path[t])<x_max:
                a=int((path[t]+x_max)/dx)
                rho0[a]+=1
                if calcola_eccitati:
                    y=path[(t+k)%M_value]
                    if abs(y)<x_max:
                        mat[a,int((y+x_max)/dx)]+=1

        # Correlation matrices, averaged over all the starting times t. Here there is no cutoff on the positions.
        if calcola_eccitati:
            for t in range(M_value):
                basis(path[t],d,g[t,:])      # each power is computed only once per site
            for t in range(M_value):
                t1=(t+k1)%M_value
                t2=(t+k2)%M_value
                for i in range(d+1):
                    # If i+j is odd the correlator vanishes by parity, so we only compute the even ones
                    for j in range(i%2,d+1,2):
                        G1[i,j]+=g[t,i]*g[t1,j]
                        G2[i,j]+=g[t,i]*g[t2,j]

    norm=n_mis*M_value
    return energy_history, rho0, mat, G1/norm, G2/norm, acc_counter/(nmcs*M_value)

# mode='seeds': every path has its own seed and its own equilibration, so they can run in parallel
@njit(parallel=True)
def run_seeds(M_value, B_value, nmcs, mc_length, nmcs_eq, stride, k, k1, k2, n_bins, x_max, d, calcola_eccitati, n_seeds, seed):
    energy=np.empty((n_seeds,(nmcs+stride-1)//stride))
    rho0=np.empty((n_seeds,n_bins))
    mat=np.empty((n_seeds,n_bins,n_bins))
    G1=np.empty((n_seeds,d+1,d+1))
    G2=np.empty((n_seeds,d+1,d+1))
    acc=np.empty(n_seeds)
    for i in prange(n_seeds):
        seed_rng(seed+i)
        path=random_path(1,M_value)
        energy[i,:],rho0[i,:],mat[i,:,:],G1[i,:,:],G2[i,:,:],acc[i]=run_simulation(
            path,B_value,nmcs,mc_length,nmcs_eq,stride,k,k1,k2,n_bins,x_max,d,calcola_eccitati)
    return energy, rho0, mat, G1, G2, acc

# mode='binning': we equilibrate once, then each block starts from the last path of the previous one
@njit
def run_blocks(M_value, B_value, nmcs, mc_length, nmcs_eq, stride, k, k1, k2, n_bins, x_max, d, calcola_eccitati, n_blocks, seed):
    energy=np.empty((n_blocks,(nmcs+stride-1)//stride))
    rho0=np.empty((n_blocks,n_bins))
    mat=np.empty((n_blocks,n_bins,n_bins))
    G1=np.empty((n_blocks,d+1,d+1))
    G2=np.empty((n_blocks,d+1,d+1))
    acc=np.empty(n_blocks)
    seed_rng(seed)
    path=random_path(1,M_value)
    for i in range(n_blocks):
        energy[i,:],rho0[i,:],mat[i,:,:],G1[i,:,:],G2[i,:,:],acc[i]=run_simulation(
            path,B_value,nmcs,mc_length,nmcs_eq if i==0 else 0,stride,k,k1,k2,n_bins,x_max,d,calcola_eccitati)
    return energy, rho0, mat, G1, G2, acc

# Single entry point for the simulations. The first index of each returned array is the seed (or the block):
#   energy (n_runs, n_measurements), rho0 (n_runs, N_BINS), mat (n_runs, N_BINS, N_BINS), G1 and G2 (n_runs, D_POW+1, D_POW+1)
def simulate(M_value, B_value, mc_length, nmcs, nmcs_eq, n_runs, stride=1, k=0, k1=0, k2=0, calcola_eccitati=False, mode='seeds', seed=SEED):
    if mode=='seeds':
        run=run_seeds
    elif mode=='binning':
        run=run_blocks
    else:
        raise ValueError("Choose 'binning' or 'seeds'")
    return run(int(M_value),float(B_value),int(nmcs),float(mc_length),int(nmcs_eq),int(stride),int(k),int(k1),int(k2),
               N_BINS,float(XMAX),D_POW,calcola_eccitati,int(n_runs),int(seed))

# Number of slices corresponding to a separation tau in imaginary time
def slices(tau, M_value, B_value):
    k=int(round(tau*M_value/B_value))
    if abs(k*B_value/M_value-tau)>1e-9:
        raise ValueError(f"tau={tau} is not a multiple of eps={B_value/M_value}: change M")
    return k

# >> ANALYSIS: AUTOCORRELATION

# Integrated autocorrelation time, in sweeps:
#     tau_int = 1/2 + sum_{k=1}^{W} rho(k)
# If rho(k)=exp(-k/tau) with tau>>1 then tau_int=tau, so this is the decay time of the correlation function.
# Summing up to the largest lag would only add noise: we stop at the first W with W>=c*tau_int(W).
def integrated_time(rho, c=6):
    tau=np.cumsum(rho)-0.5                   # rho[0]=1, so this is 1/2 + sum from k=1
    window=np.nonzero(np.arange(len(rho))>=c*tau)[0]
    if len(window)==0:
        print("ATTENTION! max_lag is too short compared to the decay time: tau_int is underestimated.")
        return tau[-1]
    return tau[window[0]]

# Average rho(k) over the seeds, decay time and its jackknife error.
# energy has shape (n_seeds, nmcs) and must be measured at every sweep (stride=1).
def autocorrelation_analysis(energy, max_lag):
    n_seeds=len(energy)
    # mg.calc_autocorrelation prints some lines at every call. Here it is called once per seed, so we hide them.
    with contextlib.redirect_stdout(io.StringIO()):
        rho_seed=np.array([mg.calc_autocorrelation(E_history=E, max_lag=max_lag) for E in energy])
    rho=rho_seed.mean(axis=0)
    tau_int=integrated_time(rho)
    if n_seeds==1:
        return rho, tau_int, 0.
    jack=np.array([integrated_time((rho*n_seeds-r)/(n_seeds-1)) for r in rho_seed])
    return rho, tau_int, np.sqrt((n_seeds-1)*jack.var())

# >> ANALYSIS: EXCITED STATES

# Exact eigenfunctions, for comparison
def psi_exact(x, n):
    c=np.zeros(n+1); c[n]=1
    return hermval(x,c)*np.exp(-x**2/2)/np.sqrt(2.0**n*factorial(n)*np.sqrt(pi))

# METHOD 1: 2D histogram. We diagonalize S_ij=P_ij/sqrt(p_i p_j), whose eigenvalues are exp(-tau(E_n-E0)).
def extraction_1(psi0, mat, n_max, E0, tau, dx, centers):
    if tau<=0:
        raise ValueError("tau must be positive")
    P=(mat+mat.T)/2                  # impose symmetry under exchange of the two positions
    P=(P+P[::-1,::-1])/2             # impose parity by reversing both axes
    if P.sum()<=0:
        raise ValueError("Empty histogram")
    P/=P.sum()                       # normalization
    pm=P.sum(axis=1)                 # probability per bin
    mask=pm>1e-7                     # avoid dividing by very small probabilities
    S=P[np.ix_(mask,mask)]/np.sqrt(np.outer(pm[mask],pm[mask]))     # construct S on the retained bins
    lam,v=np.linalg.eigh(S)          # diagonalize S
    idx=np.argsort(lam)[::-1]        # sort eigenvalues in decreasing order
    lam,v=lam[idx],v[:,idx]
    nlev=min(n_max,6)+1              # number of energy levels we extract
    # initialize eigval and eigfunc with NaN so missing results are skipped in the plots
    eigval=np.full(nlev,np.nan)
    eigfunc=np.full((len(centers),nlev),np.nan)
    eigval[0]=E0
    # the first eigenvector corresponds to the ground state, which we already have
    eigfunc[:,0]=np.sqrt((psi0+psi0[::-1])/2)   # take the square root of the symmetrized density
    for n in range(1,min(nlev,len(lam))):
        # stop at the first non-positive eigenvalue since we take the log
        if lam[n]<=0:
            break
        eigval[n]=-np.log(lam[n])/tau+E0        # this extracts the energy eigenvalue
        # normalize so that sum(|psi|^2)*dx=1
        psi_mc=v[:,n]/np.sqrt(dx)
        if np.dot(psi_mc,psi_exact(centers[mask],n))<0: # match the sign of the exact wavefunction
            psi_mc*=-1
        # leave excluded bins as NaN so they are skipped in the plots
        eigfunc[mask,n]=psi_mc
    return eigval,eigfunc

# Connected correlation matrices of the centered operators O_i=x^i-<x^i>, for i=1,...,d
@njit
def connected(G1, G2):
    # symmetrize and set correlations between opposite parities to zero
    parity=(-1)**np.arange(len(G1))
    G1=(G1+G1.T)/2
    G2=(G2+G2.T)/2
    P=np.outer(parity,parity)
    G1=(G1+G1*P)/2
    G2=(G2+G2*P)/2
    mom=G1[0,1:]
    prod=np.outer(mom,mom)
    return G1[1:,1:]-prod,G2[1:,1:]-prod,mom

# METHOD 2: GEVP (Generalized Eigenvalue Problem), C(k2)v=lambda C(k1)v with lambda=exp(-(tau_2-tau_1)(E_n-E0)).
def extraction_2(psi0, G1, G2, E0, n_max, d, dx, centers, tau_1, tau_2):
    C1,C2,mom=connected(G1,G2)
    if tau_2<=tau_1:
        raise ValueError('tau_2 must be greater than tau_1')
    nlev=min(n_max,d,6)+1
    eigval=np.full(nlev,np.nan)
    eigfunc=np.full((len(centers),nlev),np.nan)
    eigval[0]=E0
    eigfunc[:,0]=np.sqrt((psi0+psi0[::-1])/2)
    try:
        lam_g,vg=eigh(C2,C1)
    except np.linalg.LinAlgError:
        # keep E0 even if the generalized diagonalization fails
        return eigval,eigfunc
    # revert the order
    lam_g,vg=lam_g[::-1],vg[:,::-1]
    # use the same moments to reconstruct the excited states
    garr=np.empty((len(centers),d))
    for j in range(d):
        garr[:,j]=centers**(j+1)-mom[j]
    for n in range(1,nlev):
        # stop at the first non-positive eigenvalue since we take the log
        if lam_g[n-1]<=0:
            break
        # extract eigenvalue
        eigval[n]=-np.log(lam_g[n-1])/(tau_2-tau_1)+E0
        # combine the centered powers using the coefficients of the n-th mode
        poly=garr@vg[:,n-1]
        # multiply by ground state wavefunction
        f=eigfunc[:,0]*poly
        # normalize so that sum(|psi|^2)*dx=1
        norm=np.sqrt(np.sum(f**2)*dx)
        if norm==0 or not np.isfinite(norm):
            continue
        f/=norm
        # only the overall sign is fixed using the exact wavefunction
        if np.dot(f,psi_exact(centers,n))<0:
            f*=-1
        eigfunc[:,n]=f
    return eigval,eigfunc

# Apply the two methods to the same data. Index 0 is the histogram and index 1 is the GEVP.
def extract_both(counts, mat, G1, G2, E0):
    # normalize the 1D histogram after combining the blocks
    psi0=counts/(counts.sum()*DX)
    e1,f1=extraction_1(psi0,mat,N_MAX,E0,TAU,DX,CENTERS)
    e2,f2=extraction_2(psi0,G1,G2,E0,N_MAX,D_POW,DX,CENTERS,TAU_1,TAU_2)
    return np.array([e1,e2]),np.array([f1,f2])

# Energies from the averages over all the blocks, with statistical errors and bias correction
def jackknife(rho0arr, matarr, G1arr, G2arr, E0arr):
    nb=len(E0arr)
    data=(rho0arr,matarr,G1arr,G2arr,E0arr)
    sums=[x.sum(axis=0) for x in data]
    full,func=extract_both(*[s/nb for s in sums])
    # one set of energies per block and method, including the ground state
    samples=np.empty((nb,)+full.shape)
    for b in range(nb):
        # omit the same block or seed from all observables, to preserve their correlations
        samples[b],_=extract_both(*[(s-x[b])/(nb-1) for s,x in zip(sums,data)])
    err=np.sqrt((nb-1)*samples.var(axis=0))
    corrected=nb*full-(nb-1)*samples.mean(axis=0)
    # the virial energy is already a linear average
    corrected[:,0]=full[:,0]
    return full,corrected,err,func

# Fit E_n(eps)=E_n(0)+a_n*eps^2 for each excited level
def fit_energies(eps2, values, err):
    # keep the physical index n even if we cannot fit a level
    nlev=values.shape[1]
    intercept=np.full(nlev,np.nan)
    fit_err=np.full(nlev,np.nan)
    slope=np.full(nlev,np.nan)
    # we already have E0 from the virial estimator
    for n in range(1,nlev):
        valid=np.isfinite(values[:,n])&np.isfinite(err[:,n])&(err[:,n]>0)
        if np.sum(valid)>=3:
            # w=1/sigma since np.polyfit squares the weighted residuals
            coeff,cov=np.polyfit(eps2[valid],values[valid,n],deg=1,w=1/err[valid,n],cov='unscaled')
            slope[n]=coeff[0]
            intercept[n]=coeff[1]
            fit_err[n]=np.sqrt(cov[1,1])
    return intercept,fit_err,slope

# >> STUDIES

# Acceptance rate for each trial length. The path is not reset when the length changes.
@njit
def acceptance_scan(lengths, M_value, B_value, nmcs, nmcs_eq, seed):
    seed_rng(seed)
    path=random_path(1,M_value)
    y=np.empty(len(lengths))
    for i in range(len(lengths)):
        for j in range(nmcs_eq):
            metropolis_sweep(path,lengths[i],B_value)
        a=0
        for j in range(nmcs):
            a+=metropolis_sweep(path,lengths[i],B_value)
        y[i]=a/(nmcs*M_value)
    return y

# Calibration of mc_length: we look for the proposal step with an acceptance of 50%.
# The ideal step depends on eps=B/M, so it must be calibrated again whenever M or B change.
def taratura(M_value, B_value, nmcs=1000, nmcs_eq=100, n_lengths=81, max_length=1.6, grafico=False):
    # OBS. max_length=1.6 because for eps=0.5 (M=20, B=10) the ideal step is about 1.4
    x=np.linspace(0, max_length, n_lengths)
    y=acceptance_scan(x, M_value, float(B_value), nmcs, nmcs_eq, SEED)
    diff=y-0.5
    idx=np.where(diff[:-1]*diff[1:]<=0)[0]
    if len(idx):
        # linear interpolation between the two points around the first crossing
        i=idx[0]
        ideal_mc_length=x[i]-diff[i]*(x[i+1]-x[i])/(diff[i+1]-diff[i])
    else:
        ideal_mc_length=x[np.argmin(np.abs(diff))]
        print("ATTENTION! The acceptance never crosses 0.50: we use the closest value. Increase max_length.")
    print(f"M={M_value}, B={B_value:g}: ideal MC length = {ideal_mc_length:.3f}", flush=True)

    if grafico:
        mg.plot2(
            datiX=x,
            datiY1=y,
            datiY2=np.full(n_lengths, 0.5),
            titoloPrincipale=f"Acceptance Rate, M={M_value}, B={B_value:g}",
            titoloX="proposal step size",
            titoloY="acceptance",
            titoloLegenda1="Measured acceptance",
            titoloLegenda2="Target (0.50)",
            nome_output=f"{PLOTS}/acceptance__M{M_value}_B{B_value:g}"
        )
    return ideal_mc_length

# Virial energy of one trial path for each M, to check that NMCS_EQ is long enough.
# The production paths are equilibrated separately.
@separa_stampa
@timeit
def equilibration_test(M_values, mc_lengths, B_value, nmcs_eq):
    E_eq=[]
    for M_value,mc_length in zip(M_values,mc_lengths):
        energy,_,_,_,_,_=simulate(M_value,B_value,mc_length,nmcs=nmcs_eq,nmcs_eq=0,n_runs=1)
        E_eq.append(energy[0])
    mg.plot_equilibration(M_values,E_eq,titoloPrincipale=f"Virial energy during equilibration, B={B_value:g}",
        nome_output=f"{PLOTS}/equilibration__B{B_value:g}_step{nmcs_eq}")

# Energy along the simulation, its autocorrelation function and the ground state wavefunction, for a single M
@separa_stampa
@timeit
def energy_vs_step(M_value, B_value, mc_length, nmcs, nmcs_eq, n_seeds, max_lag):

    # SIMULATION
    # energy has shape (n_seeds, nmcs): rows = seeds, columns = Monte Carlo steps.
    # We measure at every sweep (stride=1), otherwise the lag of the autocorrelation would not be in sweeps.
    energy,rho0,_,_,_,acc=simulate(M_value,B_value,mc_length,nmcs,nmcs_eq,n_seeds)
    rho,tau_int,tau_err=autocorrelation_analysis(energy,max_lag)
    print(f"M={M_value}, B={B_value:g}, {n_seeds} seed(s) of {nmcs} sweeps, acceptance={acc.mean():.3f}")
    print(f"Decay time of the energy autocorrelation: tau_int = {tau_int:.1f} +/- {tau_err:.1f} sweeps")

    # ERROR ON THE ENERGY
    E0=energy.mean()
    naive_err=energy.std()/np.sqrt(energy.size)
    # naive error: treats all sweeps as independent, so it is too small by a factor sqrt(2*tau_int)
    print(f"E0 = {E0:.6f} +/- {naive_err:.6f} (naive)")
    print(f"E0 = {E0:.6f} +/- {naive_err*np.sqrt(2*tau_int):.6f} (naive, corrected with tau_int)")
    if n_seeds==1:
        # blocking error, for several numbers of blocks
        for n_blocks in (10,20,50):
            size=nmcs//n_blocks
            blocks=energy[0,:size*n_blocks].reshape(n_blocks,size).mean(axis=1)
            print(f"E0 = {E0:.6f} +/- {mg.calc_error_bar(blocks,axis=0):.6f} ({n_blocks} blocks of {size})")
    else:
        # one independent average per seed
        print(f"E0 = {E0:.6f} +/- {mg.calc_error_bar(energy.mean(axis=1),axis=0):.6f} ({n_seeds} seeds)")

    # PLOT
    mg.plot1error(
        datiX=np.arange(nmcs),
        datiY=energy.mean(axis=0),
        titoloPrincipale=f"Energy value evolution, M={M_value}",
        titoloX="Monte Carlo steps",
        titoloY="energy",
        titoloLegenda=f"average over {n_seeds} seed(s)",
        nome_output=f"{PLOTS}/EvsSTEP__M{M_value}_B{B_value:g}_step{nmcs_eq}-{nmcs}",
        erroriY1=mg.calc_error_bar(energy,axis=0) if n_seeds>1 else np.zeros(nmcs)    # with one seed there is no spread
    )
    mg.plot1(
        datiX=np.arange(len(rho)),
        datiY=rho,
        titoloPrincipale=f"Average energy autocorrelation on {n_seeds} run(s), M={M_value}",
        titoloX="k (sweeps)",
        titoloY=r"$\rho(k)$",
        titoloLegenda=rf"$\tau_{{int}}={tau_int:.0f}$ sweeps",
        nome_output=f"{PLOTS}/Eautocorr__M{M_value}_B{B_value:g}_step{nmcs_eq}-{nmcs}"
    )

    # Ground state wavefunction. It is real and strictly positive, so it is the square root of the density.
    density=rho0.sum(axis=0)
    density=density/(density.sum()*DX)
    print(f"<x> (numerical): {np.sum(CENTERS*density)*DX:.6f}, <x> (analytical): 0")
    mg.plot2(
        datiX=CENTERS,
        datiY1=np.sqrt(density),
        datiY2=psi_exact(CENTERS,0),
        titoloPrincipale=f"Ground State Wavefunction, M={M_value}",
        titoloX="x",
        titoloY=r"$\psi_0(x)$",
        titoloLegenda1="Monte Carlo",
        titoloLegenda2="Analytical",
        nome_output=f"{PLOTS}/psi0_comparison__M{M_value}_B{B_value:g}"
    )
    return E0,rho,tau_int

# Decay time of the energy autocorrelation as a function of M, at fixed B.
# nmcs must be much longer than the decay time: some hundreds of tau_int at least.
@separa_stampa
@timeit
def correlation_time_vs_M(M_values, B_value, nmcs, nmcs_eq, n_seeds):
    rho_M=[]
    tau=np.empty(len(M_values))
    tau_err=np.empty(len(M_values))
    for j,M_value in enumerate(M_values):
        mc_length=taratura(M_value,B_value)
        energy,_,_,_,_,_=simulate(M_value,B_value,mc_length,nmcs,nmcs_eq,n_seeds)
        rho,tau[j],tau_err[j]=autocorrelation_analysis(energy,max_lag=nmcs//5)
        rho_M.append(rho)
        print(f"    tau_int = {tau[j]:.1f} +/- {tau_err[j]:.1f} sweeps (nmcs = {nmcs/tau[j]:.0f} tau_int)", flush=True)

    # Power law tau_int=A*M^z: a straight line in log-log scale. The error on log(tau) is err/tau.
    # z is an effective exponent: a local algorithm diffuses along the path, so it approaches 2 for large M.
    coeff,cov=np.polyfit(np.log(M_values),np.log(tau),deg=1,w=tau/tau_err,cov='unscaled')
    z,z_err=coeff[0],np.sqrt(cov[0,0])
    print(f"Fit tau_int = A*M^z: z = {z:.2f} +/- {z_err:.2f}, A = {np.exp(coeff[1]):.4f}")

    # PLOT
    mg.plot_autocorrelations(M_values,rho_M,tau,titoloPrincipale=f"Energy autocorrelation vs M, B={B_value:g}",
        nome_output=f"{PLOTS}/Eautocorr_vsM__B{B_value:g}_step{nmcs_eq}-{nmcs}")
    mg.plot2error(
        datiX=M_values,
        datiY1=tau,
        datiY2=np.exp(coeff[1])*np.asarray(M_values,dtype=float)**z,
        titoloPrincipale=f"Correlation decay time vs M, B={B_value:g}",
        titoloX="M",
        titoloY=r"$\tau_{int}$ (sweeps)",
        titoloLegenda1="Measured decay time",
        titoloLegenda2=rf"Fit $A\,M^z$, $z={z:.2f}\pm{z_err:.2f}$",
        nome_output=f"{PLOTS}/tau_vsM__B{B_value:g}_step{nmcs_eq}-{nmcs}",
        erroriY1=tau_err
    )
    return tau,tau_err,z

# Energy as a function of B, compared with the thermal energy 0.5*coth(B/2).
# By default the time step eps is fixed and M=B/eps grows with B. In this way the discretization error and
# the decay time are about the same for all the points.
# ATTENTION! With M_fixed the number of slices is the same for every B, as in the first code. At small B the time step
# becomes very small and the decay time very long (about 17000 sweeps for M=200 and B=2): nmcs_eq must be larger than that.
@separa_stampa
@timeit
def energy_vs_B(nmcs, nmcs_eq, B_i, B_f, delta_B, n_seeds, eps=0.1, M_fixed=None):

    # PARAMETERS
    # Round to the nearest integer and add 1 to include both endpoints
    n_B=int(round((B_f-B_i)/delta_B))+1
    B_steps=np.linspace(B_i,B_f,n_B)

    # OBSERVABLES
    # Rows: different seeds
    # Columns: different values of B
    E_seed=np.empty((n_seeds,n_B))

    # SIMULATION
    for i,B_value in enumerate(B_steps):
        M_value=M_fixed if M_fixed is not None else int(round(B_value/eps))
        # the proposal step is calibrated separately for every B
        mc_length=taratura(M_value,B_value)
        energy,_,_,_,_,acc=simulate(M_value,B_value,mc_length,nmcs,nmcs_eq,n_seeds,stride=max(1,M_value//10),seed=SEED+1000*i)
        # one average for each seed: they are independent, so their spread gives the error
        E_seed[:,i]=energy.mean(axis=1)
        print(f"    E={E_seed[:,i].mean():.4f} +/- {mg.calc_error_bar(E_seed[:,i],axis=0):.4f}, acceptance={acc.mean():.3f}", flush=True)

    # numpy doesn't provide a coth function
    E_analytical=0.5/np.tanh(B_steps/2)

    # PLOT
    griglia=f"M{M_fixed}" if M_fixed is not None else f"eps{eps}"
    mg.plot2error(
        datiX=B_steps,
        datiY1=E_seed.mean(axis=0),
        datiY2=E_analytical,
        titoloPrincipale="Energy vs Beta",
        titoloX="Beta",
        titoloY="Energy",
        titoloLegenda1="Virial energy estimator",
        titoloLegenda2="Analytical",
        nome_output=f"{PLOTS}/E0vsB__{griglia}_B{B_i:g}-{B_f:g}_dB{delta_B}_MCstep{nmcs_eq}-{nmcs}",
        erroriY1=mg.calc_error_bar(E_seed,axis=0)
    )
    return B_steps,E_seed

# Simulation for the excited states at each M, followed by the jackknife analysis.
# In the energy arrays the indices are [M, method, level]: method 0 is the histogram and 1 is the GEVP.
@separa_stampa
@timeit
def excited_states(M_values, mc_lengths, B_value, nmcs_tot, nmcs_eq, n_blocks, mode):
    shape=(len(M_values),2,min(N_MAX,D_POW,6)+1)
    energies=np.empty(shape)
    corrected=np.empty(shape)
    errors=np.empty(shape)
    functions=np.empty(shape[:2]+(N_BINS,shape[2]))
    for j,M_value in enumerate(M_values):
        k,k1,k2=[slices(tau,M_value,B_value) for tau in (TAU,TAU_1,TAU_2)]
        # Successive paths are correlated, so we measure only once every stride sweeps
        stride=max(1,M_value//10)
        energy,rho0,mat,G1,G2,acc=simulate(M_value,B_value,mc_lengths[j],nmcs_tot//n_blocks,nmcs_eq,n_blocks,
            stride=stride,k=k,k1=k1,k2=k2,calcola_eccitati=True,mode=mode,seed=M_value*n_blocks)
        # the seed M_value*n_blocks gives each M a different set of seeds
        energies[j],corrected[j],errors[j],functions[j]=jackknife(rho0,mat,G1,G2,energy.mean(axis=1))
        print(f"M={M_value}, k={k}, k1={k1}, k2={k2}, stride={stride}, acceptance={acc.mean():.2%}, "
              f"E0={energies[j,0,0]:.6f} +/- {errors[j,0,0]:.6f}", flush=True)
    return energies,corrected,errors,functions

# Big panels with the wavefunctions and the energy spectrum, for the M of index j
def plot_excited_states(j, M_values, B_value, energies, corrected, errors, functions, info):
    xx=np.linspace(-XMAX,XMAX,1000)
    psi_ex=[psi_exact(xx,n) for n in range(energies.shape[2])]
    M_value=M_values[j]
    mg.plot2(
        datiX=CENTERS,
        datiY1=functions[j,0,:,0]**2,
        datiY2=psi_exact(CENTERS,0)**2,
        titoloPrincipale=f"Ground state density, M={M_value}",
        titoloX="x",
        titoloY=r"$|\psi_0(x)|^2$",
        titoloLegenda1="Metropolis",
        titoloLegenda2="Exact",
        nome_output=f"{PLOTS}/density__M{M_value}_B{B_value:g}"
    )
    for m in range(2):
        mg.plot_results(CENTERS,energies[j,m],corrected[j,m],errors[j,m],functions[j,m],xx,psi_ex,
            titoloPrincipale=rf"{METHODS[m]}, $\beta={B_value:g}$, $M={M_value}$, {info}",
            nome_output=f"{PLOTS}/levels_{METHODS[m]}__M{M_value}_B{B_value:g}")

# Extrapolation of the excited energies to eps=0
@separa_stampa
def continuum_extrapolation(M_values, B_value, energies, corrected, errors, info):
    eps2=(B_value/np.asarray(M_values))**2
    for m in range(2):
        # the original and the bias-corrected energies are fitted separately
        fit,fit_err,slope=fit_energies(eps2,energies[:,m],errors[:,m])
        fit_jk,fit_err_jk,slope_jk=fit_energies(eps2,corrected[:,m],errors[:,m])
        print(METHODS[m])
        print(' n    Exact        Original ± error       Bias-corrected ± error')
        for n in range(1,len(fit)):
            print(f'{n:2d}    {n+0.5:.1f}       {fit[n]:.5f} ± {fit_err[n]:.5f}       {fit_jk[n]:.5f} ± {fit_err_jk[n]:.5f}')
        mg.plot_continuum(eps2,energies[:,m],corrected[:,m],errors[:,m],fit,fit_err,slope,fit_jk,fit_err_jk,slope_jk,
            titoloPrincipale=f'{METHODS[m]} — continuum extrapolation ({info})',
            nome_output=f"{PLOTS}/continuum_{METHODS[m]}__B{B_value:g}")

# Video of the trajectories of the sampled slices during the simulation
@separa_stampa
@timeit
def make_video(M_value, B_value, mc_length, n_walkers_sampled, nmcs, nmcs_eq, color, fps=10, target_frames=200):
    # max is needed to avoid zero, which would be the result of // for short simulations
    intervallo_snapshot=max(1,nmcs//target_frames)
    walkers_sampled=np.linspace(0,M_value,min(n_walkers_sampled,M_value),endpoint=False,dtype=int)
    seed_rng(SEED)
    path=random_path(1,M_value)
    total_path_sampled=[]
    for j in range(nmcs_eq):
        metropolis_sweep(path,mc_length,float(B_value))
    for mc_step in range(nmcs):
        metropolis_sweep(path,mc_length,float(B_value))
        if mc_step%intervallo_snapshot==0:
            total_path_sampled.append(path[walkers_sampled])
    print(f"{len(total_path_sampled)} frames sampled, {len(walkers_sampled)} slices each")
    return mg.video_from_path(
        xmax=XMAX,
        sampled_path=total_path_sampled,
        color=color,
        dx=DX,
        fps=fps,
        video_output=f"{PLOTS}/walkers_video__M{M_value}_B{B_value:g}.mp4"
    )

# >> OPTIONAL TESTS

# GEVP with a given pair (k1,k2). We use the same seed for all the pairs at fixed M.
def test_pair(M_value, B_value, mc_length, k1, k2, nmcs_tot, nmcs_eq, n_blocks, mode):
    energy,rho0,_,G1,G2,_=simulate(M_value,B_value,mc_length,nmcs_tot//n_blocks,nmcs_eq,n_blocks,
        stride=max(1,M_value//10),k=k2,k1=k1,k2=k2,calcola_eccitati=True,mode=mode,seed=M_value*n_blocks)
    counts=rho0.sum(axis=0)
    density=counts/(counts.sum()*DX)
    return extraction_2(density,G1.mean(axis=0),G2.mean(axis=0),energy.mean(),N_MAX,D_POW,DX,CENTERS,
        k1*B_value/M_value,k2*B_value/M_value)

# Varying k1 and k2 at fixed M. We print the energies of all the pairs and plot the levels 5 and 6 for the chosen k2.
@separa_stampa
@timeit
def test_k1_k2(M_value, B_value, mc_length, nmcs_tot, nmcs_eq, n_blocks, mode, max_gap=4, n_couples=5, k2_plot=5):
    xx=np.linspace(-XMAX,XMAX,1000)
    psi_ex=[psi_exact(xx,n) for n in range(N_MAX+1)]
    for k_gap in range(1,max_gap+1):
        for k1 in range(n_couples):
            k2=k1+k_gap
            eigval,eigfunc=test_pair(M_value,B_value,mc_length,k1,k2,nmcs_tot,nmcs_eq,n_blocks,mode)
            print(f"(k1,k2)=({k1},{k2}): "+"  ".join(f"{E:.4f}" for E in eigval), flush=True)
            if k2==k2_plot:
                mg.plot_levels(CENTERS,eigval,eigfunc,xx,psi_ex,titoloPrincipale=f"(k1,k2)=({k1},{k2})",
                    nome_output=f"{PLOTS}/test_k1{k1}_k2{k2}__M{M_value}_B{B_value:g}",levels=[5,6])

# Varying B at fixed eps, so M=B/eps. The proposal step is calibrated only once, since eps is always the same.
@separa_stampa
@timeit
def test_B(B_values, eps, k1, k2, nmcs_tot, nmcs_eq, n_blocks, mode):
    xx=np.linspace(-XMAX,XMAX,1000)
    psi_ex=[psi_exact(xx,n) for n in range(N_MAX+1)]
    mc_length=taratura(int(round(B_values[0]/eps)),B_values[0])
    for B_value in B_values:
        M_value=int(round(B_value/eps))
        eigval,eigfunc=test_pair(M_value,B_value,mc_length,k1,k2,nmcs_tot,nmcs_eq,n_blocks,mode)
        print(f"B={B_value:g}, M={M_value}: "+"  ".join(f"{E:.4f}" for E in eigval), flush=True)
        mg.plot_levels(CENTERS,eigval,eigfunc,xx,psi_ex,titoloPrincipale=rf"$\beta={B_value:g}$, $M={M_value}$, (k1,k2)=({k1},{k2})",
            nome_output=f"{PLOTS}/test_B{B_value:g}__M{M_value}_k1{k1}_k2{k2}")


def main():
    # 1) Calibration of the proposal step for each M (the plot is made only for the reference M)
    mc_lengths=[taratura(M_value,B,grafico=(M_value==M)) for M_value in M_VALUES]

    # 2) Equilibration test
    equilibration_test(M_VALUES,mc_lengths,B,NMCS_EQ)

    # 3) Energy along the simulation, autocorrelation and ground state
    E0,rho,tau_int=energy_vs_step(
        M_value=M,
        B_value=B,
        mc_length=taratura(M,B),
        nmcs=100000,
        nmcs_eq=2000,
        n_seeds=30,
        max_lag=2000
    )

    # 4) Correlation decay time as a function of M
    tau,tau_err,z=correlation_time_vs_M(
        M_values=np.array([20,40,60,80,100,120,150]),
        B_value=B,
        nmcs=200000,
        nmcs_eq=5000,
        n_seeds=30
    )

    # 5) Energy as a function of B
    B_steps,E_seed=energy_vs_B(
        nmcs=200000,
        nmcs_eq=5000,
        B_i=2.0,
        B_f=12.0,
        delta_B=0.5,
        n_seeds=30
    )

    # 6) Excited states: big panels and continuum extrapolation
    info=f"{MODE}, {NBLOCKS} blocks, nmcs={NMCS_TOT}"
    energies,corrected,errors,functions=excited_states(M_VALUES,mc_lengths,B,NMCS_TOT,NMCS_EQ,NBLOCKS,MODE)
    plot_excited_states(-1,M_VALUES,B,energies,corrected,errors,functions,info)
    continuum_extrapolation(M_VALUES,B,energies,corrected,errors,info)

    # 7) Video of the path
    # video=make_video(
    #     M_value=M,
    #     B_value=B,
    #     mc_length=taratura(M,B),
    #     n_walkers_sampled=200,
    #     nmcs=2000,
    #     nmcs_eq=2000,
    #     color="viridis"
    # )

    # 8) Optional tests. They run additional simulations and leave the main results unchanged.
    # test_k1_k2(M,B,taratura(M,B),NMCS_TOT,NMCS_EQ,NBLOCKS,MODE)
    # test_B(B_values=np.arange(5,15),eps=0.05,k1=2,k2=5,nmcs_tot=NMCS_TOT,nmcs_eq=NMCS_EQ,n_blocks=NBLOCKS,mode=MODE)


if __name__ == "__main__":
    main()
