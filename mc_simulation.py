import tempfile
import time
from functools import wraps
from numba import njit
import make_graphs as mg
import numpy as np
from scipy.linalg import eigh

# For quantum harmonic oscillator in 1D
XMAX=4
M=200
B=10

# Global parameters
k=3
k2=3
d=6
N_BINS=41
DX=2*XMAX/N_BINS
SEED=42

# All plot outputs are of the form: 
# nome_output=f"E0vsB__M{M}_B{B_i}-{B_f}_dB{delta_B}_MCstep{nmcs_eq}-{nmcs}"

# >> WRAPPERS

def timeit(func):
    @wraps(func)
    def _func(*args, **kwargs):
        ti = time.time()
        res = func(*args, **kwargs)
        tf = time.time()
        dt = tf - ti
        print(f"Wall time: {dt:.6f} s")
        return res
    return _func

def separa_stampa(func):
    @wraps(func)
    def _wrapper(*args, **kwargs):
        print("-"*60)
        print(f">> {func.__name__}")
        res = func(*args, **kwargs)
        print("-"*60 + "\n")
        return res
    return _wrapper

@njit
def f_esponenziale(x, B):
    return np.exp(-B*x)

@njit
def basis(x,d,g):
    g[0]=1.0
    for i in range(1,d):
        g[i]=g[i-1]*x

@njit
def E_vir(path):
    s=0
    for x in path:
        s+=x**2
    return s/len(path)

@njit
def metropolis_sweep(path, mc_length, B_value):
    a = 0
    eps = B_value/M

    for t in range(M):
        x_step = np.random.random()*mc_length*2-mc_length

        dS = (
            -(path[(t+1)%M]-path[t])**2/(2*eps)
            +(path[(t+1)%M]-x_step-path[t])**2/(2*eps)
            -(path[t]-path[(t-1)%M])**2/(2*eps)
            +(path[t]+x_step-path[(t-1)%M])**2/(2*eps)
            -eps*path[t]**2/2
            +eps*(path[t]+x_step)**2/2
        )

        w = np.exp(-dS)
        test = np.random.random()

        if test < w:
            path[t] += x_step
            a += 1

    return a

@njit
def run_simulation(B, path, nmcs, mc_length, XMAX, calcola_eccitati):

    # PARAMETERS
    acc_counter=0

    # OBSERVABLES
    energy_history = np.zeros(nmcs)
    rho0=np.zeros(N_BINS)
    mat=np.zeros((N_BINS,N_BINS))
    # matrici dei correlatori per il metodo GEVP.
    # accanto a psi0 e mat, così vengono accumulate durante gli stessi MCS.
    C=np.zeros((d,d))
    C_k=np.zeros((d,d))
    g0=np.empty(d)
    g1=np.empty(d)

    for mc_step in range(nmcs):
        a=metropolis_sweep(path,mc_length, B)
        acc_counter+=a
        energy_history[mc_step - 1] = E_vir(path)
        for t in range(M):
            if abs(path[t])<XMAX:
                a=int((path[t]+XMAX)/DX)
                if 0<=a<N_BINS:
                    rho0[a]+=1
                    if calcola_eccitati and abs(path[(t+k)%M])<XMAX:
                        b=int((path[(t+k)%M]+XMAX)/DX)
                        if 0<=b<N_BINS:
                            mat[a,b]+=1
            # C misura <x(t)^i x(t)^j>; C_k misura <x(t)^i x(t+k2)^j>.
            if calcola_eccitati:
                basis(path[t],d,g0)
                basis(path[(t+k2)%M],d,g1)
                for i in range(d):
                    for j in range(d):
                        C[i,j]+=g0[i]*g0[j]
                        C_k[i,j]+=g0[i]*g1[j]

    # norm_psi0 = np.sum(psi0)*DX
    # if norm_psi0 > 0:
    #     psi0 = np.sqrt(psi0/norm_psi0)
    # per il numero di misure (nmcs*M), come nel secondo codice.

    return energy_history, rho0, mat, path, C/(nmcs*M), C_k/(nmcs*M), acc_counter

@separa_stampa
def analisi_stati_eccitati(E0, psi0, mat, C, C_k, centers, tau, tau_2, M, B):
    # NUOVA PARTE 10: metodo dell'istogramma 2D.
    # POSIZIONE: subito dopo il confronto della funzione fondamentale e prima dei grafici di autocorrelazione.
    # Si riutilizza mat, già accumulata nella simulazione originale a separazione temporale k.
    dx=DX
    n_max=6
    P=(mat+mat.T)/2
    P=(P+P[::-1,::-1])/2
    if P.sum()>0:
        P=P/P.sum()
        pm=P.sum(axis=1)
        mask=pm>1e-6
        S=P[np.ix_(mask,mask)]/np.sqrt(np.outer(pm[mask],pm[mask]))
        lam,v=np.linalg.eigh(S)
        idx=np.argsort(lam)[::-1]
        lam,v=lam[idx],v[:,idx]
        for n in range(min(n_max,len(lam))):
            if lam[n]<=0:
                continue
            eigval=E0-np.log(lam[n])/tau
            eigvec=v[:,n]
            psi_mc=eigvec/np.sqrt(dx)
            # Il segno globale di un autovettore è arbitrario: fissiamo il massimo positivo.
            if psi_mc[np.argmax(np.abs(psi_mc))]<0:
                psi_mc=-psi_mc
            print(f"Histogram method: E_{n} = {eigval:.6f}")
            mg.plot1(
                datiX=centers[mask],
                datiY=psi_mc,
                titoloPrincipale=f"Excited state n={n} - Histogram method",
                titoloX="x",
                titoloY=rf"$\psi_{n}(x)$",
                titoloLegenda=f"Monte Carlo, E={eigval:.6f}",
                nome_output=f"psi{n}_histogram__M{M}_B{B}"
            )
    else:
        print("Attenzione: la matrice di transizione è vuota.")
    # metodo GEVP (Generalized Eigenvalue Problem).
    # immediatamente dopo il metodo dell'istogramma 2D.
    # Si usano C e C_k accumulati in run_simulation e mediati sui seed.
    Cs=(C+C.T)/2
    Cks=(C_k+C_k.T)/2
    try:
        lam_g,vg=eigh(Cks,Cs)
        idx=np.argsort(lam_g)[::-1]
        lam_g,vg=lam_g[idx],vg[:,idx]
        mask2=psi0**2>1e-4
        xc=centers[mask2]
        psi0_mc=psi0[mask2]
        for n in range(min(n_max,d,len(lam_g))):
            if lam_g[n]<=0:
                continue
            eigval=E0-np.log(lam_g[n])/tau_2
            poly=np.zeros(len(xc))
            for m in range(d):
                poly+=vg[m,n]*xc**m
            f=psi0_mc*poly
            norm_f=np.sqrt(np.sum(f**2)*dx)
            if norm_f>0:
                f=f/norm_f
            else:
                continue
            # Il segno globale di un autovettore è arbitrario: fissiamo il massimo positivo.
            if f[np.argmax(np.abs(f))]<0:
                f=-f
            print(f"GEVP method: E_{n} = {eigval:.6f}")
            mg.plot1(
                datiX=xc,
                datiY=f,
                titoloPrincipale=f"Excited state n={n} - GEVP method",
                titoloX="x",
                titoloY=rf"$\psi_{n}(x)$",
                titoloLegenda=f"Monte Carlo, E={eigval:.6f}",
                nome_output=f"psi{n}_GEVP__M{M}_B{B}"
            )
    except np.linalg.LinAlgError as err:
        print("GEVP non risolto: la matrice C non è definita positiva o è mal condizionata.")
        print(f"Dettaglio: {err}")

@separa_stampa
def taratura(path, nmcs, nmcs_eq, n_lengths):
    
    x=np.linspace(0, 1, n_lengths) #100 points linearly spaced generated among 0 and 1
    y=np.empty(len(x)) # pre allocamento
    compare = np.full(n_lengths, 0.5)

    for i in range(n_lengths):
        acc_counter=0
        if nmcs_eq != 0:
            # durante la taratura si eseguono soltanto sweep Metropolis.
            for j in range(nmcs_eq):  
                metropolis_sweep(path, x[i], B)
        for j in range(nmcs):  
            acc_counter+=metropolis_sweep(path, x[i], B)    
        y[i]=acc_counter/(nmcs*M)
    mg.plot2(
        datiX=x,
        datiY1=y,
        datiY2=compare,
        titoloPrincipale="Acceptance Rate",
        titoloX="proposal step size",
        titoloY=r"acceptance",
        titoloLegenda1="Measured acceptance",
        titoloLegenda2="Target (0.50)",
        nome_output=f"acceptance__M{M}_B{B}"
    )

    diff = y - 0.5
    idx = np.where((diff[:-1] == 0) | (diff[1:] == 0) | (diff[:-1]*diff[1:] < 0))[0]
    if len(idx):
        i=idx[0]
        if diff[i] == 0:
            ideal_mc_length=x[i]
        elif diff[i+1] == 0:
            ideal_mc_length=x[i+1]
        else:
            ideal_mc_length=x[i]-diff[i]*(x[i+1]-x[i])/(diff[i+1]-diff[i])
    else:
        ideal_mc_length=np.nan
        print("Il target di accettanza 0.50 non è stato attraversato nell'intervallo campionato.") 
    print(f"Ideal MC length is {ideal_mc_length}")

    # OBS. A function decorated with @njit must itself contain only operations and function calls supported by Numba
    # and cannot include print statements. also cannot include calls to functions that are not supported by Numba, 
    # such as mg.plot2.

    return ideal_mc_length

@separa_stampa
def energy_vs_B(mc_length, nmcs, nmcs_eq, B_i, B_f, delta_B, n_seeds, calcola_eccitati):

    # PARAMETERS
    n_intervals = (B_f - B_i) / delta_B
    # Round to the nearest integer and add 1 to include both endpoints         
    n_B = int(round(n_intervals)) + 1 
    B_steps = B_i + delta_B * np.arange(n_B)
    B_steps[-1] = B_f # Forced to ensure the last value is exactly B_f

    # OBSERVABLES
    # Rows: different seeds
    # Columns: different values of B
    E0_vs_B_seed = np.zeros((n_seeds, n_B))

    # SIMULATION
    for j in range(n_seeds):
        seed = SEED + j

        # Initialize path
        path = random_path(XMAX, M, seed)

        # Scan over B
        for i in range(n_B):
            B_value = B_steps[i]

            print("\n" + "+"*60)
            print(f"Simulation for seed {seed}: B={B_value}")
            print("\n" + "+"*60)
            
            # Starting equilibration phase
            for step in range(nmcs_eq):
                metropolis_sweep(path, mc_length, B_value)
            # Calling main simulation function to receive energy history and other observables
            energy_hist, psi0, mat, path, C, C_k, acc_counter = run_simulation(B_value, path, nmcs, mc_length, XMAX, calcola_eccitati)

            # Average energy for this seed and this B over monte carlo steps
            E0_vs_B_seed[j, i] = np.mean(energy_hist)

            # Acceptance rate (diagnostic only)
            acceptance = acc_counter / (nmcs * M)

            print(f"B={B_value:.1f}, E0={E0_vs_B_seed[j, i]:.3f}, acceptance={acceptance:.3f}")
            # ATTENTION! acceptance rate depends not only on mc_length, but also on the inverse temperature
            # proposal step calibrated under one set of conditions for all temperatures
            # SUGGESTION! Calibrate mc_length separately for every B by using taratura() function.

    # AVERAGES OVER SEEDS
    E0_vs_B_avg = np.mean(E0_vs_B_seed, axis=0)
    # axis=0 samples a matrix along rows fixed column value

    # Standard error of the mean across independent seeds with calc_error_bar(data, axis=0)
    error_E0_vs_B = mg.calc_error_bar(E0_vs_B_seed, axis=0)

    # PLOT
    E0_analytical=0.5 / np.tanh(B_steps / 2)
    # B_steps is a numpy array, E0_analytical is a numpy array of the same shape as B_steps
    # numpy doesn't provide a coth function.

    mg.plot2error(
        datiX=B_steps,
        datiY1=E0_vs_B_avg,
        datiY2=E0_analytical,
        titoloPrincipale="Ground-state energy vs Beta",
        titoloX="Beta",
        titoloY="Energy",
        titoloLegenda1="Virial energy estimator",
        titoloLegenda2="Analytical",
        nome_output=f"E0vsB_M{M}_B{B_i}-{B_f}_dB{delta_B}_MCstep{nmcs_eq}-{nmcs}",
        erroriY1=error_E0_vs_B
    )

    # OBS. A function decorated with @njit must itself contain only operations and function calls supported by Numba
    # and cannot include print statements. also cannot include calls to functions that are not supported by Numba, 
    # such as mg.plot2.

@separa_stampa
def energy_vs_step(mc_length, nmcs, nmcs_eq, n_seeds, max_lag, calcola_eccitati):

    # PARAMETERS
    tau=k*B/M
    tau_2=k2*B/M

    # OBSERVABLES
    energy_hist = np.zeros(nmcs)
    energy_cols = []
    rho0=np.zeros(N_BINS)
    mat=np.zeros((N_BINS,N_BINS))
    C=np.zeros((d,d))
    C_k=np.zeros((d,d))

    # CORRELATION
    rho_seed = []
    print(f"max_lag = {max_lag}")

    # SIMULAZIONE e media su seed
    # Faccio la media dell'energia e della magnetizzazione su più seed
    for j in range(n_seeds): # range(n) arriva a n-1
        seed=SEED+j

        print("\n" + "+"*60)
        print(f"seed utilizzato: {seed}")
        print("\n" + "+"*60)

        path = random_path(XMAX, M, seed)

        if nmcs_eq != 0:
            # durante l'equilibrazione i correlatori vengono calcolati ma ignorati.
            # Si evolve soltanto il path, senza calcolare osservabili non necessarie.
            for i in range(nmcs_eq):  
                metropolis_sweep(path, mc_length, B)

        # Check over average position

        # la simulazione di misura restituisce anche C_seed e C_k_seed in base a calcola_eccitati=True, così da poter fare la media sui seed.
        energy_hist_seed, rho0_seed, mat_seed, _, C_seed, C_k_seed, _ = run_simulation(B,path,nmcs,mc_length,XMAX,calcola_eccitati)

        # energy_cols is a list of arrays, each row corresponds to a seed, mcs evolves along coloumns
        energy_cols.append(np.asarray(energy_hist_seed))
        # each element of the list corresponds to one seed, while the entries inside each array correspond to successive MCS measurements

        rho_seed.append(mg.calc_autocorrelation(
                E_history=energy_hist_seed,
                max_lag = max_lag
            )
        )

        rho0+=rho0_seed
        mat+=mat_seed
        # accumulo delle matrici GEVP sui diversi seed.
        C+=C_seed
        C_k+=C_k_seed

    # Shape: (nmcs, n_seeds) -> (rows = MCS, columns = seeds), it has to be made as a matrix and trasposed 
    energy_matrix = np.column_stack(energy_cols)
    # Eerrors_vs_mcs = mg.calc_error_bar(energy_matrix, axis=1)
    energy_hist = energy_matrix.mean(axis=1)  # shape (nmcs)
    if n_seeds == 1:
        series = energy_matrix[:, 0]
        E_mean = np.mean(series)

        # naive error: treats all sweeps as independent
        naive_err = np.std(series, ddof=1) / np.sqrt(len(series))
        print(f"E0 = {E_mean:.6f} +/- {naive_err:.6f} (naive)")

        # blocking error, for several numbers of blocks
        for n_blocks in (10, 20, 50):
            size = len(series) // n_blocks
            blocks = series[:size*n_blocks].reshape(n_blocks, size).mean(axis=1)
            block_err = np.std(blocks, ddof=1) / np.sqrt(n_blocks)
            print(f"E0 = {E_mean:.6f} +/- {block_err:.6f} ({n_blocks} blocks of {size})")

        # no spread across seeds at each step
        Eerrors_vs_mcs = np.zeros(nmcs)
    else:
        Eerrors_vs_mcs = mg.calc_error_bar(energy_matrix, axis=1)

        # error on E0: one independent average per seed
        E_seeds = energy_matrix.mean(axis=0)     # shape (n_seeds,)
        E_mean = np.mean(E_seeds)
        E_err = np.std(E_seeds, ddof=1) / np.sqrt(n_seeds)
        print(f"E0 = {E_mean:.6f} +/- {E_err:.6f} ({n_seeds} seeds)")

    psi0 = np.sqrt(rho0/n_seeds)
    # For the ground state of the harmonic oscillator the wavefunction is real and strictly positive everywhere.
    norm_psi0=np.sum(psi0**2)*DX
    # Normalizing psi0 as a wavefunction, so that the integral of |psi0|^2 over x is 1.
    if norm_psi0 > 0:
        psi0=psi0/np.sqrt(norm_psi0)
    mat=mat/n_seeds
    # media dei correlatori sul numero di seed.
    C=C/n_seeds
    C_k=C_k/n_seeds
    rho=[sum(col)/n_seeds for col in zip(*rho_seed)]
    E0=np.mean(energy_hist)

    # La funzione arange di numpy permette di creare un array contenente il numero passato come primo argomento e generando numeri progressivi.
    print("Simulazione completata!")
    print(f"Energia di ground state (stima viriale): E0 = {E0:.6f}")

    mc_steps = np.arange(nmcs)
    #plot1error(datiX, datiY, titoloPrincipale, titoloX, titoloY, titoloLegenda, nome_output, erroriY1)
    mg.plot1error(
        datiX=mc_steps,
        datiY=energy_hist,
        titoloPrincipale="Energy value evolution",
        titoloX="Monte Carlo steps",
        titoloY="energy",
        titoloLegenda="total energy",
        nome_output=f"EvsSTEP__M{M}_B{B}_step{nmcs_eq}-{nmcs}",
        erroriY1=Eerrors_vs_mcs
    )

    centers=-XMAX+DX*(np.arange(N_BINS)+0.5)
    psi0_analytical=np.pi**(-0.25)*np.exp(-centers**2/2)
    x_analytical=np.mean(centers*psi0_analytical**2)*DX # integral mean value
    P_mc = psi0**2
    P_mc = P_mc / (np.sum(P_mc)*DX)
    x_mean = np.sum(centers*P_mc)*DX
    print(f"<x> (numerical): {x_mean:.6f}")
    print(f"<x> (analytical): {x_analytical:.6f}")
    mg.plot2(
        datiX=centers,
        datiY1=psi0,
        datiY2=psi0_analytical,
        titoloPrincipale="Ground State Wavefunction",
        titoloX="x",
        titoloY=r"$\psi_0(x)$",
        titoloLegenda1="Monte Carlo",
        titoloLegenda2="Analytical",
        nome_output=f"psi0_comparison__M{M}_B{B}"
    )


    if calcola_eccitati:
        analisi_stati_eccitati(E0,psi0,mat,C,C_k,centers,tau,tau_2,M,B)

    lag = np.arange(len(rho))
    print(f"la funzione di correlazione ha lunghezza {len(rho)}")
    mg.plot1(
        datiX=lag,
        datiY=rho,
        titoloPrincipale=f"Average energy autocorrelation on {n_seeds} run(s)",
        titoloX="k",
        titoloY=r"$\rho(k)$",
        titoloLegenda="Average autocorrelation",
        nome_output=f"try_Eautocorr__M{M}_B{B}_{nmcs_eq}"
    )

    # OBS. A function decorated with @njit must itself contain only operations and function calls supported by Numba
    # and cannot include print statements. also cannot include calls to functions that are not supported by Numba, 
    # such as mg.plot2.
    
def make_video(mc_length, n_walkers_sampled, nmcs, nmcs_eq, color):
    path = random_path(XMAX, M, SEED)
    fps = 8
    target_frames = 200 
    
    # IMPOSTAZIONI VIDEO
    # Per evitare lo zero, risultante dal comando //, prendiamo 1.
    intervallo_snapshot = max(1, nmcs // target_frames)
    # In vsT conserviamo soltanto gli ultimi 8 frame (circa 1 secondo).
    da_step = max(0, nmcs - fps * intervallo_snapshot)
    walkers_sampled=np.linspace(0, M, n_walkers_sampled, endpoint=False, dtype=int)
    total_path_sampled = []
    
    if nmcs_eq != 0:
        for j in range(nmcs_eq):  
            metropolis_sweep(path, mc_length, B)
    for mc_step in range(nmcs):  
        metropolis_sweep(path, mc_length, B)
        if mc_step % intervallo_snapshot == 0:
            #print(f"Registering path atmc_step={mc_step}")
            total_path_sampled.append(path[walkers_sampled])

    print(f"Video generation completed: {len(total_path_sampled)} frames sampled.")
    print(f"total_path_sampled shape: {np.array(total_path_sampled).shape}")
    #print(f"total_path_sampled print is: {np.array(total_path_sampled)}")

    mg.video_from_path(
        xmax=XMAX,
        sampled_path=total_path_sampled,
        color=color,
        dx=DX,
        fps=10,
        video_output="walkers_video.mp4"
    ) 

@njit
def random_path(x_max, M, seed):
    np.random.seed(seed)

    path=np.empty(M)
    for t in range(M):
        path[t]=np.random.random()*2*x_max-x_max
    return path

    # ATTENTION: Pre compiled functions in numba do not share same random state with numpy. 
    # Changing the Python NumPy seed does not change the Numba random sequence, and vice versa, 
    # as they act as different random numbers generators. 
    # For this code, random numbers are only used in numba functions, 
    # so we set the seed only in random_path function, 
    # which is called before any other numba function that uses random numbers.
    # In case we would use a method like: 
    # @njit
    # def set_numba_seed(seed):
    #     np.random.seed(seed)
    # And calling both:
    # np.random.seed(SEED)
    # set_numba_seed(SEED)

    # path is an array with lenght M and represents the multi dimentional path at a certain step of the simulation, so this is the sum over M


def main():
    path = random_path(XMAX, M, SEED)

    mc_length=taratura(
        path,
        nmcs=2000,
        nmcs_eq=200,
        n_lengths=100
    )

    path=energy_vs_step(
        mc_length,
        nmcs=100000,
        nmcs_eq=2000, 
        n_seeds=30,
        max_lag=2000,
        calcola_eccitati=False
    )

    # energy_vs_B(
    #     mc_length=mc_length,
    #     nmcs=200000,
    #     nmcs_eq=10000,
    #     B_i=2.0,
    #     B_f=12.0,
    #     delta_B=0.5,
    #     n_seeds=30,
    #     calcola_eccitati=False
    # )

    # make_video(
    #     mc_length,
    #     n_walkers_sampled=200,
    #     nmcs=2000,
    #     nmcs_eq=200,
    #     color="viridis"    
    # )


if __name__ == "__main__":
    main()