import tempfile
import time
from functools import wraps
from numba import njit
import make_graphs as mg
import numpy as np
from scipy.linalg import eigh

DIRECTORY = "/home/emanuele/Magistrale/LAB_COMP_I/Path_integrals"
VIDEO_FPS = 8
VIDEO_TARGET_FRAMES = 200 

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
np.random.seed(SEED)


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

# NUOVA PARTE 1: base polinomiale per il metodo GEVP.
# POSIZIONE: subito dopo f_esponenziale, prima delle funzioni della simulazione.
@njit
def basis(x,d,g):
    g[0]=1.0
    for i in range(1,d):
        g[i]=g[i-1]*x

# path is an array with lenght M and represents the multi dimentional path at a certain step of the simulation, so this is the sum over M
@njit
def E_vir(path):
    s=0
    for x in path:
        s+=x**2
    return s/len(path)

@njit
def metropolis_sweep(path, mc_length, B_value):
    a = 0
    N = len(path)
    eps = B_value/N

    for t in range(N):
        x_step = np.random.random()*mc_length*2-mc_length

        dS = (
            -(path[(t+1)%N]-path[t])**2/(2*eps)
            +(path[(t+1)%N]-x_step-path[t])**2/(2*eps)
            -(path[t]-path[(t-1)%N])**2/(2*eps)
            +(path[t]+x_step-path[(t-1)%N])**2/(2*eps)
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
def random_path(x_max, M):
    path=np.empty(M)
    for t in range(M):
        path[t]=np.random.random()*2*x_max-x_max
    return path

#@njit
@separa_stampa
def run_simulation(B, path, nmcs, mc_length, XMAX, calcola_eccitati):
    """Esegue la simulazione e registra energia e funzione d'onda fondamentale.

    I correlatori e l'istogramma 2D necessari agli stati eccitati vengono
    accumulati soltanto quando calcola_eccitati=True.
    """
    # CONTROLS
    if nmcs <= 0:
        raise ValueError("nmcs deve essere positivo.")
    if len(path) <= 0:
        raise ValueError("path deve contenere almeno un punto.")
    if B <= 0 or XMAX <= 0:
        raise ValueError("B e XMAX devono essere positivi.")
    if mc_length < 0:
        raise ValueError("mc_length non può essere negativo.")
    if d < 1:
        raise ValueError("d deve essere almeno 1.")

    # PARAMETERS
    M=len(path)
    n_bin=N_BINS
    dx=DX #2*XMAX/n_bin
    acc_counter=0

    # OBSERVABLES
    energy_history = np.zeros(nmcs)
    psi0=np.zeros(n_bin)
    mat=np.zeros((n_bin,n_bin))
    # NUOVA PARTE 2: matrici dei correlatori per il metodo GEVP.
    # POSIZIONE: accanto a psi0 e mat, così vengono accumulate durante gli stessi MCS.
    C=np.zeros((d,d))
    C_k=np.zeros((d,d))
    g0=np.empty(d)
    g1=np.empty(d)

    mc_step = 0
    while mc_step < nmcs:
        a=metropolis_sweep(path,mc_length, B)
        acc_counter+=a
        mc_step+=1
        if mc_step == 1 or mc_step % max(1, nmcs // 10) == 0:
            print(f"mc_step={mc_step}")
        energy_history[mc_step - 1] = E_vir(path)
        for t in range(M):
            if abs(path[t])<XMAX:
                a=int((path[t]+XMAX)/dx)
                if 0<=a<n_bin:
                    psi0[a]+=1
                    if calcola_eccitati and abs(path[(t+k)%M])<XMAX:
                        b=int((path[(t+k)%M]+XMAX)/dx)
                        if 0<=b<n_bin:
                            mat[a,b]+=1
            # NUOVA PARTE 3: correlatori C e C_k per il GEVP.
            # POSIZIONE: dentro il ciclo sui punti del path, dopo l'istogramma 2D.
            # C misura <x(t)^i x(t)^j>; C_k misura <x(t)^i x(t+k2)^j>.
            if calcola_eccitati:
                basis(path[t],d,g0)
                basis(path[(t+k2)%M],d,g1)
                for i in range(d):
                    for j in range(d):
                        C[i,j]+=g0[i]*g0[j]
                        C_k[i,j]+=g0[i]*g1[j]

    norm_psi0 = np.sum(psi0)*dx
    if norm_psi0 > 0:
        psi0 = np.sqrt(psi0/norm_psi0)

    print(f"ciclo completato: last mc_step {mc_step} == nmcs {nmcs}")
    # NUOVA PARTE 4: vengono restituite anche le matrici GEVP, normalizzate
    # per il numero di misure (nmcs*M), come nel secondo codice.
    return energy_history, psi0, mat, path, C/(nmcs*M), C_k/(nmcs*M), acc_counter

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

    # CONTROLS
    if nmcs<=0 or nmcs_eq<0:
        raise ValueError("nmcs deve essere positivo e nmcs_eq non negativo.")
    if B<=0 or M<=0:
        raise ValueError("B e la lunghezza di path devono essere positivi.")
    if n_lengths<2:
        raise ValueError("n_lengths deve essere almeno 2.")
    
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
    return ideal_mc_length

@njit
def set_numba_seed(seed):
    np.random.seed(seed)


@separa_stampa
def energy_vs_B(mc_length, nmcs, nmcs_eq, B_i, B_f, delta_B, n_seeds):

    # PARAMETERS
    vs = "B"

    #CONTROLS
    if M <= 0 or XMAX <= 0:
        raise ValueError("M e XMAX devono essere positivi.")

    if nmcs <= 0 or nmcs_eq < 0:
        raise ValueError("nmcs deve essere positivo e nmcs_eq non negativo.")
    if n_seeds < 2:
        raise ValueError("Servono almeno 2 seed per calcolare l'errore statistico.")
    if mc_length <= 0:
        raise ValueError("mc_length deve essere positivo.")
    if B_i <= 0 or B_f < B_i or delta_B <= 0:
        raise ValueError("Intervallo di B non valido.")
    # Check that the B interval is compatible with delta_B
    n_intervals = (B_f - B_i) / delta_B
    if not np.isclose(n_intervals, round(n_intervals)):
        raise ValueError(
            "(B_f-B_i)/delta_B deve essere un numero intero."
        )

    n_B = int(round(n_intervals)) + 1
    B_steps = B_i + delta_B * np.arange(n_B)
    B_steps[-1] = B_f

    # OBSERVABLES
    # Rows: different seeds
    # Columns: different values of B
    E0_vs_B_seed = np.zeros((n_seeds, n_B))

    # SIMULATION
    for j in range(n_seeds):
        seed = SEED + j

        # Initialize random generators
        np.random.seed(int(seed))
        set_numba_seed(int(seed))
        #????

        print("\n" + "+"*60)
        print(f"-energy_vs_B, seed utilizzato: {seed}")
        print("\n" + "+"*60)

        # Initialize path
        path = random_path(XMAX, M)
        #????
        # Scan over B
        for i in range(n_B):

            B_value = B_steps[i]

            print(
                f"-energy_vs_B, avvio simulazione: "
                f"M={M}, B={B_value}"
            )

            # ------------------------------------------
            # EQUILIBRATION
            # ------------------------------------------

            for step in range(nmcs_eq):
                metropolis_sweep(path, mc_length, B_value)

            # ------------------------------------------
            # MEASUREMENTS
            # ------------------------------------------

            (
                energy_hist,
                psi0,
                mat,
                path,
                C,
                C_k,
                acc_counter
            ) = run_simulation(
                B_value,
                path,
                nmcs,
                mc_length,
                XMAX,
                calcola_eccitati=False
            )

            # Average energy for this seed and this B
            E0_vs_B_seed[j, i] = np.mean(energy_hist)

            # Acceptance rate (diagnostic only)
            acceptance = acc_counter / (nmcs * M)

            print(
                f"-energy_vs_B, B={B_value:.4f}, "
                f"E0={E0_vs_B_seed[j, i]:.6f}, "
                f"acceptance={acceptance:.4f}"
            )

    # --------------------------------------------------
    # AVERAGES OVER SEEDS
    # --------------------------------------------------

    E0_vs_B_avg = np.mean(E0_vs_B_seed, axis=0)

    # Standard error of the mean across independent seeds
    error_E0_vs_B = (
        np.std(E0_vs_B_seed, axis=0, ddof=1)
        / np.sqrt(n_seeds)
    )

    # --------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------

    print("\nEnergy results:")

    for i in range(n_B):
        print(
            f"B={B_steps[i]:.4f} | "
            f"E0={E0_vs_B_avg[i]:.6f} "
            f"+/- {error_E0_vs_B[i]:.6f}"
        )

    # --------------------------------------------------
    # PLOT
    # --------------------------------------------------

    mg.plot1error(
        datiX=B_steps,
        datiY=E0_vs_B_avg,
        titoloPrincipale="Ground-state energy vs B",
        titoloX="B",
        titoloY="Energy",
        titoloLegenda="Virial energy estimator",
        nome_output=(
            f"E0vsB__M{M}_B{B_i}-{B_f}_"
            f"dB{delta_B}_step{nmcs_eq}-{nmcs}"
        ),
        erroriY1=error_E0_vs_B
    )

    # --------------------------------------------------
    # RETURN
    # --------------------------------------------------

    return (
        B_steps,
        E0_vs_B_avg,
        error_E0_vs_B,
        E0_vs_B_seed
    )

@separa_stampa
def energy_vs_step(mc_length, nmcs, nmcs_eq, n_seeds, max_lag):
    # ! La funzione metropolis_step che esegue i flip casualmente, se il numero nmcs non è adeguato, porta al fatto che alcuni spin potrebbero non essere mai capovolti.

    # Emanuele -> aggiungere errore per l'energia su più seed o sulla varianza dei monte carlo steps (confronto); errore su psi0 per il ground state; 
    # posizione media al variare dei monte carlo steps, autocorrelazione e variare B
    # Luca -> calcolo dell'errore per gli stati eccitati statistico o dovuto ad altri parametri
    # Incognito -> problema traslazione

    # PARAMETERS
    tau=k*B/M
    tau_2=k2*B/M

    # CONTROLS
    if M<=0 or n_seeds<=0 or nmcs<=0 or nmcs_eq<0:
        raise ValueError("M, n_seeds e nmcs devono essere positivi; nmcs_eq deve essere non negativo.")
    if B<=0 or XMAX<=0:
        raise ValueError("B e XMAX devono essere positivi.")

    # OBSERVABLES
    energy_hist = np.zeros(nmcs)
    energy_cols = []
    psi0=np.zeros(N_BINS)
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
        np.random.seed(seed)

        print("\n" + "+"*60)
        print(f"seed utilizzato: {seed}")
        print("\n" + "+"*60)

        path = random_path(XMAX, M)

        if nmcs_eq != 0:
            # durante l'equilibrazione i correlatori vengono calcolati ma ignorati.
            # Si evolve soltanto il path, senza calcolare osservabili non necessarie.
            for i in range(nmcs_eq):  
                metropolis_sweep(path, mc_length, B)

        # la simulazione di misura restituisce anche C_seed e C_k_seed in base a calcola_eccitati=True, così da poter fare la media sui seed.
        energy_hist_seed, psi0_seed, mat_seed, _, C_seed, C_k_seed, _ = run_simulation(B,path,nmcs,mc_length,XMAX,calcola_eccitati=False)

        # energy_cols is a list of arrays, each column corresponds to a seed, mcs evolves along the rows (nmcs, n_seeds)
        energy_cols.append(np.asarray(energy_hist_seed))

        rho_seed.append(mg.calc_autocorrelation(
                E_history=energy_hist_seed,
                max_lag = max_lag
            )
        )

        psi0+=psi0_seed**2
        mat+=mat_seed
        # accumulo delle matrici GEVP sui diversi seed.
        C+=C_seed
        C_k+=C_k_seed

    # Shape: (nmcs, n_seeds) -> rows = MCS, columns = seeds
    energy_matrix = np.column_stack(energy_cols)#????
    Eerrors_vs_mcs = np.array([mg.calc_error_bar(row) for row in energy_matrix])
    energy_hist = energy_matrix.mean(axis=1)  # shape (nmcs,)

    #energy_hist=energy_hist/n_seeds
    psi0=np.sqrt(psi0/n_seeds)

    norm_psi0=np.sum(psi0**2)*DX
    if norm_psi0 > 0:
        psi0=psi0/np.sqrt(norm_psi0)
    mat=mat/n_seeds
    # NUOVA PARTE 9: media dei correlatori sul numero di seed.
    C=C/n_seeds
    C_k=C_k/n_seeds
    rho=[sum(col)/n_seeds for col in zip(*rho_seed)]
    E0=np.mean(energy_hist)

    # La funzione arange di numpy permette di creare un array contenente il numero passato come primo argomento e generando numeri progressivi.
    print("Simulazione completata!")
    print(f"Energia di ground state (stima viriale): E0 = {E0:.6f}")

    mc_steps = np.arange(nmcs)
    #plot1error(datiX, datiY, titoloPrincipale, titoloX, titoloY, titoloLegenda, nome_output, erroriY1):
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

    P_mc=psi0**2
    dx=centers[1]-centers[0]
    P_mc=P_mc/(np.sum(P_mc)*dx)
    x_mean=np.sum(centers*P_mc)*dx
    x2_mean=np.sum(centers**2*P_mc)*dx
    print(f"Mean position: {x_mean:.6f}")
    print(f"RMS position: {np.sqrt(x2_mean):.6f}")
    print(f"Maximum asymmetry: {np.max(np.abs(P_mc-P_mc[::-1])):.6f}")

    # NUOVA PARTE 10 e 11: analisi degli stati eccitati separata dalla simulazione.
    #analisi_stati_eccitati(E0,psi0,mat,C,C_k,centers,tau,tau_2,M,B)

    lag = np.arange(len(rho))
    print(f"la funzione di correlazione ha lunghezza {len(rho)}")
    mg.plot1(
        datiX=lag,
        datiY=rho,
        titoloPrincipale=f"Average energy autocorrelation on many runs",
        titoloX="k",
        titoloY=r"$\rho(k)$",
        titoloLegenda="Average autocorrelation",
        nome_output=f"try_Eautocorr__M{M}_B{B}_{nmcs_eq}"
    )

def make_video(mc_length, n_walkers_sampled, nmcs, nmcs_eq, color):
    path = random_path(XMAX, M)
    
    # IMPOSTAZIONI VIDEO
    # Per evitare lo zero, risultante dal comando //, prendiamo 1.
    intervallo_snapshot = max(1, nmcs // VIDEO_TARGET_FRAMES)
    # In vsT conserviamo soltanto gli ultimi 8 frame (circa 1 secondo).
    da_step = max(0, nmcs - VIDEO_FPS * intervallo_snapshot)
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


def main():
    path = random_path(XMAX, M)

    mc_length=taratura(
        path,
        nmcs=2000,
        nmcs_eq=200,
        n_lengths=100
    )

    path=energy_vs_step(
        mc_length,
        nmcs=10000,
        nmcs_eq=200, # unbounded loop!
        n_seeds=3,
        max_lag=100
    )

    B_steps, E0_avg, E0_error, E0_seed = energy_vs_B(
        mc_length=mc_length,
        nmcs=10000,
        nmcs_eq=500,
        B_i=2.0,
        B_f=12.0,
        delta_B=1.0,
        n_seeds=5
    )

    #????

    mg.plot1error(
        datiX=B_steps,
        datiY=E0_avg,
        titoloPrincipale="Ground-state energy vs B",
        titoloX="B",
        titoloY="Energy",
        titoloLegenda="Monte Carlo energy",
        nome_output=f"E0vsB_M{M}_nmcs10000",
        erroriY1=E0_error
    )

    # make_video(
    #     mc_length,
    #     n_walkers_sampled=200,
    #     nmcs=2000,
    #     nmcs_eq=200,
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