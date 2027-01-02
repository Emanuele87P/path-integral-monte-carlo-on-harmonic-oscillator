import subprocess
import threading
import io
import io 
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import colormaps as cmaps
import time
import cv2
import os
from statistics import mean
from scipy import constants
from functools import wraps
from numba import njit
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.optimize import curve_fit

from PIL import Image

# Raccoglitore di funzioni di analisi dati


def timeit(func):
    @wraps(func)
    #args e kwargs permettono a una funzione "wrapper" di accettare qualsiasi tipo di input senza sapere in anticipo quanti 
    #o quali parametri riceverà la funzione originale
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
        #print("\n" + "="*60)
        #print("-"*60)
        print(f">>{func.__name__}")
        #print("="*60)
        res = func(*args, **kwargs)
        print("\n")
        return res
    return _wrapper

# >> HiSTO

def istogramma(dati, titoloPrincipale, titoloX, titoloY, titoloLegenda, nome_output):
    #FONT
    #Definizione esplicita delle proprietà del font Times New Roman
    times_font = FontProperties(family='Times New Roman', style='normal')
    times_dict = {'fontname': 'Times New Roman'}
    #Configurazione globale di backup
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    plt.rcParams['mathtext.fontset'] = 'stix'
    # Mantiene lo stile Times anche per formule matematiche

    #Creazione della figura
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=300)

    #BIN
    # Colori e trasparenze e bin
    ax.hist(dati, bins=96, color='#8ACDF9', alpha=0.8, label=titoloLegenda)

    #TITOLI
    #Etichette degli assi e titolo interno
    ax.set_xlabel(titoloX, fontsize=14, labelpad=8)
    ax.set_ylabel(titoloY, fontsize=14, labelpad=8)
    #Posizione del titolo (in questo caso centrato in alto)
    ax.text(0.5, 0.95, titoloPrincipale, 
            transform=ax.transAxes, fontsize=12,
            verticalalignment='top', horizontalalignment='center')
    #Aumenta il limite Y massimo del 25% per creare spazio bianco in alto
    y_max = ax.get_ylim()[1]
    ax.set_ylim(0, y_max * 1.25)

    #LEGENDA
    #Impostazione della legenda (senza bordo/frame e centrata sotto il titolo)
    ax.legend(frameon=False, fontsize=11, loc='upper center', bbox_to_anchor=(0.5, 0.88))

    #TICK
    #Gestione dei tick (max 6 punti per asse, tacche rivolte all'interno)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
    ax.tick_params(axis='both', which='major', labelsize=11, direction='in', top=True, right=True)
    # RIMOZIONE tick in alto e a destra (top=False, right=False)
    ax.tick_params(axis='both', which='major', labelsize=11, direction='in', top=False, right=False)
    #Forzatura del font sui numeri degli assi (tick labels)
    fig.canvas.draw()  # Genera i tick prima di modificarne le proprietà
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily('serif')
        label.set_fontname('STIXGeneral')

    #SALVATAGGIO
    # Layout e salvataggio
    plt.tight_layout()
    # Salvataggio in formato JPEG e risoluzione
    plt.savefig(f'{nome_output}.jpg', format='jpeg', dpi=300)
    #plt.show()
    plt.close(fig)

# >> PLOT

def plot1(datiX, datiY, titoloPrincipale, titoloX, titoloY,
         titoloLegenda, nome_output):

    # FONT
    times_font = FontProperties(family='Times New Roman', style='normal')
    times_dict = {'fontname': 'Times New Roman'}

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    plt.rcParams['mathtext.fontset'] = 'stix'

    # CREAZIONE FIGURA
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)

    # GRAFICO
    ax.plot(
        datiX,
        datiY,
        color="#B22222",
        alpha=0.8,
        linewidth=0.8,
        label=titoloLegenda
    )

    # TITOLI
    ax.set_xlabel(titoloX, fontsize=16, labelpad=8)
    ax.set_ylabel(titoloY, fontsize=16, labelpad=8)

    ax.text(
        0.5, 0.95, titoloPrincipale,
        transform=ax.transAxes,
        fontsize=13,
        verticalalignment='top',
        horizontalalignment='center'
    )

    # LIMITI DINAMICI
    ymin, ymax = np.min(datiY), np.max(datiY)
    yrange = ymax - ymin

    if yrange == 0:
        yrange = max(abs(ymin), 1.0)

    xrange = np.max(datiX) - np.min(datiX)

    if xrange == 0:
        xrange = max(abs(np.min(datiX)), 1.0)

    ax.set_ylim(
        ymin - 0.05 * yrange,
        ymax + 0.35 * yrange
    )

    ax.set_xlim(
        np.min(datiX) - 0.02 * xrange,
        np.max(datiX) + 0.02 * xrange
    )

    # LEGENDA
    ax.legend(
        frameon=False,
        fontsize=11,
        loc='upper center',
        bbox_to_anchor=(0.7, 0.88)
    )

    # TICK
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=7))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=7))

    ax.tick_params(
        axis='both',
        which='major',
        labelsize=12,
        direction='in',
        top=False,
        right=False
    )

    # FONT DEI TICK
    fig.canvas.draw()

    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily('serif')
        label.set_fontname('STIXGeneral')

    # SALVATAGGIO
    plt.tight_layout()

    plt.savefig(
        f'{nome_output}.jpg',
        format='jpeg',
        dpi=300
    )

    plt.close(fig)

def plot1error(datiX, datiY, titoloPrincipale, titoloX, titoloY, titoloLegenda, nome_output, erroriY1):

    # FONT
    times_font = FontProperties(family='Times New Roman', style='normal')

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    plt.rcParams['mathtext.fontset'] = 'stix'

    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)

    # CONTROLLO BARRE DI ERRORE
    if erroriY1 is not None:
        erroriY1 = np.asarray(erroriY1, dtype=float)

        if erroriY1.shape != np.asarray(datiY).shape:
            raise ValueError("erroriY1 deve avere la stessa lunghezza dei dati!")

        if not np.all(np.isfinite(erroriY1)) or np.any(erroriY1 < 0):
            raise ValueError("erroriY1 deve contenere valori finiti e non negativi!")

    # SERIE
    ax.errorbar(
        datiX, datiY,
        yerr=erroriY1,
        color="#B22222",
        alpha=0.8,
        linewidth=0.8,
        elinewidth=0.8,
        capsize=2,
        label=titoloLegenda
    )

    # TITOLI
    ax.set_xlabel(titoloX, fontsize=16, labelpad=8)
    ax.set_ylabel(titoloY, fontsize=16, labelpad=8)

    ax.text(
        0.5, 0.95, titoloPrincipale,
        transform=ax.transAxes,
        fontsize=13,
        verticalalignment='top',
        horizontalalignment='center'
    )

    # LIMITI DINAMICI
    all_y = np.asarray(datiY)

    ymin, ymax = np.min(all_y), np.max(all_y)
    yrange = ymax - ymin

    ax.set_ylim(
        ymin - 0.05 * yrange,
        ymax + 0.35 * yrange
    )

    ax.set_xlim(
        np.min(datiX) - 0.02 * (np.max(datiX) - np.min(datiX)),
        np.max(datiX) + 0.02 * (np.max(datiX) - np.min(datiX))
    )

    # LEGENDA
    ax.legend(
        frameon=False,
        fontsize=11,
        loc='upper center',
        bbox_to_anchor=(0.7, 0.88)
    )

    # TICK
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=7))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=7))

    ax.tick_params(
        axis='both',
        which='major',
        labelsize=12,
        direction='in',
        top=False,
        right=False
    )

    fig.canvas.draw()

    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily('serif')
        label.set_fontname('STIXGeneral')

    # SALVATAGGIO
    plt.tight_layout()

    plt.savefig(
        f'{nome_output}.jpg',
        format='jpeg',
        dpi=300
    )

    plt.close(fig)

def plot2(datiX, datiY1, datiY2, titoloPrincipale, titoloX, titoloY, titoloLegenda1, titoloLegenda2, nome_output):
    # FONT
    # Definizione esplicita delle proprietà del font Times New Roman
    times_font = FontProperties(family='Times New Roman', style='normal')
    times_dict = {'fontname': 'Times New Roman'}
    # Configurazione globale di backup
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    plt.rcParams['mathtext.fontset'] = 'stix'
    # Mantiene lo stile Times anche per formule matematiche

    # print("Y1 min:", np.min(datiY1))
    # print("Y1 max:", np.max(datiY1))
    # #print("Y1 primi valori:", datiY1[:10])
    # print("Y2 min:", np.min(datiY2))
    # print("Y2 max:", np.max(datiY2))

    # Creazione della figura fig con dimensioni (width, height), ax sono gli assi
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)

    # SCATTERPLOT
    # Grafico a dispersione con punti adattati allo stile dell'istogramma. s è un parametro di size
    ax.plot(datiX, datiY1, color="#B22222", alpha=0.8, linewidth=0.8, label=titoloLegenda1)
    #ax.scatter(datiX, datiY1, color="#B22222", alpha=0.8, edgecolors="#B22222", linewidths=0.0, s=3, label=titoloLegenda1)

    # SCATTERPLOT 2 (Seconda serie di dati aggiunta, es. Energia Potenziale)
    ax.plot(datiX, datiY2, color="#00416D", alpha=0.8, linewidth=0.8, label=titoloLegenda2)
    #ax.scatter(datiX, datiY2, color="#00416D", alpha=0.8, edgecolors="#00416D", linewidths=0.0, s=3, label=titoloLegenda2)

    # TITOLI
    # Etichette degli assi e titolo interno
    ax.set_xlabel(titoloX, fontsize=16, labelpad=8)
    ax.set_ylabel(titoloY, fontsize=16, labelpad=8)
    # Posizione del titolo (centrato in alto)
    ax.text(0.5, 0.95, titoloPrincipale, 
            transform=ax.transAxes, fontsize=13,
            verticalalignment='top', horizontalalignment='center')
    # Aumenta il limite Y massimo del 25% per creare spazio bianco in alto ( *1.25)
    # interval_max = max(ax.get_ylim()[1], ax.get_xlim()[1])
    # interval_min = min(ax.get_ylim()[0], ax.get_xlim()[0])
    # ax.set_ylim(interval_min, interval_max * 1.25)
    # ax.set_xlim(interval_min, interval_max * 1.25)
    # #stessa scala
    # ax.set_aspect('equal', adjustable='box') 

    #AGGIUNTA DINAMICA
    all_y = np.concatenate([datiY1, datiY2])
    ymin, ymax = np.min(all_y), np.max(all_y)
    yrange = ymax - ymin
    # Crea dinamicamente uno spazio bianco extra in alto (~35%) per titolo e legenda
    ax.set_ylim(ymin - 0.05 * yrange, ymax + 0.35 * yrange)
    ax.set_xlim(np.min(datiX) - 0.02 * (np.max(datiX) - np.min(datiX)), 
                np.max(datiX) + 0.02 * (np.max(datiX) - np.min(datiX)))

    # LEGENDA
    # Impostazione della legenda (senza bordo/frame e centrata sotto il titolo)
    #ax.legend(frameon=False, fontsize=11, loc='upper center', bbox_to_anchor=(0.5, 0.88))
    ax.legend(frameon=False, fontsize=11, loc='upper center', bbox_to_anchor=(0.7, 0.88))

    # TICK
    # Gestione dei tick (max 6 punti per asse, tacche rivolte all'interno)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=7))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=7))
    # RIMOZIONE tick in alto e a destra (top=False, right=False)
    ax.tick_params(axis='both', which='major', labelsize=12, direction='in', top=False, right=False)
    # Forzatura del font sui numeri degli assi (tick labels)
    fig.canvas.draw()  # Genera i tick prima di modificarne le proprietà
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily('serif')
        label.set_fontname('STIXGeneral')

    # SALVATAGGIO
    # Layout e salvataggio
    plt.tight_layout()
    # Salvataggio in formato JPEG e risoluzione
    plt.savefig(f'{nome_output}.jpg', format='jpeg', dpi=300)
    #plt.show()
    plt.close(fig)

def plot2error(datiX, datiY1, datiY2,
         titoloPrincipale, titoloX, titoloY,
         titoloLegenda1, titoloLegenda2,
         nome_output,
         erroriY1=None, erroriY2=None):

    # FONT
    times_font = FontProperties(family='Times New Roman', style='normal')

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    plt.rcParams['mathtext.fontset'] = 'stix'

    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)

    # CONTROLLO BARRE DI ERRORE
    for nome, errore, dati in [
        ("erroriY1", erroriY1, datiY1),
        ("erroriY2", erroriY2, datiY2)
    ]:
        if errore is not None:
            errore = np.asarray(errore, dtype=float)

            if errore.shape != np.asarray(dati).shape:
                raise ValueError(f"{nome} deve avere la stessa lunghezza dei dati!")

            if not np.all(np.isfinite(errore)) or np.any(errore < 0):
                raise ValueError(f"{nome} deve contenere valori finiti e non negativi!")

    # PRIMA SERIE
    ax.errorbar(
        datiX, datiY1,
        yerr=erroriY1,
        color="#B22222",
        alpha=0.8,
        linewidth=0.8,
        elinewidth=0.8,
        capsize=2,
        label=titoloLegenda1
    )

    # SECONDA SERIE
    ax.errorbar(
        datiX, datiY2,
        yerr=erroriY2,
        color="#00416D",
        alpha=0.8,
        linewidth=0.8,
        elinewidth=0.8,
        capsize=2,
        label=titoloLegenda2
    )

    # TITOLI
    ax.set_xlabel(titoloX, fontsize=16, labelpad=8)
    ax.set_ylabel(titoloY, fontsize=16, labelpad=8)

    ax.text(
        0.5, 0.95, titoloPrincipale,
        transform=ax.transAxes,
        fontsize=13,
        verticalalignment='top',
        horizontalalignment='center'
    )

    # LIMITI DINAMICI
    all_y = np.concatenate([datiY1, datiY2])

    ymin, ymax = np.min(all_y), np.max(all_y)
    yrange = ymax - ymin

    ax.set_ylim(
        ymin - 0.05 * yrange,
        ymax + 0.35 * yrange
    )

    ax.set_xlim(
        np.min(datiX) - 0.02 * (np.max(datiX) - np.min(datiX)),
        np.max(datiX) + 0.02 * (np.max(datiX) - np.min(datiX))
    )

    # LEGENDA
    ax.legend(
        frameon=False,
        fontsize=11,
        loc='upper center',
        bbox_to_anchor=(0.7, 0.88)
    )

    # TICK
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=7))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=7))

    ax.tick_params(
        axis='both',
        which='major',
        labelsize=12,
        direction='in',
        top=False,
        right=False
    )

    fig.canvas.draw()

    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily('serif')
        label.set_fontname('STIXGeneral')

    # SALVATAGGIO
    plt.tight_layout()

    plt.savefig(
        f'{nome_output}.jpg',
        format='jpeg',
        dpi=300
    )

    plt.close(fig)

# >> PANNELLI
# Figure con più grafici nello stesso foglio, nello stile di plot1 e plot2:
# font Times, rosso (#B22222) per i dati Monte Carlo, blu (#00416D) per la seconda serie, tick interni, legenda senza bordo.

def _stile_pannello(ax, titolo, titoloX, titoloY, all_y, spazio=0.35, legenda=(0.98, 0.88)):
    # Applica a un singolo pannello lo stile di plot1. Le dimensioni dei testi sono ridotte perché il pannello è più piccolo.
    # spazio: frazione di spazio bianco in alto per titolo e legenda
    # legenda: posizione dell'angolo in alto a destra della legenda, None per non disegnarla

    # TITOLI
    ax.set_xlabel(titoloX, fontsize=13, labelpad=4)
    ax.set_ylabel(titoloY, fontsize=13, labelpad=4)
    ax.text(0.5, 0.95, titolo,
            transform=ax.transAxes, fontsize=12,
            verticalalignment='top', horizontalalignment='center')

    # LIMITI DINAMICI
    # I livelli non estratti sono NaN e vengono ignorati
    ymin, ymax = np.nanmin(all_y), np.nanmax(all_y)
    yrange = ymax - ymin
    if yrange == 0:
        yrange = max(abs(ymin), 1.0)
    ax.set_ylim(ymin - 0.05 * yrange, ymax + spazio * yrange)

    # LEGENDA
    if legenda is not None:
        ax.legend(frameon=False, fontsize=9, loc='upper right', bbox_to_anchor=legenda)

    # TICK
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=7))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
    ax.tick_params(axis='both', which='major', labelsize=10, direction='in', top=False, right=False)

def _font_pannelli():
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    plt.rcParams['mathtext.fontset'] = 'stix'

def _salva_pannelli(fig, titoloPrincipale, nome_output):
    # Titolo generale, font dei tick e salvataggio, in comune a tutte le figure a pannelli
    if titoloPrincipale is not None:
        fig.suptitle(titoloPrincipale, fontsize=14)
    plt.tight_layout()
    fig.canvas.draw()
    for ax in fig.axes:
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontfamily('serif')
            label.set_fontname('STIXGeneral')
    plt.savefig(f'{nome_output}.jpg', format='jpeg', dpi=300)
    plt.close(fig)

def _pannello_livello(ax, centers, psi_n, E_n, xx, psi_ex, n):
    # Una funzione d'onda confrontata con quella esatta. Se il livello non è stato estratto (NaN) resta solo la curva esatta.
    all_y = psi_ex
    if np.isfinite(E_n):
        ax.plot(centers, psi_n, 'o-', color="#B22222", alpha=0.8, linewidth=0.8, markersize=2, label=fr'Monte Carlo, $E={E_n:.4f}$')
        all_y = np.concatenate([psi_n, psi_ex])
    ax.plot(xx, psi_ex, color="#00416D", alpha=0.8, linewidth=0.8, label='Exact')
    _stile_pannello(ax, fr'$n={n}$', r'$x$', fr'$\psi_{{{n}}}(x)$', all_y, spazio=0.55, legenda=(1.0, 1.0))

def plot_equilibration(M_values, E_eq, titoloPrincipale, nome_output):
    # Un pannello per ogni M: energia viriale di un cammino di prova, sweep per sweep
    _font_pannelli()
    fig, axes = plt.subplots(len(M_values), 1, figsize=(10, 8), dpi=300, sharex=True, squeeze=False)
    for ax, M, E in zip(axes[:, 0], M_values, E_eq):
        ax.plot(np.arange(1, len(E)+1), E, color="#B22222", alpha=0.8, linewidth=0.5)
        ax.axhline(0.5, color="#00416D", linestyle='--', linewidth=1)
        _stile_pannello(ax, fr'$M={M}$', '', 'energy', E, legenda=None)
    axes[-1, 0].set_xlabel('Equilibration sweep', fontsize=13)
    _salva_pannelli(fig, titoloPrincipale, nome_output)

def plot_autocorrelations(M_values, rho_M, tau_M, titoloPrincipale, nome_output):
    # Autocorrelazione per tutti i valori di M nella stessa figura.
    # Ogni curva si ferma a 6 tempi di decadimento: oltre c'è solo rumore. L'asse dei lag è logaritmico, quindi parte da k=1.
    _font_pannelli()
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    colori = plt.get_cmap('viridis')(np.linspace(0, 0.9, len(M_values)))
    for M, rho, tau, colore in zip(M_values, rho_M, tau_M, colori):
        lag = np.arange(1, min(len(rho), int(6*tau)+2))
        ax.plot(lag, rho[lag], color=colore, linewidth=1, label=fr'$M={M}$, $\tau_{{int}}={tau:.0f}$')
    ax.axhline(0, color='k', linewidth=0.5)
    _stile_pannello(ax, titoloPrincipale, 'k (sweeps)', r'$\rho(k)$', np.array([0, 1]), legenda=(1.0, 0.9))
    ax.set_xscale('log')
    _salva_pannelli(fig, None, nome_output)

def plot_results(centers, eigval, corrected, errors, eigfunc, xx, psi_ex, titoloPrincipale, nome_output):
    # Funzioni d'onda n=0,...,6 e, nell'ultimo pannello, lo spettro delle energie
    _font_pannelli()
    fig, axes = plt.subplots(4, 2, figsize=(12, 12), dpi=300)
    axes = axes.ravel()
    for n in range(7):
        if n < len(eigval):
            _pannello_livello(axes[n], centers, eigfunc[:, n], eigval[n], xx, psi_ex[n], n)
        else:
            axes[n].axis('off')

    # SPETTRO
    # Le due stime sono leggermente spostate in orizzontale per distinguere le barre di errore
    n = np.arange(len(eigval))
    ax = axes[7]
    ax.hlines(n+0.5, n-0.35, n+0.35, color='k', linewidth=0.8, label='Exact')
    ax.errorbar(n-0.07, eigval, yerr=errors, color="#B22222", fmt='o', markersize=3, elinewidth=0.8, capsize=2, label='Original')
    ax.errorbar(n+0.07, corrected, yerr=errors, color="#00416D", fmt='s', markersize=3, elinewidth=0.8, capsize=2, label='Bias-corrected')
    _stile_pannello(ax, 'Energy spectrum', r'$n$', r'$E_n$', np.concatenate([n+0.5, eigval+errors, corrected+errors]), legenda=None)
    ax.legend(frameon=False, fontsize=9, loc='upper left')
    ax.set_xticks(n)
    _salva_pannelli(fig, titoloPrincipale, nome_output)

def plot_levels(centers, eigval, eigfunc, xx, psi_ex, titoloPrincipale, nome_output, levels=None):
    # Solo funzioni d'onda. Con levels=None si disegnano tutte nel foglio 4x2, altrimenti solo i livelli scelti, affiancati.
    _font_pannelli()
    if levels is None:
        levels = range(len(eigval))
        fig, axes = plt.subplots(4, 2, figsize=(12, 12), dpi=300)
    else:
        fig, axes = plt.subplots(1, len(levels), figsize=(5*len(levels), 4), dpi=300, squeeze=False)
    axes = axes.ravel()
    for ax, n in zip(axes, levels):
        _pannello_livello(ax, centers, eigfunc[:, n], eigval[n], xx, psi_ex[n], n)
    for ax in axes[len(levels):]:
        ax.axis('off')
    _salva_pannelli(fig, titoloPrincipale, nome_output)

def plot_continuum(eps2, energies, corrected, errors, fit, fit_err, slope, fit_jk, fit_err_jk, slope_jk, titoloPrincipale, nome_output):
    # Un pannello per ogni livello eccitato: E_n in funzione di eps^2, con i fit lineari e le intercette in eps=0
    _font_pannelli()
    fig, axes = plt.subplots(3, 2, figsize=(11, 10), dpi=300)
    axes = axes.ravel()
    n_max = energies.shape[1] - 1
    serie = [
        # energie, intercetta, errore, pendenza, colore, simbolo, dimensione, legenda
        (energies, fit, fit_err, slope, "#B22222", 'o', 7, 'Original'),
        (corrected, fit_jk, fit_err_jk, slope_jk, "#00416D", 's', 4, 'Bias-corrected')
    ]
    for n in range(1, n_max+1):
        ax = axes[n-1]
        err = errors[:, n]
        ax.axhline(n+0.5, color='k', linestyle=':', linewidth=1, label='Exact')
        all_y = [n+0.5]
        for E, E0, E0_err, a, colore, simbolo, size, nome in serie:
            y = E[:, n]
            valid = np.isfinite(y) & np.isfinite(err) & (err > 0)
            # i simboli vuoti sono le energie simulate, quelli pieni in eps^2=0 sono le intercette
            ax.errorbar(eps2[valid], y[valid], yerr=err[valid], color=colore, alpha=0.8, fmt=simbolo, markerfacecolor='none',
                        markersize=size, elinewidth=0.8, capsize=2, label=nome)
            all_y += [*(y[valid]-err[valid]), *(y[valid]+err[valid])]
            if np.isfinite(E0[n]):
                xf = np.array([0, eps2[valid].max()])
                ax.plot(xf, E0[n]+a[n]*xf, color=colore, alpha=0.8, linewidth=0.8)
                ax.errorbar(0, E0[n], yerr=E0_err[n], color=colore, alpha=0.8, fmt=simbolo, markersize=4, elinewidth=0.8, capsize=2)
                all_y += [E0[n]-E0_err[n], E0[n]+E0_err[n]]
        _stile_pannello(ax, fr'$n={n}$', r'$\epsilon^2$', fr'$E_{n}$', np.array(all_y), legenda=None)
        if n == 1:
            # in basso a sinistra non ci sono dati, perché le energie decrescono con eps^2
            ax.legend(frameon=False, fontsize=9, loc='lower left')
    for ax in axes[n_max:]:
        ax.axis('off')
    _salva_pannelli(fig, titoloPrincipale, nome_output)

# >> SCATTERPLOT


def scatterPlotV1(datiX, datiY, titoloPrincipale, titoloX, titoloY, titoloLegenda, nome_output):
    # FONT
    # Definizione esplicita delle proprietà del font Times New Roman
    times_font = FontProperties(family='Times New Roman', style='normal')
    times_dict = {'fontname': 'Times New Roman'}
    # Configurazione globale di backup
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    plt.rcParams['mathtext.fontset'] = 'stix'
    # Mantiene lo stile Times anche per formule matematiche

    # Creazione della figura
    fig, ax = plt.subplots(figsize=(5, 6), dpi=300)

    # SCATTERPLOT
    # Grafico a dispersione con punti adattati allo stile dell'istogramma
    ax.scatter(datiX, datiY, color='#8ACDF9', alpha=0.8, edgecolors='#4F819D', linewidths=0.0, s=10, label=titoloLegenda)

    # TITOLI
    # Etichette degli assi e titolo interno
    ax.set_xlabel(titoloX, fontsize=16, labelpad=8)
    ax.set_ylabel(titoloY, fontsize=16, labelpad=8)
    # Posizione del titolo (centrato in alto)
    ax.text(0.5, 0.95, titoloPrincipale, 
            transform=ax.transAxes, fontsize=13,
            verticalalignment='top', horizontalalignment='center')
    # Aumenta il limite Y massimo del 25% per creare spazio bianco in alto ( *1.25)
    interval_max = max(ax.get_ylim()[1], ax.get_xlim()[1])
    interval_min = min(ax.get_ylim()[0], ax.get_xlim()[0])
    ax.set_ylim(interval_min, interval_max * 1.25)
    ax.set_xlim(interval_min, interval_max * 1.25)
    #stessa scala
    ax.set_aspect('equal', adjustable='box')

    # LEGENDA
    # Impostazione della legenda (senza bordo/frame e centrata sotto il titolo)
    ax.legend(frameon=False, fontsize=11, loc='upper center', bbox_to_anchor=(0.5, 0.88))

    # TICK
    # Gestione dei tick (max 6 punti per asse, tacche rivolte all'interno)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
    # RIMOZIONE tick in alto e a destra (top=False, right=False)
    ax.tick_params(axis='both', which='major', labelsize=12, direction='in', top=False, right=False)
    
    # Forzatura del font sui numeri degli assi (tick labels)
    fig.canvas.draw()  # Genera i tick prima di modificarne le proprietà
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily('serif')
        label.set_fontname('STIXGeneral')

    # SALVATAGGIO
    # Layout e salvataggio
    plt.tight_layout()
    # Salvataggio in formato JPEG e risoluzione
    plt.savefig(f'{nome_output}.jpg', format='jpeg', dpi=300)
    #plt.show()
    plt.close(fig)

# ScatterPlotV2 utilizza dei limiti fissi, adatti per fare grafici identici su piu sistemi


def scatterPlotV2(datiX, datiY, titoloPrincipale, titoloX, titoloY,
         titoloLegenda, nome_output, xmin, xmax, ymin, ymax):

    # FONT
    times_font = FontProperties(family='Times New Roman', style='normal')
    times_dict = {'fontname': 'Times New Roman'}

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    plt.rcParams['mathtext.fontset'] = 'stix'

    # CREAZIONE FIGURA
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)

    # GRAFICO
    # ax.plot(
    #     datiX,
    #     datiY,
    #     color="#B22222",
    #     alpha=0.8,
    #     linewidth=0.8,
    #     label=titoloLegenda
    # )
    ax.scatter(datiX, datiY, color='#8ACDF9', alpha=0.8, edgecolors='#4F819D', linewidths=0.0, s=10, label=titoloLegenda)

    # TITOLI
    ax.set_xlabel(titoloX, fontsize=16, labelpad=8)
    ax.set_ylabel(titoloY, fontsize=16, labelpad=8)

    ax.text(
        0.5, 0.95, titoloPrincipale,
        transform=ax.transAxes,
        fontsize=13,
        verticalalignment='top',
        horizontalalignment='center'
    )

    # LIMITI FISSI
    #ymin, ymax = np.min(datiY), np.max(datiY)
    yrange = ymax - ymin
    # if yrange == 0:
    #     yrange = max(abs(ymin), 1.0)

    xrange = xmax - xmin
    # if xrange == 0:
    #     xrange = max(abs(np.min(datiX)), 1.0)

    ax.set_ylim(
        ymin - 0.05 * yrange,
        ymax + 0.35 * yrange
    )
    ax.set_xlim(
        xmin - 0.02 * xrange,
        xmax + 0.02 * xrange
    )

    # LEGENDA
    ax.legend(
        frameon=False,
        fontsize=11,
        loc='upper center',
        bbox_to_anchor=(0.7, 0.88)
    )

    # TICK
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=7))
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=7))

    ax.tick_params(
        axis='both',
        which='major',
        labelsize=12,
        direction='in',
        top=False,
        right=False
    )

    # FONT DEI TICK
    fig.canvas.draw()

    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily('serif')
        label.set_fontname('STIXGeneral')

    # SALVATAGGIO
    plt.tight_layout()

    plt.savefig(
        f'{nome_output}.jpg',
        format='jpeg',
        dpi=300
    )

    plt.close(fig)

def scatterPlotV3(
    datiX,
    datiY,
    titoloPrincipale,
    titoloX,
    titoloY,
    titoloLegenda,
    nome_output
):
    # 1. PREPARAZIONE DEI DATI
    datiX = np.asarray(datiX, dtype=float).flatten()
    datiY = np.asarray(datiY, dtype=float).flatten()
    if len(datiX) != len(datiY):
        raise ValueError(
            "I vettori datiX e datiY devono avere la stessa lunghezza."
        )
    # Eliminiamo eventuali coppie contenenti NaN o infiniti
    maschera = np.isfinite(datiX) & np.isfinite(datiY)
    datiX = datiX[maschera]
    datiY = datiY[maschera]
    if len(datiX) == 0:
        raise ValueError(
            "Nessuna coppia di dati valida da rappresentare."
        )
    # 2. CONFIGURAZIONE FONT
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = [
        'Times New Roman',
        'DejaVu Serif'
    ]
    plt.rcParams['mathtext.fontset'] = 'stix'
    # 3. CREAZIONE FIGURA
    fig = plt.figure(figsize=(8, 8), dpi=300)
    # Creazione esplicita della box quadrata.
    # Lasciamo spazio sopra per titolo e legenda.
    ax = fig.add_axes([
        0.17,   # margine sinistro
        0.14,   # margine inferiore
        0.70,   # larghezza
        0.70    # altezza
    ])
    # 4. SCATTERPLOT
    scatter = ax.scatter(
        datiX,
        datiY,
        color='#8ACDF9',
        alpha=0.8,
        edgecolors='#4F819D',
        linewidths=0.2,
        s=14,
        label=titoloLegenda
    )
    # 5. LIMITI DEGLI ASSI: IDENTICI PER X E Y
    # Consideriamo contemporaneamente tutti i valori X e Y
    valore_min = min(
        np.min(datiX),
        np.min(datiY)
    )
    valore_max = max(
        np.max(datiX),
        np.max(datiY)
    )
    intervallo = valore_max - valore_min
    # Margine del 5% rispetto all'intervallo complessivo
    if intervallo > 0:
        margine = 0.05 * intervallo
    else:
        margine = max(abs(valore_min) * 0.05, 1.0)
    limite_min = valore_min - margine
    limite_max = valore_max + margine
    # Impostiamo rigorosamente gli stessi limiti
    ax.set_xlim(limite_min, limite_max)
    ax.set_ylim(limite_min, limite_max)
    # Box quadrata e proporzioni identiche
    ax.set_aspect('equal', adjustable='box')
    # 6. ETICHETTE DEGLI ASSI
    ax.set_xlabel(
        titoloX,
        fontsize=16,
        labelpad=12
    )
    ax.set_ylabel(
        titoloY,
        fontsize=16,
        labelpad=12
    )
    # 7. TITOLO PRINCIPALE
    fig.suptitle(
        titoloPrincipale,
        fontsize=14,
        fontname='Times New Roman',
        y=0.975,
        horizontalalignment='center'
    )
    # 8. LEGENDA
    fig.legend(
        handles=[scatter],
        labels=[titoloLegenda],
        loc='upper center',
        bbox_to_anchor=(0.52, 0.925),
        frameon=False,
        fontsize=12,
        markerscale=1.3
    )
    # 9. TICKS
    ax.xaxis.set_major_locator(
        ticker.MaxNLocator(nbins=6)
    )
    ax.yaxis.set_major_locator(
        ticker.MaxNLocator(nbins=6)
    )
    ax.tick_params(
        axis='both',
        which='major',
        labelsize=12,
        direction='in',
        length=5,
        width=1,
        top=False,
        right=False
    )
    # Evitiamo notazioni scientifiche con offset automatici
    ax.ticklabel_format(
        axis='both',
        style='plain',
        useOffset=False
    )
    # Font dei numeri sugli assi
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontname('STIXGeneral')
    # 10. BORDI DELLA BOX
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
    # 11. SALVATAGGIO
    # Creiamo automaticamente la directory se non esiste
    directory = os.path.dirname(nome_output)
    if directory:
        os.makedirs(directory, exist_ok=True)
    # Evitiamo di duplicare l'estensione
    nome_base = os.path.splitext(nome_output)[0]
    percorso_finale = nome_base + '.jpg'
    fig.savefig(
        percorso_finale,
        format='jpeg',
        dpi=300,
        bbox_inches='tight',
        pad_inches=0.15
    )
    plt.close(fig)
    print(
        f"Scatterplot salvato correttamente: {percorso_finale}"
    )
    
# >> MAPS

#https://matplotlib.org/stable/users/explain/colors/colormaps.html
def colormap_per_walker(final_lattice, step, color, nome_output):
    # FONT
    # Definizione esplicita delle proprietà del font Times New Roman
    times_font = FontProperties(family='Times New Roman', style='normal')
    # Configurazione globale di backup
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    plt.rcParams['mathtext.fontset'] = 'stix'
    # Mantiene lo stile Times anche per formule matematiche

    #plt.register_cmap(name='viridis', cmap=cmaps.viridis)
    #plt.set_cmap(cmaps.viridis)

    #img=mpimg.imread('stinkbug.png')
    #lum_img = np.flipud(img[:,:,0])
    #imgplot = plt.pcolormesh(lum_img)

    # Generazione dello snapshot
    #Alternativamente posso decidere io i colori per l'oggetto cmap
    n_particles = int(np.max(final_lattice))
    base_cmap = plt.get_cmap(color, max(n_particles, 1))
    colors = ['white'] + [base_cmap(i) for i in range(max(n_particles, 1))]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, max(n_particles, 1)+1.5, 1), cmap.N)
    fig, ax = plt.subplots(figsize=(5, 5), dpi=300) #figure and axes
    im = ax.imshow(final_lattice, cmap=cmap, norm=norm, interpolation='nearest', origin='lower')
    ax.set_title(f"DLA cluster after {step} particles", fontsize=12)

    # LEGENDA
    ticks = np.unique(np.linspace(0, n_particles, min(6, n_particles+1), dtype=int))
    cbar = fig.colorbar(im, ax=ax, ticks=ticks)
    cbar.set_label("Aggregation order (0 = empty site)", fontsize=10)

    # SALVATAGGIO
    plt.tight_layout()
    plt.savefig(f"{nome_output}.jpg", format='jpeg', dpi=300, bbox_inches='tight')
    #plt.show()
    plt.close(fig)

def colormap_per_walker_toVideo(final_lattice, step, color, nome_output):
    # FONT
    # Definizione esplicita delle proprietà del font Times New Roman
    times_font = FontProperties(family='Times New Roman', style='normal')
    # Configurazione globale di backup
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    plt.rcParams['mathtext.fontset'] = 'stix'
    # Mantiene lo stile Times anche per formule matematiche

    #plt.register_cmap(name='viridis', cmap=cmaps.viridis)
    #plt.set_cmap(cmaps.viridis)

    #img=mpimg.imread('stinkbug.png')
    #lum_img = np.flipud(img[:,:,0])
    #imgplot = plt.pcolormesh(lum_img)

    # Generazione dello snapshot
    #Alternativamente posso decidere io i colori per l'oggetto cmap
    n_particles = int(np.max(final_lattice))
    base_cmap = plt.get_cmap(color, max(n_particles, 1))
    colors = ['white'] + [base_cmap(i) for i in range(max(n_particles, 1))]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, max(n_particles, 1)+1.5, 1), cmap.N)
    fig, ax = plt.subplots(figsize=(5, 5), dpi=300) #figure and axes
    im = ax.imshow(final_lattice, cmap=cmap, norm=norm, interpolation='nearest', origin='lower')
    ax.set_title(f"DLA cluster after {step} particles", fontsize=12)

    # LEGENDA
    ticks = np.unique(np.linspace(0, n_particles, min(6, n_particles+1), dtype=int))
    cbar = fig.colorbar(im, ax=ax, ticks=ticks)
    cbar.set_label("Aggregation order (0 = empty site)", fontsize=10)

    # SALVATAGGIO
    # plt.tight_layout()
    # plt.savefig(f"{nome_output}.jpg", format='jpeg', dpi=300, bbox_inches='tight')
    # #plt.show()
    # plt.close(fig)

    plt.tight_layout()

    # Render in memory instead of saving a file locally
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
    buf.seek(0)
    img_array = np.array(Image.open(buf).convert("RGB"))
    buf.close()
    plt.close(fig)

    return img_array

def colormap_walkers_toVideo(walker_trajectories, mcstep, xmax, nmcs, color, dx):
    trajectories = np.asarray(walker_trajectories, dtype=np.float32)

    if trajectories.ndim != 2:
        raise ValueError("walker_trajectories deve essere bidimensionale.")
    n_recorded, M = trajectories.shape
    if M < 1:
        raise ValueError("Deve esserci almeno un walker.")
    if nmcs < 1 or xmax < 0 or dx <= 0:
        raise ValueError("nmcs, xmax e dx devono essere validi.")
    if not (0 <= mcstep <= nmcs):
        raise ValueError("mcstep deve essere compreso tra 0 e nmcs.")
    nsteps = min(n_recorded, mcstep + 1, nmcs)
    if nsteps == 0:
        raise ValueError("Nessuna traiettoria disponibile.")
    data = trajectories[:nsteps, :]
    if np.isinf(data).any():
        raise ValueError("Le traiettorie non possono contenere valori infiniti.")
    x_values_all = data[np.isfinite(data)]
    if x_values_all.size > 0:
        xmin_plot = dx * np.floor(min(-xmax, np.min(x_values_all)) / dx)
        xmax_plot = dx * np.ceil(max(xmax, np.max(x_values_all)) / dx)
    else:
        xmin_plot = -xmax
        xmax_plot = xmax
    nx = int(round((xmax_plot - xmin_plot) / dx)) + 1
    xmax_grid = xmin_plot + (nx - 1) * dx
    dtype = np.uint8 if M <= 255 else np.uint16
    occupancy = np.zeros((nsteps, nx), dtype=dtype)
    for walker in range(M):
        x_positions = data[:, walker]
        valid = np.isfinite(x_positions)
        x_values = x_positions[valid]
        t_values = np.arange(nsteps)[valid]
        x_indices = np.rint((x_values - xmin_plot) / dx).astype(int)
        x_indices = np.clip(x_indices, 0, nx - 1)
        np.add.at(occupancy, (t_values, x_indices), 1)
    base_cmap = plt.get_cmap(color, M)
    cmap = ListedColormap([base_cmap(i) for i in range(M)])
    occupancy_masked = np.ma.masked_equal(occupancy, 0)
    cmap.set_bad("white")
    norm = BoundaryNorm(np.arange(0.5, M + 1.5, 1), cmap.N)
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    plt.rcParams["mathtext.fontset"] = "stix"

    fig, ax = plt.subplots(figsize=(5, 5), dpi=300)

    im = ax.imshow(occupancy_masked, cmap=cmap, norm=norm, interpolation="nearest", origin="upper", aspect="auto", extent=(xmin_plot-dx/2, xmax_grid+dx/2, nsteps-0.5, -0.5))
    ax.set_xlabel("x", fontsize=10)
    ax.set_ylabel("Monte Carlo step", fontsize=10)
    ax.set_title(f"Trajectories of {M} walkers (MC step = {mcstep})", fontsize=10)
    ax.set_xlim(xmin_plot-dx/2, xmax_grid+dx/2)
    ax.set_ylim(nmcs-0.5, -0.5)
    ax.set_xticks(np.linspace(xmin_plot, xmax_grid, min(8, nx)))
    ax.set_yticks(np.unique(np.linspace(0, nmcs-1, min(8, nmcs), dtype=int)))
    ticks = np.unique(np.linspace(1, M, min(6, M), dtype=int))
    cbar = fig.colorbar(im, ax=ax, ticks=ticks, boundaries=np.arange(0.5, M+1.5, 1))
    cbar.set_label("Number of overlapping walkers", fontsize=9)
    plt.tight_layout()
    fig.canvas.draw()
    img_array = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return img_array

def snapshot(final_lattice, T, step, color, nome_output):
    # FONT
    # Definizione esplicita delle proprietà del font Times New Roman
    times_font = FontProperties(family='Times New Roman', style='normal')
    # Configurazione globale di backup
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    plt.rcParams['mathtext.fontset'] = 'stix'
    # Mantiene lo stile Times anche per formule matematiche


    #plt.register_cmap(name='viridis', cmap=cmaps.viridis)
    #plt.set_cmap(cmaps.viridis)

    #img=mpimg.imread('stinkbug.png')
    #lum_img = np.flipud(img[:,:,0])
    #imgplot = plt.pcolormesh(lum_img)

    # Generazione dello snapshot
    #Alternativamente posso decidere io i colori per l'oggetto cmap
    #cmap = ListedColormap(['#00416D', '#B22222']) 
    fig, ax = plt.subplots(figsize=(5, 5), dpi=300) #figure and axes
    ax.imshow(final_lattice, cmap=color,
                interpolation='nearest')
    ax.set_title(f"Spin configuration for $T = {T:.2f}$",
                fontsize=12)

    # LEGENDA
    cmap = plt.get_cmap(color)
    legenda = [
        Patch(facecolor=cmap(1.0), label=r"$s_i = +1$"),
        Patch(facecolor=cmap(0.0), label=r"$s_i = -1$")
    ]
    ax.legend(handles=legenda,
            loc='upper center',
            bbox_to_anchor=(0.5, -0.08),
            ncol=2,
            frameon=False,
            fontsize=12)
    
    # SALVATAGGIO
    plt.tight_layout()
    plt.savefig(f"{nome_output}.jpg",
                format='jpeg', dpi=300, bbox_inches='tight')
    #plt.show()
    plt.close(fig)

def snapshot_berlin(final_lattice, T, step, nome_output):
    # FONT
    # Definizione esplicita delle proprietà del font Times New Roman
    times_font = FontProperties(family='Times New Roman', style='normal')
    # Configurazione globale di backup
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    plt.rcParams['mathtext.fontset'] = 'stix'
    # Mantiene lo stile Times anche per formule matematiche


    #plt.register_cmap(name='viridis', cmap=cmaps.viridis)
    #plt.set_cmap(cmaps.viridis)

    #img=mpimg.imread('stinkbug.png')
    #lum_img = np.flipud(img[:,:,0])
    #imgplot = plt.pcolormesh(lum_img)

    # Generazione dello snapshot
    #Alternativamente posso decidere io i colori per l'oggetto cmap
    #cmap = ListedColormap(['#00416D', '#B22222']) 
    fig, ax = plt.subplots(figsize=(5, 5), dpi=300) #figure and axes
    ax.imshow(final_lattice, cmap='berlin',
                interpolation='nearest')
    ax.set_title(f"Spin configuration for $T = {T:.2f}$",
                fontsize=12)

    # LEGENDA
    cmap = plt.get_cmap('berlin')
    legenda = [
        Patch(facecolor=cmap(1.0), label=r"$s_i = +1$"),
        Patch(facecolor=cmap(0.0), label=r"$s_i = -1$")
    ]
    ax.legend(handles=legenda,
            loc='upper center',
            bbox_to_anchor=(0.5, -0.08),
            ncol=2,
            frameon=False,
            fontsize=12)
    
    # SALVATAGGIO
    plt.tight_layout()
    plt.savefig(f"{nome_output}.jpg",
                format='jpeg', dpi=300, bbox_inches='tight')
    #plt.show()
    plt.close(fig)
#snapshot in viridis
def snapshot_viridis(final_lattice, T, step, nome_output):
    # FONT
    # Definizione esplicita delle proprietà del font Times New Roman
    times_font = FontProperties(family='Times New Roman', style='normal')
    # Configurazione globale di backup
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    plt.rcParams['mathtext.fontset'] = 'stix'
    # Mantiene lo stile Times anche per formule matematiche


    #plt.register_cmap(name='viridis', cmap=cmaps.viridis)
    #plt.set_cmap(cmaps.viridis)

    #img=mpimg.imread('stinkbug.png')
    #lum_img = np.flipud(img[:,:,0])
    #imgplot = plt.pcolormesh(lum_img)

    # Generazione dello snapshot
    #Alternativamente posso decidere io i colori per l'oggetto cmap
    #cmap = ListedColormap(['#00416D', '#B22222']) 
    fig, ax = plt.subplots(figsize=(5, 5), dpi=300) #figure and axes
    ax.imshow(final_lattice, cmap='viridis',
                interpolation='nearest')
    ax.set_title(f"Spin configuration for $T = {T:.2f}$",
                fontsize=12)

    # LEGENDA
    cmap = plt.get_cmap('viridis')
    legenda = [
        Patch(facecolor=cmap(1.0), label=r"$s_i = +1$"),
        Patch(facecolor=cmap(0.0), label=r"$s_i = -1$")
    ]
    ax.legend(handles=legenda,
            loc='upper center',
            bbox_to_anchor=(0.5, -0.08),
            ncol=2,
            frameon=False,
            fontsize=12)
    
    # SALVATAGGIO
    plt.tight_layout()
    plt.savefig(f"{nome_output}.jpg",
                format='jpeg', dpi=300, bbox_inches='tight')
    #plt.show()
    plt.close(fig)

def crea_video_da_immagini(lista_immagini, fps, video_output):
    if not lista_immagini:
        print("La lista delle immagini è vuota!")
        return

    # Leggi la prima immagine per ricavare larghezza e altezza (risoluzione)
    frame_esempio = cv2.imread(lista_immagini[0])
    if frame_esempio is None:
        print(f"Errore nella lettura del file: {lista_immagini[0]}")
        res = None
        return
        
    altezza, larghezza, canali = frame_esempio.shape

    # Imposta il codec video per il formato .mp4 ('mp4v' è ampiamente compatibile)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    
    # Inizializza l'oggetto VideoWriter
    video_writer = cv2.VideoWriter(video_output, fourcc, fps, (larghezza, altezza))

    print(f"Sto generando il video ({video_output})...")
    
    for nome_file in lista_immagini:
        frame = cv2.imread(nome_file)
        if frame is not None:
            video_writer.write(frame)  # Scrive il frame nel video
        else:
            print(f"Attenzione: impossibile leggere {nome_file}, saltato.")

    # Rilascia e chiude il file video
    video_writer.release()
    print("Video completato e salvato con successo!")

    # Facoltativo: elimina i file JPG temporanei dopo aver fatto il video
    for nome_file in lista_immagini:
        if os.path.exists(nome_file):
            os.remove(nome_file)

def crea_video_da_array(lista_array, fps, video_output):
    if not lista_array:
        print("La lista delle immagini è vuota!")
        return

    # Ricava altezza e larghezza dal primo array (shape: H, W, C)
    altezza, larghezza, _ = lista_array[0].shape

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(video_output, fourcc, fps, (larghezza, altezza))

    print(f"Sto generando il video ({video_output})...")

    for frame_rgb in lista_array:
        # Assicura che ogni frame abbia esattamente le stesse dimensioni del primo
        if (frame_rgb.shape[1], frame_rgb.shape[0]) != (larghezza, altezza):
            frame_rgb = cv2.resize(frame_rgb, (larghezza, altezza))

        # Converte da RGB a BGR per OpenCV
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        video_writer.write(frame_bgr)

    video_writer.release()
    print("Video completato e salvato con successo!")


def crea_video_da_array_2(lista_array, fps, video_output):

    frames = iter(lista_array)

    try:
        first_frame = np.asarray(next(frames))
    except StopIteration:
        raise ValueError("La lista delle immagini è vuota!")

    altezza, larghezza, _ = first_frame.shape

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(
        video_output,
        fourcc,
        fps,
        (larghezza, altezza)
    )

    if not video_writer.isOpened():
        raise RuntimeError("Impossibile creare il file video.")

    def write_frame(frame_rgb):

        frame_rgb = np.asarray(frame_rgb)

        if (frame_rgb.shape[1], frame_rgb.shape[0]) != (larghezza, altezza):
            frame_rgb = cv2.resize(
                frame_rgb,
                (larghezza, altezza)
            )

        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        video_writer.write(frame_bgr)

    print(f"Sto generando il video ({video_output})...")

    try:
        write_frame(first_frame)

        for frame_rgb in frames:
            write_frame(frame_rgb)

    finally:
        video_writer.release()

    print("Video completato e salvato con successo!")

# def video_from_path(sampled_path, color):
def video_from_path(
    xmax,
    sampled_path,
    color,
    dx=0.1,
    fps=10,
    video_output="walkers_video.mp4"
):

    sampled_path = np.asarray(sampled_path, dtype=np.float32)

    # Check input dimensions
    if sampled_path.ndim != 2:
        raise ValueError("sampled_path must be a 2D array.")

    nsteps, M = sampled_path.shape

    if nsteps == 0 or M == 0:
        raise ValueError("sampled_path cannot be empty.")

    if np.isinf(sampled_path).any():
        raise ValueError("The trajectories cannot contain infinite values.")

    if xmax < 0 or dx <= 0 or fps <= 0:
        raise ValueError("xmax, dx and fps must be valid.")

    # Keep the horizontal axis fixed throughout the video.
    # This prevents the plot from zooming as walkers move.
    finite_positions = sampled_path[np.isfinite(sampled_path)]

    if finite_positions.size > 0:
        xmax_video = max(
            xmax,
            np.max(np.abs(finite_positions))
        )
    else:
        xmax_video = xmax

    # Generate one frame for each Monte Carlo step
    frames = (
        colormap_walkers_toVideo(
            walker_trajectories=sampled_path,
            mcstep=mcstep,
            xmax=xmax_video,
            nmcs=nsteps,
            color=color,
            dx=dx
        )
        for mcstep in range(nsteps)
    )

    # Assemble the frames into a video
    crea_video_da_array_2(
        lista_array=frames,
        fps=fps,
        video_output=video_output
    )

    return video_output

# >> ANALYSIS


#@njit
def calc_error_bar(data, axis):
    data = np.asarray(data, dtype=np.float64)
    n = data.shape[axis]
    if n < 2:
        raise ValueError("Servono almeno due misurazioni!")
    sigma = np.std(data, axis=axis, ddof=1)
    error = sigma / np.sqrt(n)

    # This function takes an array of the type array.shape = (n1, n2) 
    # and basing on the axis parameter, it calculates the error bar along 
    # that axis (eg axis=0), returning an error vector of length n2. 
    # It should be called like calc_error_bar(data, axis=0)

    # Numba supports np.std(), but its implementation does not support axis in this context

    return error

#@timeit
@njit
def _calc_autocorrelation_numba(E, max_lag):
    delta_E = E - np.mean(E)
    normalize = np.sum(delta_E**2)
    # Calcolo dell'autocorrelazione
    rho = np.empty(max_lag, dtype=np.float64)
    step_totali = len(E)
    for k in range(max_lag):
        if k < step_totali:
            somma = np.dot(delta_E[:step_totali-k], delta_E[k:])
            rho[k] = somma / normalize
        else:
            rho[k] = 0.0
    return rho

@timeit
def _calc_autocorrelation_fft(E, max_lag):

    E = np.asarray(E, dtype=np.float64)

    N = len(E)

    # Sottrazione della media
    delta_E = E - np.mean(E)

    # Normalizzazione identica alla tua formula
    normalize = np.sum(delta_E**2)

    # Output
    rho = np.zeros(max_lag, dtype=np.float64)

    # Numero di lag effettivamente calcolabili
    n_lags = min(max_lag, N)

    if n_lags == 0:
        return rho

    # Zero-padding: lunghezza FFT >= 2*N - 1
    n_fft = 1 << (2 * N - 2).bit_length()

    # FFT
    fft_E = np.fft.rfft(delta_E, n=n_fft)

    # Spettro di potenza
    power_spectrum = fft_E * np.conjugate(fft_E)

    # Trasformata inversa
    autocorr = np.fft.irfft(power_spectrum, n=n_fft)

    # Normalizzazione
    rho[:n_lags] = autocorr[:n_lags] / normalize

    return rho

#@njit
@timeit
def calc_autocorrelation(E_history, max_lag):
    E = np.asarray(E_history, dtype=float)
    step_totali = len(E)

    # Controlli
    if step_totali != max_lag + 1:
        print(f"-calc_autocorrelation, attenzione step_totali={step_totali} != max_lag={max_lag+1} (max_lag + 1)")
    if step_totali < 2:
        raise ValueError("-calc_autocorrelation, servono almeno due valori di energia!")
    if np.var(E) == 0:
        raise ValueError("-calc_autocorrelation, la varianza dell'energia è nulla!")
    
    # Calcolo dell'autocorrelazione
    rho = _calc_autocorrelation_fft(E, max_lag)
    lag = np.arange(max_lag)

    print(f"-calc_autocorrelation, len(rho)={len(rho)}, len(lag)={len(lag)}")

    return rho


@timeit
def fit_funzione(dati, f, p0):
    # Estrazione dei dati
    dati_arr = np.asarray(dati, dtype=float)
    x = dati_arr[:, 0]
    y = dati_arr[:, 1]

    # Modello con A fissato a 1: 1 * f(x, B) + C -> togliere A
    def modello(x, A, B, C):
        return A*f(x, B) + C
    # Fit (ora ottimizza solo B e C)
    parametri, covarianza = curve_fit(
        modello,
        x,
        y,
        p0=p0,
        maxfev=20000
    )
    return parametri

@njit
def f_esponenziale(x, B):
    return np.exp(-B*x)
