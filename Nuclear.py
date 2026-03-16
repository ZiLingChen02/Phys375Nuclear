"""
Our independent variables are lambda_pp, lambda_CNO, n_PP, n_CNO, in which the two n are the power of T

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%IF YOU JUST WANT TO PLOT %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% CTRL - F generate_sequence %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% VARIABLES CAN BE CHANGED THERE %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

Known issue: 
- insanely slow, need optimization 
- plotting ugly, will update 
- not user friendly, will update

2026/03/15 Zi

"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
#%%%%%%%%%%%%%%%%%%%   CONSTANTS(ALL IN SI UNIT)   %%%%%%%%%%%%%%%%%%%%%%
#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

#GENERAL CONSTANTS
G = 6.67430e-11 #gravitational constant
k_B = 1.380649e-23 #boltzmann constant
m_p = 1.6726219e-27 #mass of proton
m_e = 9.1093837e-31 #mass of electron
hbar = 1.0545718e-34 #planck constant
sigma = 5.670374419e-8 #stefan-boltzmann constant
c = 2.99792458e8 #speed of light
a_rad = 4.0 * sigma / c #radiation constant

#STATISTICS OF THE SUN
M_sun = 1.98847e30 
R_sun = 6.957e8
L_sun = 3.828e26

# ELEMENTAL COMPOSITION OF STAR
X = 0.70 #hydrogen fraction
Y = 0.28 #helium fraction
Z = 0.02 #'metal' fraction
gamma = 5.0 / 3.0 #adiabatic index
mu = 1.0 / (2.0 * X + 0.75 * Y + 0.5 * Z) #mean molecular weight

# FLOOR VALUES
###these are here for the code, if they drop below certain value, they gets capped to this value 
###because or else we'll get divisible by zero errors 
RHO_FLOOR = 1e-12
T_FLOOR = 10.0

def sanitize(rho, T):
    """
    This function makes sure that our value doesnt go below our floor 
    """
    return max(float(rho), RHO_FLOOR), max(float(T), T_FLOOR)

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
#%%%%%%%%%%%%%%%%%%%########   EQUATIONS   %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
def pressure_total(rho, T):
    """
    The total pressure within a star 
    """
    rho, T = sanitize(rho, T)

    P_gas = rho * k_B * T / (mu * m_p)
    P_rad = a_rad * T**4 / 3.0
    P_deg = ((3.0 * np.pi**2) ** (2.0 / 3.0) / 5.0) * (hbar**2 / m_e) * (rho / (mu*m_p))** (5.0 / 3.0)
    return P_gas + P_rad + P_deg

def dP_drho_num(rho, T):
    "Analytic dP/drho at constant T."
    rho, T = sanitize(rho, T)
    # P = P_gas + P_rad + P_deg
    # dP_gas/drho = k_B T / (mu m_p)
    # dP_rad/drho = 0
    # P_deg = K * (rho/(mu m_p))^(5/3) -> dP_deg/drho = (5/3) K (rho/(mu m_p))^(2/3) / (mu m_p)
    K = ((3.0 * np.pi**2) ** (2.0 / 3.0) / 5.0) * (hbar**2 / m_e)
    return (k_B * T / (mu * m_p)) + (5.0 / 3.0) * K * (rho / (mu * m_p)) ** (2.0 / 3.0) / (mu * m_p)

def dP_dT_num(rho, T):
    "Analytic dP/dT at constant rho."
    rho, T = sanitize(rho, T)
    # dP_gas/dT = rho k_B / (mu m_p), dP_rad/dT = 4 a T^3 / 3, dP_deg/dT = 0
    return (rho * k_B / (mu * m_p)) + (4.0 / 3.0) * a_rad * T**3

def opacity_total(rho, T):
    """Harmonic mean conbination"""
    rho, T = sanitize(rho, T)

    rho3 = rho / 1e3
    k_es = 0.02 * (1.0 + X) #electron scattering opacity
    k_ff = 1.0e24 * (Z + 1e-4) * (rho3**0.7) * (T**-3.5) #kramer opacity (free-free)
    k_hm = 2.5e-32 * (Z / 0.02) * (rho3**0.5) * (T**9.0) #hydrogen ion opacity
    k_rad = max(k_es, k_ff) #interior radiative opacity

    return 1.0 / (1.0 / k_hm + 1.0 / k_rad) 

def epsilon_total(rho, T, lambda_pp=1.0, lambda_cno=1.0, n_pp=0.0, n_cno=0.0):
    rho, T = sanitize(rho, T)
    """
    Our main star of the show 
    The total energy generation rate per unit mass
    """

    rho5 = rho / 1e5
    T6 = T / 1e6
    XCNO = 0.03 * X

    eps_pp = lambda_pp * 1.07e-7 * rho5 * (X**2) * (T6 ** (4.0 + n_pp)) #proton-proton chain energy generation
    eps_cno = lambda_cno * 8.24e-26 * rho5 * X * XCNO * (T6 ** (19.9 + n_cno)) #CNO cycle energy geneation
    return eps_pp + eps_cno


def pressure_components(rho, T):
    rho, T = sanitize(rho, T)

    P_gas = rho * k_B * T / (mu * m_p)
    P_rad = a_rad * T**4 / 3.0
    P_deg = ((3.0 * np.pi**2) ** (2.0 / 3.0) / 5.0) * (hbar**2 / m_e) * (rho / m_p) ** (5.0 / 3.0)
    return P_gas, P_rad, P_deg


def opacity_components(rho, T):
    rho, T = sanitize(rho, T)

    rho3 = rho / 1e3
    k_es = 0.02 * (1.0 + X)
    k_ff = 1.0e24 * (Z + 1e-4) * (rho3**0.7) * (T**-3.5)
    k_hm = 2.5e-32 * (Z / 0.02) * (rho3**0.5) * (T**9.0)
    return k_es, k_ff, k_hm


def epsilon_components(rho, T, lambda_pp=1.0, lambda_cno=1.0, n_pp=0.0, n_cno=0.0):
    rho, T = sanitize(rho, T)

    rho5 = rho / 1e5
    T6 = T / 1e6
    XCNO = 0.03 * X

    eps_pp = lambda_pp * 1.07e-7 * rho5 * (X**2) * (T6 ** (4.0 + n_pp))
    eps_cno = lambda_cno * 8.24e-26 * rho5 * X * XCNO * (T6 ** (19.9 + n_cno))
    return eps_pp, eps_cno



#STELLAR STRUCTURE EQUATIONS
# y = [rho, T, M, L, tau] for simplicity for me 

def stellar_rhs(r, y, lambda_pp=1.0, lambda_cno=1.0, n_pp=0.0, n_cno=0.0):
    """
    The right hand side of the stellar equations so its easier to put into numerical ODE 
    """
    rho, T, M, L, tau = y

    #making sure nothing is negative
    rho, T = sanitize(rho, T)
    r = max(float(r), 1e3)
    M = max(float(M), 0.0)
    L = max(float(L), 0.0)

    P = pressure_total(rho, T)
    kappa = opacity_total(rho, T)
    eps = epsilon_total(rho, T, lambda_pp, lambda_cno, n_pp, n_cno)

    #mass conservation equation
    dMdr = 4.0 * np.pi * r**2 * rho
    #luminosity equation 
    dLdr = 4.0 * np.pi * r**2 * rho * eps
    #graviational
    grav = G * M * rho / r**2
    #temperature gradient
    dTdr_rad_mag = 3.0 * kappa * rho * L / (16.0 * np.pi * a_rad * c * T**3 * r**2) #radiative gradient
    dTdr_conv_mag = (1.0 - 1.0 / gamma) * T / P * grav # Convective gradient
    dTdr = -min(dTdr_rad_mag, dTdr_conv_mag) #actual gradient is the shallower of the two

    #hydrostatic equalibrium pressure gradient
    dPdr = -grav
    #density gradient
    dPdrho = dP_drho_num(rho, T)
    dPdT = dP_dT_num(rho, T)
    drhodr = (dPdr - dPdT * dTdr) / max(dPdrho, 1e-30)
    #optical depth eq
    dtaudr = kappa * rho

    return [drhodr, dTdr, dMdr, dLdr, dtaudr]

# Optical-depth approximation
def delta_tau(r, y, lambda_pp=1.0, lambda_cno=1.0, n_pp=0.0, n_cno=0.0):
    """
    Optical depth equation
    """
    rho, T, M, L, tau = y
    rho, T = sanitize(rho, T)

    drhodr = stellar_rhs(r, y, lambda_pp, lambda_cno, n_pp, n_cno)[0]
    kappa = opacity_total(rho, T)

    #if the density is extremely small for some reason, the code will blow up, so it returns 
    # a big number as a safety net, its purly computational 
    if abs(drhodr) < 1e-20:
        return 1e10
    return kappa * rho**2 / abs(drhodr)

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
#%%%%%%%%%%%%%%%%%%%%%%%%%%   ODE SOLVING   %%%%%%%%%%%%%%%%%%%%%%%%%%%%
#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

# Events
"""
Theses functions are whats needed for ODE solver, they stop the integration 
when a boundary condition is reached, so its something like this 

f(r,y) = 0

Since we have conditions for what is consider the outer layer of the photosphere
we can use that to stop the integration, so it doesnt go forever and into negative 
temperature etc
"""
def make_photosphere_event(lambda_pp=1.0, lambda_cno=1.0, n_pp=0.0, n_cno=0.0):
    """
    Stop when the estimated remaining optical depth reaches 2/3.
    """
    def photosphere_event(r, y):
        return delta_tau(r, y, lambda_pp, lambda_cno, n_pp, n_cno) - 2.0 / 3.0

    photosphere_event.terminal = True
    photosphere_event.direction = -1
    return photosphere_event

def low_density_event(r, y):
    return y[0] - 1e-8
low_density_event.terminal = True
low_density_event.direction = -1

# Integrate trial stars
def integrate_star(
    Tc, rhoc,
    lambda_pp=1.0, lambda_cno=1.0, n_pp=0.0, n_cno=0.0,
    r_max=300.0 * R_sun,
    build_profile=True,
):
    
    """
    A trial Tc and rhoc are chosen with a small radius, integrate outwards until it reaches 
    the event functions = 0, compare the trial star to the surface luminosity condition 

    Then the shooting method can decide if this is the right rhoc or not
    """
    rhoc, Tc = sanitize(rhoc, Tc)

    r0 = 1e3
    eps0 = epsilon_total(rhoc, Tc, lambda_pp, lambda_cno, n_pp, n_cno)

    y0 = [
        rhoc,
        Tc,
        4.0 * np.pi * r0**3 * rhoc / 3.0,
        4.0 * np.pi * r0**3 * rhoc * eps0 / 3.0,
        0.0,
    ]
    #building up the event to tell the ODE solver 'hey girl stop when you get here'
    photosphere_event = make_photosphere_event(
        lambda_pp=lambda_pp,
        lambda_cno=lambda_cno,
        n_pp=n_pp,
        n_cno=n_cno
    )
    #finally, integrating outwards using solve_ivp
    sol = solve_ivp(
        lambda r, y: stellar_rhs(r, y, lambda_pp, lambda_cno, n_pp, n_cno),
        (r0, r_max),
        y0,
        method="RK45",
        rtol=1e-5,
        atol=1e-8,
        max_step=0.03 * R_sun,
        events=[photosphere_event, low_density_event],
        dense_output=False,
    )

    #solution array! woo hoo 
    r = sol.t
    rho, T, M, L, tau = sol.y

    ##reject all bad resulst 
    #if the integrate expands too quickly, its gives bad result
    if len(r) < 20:
        return None

    #If anything gets to Nan or inf, its bad result
    if np.any(~np.isfinite(rho)) or np.any(~np.isfinite(T)) or np.any(~np.isfinite(M)) or np.any(~np.isfinite(L)):
        return None

    #if the optical depth decrease somehow, idk what to do with it, so i call it bad result
    if np.any(np.diff(tau) < 0):
        return None

    # Event 0 = photosphere event, event 1 = low-density fallback
    photo_hit = len(sol.t_events) > 0 and len(sol.t_events[0]) > 0
    lowrho_hit = len(sol.t_events) > 1 and len(sol.t_events[1]) > 0

    if photo_hit:
        # Best case: use the event location directly as the surface
        R = sol.t_events[0][-1]
        ysurf = sol.y_events[0][-1]
        rho_surf, Tsurf, Msurf, Lsurf, tausurf = ysurf
    elif lowrho_hit:
        # Fallback: if we only hit the low-density event, estimate the surface
        # by interpolating to where the remaining optical depth would be 2/3.
        tau_inf = tau[-1]
        tau_target = tau_inf - 2.0 / 3.0

        if tau_inf < 2.0 / 3.0:
            return None
        if not (tau[0] <= tau_target <= tau[-1]):
            return None

        R = np.interp(tau_target, tau, r)
        rho_surf = np.interp(R, r, rho)
        Tsurf = np.interp(R, r, T)
        Msurf = np.interp(R, r, M)
        Lsurf = np.interp(R, r, L)
    else:
        return None

    if not np.isfinite(R) or not np.isfinite(Tsurf) or not np.isfinite(Msurf) or not np.isfinite(Lsurf):
        return None

    if Tsurf < 1200 or Tsurf > 2e5:
        return None
    if R <= 0 or Msurf <= 0 or Lsurf <= 0:
        return None

    L_target = 4.0 * np.pi * sigma * R**2 * Tsurf**4
    if not np.isfinite(L_target) or L_target <= 0:
        return None

    resid = np.log(Lsurf / L_target)

    if not build_profile:
        # Fast path for shooting: keep only surface/global quantities needed for residual comparison.
        return {
            "R": R,
            "Tsurf": Tsurf,
            "M": Msurf,
            "L": Lsurf,
            "rho_c": rhoc,
            "T_c": Tc,
            "resid": resid,
        }

    # ---- things we need for plottnig and i just wanna keep cuz what if they become useful ----
    P_tot = np.zeros_like(r)
    P_gas = np.zeros_like(r)
    P_rad = np.zeros_like(r)
    P_deg = np.zeros_like(r)

    kappa_tot = np.zeros_like(r)
    k_es = np.zeros_like(r)
    k_ff = np.zeros_like(r)
    k_hm = np.zeros_like(r)

    eps_tot = np.zeros_like(r)
    eps_pp = np.zeros_like(r)
    eps_cno = np.zeros_like(r)

    dLdr_tot = np.zeros_like(r)
    dLdr_pp = np.zeros_like(r)
    dLdr_cno = np.zeros_like(r)

    convective = np.zeros_like(r, dtype=bool)
    dlogP_dlogT = np.zeros_like(r)

    for i in range(len(r)):
        rr = max(r[i], 1e3)
        rhoi, Ti = sanitize(rho[i], T[i])

        P_gas[i], P_rad[i], P_deg[i] = pressure_components(rhoi, Ti)
        P_tot[i] = P_gas[i] + P_rad[i] + P_deg[i]

        k_es[i], k_ff[i], k_hm[i] = opacity_components(rhoi, Ti)
        kappa_tot[i] = opacity_total(rhoi, Ti)

        eps_pp[i], eps_cno[i] = epsilon_components(rhoi, Ti, lambda_pp, lambda_cno, n_pp, n_cno)
        eps_tot[i] = eps_pp[i] + eps_cno[i]

        dLdr_pp[i] = 4.0 * np.pi * rr**2 * rhoi * eps_pp[i]
        dLdr_cno[i] = 4.0 * np.pi * rr**2 * rhoi * eps_cno[i]
        dLdr_tot[i] = dLdr_pp[i] + dLdr_cno[i]

        grav = G * max(M[i], 0.0) * rhoi / rr**2
        dTdr_rad_mag = 3.0 * kappa_tot[i] * rhoi * max(L[i], 0.0) / (16.0 * np.pi * a_rad * c * Ti**3 * rr**2)
        dTdr_conv_mag = (1.0 - 1.0 / gamma) * Ti / P_tot[i] * grav
        convective[i] = dTdr_conv_mag < dTdr_rad_mag

        # approximate d log P / d log T
        dPdrho = dP_drho_num(rhoi, Ti)
        dPdT = dP_dT_num(rhoi, Ti)
        dTdr = -min(dTdr_rad_mag, dTdr_conv_mag)
        drhodr = (-grav - dPdT * dTdr) / max(dPdrho, 1e-30)
        dPdr = dPdrho * drhodr + dPdT * dTdr

        if abs(dTdr) > 1e-30 and abs(P_tot[i]) > 1e-30 and abs(Ti) > 1e-30:
            dlogP_dlogT[i] = (Ti / P_tot[i]) * (dPdr / dTdr)
        else:
            dlogP_dlogT[i] = np.nan

    return {
        "R": R,
        "Tsurf": Tsurf,
        "M": Msurf,
        "L": Lsurf,
        "rho_c": rhoc,
        "T_c": Tc,
        "resid": resid,

        "r": r,
        "rho": rho,
        "T": T,
        "Mprof": M,
        "Lprof": L,
        "tau": tau,

        "P_tot": P_tot,
        "P_gas": P_gas,
        "P_rad": P_rad,
        "P_deg": P_deg,

        "kappa_tot": kappa_tot,
        "k_es": k_es,
        "k_ff": k_ff,
        "k_hm": k_hm,

        "eps_tot": eps_tot,
        "eps_pp": eps_pp,
        "eps_cno": eps_cno,

        "dLdr_tot": dLdr_tot,
        "dLdr_pp": dLdr_pp,
        "dLdr_cno": dLdr_cno,

        "convective": convective,
        "dlogP_dlogT": dlogP_dlogT,
    }

# Shooting method
def solve_star(
    Tc,
    prev_logrho=None,
    lambda_pp=1.0, lambda_cno=1.0, n_pp=0.0, n_cno=0.0
):
    # continuation-style search
    if prev_logrho is None:
        grid = np.linspace(1.5, 8.0, 22)     # ~30 to 1e8 kg/m^3
    else:
        local = np.linspace(prev_logrho - 0.7, prev_logrho + 0.7, 16)
        wide = np.linspace(1.5, 8.0, 10)
        grid = np.unique(np.clip(np.concatenate([local, wide]), 1.5, 8.0))

    # Cache fast residual-only integrations by log10(rho_c) so root-finding
    # and fallback selection can reuse already computed trial stars.
    trial_cache = {}

    def trial_star_fast(logrho):
        key = float(np.round(logrho, 10))
        if key not in trial_cache:
            trial_cache[key] = integrate_star(
                Tc, 10**key, lambda_pp, lambda_cno, n_pp, n_cno,
                build_profile=False,
            )
        return trial_cache[key]

    trials = [trial_star_fast(g) for g in grid]

    valid = [i for i, tr in enumerate(trials) if tr is not None]
    print(f"Tc = {Tc:.3e}, valid trial stars = {len(valid)}")

    if len(valid) == 0:
        return None, prev_logrho

    brackets = []
    for i in range(len(grid) - 1):
        a = trials[i]
        b = trials[i + 1]
        if a is not None and b is not None:
            if a["resid"] * b["resid"] < 0:
                brackets.append((grid[i], grid[i + 1]))

    if len(brackets) > 0:
        if prev_logrho is None:
            chosen = brackets[0]
        else:
            chosen = min(brackets, key=lambda br: abs(0.5 * (br[0] + br[1]) - prev_logrho))

        def resid_of_logrho(x):
            st = trial_star_fast(x)
            if st is None:
                # Keep bracketed methods stable if a trial fails.
                return np.nan
            return st["resid"]

        try:
            root = root_scalar(
                resid_of_logrho,
                bracket=chosen,
                method="brentq",
                xtol=1e-3,
                rtol=1e-3,
                maxiter=30,
            )
            # Build the full profile once the best rho_c is identified.
            star = integrate_star(
                Tc, 10**root.root, lambda_pp, lambda_cno, n_pp, n_cno,
                build_profile=True,
            )
            if star is not None:
                return star, root.root
        except ValueError:
            # If a root attempt fails numerically, continue to fallback selection.
            pass

    if prev_logrho is None:
        ordered = sorted(valid, key=lambda i: abs(trials[i]["resid"]))
    else:
        ordered = sorted(valid, key=lambda i: (abs(grid[i] - prev_logrho), abs(trials[i]["resid"])))

    for i in ordered:
        full_star = integrate_star(
            Tc, 10**grid[i], lambda_pp, lambda_cno, n_pp, n_cno,
            build_profile=True,
        )
        if full_star is not None:
            return full_star, grid[i]

    return None, prev_logrho

# Sequence generation for the main sequence
###########THIS IS WHERE YOU CAN CHANGE 
def generate_sequence(
    Tc_values,
    lambda_pp=1.0, lambda_cno=1.0, n_pp=0.0, n_cno=0.0
):
    stars = []
    prev_logrho = None

    for Tc in Tc_values:
        star, prev_logrho = solve_star(Tc, prev_logrho, lambda_pp, lambda_cno, n_pp, n_cno)
        if star is not None:
            stars.append(star)

    if len(stars) == 0:
        return None

    M = np.array([s["M"] / M_sun for s in stars])
    R = np.array([s["R"] / R_sun for s in stars])
    L = np.array([s["L"] / L_sun for s in stars])
    Teff = np.array([s["Tsurf"] for s in stars])

    idx = np.argsort(M)
    return {
        "M": M[idx],
        "R": R[idx],
        "L": L[idx],
        "Teff": Teff[idx],
        "stars": [stars[i] for i in idx]
    }

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
#%%%%%%%%%%%%%%%%%%%%%%%%%   PLOTTING   %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


# Textbook curves for comparison, this can be deleted anytime
def textbook_L_of_M(M):
    M = np.asarray(M)
    out = np.zeros_like(M)
    low = M < 0.7
    high = ~low
    out[low] = 0.35 * M[low]**2.62
    out[high] = 1.02 * M[high]**3.92
    return out

def textbook_R_of_M(M):
    M = np.asarray(M)
    out = np.zeros_like(M)
    low = M < 1.66
    high = ~low
    out[low] = 1.06 * M[low]**0.945
    out[high] = 1.33 * M[high]**0.555
    return out

#things we need for plotting
def luminosity_to_mbol(L_over_Lsun):
    """Convert luminosity in units of Lsun to absolute bolometric magnitude."""
    L_over_Lsun = np.asarray(L_over_Lsun)
    L_clip = np.clip(L_over_Lsun, 1e-30, None)
    Mbol_sun = 4.74
    return Mbol_sun - 2.5 * np.log10(L_clip)


def mbol_to_luminosity(Mbol):
    """Convert absolute bolometric magnitude to luminosity in units of Lsun."""
    Mbol_sun = 4.74
    return 10.0 ** ((Mbol_sun - np.asarray(Mbol)) / 2.5)


def plot_hr_diagram_four_scales(Teff, L):
    """
    HR diagram with four scales:
    top = temperature, bottom = spectral class, left = M_bol, right = L/Lsun.
    """
    Teff = np.asarray(Teff)
    L = np.asarray(L)

    if len(Teff) == 0:
        return

    idx = np.argsort(Teff)[::-1]
    Teff_s = Teff[idx]
    L_s = L[idx]
    Mbol_s = luminosity_to_mbol(L_s)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(Teff_s, Mbol_s, "o-", color="black", label="Model")

    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_ylabel(r"$M_{\rm bol}$")
    ax.set_xlabel("Spectral class")
    ax.set_title("HR diagram")
    ax.grid(True, alpha=0.3)

    # Brighter stars are lower M_bol, so invert y like a standard HR diagram.
    ax.invert_yaxis()

    # Bottom axis: spectral classes.
    class_labels = ["O", "B", "A", "F", "G", "K", "M"]
    class_bounds = np.array([50000.0, 30000.0, 10000.0, 7500.0, 6000.0, 5200.0, 3700.0, 2400.0])
    class_centers = np.sqrt(class_bounds[:-1] * class_bounds[1:])
    xmin, xmax = np.min(Teff_s), np.max(Teff_s)
    lo, hi = min(xmin, xmax), max(xmin, xmax)
    valid = (class_centers >= lo) & (class_centers <= hi)
    ax.set_xticks(class_centers[valid])
    ax.set_xticklabels(np.array(class_labels)[valid])

    # Top axis: temperature scale in Kelvin.
    axt = ax.twiny()
    axt.set_xscale("log")
    axt.set_xlim(ax.get_xlim())
    temp_ticks = np.array([40000, 30000, 20000, 10000, 7500, 6000, 5000, 4000, 3000, 2500], dtype=float)
    temp_ticks = temp_ticks[(temp_ticks >= lo) & (temp_ticks <= hi)]
    axt.set_xticks(temp_ticks)
    axt.set_xticklabels([f"{int(t)}" for t in temp_ticks])
    axt.set_xlabel(r"$T_{\rm eff}\ {\rm [K]}$")

    # Right axis: luminosity in solar units linked to M_bol.
    axr = ax.secondary_yaxis("right", functions=(mbol_to_luminosity, luminosity_to_mbol))
    axr.set_ylabel(r"$L/L_\odot$")
    axr.set_yscale("log")

    plt.tight_layout()

def plot_star_structure(star):
    r = star["r"]
    R = star["R"]
    x = r / R

    rho_n = star["rho"] / np.nanmax(star["rho"])
    T_n = star["T"] / np.nanmax(star["T"])
    M_n = star["Mprof"] / star["M"]
    L_n = star["Lprof"] / star["L"]

    Ptot_n = star["P_tot"] / np.nanmax(star["P_tot"])
    Pgas_n = star["P_gas"] / np.nanmax(star["P_tot"])
    Prad_n = star["P_rad"] / np.nanmax(star["P_tot"])
    Pdeg_n = star["P_deg"] / np.nanmax(star["P_tot"])

    fig = plt.figure(figsize=(10, 10))
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 1], height_ratios=[1, 1, 1])

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax3 = fig.add_subplot(gs[2, 0], sharex=ax1)
    ax4 = fig.add_subplot(gs[1, 1], sharex=ax1)
    ax5 = fig.add_subplot(gs[2, 1], sharex=ax1)
    axtext = fig.add_subplot(gs[0, 1])
    axtext.axis("off")

    # Shade convective regions
    conv = star["convective"]
    for ax in [ax1, ax2, ax3, ax4, ax5]:
        in_region = False
        start = None
        for i in range(len(x)):
            if conv[i] and not in_region:
                start = x[i]
                in_region = True
            if in_region and (i == len(x)-1 or not conv[i+1]):
                end = x[i]
                ax.axvspan(start, end, color="lightgray", alpha=0.6)
                in_region = False

    # Upper left
    ax1.plot(x, rho_n, color="black", label=r"$\rho$")
    ax1.plot(x, T_n, color="red", linestyle="--", label=r"$T$")
    ax1.plot(x, M_n, color="limegreen", linestyle="-.", label=r"$M$")
    ax1.plot(x, L_n, color="blue", linestyle=":", label=r"$L$")
    ax1.set_ylabel(r"$\rho/\rho_c,\ T/T_c,\ M/M_\ast,\ L/L_\ast$")
    ax1.legend(loc="best", fontsize=10)

    # Middle left
    ax2.plot(x, Ptot_n, color="black", label=r"$P_{\rm tot}$")
    ax2.plot(x, Pgas_n, color="limegreen", linestyle="--", label=r"$P_{\rm gas}$")
    ax2.plot(x, Prad_n, color="blue", linestyle=":", label=r"$P_{\rm rad}$")
    ax2.plot(x, Pdeg_n, color="red", linestyle="-.", label=r"$P_{\rm deg}$")
    ax2.set_ylabel(r"$P/P_c$")
    ax2.legend(loc="best", fontsize=10)

    # Bottom left
    ax3.plot(x, star["dlogP_dlogT"], color="black")
    ax3.axhline(2.5, color="gray", linestyle="--")
    ax3.set_ylabel(r"$d\log P / d\log T$")
    ax3.set_xlabel(r"$r/R_\ast$")

    # Middle right: opacity
    ax4.plot(x, np.log10(star["kappa_tot"]), color="black", label=r"$\kappa$")
    ax4.plot(x, np.log10(star["k_es"]), color="blue", linestyle=":", label=r"$\kappa_{\rm es}$")
    ax4.plot(x, np.log10(star["k_ff"]), color="limegreen", linestyle="--", label=r"$\kappa_{\rm ff}$")
    ax4.plot(x, np.log10(star["k_hm"]), color="red", linestyle="-.", label=r"$\kappa_{H^-}$")
    ax4.set_ylabel(r"$\log_{10}(\kappa)$")
    ax4.legend(loc="best", fontsize=10)

    # Bottom right: luminosity generation
    ax5.plot(x, star["dLdr_tot"] / np.nanmax(star["dLdr_tot"]), color="black", label=r"$dL/dr$")
    ax5.plot(x, star["dLdr_pp"] / np.nanmax(star["dLdr_tot"]), color="red", linestyle="--", label=r"$dL_{\rm pp}/dr$")
    ax5.plot(x, star["dLdr_cno"] / np.nanmax(star["dLdr_tot"]), color="blue", linestyle=":", label=r"$dL_{\rm CNO}/dr$")
    ax5.set_ylabel(r"normalized $dL/dr$")
    ax5.set_xlabel(r"$r/R_\ast$")
    ax5.legend(loc="best", fontsize=10)

    # Upper-right text block
    text = (
        rf"$T_\ast = {star['Tsurf']:.0f}\ \mathrm{{K}}$" "\n\n"
        rf"$\rho_c = {star['rho_c']:.3e}\ \mathrm{{kg\,m^{{-3}}}}$" "\n"
        rf"$T_c = {star['T_c']:.3e}\ \mathrm{{K}}$" "\n"
        rf"$R_\ast = {star['R']/R_sun:.3f}\ R_\odot$" "\n"
        rf"$M_\ast = {star['M']/M_sun:.3f}\ M_\odot$" "\n"
        rf"$L_\ast = {star['L']/L_sun:.3e}\ L_\odot$"
    )
    axtext.text(0.05, 0.95, text, va="top", fontsize=16)

    plt.tight_layout()
    plt.show()

def plot_family_summary(seq):
    M = seq["M"]
    R = seq["R"]
    L = seq["L"]
    Teff = seq["Teff"]
    stars = seq["stars"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left: HR diagram style
    ax1.semilogy(Teff, L, color="black")
    ax1.invert_xaxis()
    ax1.set_xlabel(r"$T\ {\rm (K)}$")
    ax1.set_ylabel(r"$L/L_\odot$")
    ax1.set_title("HR diagram")

    # Right: summary versus mass
    x = np.log10(M)
    ax2.set_xlabel(r"$\log_{10}(M/M_\odot)$")
    ax2.set_ylabel(r"fraction of total mass enclosed")

    # Shade convective regions approximately
    # We'll shade masses where center is convective as a simple visual proxy
    conv_center = np.array([bool(st["convective"][0]) for st in stars])
    for i in range(len(M)-1):
        if conv_center[i]:
            ax2.axvspan(x[i], x[i+1], color="lightgray", alpha=0.5)

    # Curves enclosing 0.25R and 0.5R in blue
    frac_mass_r025 = []
    frac_mass_r05 = []

    # Curves enclosing 0.5L and 0.9L in red
    frac_mass_l05 = []
    frac_mass_l09 = []

    for st in stars:
        rr = st["r"] / st["R"]
        Mfrac = st["Mprof"] / st["M"]
        Lfrac = st["Lprof"] / st["L"]

        frac_mass_r025.append(np.interp(0.25, rr, Mfrac))
        frac_mass_r05.append(np.interp(0.5, rr, Mfrac))
        frac_mass_l05.append(np.interp(0.5, Lfrac, Mfrac))
        frac_mass_l09.append(np.interp(0.9, Lfrac, Mfrac))

    ax2.plot(x, frac_mass_r025, color="blue")
    ax2.plot(x, frac_mass_r05, color="blue")
    ax2.plot(x, frac_mass_l05, color="red", linestyle="--")
    ax2.plot(x, frac_mass_l09, color="red", linestyle="--")

    ax2.text(x[len(x)//2], frac_mass_r05[len(x)//2], "0.5R", color="blue")
    ax2.text(x[len(x)//2], frac_mass_r025[len(x)//2], "0.25R", color="blue")
    ax2.text(x[len(x)//2], frac_mass_l05[len(x)//2], "0.5L", color="red")
    ax2.text(x[len(x)//2], frac_mass_l09[len(x)//2], "0.9L", color="red")

    ax2.set_ylim(0, 1)
    ax2.set_title("Family structure summary")

    plt.tight_layout()
    plt.show()

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%   MAIN   %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

# Main
if __name__ == "__main__":
    
    Tc_values = np.logspace(np.log10(6e6), np.log10(3.2e7), 22)

    seq = generate_sequence(Tc_values)

    if seq is None:
        print("No valid stars found.")
    else:
        M = seq["M"]
        R = seq["R"]
        L = seq["L"]
        Teff = seq["Teff"]
        stars = seq["stars"]

        print("\nSolved stars:")
        for i in range(len(M)):
            print(
                f"{i+1:2d}: "
                f"M = {M[i]:.3f} Msun, "
                f"R = {R[i]:.3f} Rsun, "
                f"L = {L[i]:.3e} Lsun, "
                f"Teff = {Teff[i]:.1f} K"
            )

        M_grid = np.logspace(np.log10(max(0.2, M.min()*0.9)), np.log10(max(1.3, M.max()*1.2)), 300)

        # HR diagram with four scales
        plot_hr_diagram_four_scales(Teff, L)

        # Mass-Luminosity
        plt.figure(figsize=(7, 5))
        plt.loglog(M, L, "o-", label="Model")
        plt.loglog(M_grid, textbook_L_of_M(M_grid), "--", label="Textbook fit")
        plt.xlabel(r"$M/M_\odot$")
        plt.ylabel(r"$L/L_\odot$")
        plt.title("Mass-Luminosity")
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Mass-Radius
        plt.figure(figsize=(7, 5))
        plt.loglog(M, R, "o-", label="Model")
        plt.loglog(M_grid, textbook_R_of_M(M_grid), "--", label="Textbook fit")
        plt.xlabel(r"$M/M_\odot$")
        plt.ylabel(r"$R/R_\odot$")
        plt.title("Mass-Radius")
        plt.legend()
        plt.grid(True, alpha=0.3)

        # choose one low-mass star 
        low_candidates = [st for st in stars if st["M"] / M_sun < 0.75]
        if len(low_candidates) > 0:
            low_star = low_candidates[len(low_candidates)//2]
        else:
            low_star = stars[0]

        # choose one high-mass star
        high_candidates = [st for st in stars if st["M"] / M_sun > 2.0]
        if len(high_candidates) > 0:
            high_star = high_candidates[0]
        else:
            high_star = stars[-1]

        print("\nPlotting low-mass structure star:")
        print(
            f"M = {low_star['M']/M_sun:.3f} Msun, "
            f"R = {low_star['R']/R_sun:.3f} Rsun, "
            f"L = {low_star['L']/L_sun:.3e} Lsun, "
            f"Teff = {low_star['Tsurf']:.1f} K"
        )

        print("Plotting high-mass structure star:")
        print(
            f"M = {high_star['M']/M_sun:.3f} Msun, "
            f"R = {high_star['R']/R_sun:.3f} Rsun, "
            f"L = {high_star['L']/L_sun:.3e} Lsun, "
            f"Teff = {high_star['Tsurf']:.1f} K"
        )

        # Figure-1-style structure plots
        plot_star_structure(low_star)
        plot_star_structure(high_star)

        # Figure-2-style family summary plot
        plot_family_summary(seq)

        # Show the old plots too
        plt.show()
