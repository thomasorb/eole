# -*- coding: utf-8 -*-
"""
eollib — Modélisation d'une petite éolienne à pales planes (carton).

Ce module regroupe :

* ``AirfoilPlateModel`` : coefficients aérodynamiques (portance Cl, traînée Cd)
  d'une plaque plane de faible allongement, interpolés dans une table.
* Des modèles géométriques simples (cylindre, moyeu, plaque) servant à calculer
  le moment d'inertie du rotor.
* ``WindTurbine_model`` : le modèle d'éolienne lui-même. Le couple
  aérodynamique est calculé par la théorie de l'élément de pale, avec ou sans
  correction de sillage (BEM, *Blade Element Momentum*). Le modèle permet :

  - de simuler la mise en rotation (dynamique temporelle) ;
  - de tracer les courbes de performance Q(ω), P(ω), η(ω) ;
  - de calculer la courbe de charge (vitesse d'équilibre pour un couple
    résistant donné, comme dans l'expérience au frein).

* ``Optimizer`` : balayage de la corde ``b`` et de l'angle de calage ``beta``
  pour trouver la géométrie qui maximise la puissance, le rendement ou la
  vitesse de rotation à vide.

Unités : SI partout (m, kg, s, rad, N·m, W), sauf les angles de calage
``beta`` passés aux constructeurs, qui sont en degrés.

Copyright (C) 2026 Thomas Martin

Ce programme est un logiciel libre : vous pouvez le redistribuer et/ou le
modifier selon les termes de la Licence Publique Générale GNU (GNU GPL) telle
que publiée par la Free Software Foundation, soit la version 3 de la licence,
soit (à votre choix) toute version ultérieure. Ce programme est distribué dans
l'espoir qu'il sera utile, mais SANS AUCUNE GARANTIE. Voir le fichier LICENSE.
"""

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import clear_output
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq


def _progress(current, total):
    """Affiche une barre de progression dans un notebook Jupyter."""
    frac = current / total
    width = 40
    n = int(width * frac)
    bar = "█" * n + "·" * (width - n)
    clear_output(wait=True)
    print(f"[{bar}] {100 * frac:5.1f}% ({current}/{total})")


# =============================================================================
# Aérodynamique d'une plaque plane
# =============================================================================

class AirfoilPlateModel:
    """Coefficients de portance et de traînée d'une plaque plane.

    Les valeurs de Cl et Cd sont tabulées en fonction de l'allongement
    ``AR`` (= envergure / corde) et de l'angle d'attaque ``alpha`` (en
    degrés, de 0 à 90°). Entre les points de la table, on interpole
    linéairement. Hors de la table, les valeurs sont **bornées** aux limites
    de la table (pas d'extrapolation).

    Le profil est supposé symétrique : Cl(-α) = -Cl(α) et Cd(-α) = Cd(α).

    Source des données : X. Ortiz, D. Rival, D. Wood, *Forces and Moments on
    Flat Plates of Small Aspect Ratio with Application to PV Wind Loads and
    Small Wind Turbine Blades*, Energies 8(4), 2438-2453 (2015),
    https://doi.org/10.3390/en8042438
    """

    #: Allongements (AR = a / b) tabulés.
    AR_VALUES = np.array([0.4, 0.6, 1.0, 1.6, 2.5, 3.6, 6.0, 9.0])

    #: Angles d'attaque tabulés (degrés).
    ALPHA_VALUES = np.array([0, 25, 35, 45, 55, 65, 75, 90])

    #: Coefficient de portance Cl[AR, alpha].
    CL_TABLE = np.array([
        [-0.15, 0.62, 0.65, 0.66, 0.62, 0.50, 0.33, 0.00],
        [-0.10, 0.70, 0.85, 0.92, 0.92, 0.55, 0.20, 0.00],
        [-0.05, 0.88, 1.05, 0.72, 0.55, 0.40, 0.18, 0.00],
        [-0.02, 0.82, 0.65, 0.68, 0.60, 0.48, 0.18, 0.00],
        [ 0.00, 0.63, 0.78, 0.72, 0.60, 0.42, 0.18, 0.12],
        [ 0.00, 0.75, 0.86, 0.84, 0.70, 0.56, 0.22, 0.02],
        [ 0.00, 0.65, 0.65, 0.65, 0.62, 0.50, 0.20, 0.00],
        [ 0.00, 0.62, 0.67, 0.64, 0.60, 0.48, 0.16, 0.00],
    ])

    #: Coefficient de traînée Cd[AR, alpha].
    CD_TABLE = np.array([
        [0.08, 0.42, 0.52, 0.60, 0.78, 0.88, 0.99, 1.03],
        [0.05, 0.40, 0.50, 0.89, 0.76, 0.84, 0.99, 1.05],
        [0.07, 0.42, 0.67, 0.62, 0.75, 0.88, 1.05, 1.12],
        [0.05, 0.42, 0.50, 0.58, 0.68, 0.82, 0.98, 1.03],
        [0.06, 0.36, 0.55, 0.64, 0.78, 0.88, 1.04, 1.08],
        [0.05, 0.35, 0.58, 0.67, 0.80, 0.92, 1.05, 1.15],
        [0.04, 0.34, 0.55, 0.62, 0.76, 0.90, 1.12, 1.16],
        [0.06, 0.38, 0.60, 0.66, 0.78, 0.90, 1.14, 1.18],
    ])

    def __init__(self):
        # Interpolateurs bilinéaires sur la grille (AR, alpha).
        self._cl_interp = RegularGridInterpolator(
            (self.AR_VALUES, self.ALPHA_VALUES), self.CL_TABLE)
        self._cd_interp = RegularGridInterpolator(
            (self.AR_VALUES, self.ALPHA_VALUES), self.CD_TABLE)

    def _points(self, alpha, AR):
        """Construit les points (AR, |alpha| en degrés) bornés à la table."""
        alpha_deg = np.clip(np.abs(np.rad2deg(alpha)),
                            self.ALPHA_VALUES.min(), self.ALPHA_VALUES.max())
        AR = np.clip(AR, self.AR_VALUES.min(), self.AR_VALUES.max())
        alpha_deg = np.atleast_1d(alpha_deg).astype(float)
        return np.column_stack([np.full_like(alpha_deg, AR), alpha_deg])

    def Cl(self, alpha, AR):
        """Coefficient de portance.

        Paramètres
        ----------
        alpha : float ou array
            Angle d'attaque (rad).
        AR : float
            Allongement de la plaque (envergure / corde).
        """
        return np.sign(alpha) * self._cl_interp(self._points(alpha, AR))

    def Cd(self, alpha, AR):
        """Coefficient de traînée (mêmes paramètres que :meth:`Cl`)."""
        return self._cd_interp(self._points(alpha, AR))

    def plot(self):
        """Trace Cl(α) et Cd(α) pour chaque allongement tabulé."""
        alpha = np.linspace(-90, 90, 500)
        fig, ax = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        for AR in self.AR_VALUES:
            ax[0].plot(alpha, self.Cl(np.deg2rad(alpha), AR), label=f"AR={AR}")
            ax[1].plot(alpha, self.Cd(np.deg2rad(alpha), AR), label=f"AR={AR}")
        ax[0].set_title("Coefficient de portance $C_l$")
        ax[1].set_title("Coefficient de traînée $C_d$")
        for a in ax:
            a.set_xlabel(r"$\alpha$ (°)")
            a.grid()
        ax[0].legend()
        return fig, ax


# =============================================================================
# Moments d'inertie
# =============================================================================

def cylinder_inertia_moment(M, R):
    """Moment d'inertie d'un cylindre plein autour de son axe : M R² / 2."""
    return 0.5 * M * R**2


def plate_inertia_moment(M, a, b):
    """Moment d'inertie d'une plaque a × b autour de l'axe perpendiculaire
    passant par son centre : M (a² + b²) / 12."""
    return 1. / 12 * M * (a**2 + b**2)


def inertia_axis_shift(M, h):
    """Terme de Huygens–Steiner (axes parallèles) : M h²."""
    return M * h**2


class Cylinder_model(object):
    """Cylindre plein de masse ``M``, rayon ``R`` et longueur ``l``."""

    def __init__(self, M, R, l):
        self.M = M
        self.R = R
        self.l = l

    def get_V(self):
        """Volume (m³)."""
        return np.pi * self.R**2 * self.l

    def get_I(self, h=0):
        """Moment d'inertie autour d'un axe parallèle à l'axe du cylindre,
        situé à la distance ``h`` de celui-ci (kg·m²)."""
        return cylinder_inertia_moment(self.M, self.R) + inertia_axis_shift(self.M, h)

    def get_rho(self):
        """Masse volumique (kg/m³)."""
        return self.M / self.get_V()


class Hub_model(object):
    """Moyeu formé de deux cylindres coaxiaux (rayons ``R1``, ``R2`` et
    longueurs ``l1``, ``l2``) de masse totale ``M``, supposé homogène."""

    def __init__(self, M, R1, R2, l1, l2):
        self.M = M
        self.R1 = R1
        self.R2 = R2
        self.l1 = l1
        self.l2 = l2

        self.C1 = Cylinder_model(np.nan, self.R1, self.l1)
        self.C2 = Cylinder_model(np.nan, self.R2, self.l2)

        # Masse volumique commune puis répartition de la masse au prorata
        # du volume de chaque cylindre.
        self.rho = self.M / self.get_V()
        self.C1.M = float(self.rho * self.C1.get_V())
        self.C2.M = float(self.rho * self.C2.get_V())

    def get_V(self):
        """Volume total (m³)."""
        return self.C1.get_V() + self.C2.get_V()

    def get_I(self):
        """Moment d'inertie autour de l'axe de rotation (kg·m²)."""
        return self.C1.get_I() + self.C2.get_I()


class Plate_model(object):
    """Plaque rectangulaire de masse ``M``, de longueur radiale ``a`` et de
    largeur ``b``, dont le bord intérieur est à la distance ``r_min`` de
    l'axe de rotation.

    Le moment d'inertie est calculé comme si la plaque était dans le plan du
    rotor (on néglige l'effet de l'angle de calage, faible pour b << a).
    """

    def __init__(self, M, a, b, r_min):
        self.a = a
        self.b = b
        self.r_min = r_min
        self.M = M
        self.h = self.a / 2. + self.r_min  # distance axe – centre de la plaque

    def get_S(self):
        """Surface (m²)."""
        return self.a * self.b

    def get_I(self):
        """Moment d'inertie autour de l'axe de rotation (kg·m²)."""
        return plate_inertia_moment(self.M, self.a, self.b) + inertia_axis_shift(self.M, self.h)


class CardBoardPlate_model(Plate_model):
    """Pale en carton : la masse est déduite de la masse surfacique mesurée
    (12,1 g pour une pale de 28 cm × 6 cm)."""

    SIGMA_CARDBOARD = 12.1e-3 / (28e-2 * 6e-2)  # kg/m²

    def __init__(self, a, b, r_min):
        M = self.SIGMA_CARDBOARD * (a * b)
        super().__init__(M, a, b, r_min)


# =============================================================================
# Modèle d'éolienne
# =============================================================================

class WindTurbine_model(object):
    """Éolienne à ``N`` pales planes rectangulaires.

    Paramètres
    ----------
    a : float
        Longueur radiale (envergure) d'une pale (m).
    b : float
        Corde (largeur) d'une pale (m).
    beta : float
        Angle de calage (degrés), mesuré entre la pale et le plan du rotor.
        L'angle d'attaque local vaut ``alpha = phi - beta`` où ``phi`` est
        l'angle du vent relatif par rapport au plan du rotor.
    N : int
        Nombre de pales.
    r_min : float
        Rayon où commence la pale (m). Le rayon du rotor est ``R = r_min + a``.
    V : float
        Vitesse du vent en amont (m/s).
    rho : float
        Masse volumique de l'air (kg/m³).
    wake_model : {'bem', 'none'}
        ``'none'`` : élément de pale seul, le vent n'est pas ralenti par le
        rotor. ``'bem'`` : théorie BEM, avec facteurs d'induction axial ``a``
        et tangentiel ``a'`` calculés de façon itérative.

    Les pièces fixes du rotor (moyeu et tiges supportant les pales) sont
    décrites par les attributs de classe ``hub`` et ``stick`` ; elles ne
    contribuent qu'au moment d'inertie.
    """

    #: Tolérance de convergence des facteurs d'induction (BEM).
    convergence_epsilon = 1e-3
    #: Nombre maximal d'itérations BEM.
    bem_max_iter = 200
    #: Facteur de sous-relaxation des itérations BEM (0 < relax <= 1).
    #: Sans relaxation, l'itération oscille pour les pales larges.
    bem_relaxation = 0.3
    #: Nombre d'éléments de pale le long de l'envergure.
    blade_sampling = 10

    # Moyeu : 26,2 g, cylindres de Ø 54 mm × 15 mm et Ø 31 mm × 30 mm.
    hub = Hub_model(26.2e-3, 54e-3 / 2, 31e-3 / 2, 1.5e-2, 3e-2)
    # Tige de fixation d'une pale : 7 g, 11,7 cm × 1 cm, part du bord du moyeu.
    stick = Plate_model(7e-3, 11.7e-2, 1e-2, 54e-3 / 2)

    def __init__(self, a=0.28, b=0.06, beta=15, N=3, r_min=0.05, V=13.0,
                 rho=1.18, wake_model='bem'):
        self.wake_model = wake_model
        self.a = a
        self.b = b
        self.N = N
        self.r_min = r_min
        self.V = V
        self.rho = rho
        self.beta = np.deg2rad(beta)

        self.blade = CardBoardPlate_model(self.a, self.b, self.r_min)

        # Discrétisation de la pale : on prend le CENTRE de chaque élément
        # (règle du point milieu), de sorte que la somme des dr vaut
        # exactement l'envergure a.
        self.dr = self.a / self.blade_sampling
        self.r = self.r_min + (np.arange(self.blade_sampling) + 0.5) * self.dr

        self.airfoil = AirfoilPlateModel()

    # ------------------------------------------------------------------
    # Grandeurs géométriques et énergétiques
    # ------------------------------------------------------------------

    @property
    def R(self):
        """Rayon extérieur du rotor (m)."""
        return self.r_min + self.a

    @property
    def AR(self):
        """Allongement d'une pale (envergure / corde)."""
        return self.a / self.b

    def get_I(self):
        """Moment d'inertie total du rotor (kg·m²)."""
        return self.hub.get_I() + self.N * (self.stick.get_I() + self.blade.get_I())

    def get_P_wind(self):
        """Puissance du vent traversant le disque du rotor : ½ ρ π R² V³ (W)."""
        return 0.5 * self.rho * np.pi * self.R**2 * self.V**3

    def tip_speed_ratio(self, omega):
        """Vitesse spécifique λ = ω R / V (sans unité)."""
        return omega * self.R / self.V

    # ------------------------------------------------------------------
    # Aérodynamique
    # ------------------------------------------------------------------

    def _flow_angles(self, omega, a, ap):
        """Angle du vent relatif phi et angle d'attaque alpha (rad)."""
        phi = np.arctan2(self.V * (1 - a), omega * self.r * (1 + ap))
        return phi, phi - self.beta

    def solve_bem(self, omega):
        """Résout les équations BEM pour la vitesse de rotation ``omega``.

        Pour chaque élément de pale, on cherche les facteurs d'induction
        axial ``a`` (le vent est ralenti à V(1-a)) et tangentiel ``a'``
        (la vitesse tangentielle vue par la pale est ωr(1+a')) qui égalent
        les efforts donnés par l'élément de pale et par la conservation de
        la quantité de mouvement. Modèle sans correction de bout de pale ni
        de Glauert ; ``a`` est borné à [0, 0,95].

        Retourne
        --------
        a, ap, phi, alpha : arrays
            Facteurs d'induction, angle du vent relatif et angle d'attaque
            (rad) en chaque point ``self.r``, cohérents entre eux.
        """
        omega = max(omega, 1e-6)

        sigma = self.N * self.b / (2 * np.pi * self.r)  # solidité locale
        AR = self.AR
        relax = self.bem_relaxation

        a = np.full_like(self.r, 0.2)
        ap = np.zeros_like(self.r)

        for _ in range(self.bem_max_iter):
            phi, alpha = self._flow_angles(omega, a, ap)

            Cl = self.airfoil.Cl(alpha, AR)
            Cd = self.airfoil.Cd(alpha, AR)

            # Coefficients des forces normale (axiale) et tangentielle.
            Cn = Cl * np.cos(phi) + Cd * np.sin(phi)
            Ct = Cl * np.sin(phi) - Cd * np.cos(phi)

            a_target = 1.0 / (1.0 + 4 * np.sin(phi)**2 / (sigma * Cn + 1e-12))
            ap_target = 1.0 / (4 * np.sin(phi) * np.cos(phi) / (sigma * Ct + 1e-12) - 1.0)

            a_target = np.clip(a_target, 0.0, 0.95)
            ap_target = np.clip(ap_target, -0.5, 1.0)

            err = max(np.max(np.abs(a_target - a)), np.max(np.abs(ap_target - ap)))

            # Sous-relaxation : on ne fait qu'une partie du pas.
            a = a + relax * (a_target - a)
            ap = ap + relax * (ap_target - ap)

            if err < self.convergence_epsilon:
                break

        # Angles recalculés avec les facteurs d'induction finaux.
        phi, alpha = self._flow_angles(omega, a, ap)
        return a, ap, phi, alpha

    def aerodynamic_torque(self, omega):
        """Couple aérodynamique total exercé par le vent sur le rotor (N·m)
        lorsque celui-ci tourne à la vitesse angulaire ``omega`` (rad/s)."""
        omega = max(omega, 1e-6)

        if self.wake_model == "none":
            # Vent non perturbé par le rotor.
            a = np.zeros_like(self.r)
            ap = np.zeros_like(self.r)
            phi, alpha = self._flow_angles(omega, a, ap)
        elif self.wake_model == "bem":
            a, ap, phi, alpha = self.solve_bem(omega)
        else:
            raise ValueError(f"Unknown wake model '{self.wake_model}'")

        # Vitesse relative vue par chaque élément de pale.
        Vax = self.V * (1 - a)
        Vtan = omega * self.r * (1 + ap)
        Vrel2 = Vax**2 + Vtan**2

        Cl = self.airfoil.Cl(alpha, self.AR)
        Cd = self.airfoil.Cd(alpha, self.AR)

        # Portance (⊥ au vent relatif) et traînée (∥ au vent relatif)
        # sur un élément de surface b·dr.
        q = 0.5 * self.rho * Vrel2 * self.b * self.dr
        dL = q * Cl
        dD = q * Cd

        # Projection sur la direction tangentielle (sens de rotation).
        dFt = dL * np.sin(phi) - dD * np.cos(phi)

        # Couple élémentaire puis somme sur les éléments et les pales.
        dQ = self.r * dFt
        return self.N * np.sum(dQ)

    def free_speed(self, omega_max=1e4):
        """Vitesse de rotation à vide (rad/s), solution de Q_aero(ω) = 0.

        Retourne 0 si l'éolienne ne démarre pas (couple de démarrage ≤ 0).
        """
        omega_lo = 1e-3
        if self.aerodynamic_torque(omega_lo) <= 0:
            return 0.0
        omega_hi = 1.0
        while self.aerodynamic_torque(omega_hi) > 0:
            omega_lo = omega_hi
            omega_hi *= 2
            if omega_hi > omega_max:
                return np.nan
        return brentq(self.aerodynamic_torque, omega_lo, omega_hi, xtol=1e-6)

    # ------------------------------------------------------------------
    # Dynamique et performances
    # ------------------------------------------------------------------

    def simulate(self, tmax=300, dt=0.01, load_torque=0.0, autostop=False,
                 equilibrium_tol=1e-5):
        """Simule la mise en rotation du rotor (méthode d'Euler explicite).

        On intègre  I dω/dt = Q_aero(ω) - Q_load  à partir de ω ≈ 0.

        Paramètres
        ----------
        tmax, dt : float
            Durée maximale et pas de temps (s).
        load_torque : float
            Couple résistant constant appliqué à l'arbre (N·m), p. ex. un frein.
        autostop : bool
            Arrête la simulation lorsque l'équilibre est atteint
            (|Q_net| < ``equilibrium_tol``) ou lorsque le rotor est bloqué
            (ω = 0 et couple net négatif).

        Retourne
        --------
        DynamicsResults
            Dictionnaire de tableaux : 'time', 'omega', 'Q_aero', 'Q_load',
            'Q_net', 'lambda_tip'.
        """
        omega = 0.01
        I = self.get_I()

        time, omega_hist = [], []
        Qaero_hist, Qload_hist, Qnet_hist, lambda_hist = [], [], [], []

        t = 0.
        while t <= tmax:
            Qaero = self.aerodynamic_torque(omega)
            Qload = load_torque
            Qnet = Qaero - Qload

            # On enregistre l'état à l'instant t (avant l'intégration).
            time.append(t)
            omega_hist.append(omega)
            Qaero_hist.append(Qaero)
            Qload_hist.append(Qload)
            Qnet_hist.append(Qnet)
            lambda_hist.append(self.tip_speed_ratio(omega))

            if autostop and t > 1:
                if abs(Qnet) < equilibrium_tol:
                    break  # équilibre atteint
                if omega == 0 and Qnet < 0:
                    break  # rotor bloqué : la charge est trop forte

            # Euler explicite ; un frein ne peut pas faire tourner à l'envers.
            omega = max(0., omega + (Qnet / I) * dt)
            t += dt

        results = DynamicsResults()
        results['time'] = np.array(time)
        results['omega'] = np.array(omega_hist)
        results['Q_aero'] = np.array(Qaero_hist)
        results['Q_load'] = np.array(Qload_hist)
        results['Q_net'] = np.array(Qnet_hist)
        results['lambda_tip'] = np.array(lambda_hist)
        return results

    def performance_curve(self, omega_min=0.1, omega_max=None, n=300,
                          load_torque=None):
        """Courbes de performance en régime permanent.

        Pour chaque vitesse ω de ``omega_min`` à ``omega_max``, calcule le
        couple aérodynamique Q, la puissance mécanique P = ωQ et le rendement
        η = P / P_vent (coefficient de puissance Cp).

        Si ``omega_max`` vaut None, il est choisi juste au-dessus de la vitesse
        à vide (au-delà, le couple est négatif et la courbe n'a plus d'intérêt).

        Si ``load_torque`` est donné, la puissance récupérée est limitée à
        ω · min(Q, Q_load).
        """
        if omega_max is None:
            omega_free = self.free_speed()
            omega_max = 1.05 * omega_free if np.isfinite(omega_free) and omega_free > omega_min else 30.

        omega = np.linspace(omega_min, omega_max, n)
        Q = np.array([self.aerodynamic_torque(w) for w in omega])

        if load_torque is None:
            P = omega * Q
        else:
            P = omega * np.minimum(Q, load_torque)

        results = PerformanceResults()
        results['omega'] = omega
        results['Q'] = Q
        results['P'] = P
        results['eta'] = P / self.get_P_wind()
        results['lambda_tip'] = self.tip_speed_ratio(omega)
        return results

    def load_curve(self, Q_load_min=0, Q_load_max=None, n=30, progress=True):
        """Courbe de charge : vitesse d'équilibre pour différents couples
        résistants (ce que l'on mesure avec un frein sur l'arbre).

        Pour chaque couple de charge, la mise en rotation est simulée
        jusqu'à l'équilibre. Par défaut, ``Q_load_max`` est le couple de
        démarrage (au-delà, l'éolienne ne tourne pas).

        Retourne
        --------
        LoadCurveResults
            'Q_load', 'omega' (vitesse d'équilibre), 'P' = ω·Q_load, 'eta'.
        """
        if Q_load_max is None:
            Q_load_max = self.aerodynamic_torque(1e-3)

        Q_loads = np.linspace(Q_load_min, Q_load_max, n)
        omega_eq = np.full(n, np.nan)
        P = np.full(n, np.nan)
        eta = np.full(n, np.nan)
        P_wind = self.get_P_wind()

        for i, Q_load in enumerate(Q_loads):
            results = self.simulate(load_torque=Q_load, autostop=True)
            omega_eq[i] = results["omega"][-1]
            P[i] = omega_eq[i] * Q_load
            eta[i] = P[i] / P_wind
            if progress:
                _progress(i + 1, n)

        curve = LoadCurveResults()
        curve["Q_load"] = Q_loads
        curve["omega"] = omega_eq
        curve["P"] = P
        curve["eta"] = eta
        return curve

    def plot_bem(self, omega):
        """Trace les grandeurs BEM le long de la pale pour une vitesse ω."""
        a, ap, phi, alpha = self.solve_bem(omega)
        fig, ax = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
        ax[0, 0].plot(self.r, a)
        ax[0, 0].set_title("Facteur d'induction axial $a(r)$")
        ax[0, 1].plot(self.r, ap)
        ax[0, 1].set_title("Facteur d'induction tangentiel $a'(r)$")
        ax[1, 0].plot(self.r, np.rad2deg(phi))
        ax[1, 0].set_title(r"Angle du vent relatif $\phi(r)$ (°)")
        ax[1, 1].plot(self.r, np.rad2deg(alpha))
        ax[1, 1].set_title(r"Angle d'attaque $\alpha(r)$ (°)")
        for x in ax.flat:
            x.set_xlabel("$r$ (m)")
            x.grid()
        return fig, ax


# =============================================================================
# Conteneurs de résultats
# =============================================================================

def _optimum(results, key, keys, argmax=np.nanargmax):
    """Extrait le point où ``results[key]`` est maximal."""
    i = argmax(results[key])
    return {k: results[k][i] for k in keys}


class PerformanceResults(dict):
    """Résultats de :meth:`WindTurbine_model.performance_curve`."""

    _KEYS = ('omega', 'P', 'eta')

    @property
    def optimum_power(self):
        """Point de puissance maximale : {'omega', 'P', 'eta'}."""
        return _optimum(self, 'P', self._KEYS)

    @property
    def optimum_efficiency(self):
        """Point de rendement maximal : {'omega', 'P', 'eta'}.

        Comme P_vent ne dépend pas de ω, c'est le même point que
        :attr:`optimum_power`."""
        return _optimum(self, 'eta', self._KEYS)

    def plot(self):
        fig, ax = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
        ax[0].plot(self['omega'], self['Q'])
        ax[0].set_title("Couple aérodynamique Q(ω)")
        ax[0].set_ylabel("Q (N·m)")
        ax[1].plot(self['omega'], self['P'])
        ax[1].set_title("Puissance P(ω)")
        ax[1].set_ylabel("P (W)")
        ax[2].plot(self['omega'], 100 * self['eta'])
        ax[2].set_title("Rendement η(ω)")
        ax[2].set_ylabel("η (%)")
        for a in ax:
            a.set_xlabel("ω (rad/s)")
            a.axhline(0, color='k', lw=0.5)
            a.grid()
        return fig, ax


class DynamicsResults(dict):
    """Résultats de :meth:`WindTurbine_model.simulate`."""

    @property
    def omega_final(self):
        return self['omega'][-1]

    @property
    def Qaero_final(self):
        return self['Q_aero'][-1]

    @property
    def Qload_final(self):
        return self['Q_load'][-1]

    def plot(self):
        fig, ax = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
        ax[0, 0].plot(self['time'], self['omega'])
        ax[0, 0].set_title("Vitesse angulaire")
        ax[0, 0].set_ylabel("ω (rad/s)")
        ax[0, 1].plot(self['time'], self['Q_aero'], label='Q aéro')
        ax[0, 1].plot(self['time'], self['Q_load'], label='Q charge')
        ax[0, 1].legend()
        ax[0, 1].set_title("Couples")
        ax[0, 1].set_ylabel("Q (N·m)")
        ax[1, 0].plot(self['time'], self['Q_net'])
        ax[1, 0].set_title("Couple net")
        ax[1, 0].set_ylabel("Q net (N·m)")
        ax[1, 1].plot(self['time'], self['lambda_tip'])
        ax[1, 1].set_title("Vitesse spécifique (TSR)")
        ax[1, 1].set_ylabel("λ")
        for a in ax.flat:
            a.set_xlabel("t (s)")
            a.grid()
        return fig, ax


class LoadCurveResults(dict):
    """Résultats de :meth:`WindTurbine_model.load_curve`."""

    _KEYS = ("Q_load", "omega", "P", "eta")

    @property
    def optimum_efficiency(self):
        return _optimum(self, "eta", self._KEYS)

    @property
    def optimum_power(self):
        return _optimum(self, "P", self._KEYS)

    def plot(self):
        fig, ax = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
        ax[0].plot(self["omega"], self["Q_load"])
        ax[0].set_ylabel("Q charge (N·m)")
        ax[0].set_title("Couple de charge")
        ax[1].plot(self["omega"], self["P"])
        ax[1].set_ylabel("P (W)")
        ax[1].set_title("Puissance")
        ax[2].plot(self["omega"], 100 * self["eta"])
        ax[2].set_ylabel("η (%)")
        ax[2].set_title("Rendement")
        for a in ax:
            a.set_xlabel("ω (rad/s)")
            a.grid()
        return fig, ax


# =============================================================================
# Optimisation de la géométrie
# =============================================================================

class Optimizer:
    """Balayage de la corde ``b`` et de l'angle de calage ``beta``.

    Pour chaque couple (beta, b), une éolienne est construite avec
    ``turbine_class(b=b, beta=beta, **turbine_kwargs)`` puis on calcule :

    * sa vitesse à vide ω_free (sans charge) ;
    * son point de fonctionnement optimal (puissance maximale) : ω_opt,
      P_opt, η_opt et λ_opt.

    Paramètres
    ----------
    B : array
        Cordes à tester (m).
    Beta : array
        Angles de calage à tester (degrés).
    objective : {'power', 'efficiency', 'omega'}
        Critère utilisé par :attr:`optimum` pour désigner la meilleure
        géométrie : puissance maximale, rendement maximal, ou vitesse de
        rotation à vide maximale.
    **turbine_kwargs
        Autres paramètres passés au constructeur (a, N, V, wake_model, ...).
    """

    OBJECTIVES = ("power", "efficiency", "omega")

    def __init__(self, turbine_class, B=np.linspace(0.01, 0.30, 20),
                 Beta=np.linspace(0, 30, 16), objective="efficiency",
                 **turbine_kwargs):
        if objective not in self.OBJECTIVES:
            raise ValueError(f"Unknown objective '{objective}'")

        self.turbine_class = turbine_class
        self.B = np.asarray(B)
        self.Beta = np.asarray(Beta)
        self.objective = objective
        self.turbine_kwargs = turbine_kwargs

        # Cartes 2D indexées [i_beta, j_b].
        shape = (len(self.Beta), len(self.B))
        self.omega_opt_map = np.full(shape, np.nan)
        self.P_opt_map = np.full(shape, np.nan)
        self.eta_opt_map = np.full(shape, np.nan)
        self.lambda_opt_map = np.full(shape, np.nan)
        self.omega_free_map = np.full(shape, np.nan)

    def run(self, progress=True):
        """Calcule toutes les cartes. Retourne ``self``."""
        total = len(self.Beta) * len(self.B)
        count = 0

        for i, beta in enumerate(self.Beta):
            for j, b in enumerate(self.B):
                turbine = self.turbine_class(b=b, beta=beta, **self.turbine_kwargs)

                self.omega_free_map[i, j] = turbine.free_speed()

                opt = turbine.performance_curve().optimum_power
                self.omega_opt_map[i, j] = opt["omega"]
                self.P_opt_map[i, j] = opt["P"]
                self.eta_opt_map[i, j] = opt["eta"]
                self.lambda_opt_map[i, j] = turbine.tip_speed_ratio(opt["omega"])

                count += 1
                if progress:
                    _progress(count, total)

        return self

    @property
    def optimum(self):
        """Meilleure géométrie selon ``objective`` (dictionnaire)."""
        target = {
            "power": self.P_opt_map,
            "efficiency": self.eta_opt_map,
            "omega": self.omega_free_map,
        }[self.objective]

        i, j = np.unravel_index(np.nanargmax(target), target.shape)

        return {
            "beta": self.Beta[i],
            "b": self.B[j],
            "omega_free": self.omega_free_map[i, j],
            "omega_opt": self.omega_opt_map[i, j],
            "P_opt": self.P_opt_map[i, j],
            "eta_opt": self.eta_opt_map[i, j],
            "lambda_opt": self.lambda_opt_map[i, j],
        }

    def show(self):
        """Affiche les cartes 2D en fonction de b et beta."""
        BB, BETA = np.meshgrid(self.B, self.Beta)
        fig, axes = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)

        maps = [
            (axes[0, 0], 100 * self.eta_opt_map, "η max (%)", "viridis"),
            (axes[0, 1], self.P_opt_map, "P max (W)", "inferno"),
            (axes[0, 2], self.omega_free_map, r"$\omega_{\rm free}$ à vide (rad/s)", "magma"),
            (axes[1, 0], self.lambda_opt_map, r"$\lambda_{\rm opt}$", "plasma"),
            (axes[1, 1], self.omega_opt_map, r"$\omega_{\rm opt}$ (rad/s)", "cividis"),
        ]
        best = self.optimum
        for ax, data, title, cmap in maps:
            pcm = ax.pcolormesh(BB, BETA, data, shading="nearest", cmap=cmap)
            ax.plot(best["b"], best["beta"], "w*", ms=14, mec="k")
            ax.set_title(title)
            ax.set_xlabel("b (m)")
            ax.set_ylabel("β (°)")
            fig.colorbar(pcm, ax=ax)

        axes[1, 2].axis("off")
        axes[1, 2].text(
            0.05, 0.5,
            f"Optimum ({self.objective}) :\n"
            f"  β = {best['beta']:.1f}°\n"
            f"  b = {100 * best['b']:.1f} cm\n"
            f"  ω à vide = {best['omega_free']:.1f} rad/s\n"
            f"  ω opt = {best['omega_opt']:.1f} rad/s\n"
            f"  P max = {best['P_opt']:.3g} W\n"
            f"  η max = {100 * best['eta_opt']:.1f} %\n"
            f"  λ opt = {best['lambda_opt']:.2f}",
            fontsize=13, family="monospace", va="center",
        )
        return fig, axes
