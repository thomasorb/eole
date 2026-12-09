import numpy as np
import matplotlib.pyplot as plt
from IPython.display import clear_output

def _progress(current, total):
    frac = current / total
    width = 40
    n = int(width * frac)
    bar = "█" * n + "·" * (width - n)
    clear_output(wait=True)
    print(f"[{bar}] {100 * frac:5.1f}% ({current}/{total})")

import numpy as np


class AirfoilPlateModel:

    def __init__(self):

        from scipy.interpolate import RegularGridInterpolator

        self._cl_interp = RegularGridInterpolator(
            (self.AR_VALUES, self.ALPHA_VALUES),
            self.CL_TABLE,
            bounds_error=False,
            fill_value=None
        )
        
        self._cd_interp = RegularGridInterpolator(
            (self.AR_VALUES, self.ALPHA_VALUES),
            self.CD_TABLE,
            bounds_error=False,
            fill_value=None
        )

    AR_VALUES = np.array([
        0.4, 0.6, 1.0, 1.6,
        2.5, 3.6, 6.0, 9.0
    ])

    ALPHA_VALUES = np.array([
         0, 25, 35, 45,
        55, 65, 75, 90
    ])

    CL_TABLE = np.array([

        [-0.15,0.62,0.65,0.66,0.62,0.50,0.33,0.00],
        [-0.10,0.70,0.85,0.92,0.92,0.55,0.20,0.00],
        [-0.05,0.88,1.05,0.72,0.55,0.40,0.18,0.00],
        [-0.02,0.82,0.65,0.68,0.60,0.48,0.18,0.00],
        [ 0.00,0.63,0.78,0.72,0.60,0.42,0.18,0.12],
        [ 0.00,0.75,0.86,0.84,0.70,0.56,0.22,0.02],
        [ 0.00,0.65,0.65,0.65,0.62,0.50,0.20,0.00],
        [ 0.00,0.62,0.67,0.64,0.60,0.48,0.16,0.00],

    ])

    CD_TABLE = np.array([

        [0.08,0.42,0.52,0.60,0.78,0.88,0.99,1.03],
        [0.05,0.40,0.50,0.89,0.76,0.84,0.99,1.05],
        [0.07,0.42,0.67,0.62,0.75,0.88,1.05,1.12],
        [0.05,0.42,0.50,0.58,0.68,0.82,0.98,1.03],
        [0.06,0.36,0.55,0.64,0.78,0.88,1.04,1.08],
        [0.05,0.35,0.58,0.67,0.80,0.92,1.05,1.15],
        [0.04,0.34,0.55,0.62,0.76,0.90,1.12,1.16],
        [0.06,0.38,0.60,0.66,0.78,0.90,1.14,1.18]

    ])

    def _interp(self, alpha_deg, AR, table):

        alpha_deg = np.clip(
            alpha_deg,
            self.ALPHA_VALUES.min(),
            self.ALPHA_VALUES.max()
        )

        vals_vs_AR = np.array([
            np.interp(
                alpha_deg,
                self.ALPHA_VALUES,
                row
            )
            for row in table
        ])

        AR = np.clip(
            AR,
            self.AR_VALUES.min(),
            self.AR_VALUES.max()
        )
        
        return np.interp(
            AR,
            self.AR_VALUES,
            vals_vs_AR
        )
    def Cl(self, alpha, AR):
    
        alpha_deg = np.abs(np.rad2deg(alpha))
    
        pts = np.column_stack([
            np.full_like(alpha_deg, AR, dtype=float),
            alpha_deg
        ])
    
        return (
            np.sign(alpha)
            * self._cl_interp(pts)
        )
    
    def Cd(self, alpha, AR):
    
        alpha_deg = np.abs(np.rad2deg(alpha))
    
        pts = np.column_stack([
            np.full_like(alpha_deg, AR, dtype=float),
            alpha_deg
        ])

        return self._cd_interp(pts)

    def plot(self):

        alpha = np.linspace(-90, 90, 500)

        fig, ax = plt.subplots(
            1, 2,
            figsize=(12,5),
            constrained_layout=True
        )

        for AR in self.AR_VALUES:

            cl = self.Cl(alpha*np.pi/180, AR)
            cd = self.Cd(alpha*np.pi/180, AR)

            ax[0].plot(
                alpha,
                cl,
                label=f"AR={AR}"
            )

            ax[1].plot(
                alpha,
                cd,
                label=f"AR={AR}"
            )

        ax[0].set_title("Cl")
        ax[1].set_title("Cd")

        ax[0].grid()
        ax[1].grid()

        ax[0].legend()

        return fig, ax


def cylinder_inertia_moment(M, R):
    return 0.5 * M * R**2

def plate_inertia_moment(M, a, b):
    return 1./12 * M * (a**2 + b**2)

def inertia_axis_shift(M, h):
    return M * h**2
    

class Cylinder_model(object):
    def __init__(self, M, R, l):
        self.M = M
        self.R = R
        self.l = l
        
    def get_V(self):
        return np.pi * self.R**2 * self.l

    def get_I(self, h=0):
        return cylinder_inertia_moment(self.M, self.R) + inertia_axis_shift(self.M, h)

    def get_rho(self):
        return M / self.get_V()

class Hub_model(object):
    def __init__(self, M, R1, R2, l1, l2):
        self.M = M
        self.R1 = R1
        self.R2 = R2
        self.l1 = l1
        self.l2 = l2

        self.C1 = Cylinder_model(np.nan, self.R1, self.l1)
        self.C2 = Cylinder_model(np.nan, self.R2, self.l2)

        self.rho = self.M / self.get_V()
        M1 = self.rho * self.C1.get_V()
        M2 = self.rho * self.C2.get_V()
        self.C1.M = float(M1)
        self.C2.M = float(M2)

    def get_V(self):
        return self.C1.get_V() + self.C2.get_V()
        

    def get_I(self):
        return self.C1.get_I() + self.C2.get_I()  
    
class Plate_model(object):
    def __init__(self, M, a, b, r_min):
        self.a = a
        self.b = b
        self.r_min = r_min
        self.M = M
        self.h = self.a/2. + self.r_min

    def get_S(self):
        return self.a * self.b

    def get_I(self):
        return plate_inertia_moment(self.M, self.a, self.b) + inertia_axis_shift(self.M, self.h)

class CardBoardPlate_model(Plate_model):
    def __init__(self, a, b, r_min):
        sigma_cardboard = 12.1e-3/(28e-2*6e-2) # kg/m^2
        M = sigma_cardboard * (a * b)
        super().__init__(M, a, b, r_min)
    
class WindTurbine_model(object):

    convergence_epsilon=1e-3
    blade_sampling = 10
    hub = Hub_model(26.2e-3 , 54e-3/2, 31e-3/2, 1.5e-2, 3e-2)
    stick = Plate_model(7e-3, 11.7e-2, 1e-2, 54e-3/2)
    
    def __init__(self, a=0.28, b=0.06, beta=15, N=3, r_min=0.05, V=13.0, rho=1.18, wake_model='bem'):
        self.wake_model = wake_model
        self.a = a
        self.b = b
        self.N = N
        self.r_min = r_min
        self.V = V
        self.rho = rho
        self.beta = np.deg2rad(beta)

        self.blade = CardBoardPlate_model(self.a, self.b, self.r_min)

        self.r = np.linspace(0, self.a, self.blade_sampling) + self.r_min
        self.dr = self.r[1] - self.r[0]

        self.airfoil = AirfoilPlateModel()

    def get_I(self):
        return self.hub.get_I() + self.N * (self.stick.get_I() + self.blade.get_I())

    def get_P_wind(self):
        return 0.5 * self.rho * np.pi * (self.r_min + self.a)**2 * self.V**3

    def solve_bem(self, omega):

        if omega <= 0:
            omega = 1e-6
    
        # solidité locale
        sigma = self.N * self.b / (2*np.pi*self.r)
    
        a = np.full_like(self.r, 0.2)
        ap = np.zeros_like(self.r)
    
        for _ in range(100):
    
            phi = np.arctan2(
                self.V * (1 - a),
                (omega * self.r * (1 + ap))
            )
    
            alpha = phi - self.beta
    
            AR = self.a / self.b

            Cl = self.airfoil.Cl(alpha, AR)
            Cd = self.airfoil.Cd(alpha, AR)
    
            Cn = (
                Cl*np.cos(phi)
                + Cd*np.sin(phi)
            )
    
            Ct = (
                Cl*np.sin(phi)
                - Cd*np.cos(phi)
            )
    
            a_new = 1.0 / (
                1.0 +
                4*np.sin(phi)**2 /
                (sigma * Cn + 1e-12)
            )
    
            ap_new = 1.0 / (
                (
                    4*np.sin(phi)*np.cos(phi)
                    /(sigma * Ct + 1e-12)
                ) - 1.0
            )
    
            a_new = np.clip(a_new, 0.0, 0.95)
            ap_new = np.clip(ap_new, -0.5, 1.0)
    
            err = max(
                np.max(np.abs(a_new-a)),
                np.max(np.abs(ap_new-ap))
            )
    
            a = a_new
            ap = ap_new
    
            if err < self.convergence_epsilon:
                break
    
        return a, ap, phi, alpha

    def aerodynamic_torque(self, omega):
    
        if omega <= 0:
            omega = 1e-6
    
        # ==========================
        # Modèle sans sillage
        # ==========================
    
        if self.wake_model == "none":
    
            phi = np.arctan2(
                self.V, (omega * self.r)
            )
    
            alpha = phi - self.beta
    
            AR = self.a / self.b

            Cl = self.airfoil.Cl(alpha, AR)
            Cd = self.airfoil.Cd(alpha, AR)
    
            Vrel = np.sqrt(
                self.V**2 +
                (omega * self.r)**2
            )
    
        # ==========================
        # BEM radial
        # ==========================
    
        elif self.wake_model == "bem":
    
            a, ap, phi, alpha = self.solve_bem(omega)
    
            Vax = self.V * (1 - a)
    
            Vtan = omega * self.r * (1 + ap)
    
            Vrel = np.sqrt(
                Vax**2 +
                Vtan**2
            )
    
            AR = self.a / self.b

            Cl = self.airfoil.Cl(alpha, AR)
            Cd = self.airfoil.Cd(alpha, AR)
    
        else:
    
            raise ValueError(
                f"Unknown wake model '{self.wake_model}'"
            )
    
        # ==========================
        # Forces aérodynamiques
        # ==========================

        
        dL = (
            0.5
            * self.rho
            * Vrel**2
            * Cl
            * self.b
            * self.dr
        )
    
        dD = (
            0.5
            * self.rho
            * Vrel**2
            * Cd
            * self.b
            * self.dr
        )
    
        dFt = (
            dL * np.sin(phi)
            - dD * np.cos(phi)
        )
    
        dQ = self.r * dFt
    
        return self.N * np.sum(dQ)



    def simulate(
        self,
        tmax=300,
        dt=0.01,
        load_torque=0.0,
        autostop=False,
        equilibrium_tol=1e-5,
    ):
    
        omega = 0.01
    
        I = self.get_I()
    
        results = DynamicsResults()
    
        time = []
        omega_hist = []
    
        Qaero_hist = []
        Qload_hist = []
        Qnet_hist = []
    
        lambda_hist = []
    
        t = 0
    
        while t <= tmax:
    
            Qaero = self.aerodynamic_torque(omega)
    
            Qload = load_torque
    
            Qnet = Qaero - Qload
    
            omega += (Qnet/I)*dt
            omega = max(0, omega)
    
            R = self.r_min + self.a
    
            lambda_tip = (
                omega * R / self.V
            )
    
            time.append(t)
    
            omega_hist.append(omega)
    
            Qaero_hist.append(Qaero)
            Qload_hist.append(Qload)
            Qnet_hist.append(Qnet)
    
            lambda_hist.append(lambda_tip)
    
            if (
                autostop
                and t > 1
                and abs(Qnet) < equilibrium_tol
            ):
                break
    
            t += dt
    
        results['time'] = np.array(time)
    
        results['omega'] = np.array(omega_hist)
    
        results['Q_aero'] = np.array(Qaero_hist)
        results['Q_load'] = np.array(Qload_hist)
        results['Q_net'] = np.array(Qnet_hist)
    
        results['lambda_tip'] = np.array(lambda_hist)
    
        return results

    def performance_curve(
        self,
        omega_min=0.1,
        omega_max=30,
        n=300,
        load_torque=None,
    ):
    
        omega = np.linspace(
            omega_min,
            omega_max,
            n
        )
    
        Q = np.array([
            self.aerodynamic_torque(w)
            for w in omega
        ])
    
        if load_torque is None:
    
            P = omega * Q
    
        else:
    
            P = omega * np.minimum(
                Q,
                load_torque
            )
    
        Pwind = self.get_P_wind()
    
        eta = P / Pwind
    
        results = PerformanceResults()
    
        results['omega'] = omega
        results['Q'] = Q
        results['P'] = P
        results['eta'] = eta
    
        return results

    def load_curve(
        self,
        Q_load_min=0,
        Q_load_max=None,
        n=30,
        progress=True,
    ):
    
        if Q_load_max is None:
    
            Q_load_max = (
                1.* self.aerodynamic_torque(1e-3)
            )
    
        Q_loads = np.linspace(
            Q_load_min,
            Q_load_max,
            n
        )
    
        omega_eq = np.full(n, np.nan)
        P = np.full(n, np.nan)
        eta = np.full(n, np.nan)
    
        P_wind = self.get_P_wind()
    
        for i, Q_load in enumerate(Q_loads):
    
            results = self.simulate(
                load_torque=Q_load,
                autostop=True,
            )
    
            omega = results["omega"][-1]
    
            omega_eq[i] = omega
    
            P[i] = omega * Q_load
    
            eta[i] = P[i] / P_wind
    
            if progress:
                _progress(i+1, n)
    
        curve = LoadCurveResults()
    
        curve["Q_load"] = Q_loads
        curve["omega"] = omega_eq
    
        curve["P"] = P
        curve["eta"] = eta
    
        return curve



    def plot_bem(self, omega):

        a, ap, phi, alpha = self.solve_bem(omega)
    
        fig, ax = plt.subplots(2,2, figsize=(10,8))
    
        ax[0,0].plot(self.r, a)
        ax[0,0].set_title("a(r)")
    
        ax[0,1].plot(self.r, ap)
        ax[0,1].set_title("a'(r)")
    
        ax[1,0].plot(self.r, np.rad2deg(phi))
        ax[1,0].set_title("phi(r)")
    
        ax[1,1].plot(self.r, np.rad2deg(alpha))
        ax[1,1].set_title("alpha(r)")
    
        plt.tight_layout()



class PerformanceResults(dict):

    @property
    def optimum_power(self):

        i = np.argmax(self['P'])

        return {
            'omega': self['omega'][i],
            'P': self['P'][i],
            'eta': self['eta'][i],
        }

    @property
    def optimum_efficiency(self):

        i = np.argmax(self['eta'])

        return {
            'omega': self['omega'][i],
            'P': self['P'][i],
            'eta': self['eta'][i],
        }

    def plot(self):

        fig, ax = plt.subplots(
            1,3,
            figsize=(14,4),
            constrained_layout=True
        )

        ax[0].plot(
            self['omega'],
            self['Q']
        )

        ax[0].set_title("Q(ω)")

        ax[1].plot(
            self['omega'],
            self['P']
        )

        ax[1].set_title("P(ω)")

        ax[2].plot(
            self['omega'],
            100*self['eta']
        )

        ax[2].set_title("η(ω)")

        return fig, ax


class DynamicsResults(dict):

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

        fig, ax = plt.subplots(
            2, 2,
            figsize=(10,8),
            constrained_layout=True
        )

        ax[0,0].plot(
            self['time'],
            self['omega']
        )
        ax[0,0].set_title("ω")

        ax[0,1].plot(
            self['time'],
            self['Q_aero'],
            label='Q aero'
        )

        ax[0,1].plot(
            self['time'],
            self['Q_load'],
            label='Q load'
        )

        ax[0,1].legend()
        ax[0,1].set_title("Couples")

        ax[1,0].plot(
            self['time'],
            self['Q_net']
        )
        ax[1,0].set_title("Q net")

        ax[1,1].plot(
            self['time'],
            self['lambda_tip']
        )
        ax[1,1].set_title("TSR")

        return fig, ax


class LoadCurveResults(dict):

    @property
    def optimum_efficiency(self):

        i = np.nanargmax(self["eta"])

        return {
            "Q_load": self["Q_load"][i],
            "omega": self["omega"][i],
            "P": self["P"][i],
            "eta": self["eta"][i],
        }

    @property
    def optimum_power(self):

        i = np.nanargmax(self["P"])

        return {
            "Q_load": self["Q_load"][i],
            "omega": self["omega"][i],
            "P": self["P"][i],
            "eta": self["eta"][i],
        }

    def plot(self):

        fig, ax = plt.subplots(
            1,
            3,
            figsize=(14,4),
            constrained_layout=True
        )

        ax[0].plot(
            self["omega"],
            self["Q_load"],
            
        )

        ax[0].set_ylabel("Q load")
        ax[0].set_xlabel("ω")
        ax[0].set_title("Qload(ω)")
        ax[0].grid()

        ax[1].plot(
            self["omega"],
            self["P"]
        )

        ax[1].set_xlabel("ω")
        ax[1].set_ylabel("P")
        ax[1].set_title("Puissance")
        ax[1].grid()

        ax[2].plot(
            self["omega"],
            100*self["eta"]
        )

        ax[2].set_xlabel("ω")
        ax[2].set_ylabel("η (%)")
        ax[2].set_title("Rendement")
        ax[2].grid()

        return fig, ax

class Optimizer:

    def __init__(
        self,
        turbine_class,
        B=np.linspace(0.01, 0.30, 20),
        Beta=np.linspace(0, 30, 16),
        objective="efficiency",
        **turbine_kwargs
    ):

        self.turbine_class = turbine_class

        self.B = np.asarray(B)
        self.Beta = np.asarray(Beta)

        self.objective = objective

        self.turbine_kwargs = turbine_kwargs

        shape = (len(self.Beta), len(self.B))

        self.omega_opt_map = np.full(shape, np.nan)
        self.P_opt_map = np.full(shape, np.nan)
        self.eta_opt_map = np.full(shape, np.nan)
        self.lambda_opt_map = np.full(shape, np.nan)
        self.omega_free_map = np.full(shape, np.nan)

    def _progress(self, current, total):

        frac = current / total
        width = 40

        n = int(width * frac)

        bar = (
            "█" * n
            + "·" * (width - n)
        )

        clear_output(wait=True)

        print(
            f"[{bar}] "
            f"{100*frac:5.1f}% "
            f"({current}/{total})"
        )

    def run(self):

        total = len(self.Beta) * len(self.B)
        count = 0

        for i, beta in enumerate(self.Beta):

            for j, b in enumerate(self.B):

                turbine = self.turbine_class(
                    b=b,
                    beta=beta,
                    **self.turbine_kwargs
                )

                free = turbine.simulate(
                    load_torque=0,
                    autostop=True,
                )

                self.omega_free_map[i,j] = free["omega"][-1]

                perf = turbine.performance_curve()

                if self.objective == "power":

                    opt = perf.optimum_power
                
                elif self.objective == "efficiency":
                
                    opt = perf.optimum_efficiency
                
                elif self.objective == "omega":
                
                    iopt = np.argmax(perf["omega"])
                
                    opt = {
                        "omega": perf["omega"][iopt],
                        "P": perf["P"][iopt],
                        "eta": perf["eta"][iopt],
                    }
                
                else:
                
                    raise ValueError(
                        f"Unknown objective '{self.objective}'"
                    )
                self.omega_opt_map[i, j] = opt["omega"]
                self.P_opt_map[i, j] = opt["P"]
                self.eta_opt_map[i, j] = opt["eta"]

                R = turbine.r_min + turbine.a

                self.lambda_opt_map[i, j] = (
                    opt["omega"] * R / turbine.V
                )

                count += 1
                self._progress(count, total)

        return self

    @property
    def optimum(self):

        if self.objective == "power":

            idx = np.unravel_index(
                np.nanargmax(self.P_opt_map),
                self.P_opt_map.shape
            )
        
        elif self.objective == "efficiency":
        
            idx = np.unravel_index(
                np.nanargmax(self.eta_opt_map),
                self.eta_opt_map.shape
            )
        
        elif self.objective == "omega":
        
            idx = np.unravel_index(
                np.nanargmax(self.omega_opt_map),
                self.omega_opt_map.shape
            )
        
        else:
        
            raise ValueError(
                f"Unknown objective '{self.objective}'"
            )

        i, j = idx

        return {
            "beta": self.Beta[i],
            "b": self.B[j],
            "omega_opt": self.omega_opt_map[i, j],
            "P_opt": self.P_opt_map[i, j],
            "eta_opt": self.eta_opt_map[i, j],
            "lambda_opt": self.lambda_opt_map[i, j],
        }

    def show(self):

        BB, BETA = np.meshgrid(
            self.B,
            self.Beta
        )

        fig, axes = plt.subplots(
            2, 3,
            figsize=(15, 10),
            constrained_layout=True
        )

        pcm = axes[0,0].pcolormesh(
            BB,
            BETA,
            self.eta_opt_map,
            shading="nearest",
            cmap="viridis"
        )

        axes[0,0].set_title("η max")
        axes[0,0].set_xlabel("b")
        axes[0,0].set_ylabel("β (deg)")
        fig.colorbar(pcm, ax=axes[0,0])

        pcm = axes[0,1].pcolormesh(
            BB,
            BETA,
            self.P_opt_map,
            shading="nearest",
            cmap="inferno"
        )

        axes[0,1].set_title("P max")
        axes[0,1].set_xlabel("b")
        axes[0,1].set_ylabel("β (deg)")
        fig.colorbar(pcm, ax=axes[0,1])

        pcm = axes[1,0].pcolormesh(
            BB,
            BETA,
            self.lambda_opt_map,
            shading="nearest",
            cmap="plasma"
        )

        axes[1,0].set_title("λ opt")
        axes[1,0].set_xlabel("b")
        axes[1,0].set_ylabel("β (deg)")
        fig.colorbar(pcm, ax=axes[1,0])

        pcm = axes[1,1].pcolormesh(
            BB,
            BETA,
            self.omega_opt_map,
            shading="nearest",
            cmap="cividis"
        )

        axes[1,1].set_title("ω opt")
        axes[1,1].set_xlabel("b")
        axes[1,1].set_ylabel("β (deg)")
        fig.colorbar(pcm, ax=axes[1,1])

        pcm = axes[0,2].pcolormesh(
            BB,
            BETA,
            self.omega_free_map,
            shading="nearest",
            cmap="magma"
        )
        
        axes[0,2].set_title(r"$\omega_{\rm free}$")
        axes[0,2].set_xlabel("b")
        axes[0,2].set_ylabel(r"$\beta$")
        
        fig.colorbar(
            pcm,
            ax=axes[0,2]
        )

        return fig, axes