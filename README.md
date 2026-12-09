# Éole — modélisation d'une petite éolienne à pales planes

Modèle numérique (Python) d'une éolienne de laboratoire à **pales planes en carton**,
placée devant un ventilateur. Il permet de :

* calculer le **couple aérodynamique** exercé par le vent en fonction de la vitesse de rotation ;
* **simuler la mise en rotation** du rotor (avec ou sans frein) ;
* tracer les **courbes de performance** : couple, puissance et rendement ;
* **comparer** le modèle aux mesures faites au frein ;
* **optimiser la géométrie** des pales (largeur et angle de calage) pour maximiser la puissance,
  le rendement ou la vitesse de rotation.

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| [`eollib.py`](eollib.py) | Le module de modélisation (classes du modèle, simulation, optimisation). |
| [`simulation.ipynb`](simulation.ipynb) | Notebook principal : utilisation de `eollib`, comparaison avec l'expérience et **optimisation de la puissance / du rendement / de la vitesse**. |
| [`prototype.ipynb`](prototype.ipynb) | Premiers essais : un modèle simple et autonome (sans `eollib`), utile pour comprendre le principe. |
| [`LICENSE`](LICENSE) | Licence GNU GPL v3. |

## Installation

Il faut Python ≥ 3.9 avec :

```bash
pip install numpy scipy matplotlib ipython jupyterlab
```

ou, avec conda :

```bash
conda install numpy scipy matplotlib ipython jupyterlab
```

Ouvrir ensuite les notebooks avec Jupyter, depuis le dossier du dépôt (pour que `import eollib` fonctionne) :

```bash
jupyter lab
```

## Utilisation rapide

```python
import eollib

# Éolienne : 3 pales de 28 cm × 6 cm, calées à 15°, vent de 3 m/s, modèle BEM
t = eollib.WindTurbine_model(a=0.28, b=0.06, beta=15, N=3, V=3.0, wake_model="bem")

t.aerodynamic_torque(10.0)        # couple (N·m) à ω = 10 rad/s
t.free_speed()                    # vitesse à vide (rad/s)

res = t.simulate(tmax=20, load_torque=0.005)   # mise en rotation avec un frein de 5 mN·m
res.plot()

perf = t.performance_curve()      # Q(ω), P(ω), η(ω)
perf.plot()
perf.optimum_power                # {'omega': ..., 'P': ..., 'eta': ...}

# Balayage de la corde b et du calage beta
opt = eollib.Optimizer(eollib.WindTurbine_model,
                       B=[0.1, 0.2, 0.3], Beta=[10, 20, 30],
                       objective="power", a=0.30, V=3.0)
opt.run()
opt.show()
opt.optimum
```

## Modèle mathématique

Le modèle suit la progression des trois laboratoires *Éolienne* (Ondes et physique moderne,
203-NYC-05) : un modèle analytique simple (labo 1), puis la mesure de la puissance au frein de
Prony (labo 2) et du rendement (labo 3). Le module `eollib` reprend ces équations et les
généralise (intégration le long de la pale, traînée, ralentissement du vent).

### Géométrie et notations

```
          axe de rotation
               │
     ┌─────────┼─────────┐
     │  moyeu  │         │◄── r_min ──►◄──────── a ────────►
     └─────────┼─────────┘             ┌───────────────────┐  ▲
               │                       │       pale        │  b (corde)
               │                       └───────────────────┘  ▼
               │◄─────── r_c (centre de la pale) ───────►│
               │◄──────────────────── R = r_min + a (bout de pale) ──►
```

| Symbole | Code | Signification | Défaut |
|---|---|---|---|
| $a$ | `a` | longueur (envergure) d'une pale | 0,28 m |
| $b$ | `b` | largeur (corde) d'une pale | 0,06 m |
| $A = ab$ | | surface d'une pale | |
| $AR = a/b$ | `AR` | allongement (*aspect ratio*) | |
| $\beta$ | `beta` | inclinaison (calage) de la pale par rapport au plan de rotation (notée θ dans les tableaux des labos) | 15° |
| $N$ | `N` | nombre de pales | 3 |
| $r_{\min}$ | `r_min` | distance de l'axe au début de la pale | 0,05 m |
| $r_c$ | | distance de l'axe au centre de la pale, $r_{\min} + a/2$ (notée $R$ au labo 1) | |
| $R$ | `R` | distance de l'axe au bout des pales, $r_{\min} + a$ (notée $L$ aux labos 1 et 3) | |
| $v$ | `V` | vitesse du vent | 13 m/s |
| $\rho$ | `rho` | masse volumique de l'air (25 °C, 1 atm) | 1,18 kg/m³ |
| $\omega$ | `omega` | vitesse angulaire du rotor (rad/s) | |
| $\varphi$ | `phi` | angle du vent relatif par rapport au plan de rotation | |
| $\alpha$ | `alpha` | angle d'attaque, $\alpha = \varphi - \beta$ | |
| $\tau$ ou $Q$ | `Q` | moment de force (couple), N·m | |
| $I$ | `get_I()` | moment d'inertie du rotor | |
| $\lambda$ | `lambda_tip` | vitesse spécifique en bout de pale, $\omega R / v$ | |

> Les labos utilisent aussi la lettre α pour l'**accélération angulaire**. Ici, α désigne
> toujours l'angle d'attaque, et l'accélération angulaire est notée $\dot\omega = d\omega/dt$.

### 1. Force du vent et portance (labo 1)

Un vent de vitesse $v$ traversant une surface $A$ sur une longueur $l$ (volume $Al$) transporte
l'énergie cinétique $E_w = \tfrac12 \rho A l\, v^2$. La force correspondante est
$F_w = E_w / l = \tfrac12 \rho A v^2$. La **portance** (perpendiculaire au vent) et la **traînée**
(parallèle au vent) en sont des fractions, données par les coefficients $C_L$ et $C_D$ :

$$L = \tfrac12\, C_L\, \rho A v^2, \qquad D = \tfrac12\, C_D\, \rho A v^2 .$$

### 2. Vent relatif et vitesse d'équilibre (labo 1)

Quand la pale tourne, elle voit en plus un « vent de rotation » de vitesse $\omega r$ dans le plan
de rotation. Le vent apparent (relatif) a pour vitesse et direction

$$v_{\rm rel} = \sqrt{v^2 + (\omega r)^2}, \qquad \tan\varphi = \frac{v}{\omega r}, \qquad \alpha = \varphi - \beta .$$

Seule la projection de la portance dans le plan de rotation fait tourner la pale :

$$F = L \sin\varphi = \tfrac12\, \rho A\, C_L(\alpha)\, v_{\rm rel}^2 \sin\varphi .$$

D'après les mesures de Ortiz et al. (2015) sur des plaques planes, pour $\alpha < 35°$ :

$$C_L \simeq 1{,}5\, \alpha \quad (\alpha \text{ en radians}).$$

En appliquant la force au centre de la pale ($r = r_c$), la deuxième loi de Newton en rotation
donne, pour $N$ pales,

$$I \frac{d\omega}{dt} = \tau = N\, r_c\, F .$$

**Pourquoi ω se stabilise-t-elle ?** Quand ω augmente, φ diminue, donc l'angle d'attaque α
et le facteur $\sin\varphi$ diminuent aussi. Le couple s'annule quand $\alpha = 0$, soit
$\varphi = \beta$. La vitesse d'équilibre de ce modèle simple est donc

$$\omega_{\rm eq} \simeq \frac{v}{r_c \tan\beta} .$$

Un petit angle β donne une grande vitesse finale, mais un faible couple au démarrage
($\varphi = 90°$ à l'arrêt, donc $\alpha = 90° - \beta$ est grand et $C_L$ est faible). La traînée,
négligée ici, ralentit encore la pale. C'est pourquoi il existe une géométrie optimale (labo 1),
que l'objectif `"omega"` de l'optimiseur recherche (section 5 de `simulation.ipynb`).

### 3. Modèle numérique de `eollib` : élément de pale

Le modèle simple applique la force au centre de la pale. Dans `eollib`, la pale est découpée en
`blade_sampling` = 10 tranches de largeur $dr$ centrées en $r$. Chaque tranche a son propre
$\varphi(r)$ et son propre $\alpha(r)$, et la **traînée** est prise en compte :

$$dL = \tfrac12 \rho\, v_{\rm rel}^2\, C_L(\alpha, AR)\, b\, dr, \qquad dD = \tfrac12 \rho\, v_{\rm rel}^2\, C_D(\alpha, AR)\, b\, dr$$

$$dF = dL \sin\varphi - dD \cos\varphi, \qquad \tau = N \sum r\, dF .$$

Avec une seule tranche, $C_D = 0$ et $C_L = 1{,}5\,\alpha$, on retrouve exactement l'équation du labo 1.

### 4. Coefficients $C_L$ et $C_D$ (`AirfoilPlateModel`)

Au lieu de l'approximation $C_L \simeq 1{,}5\,\alpha$, valable seulement pour $\alpha < 35°$, le code
utilise une **table** de $C_L(\alpha, AR)$ et $C_D(\alpha, AR)$ lue sur les courbes de Ortiz et al. (2015)
(AR de 0,4 à 9, α de 0 à 90°), interpolée linéairement. Hors de la table, les valeurs sont
bornées. Le profil est symétrique : $C_L(-\alpha) = -C_L(\alpha)$ et $C_D(-\alpha) = C_D(\alpha)$.

> X. Ortiz, D. Rival, D. Wood, *Forces and Moments on Flat Plates of Small Aspect Ratio with
> Application to PV Wind Loads and Small Wind Turbine Blades*, Energies **8**(4), 2438–2453 (2015).
> <https://doi.org/10.3390/en8042438>

### 5. Ralentissement du vent : modèle BEM (`wake_model="bem"`)

En récupérant de l'énergie, le rotor ralentit le vent. Avec `wake_model="none"`, ce ralentissement
est ignoré, comme dans les labos. Avec `wake_model="bem"` (*Blade Element Momentum*), la vitesse
axiale devient $v(1 - a)$ et la vitesse tangentielle $\omega r(1 + a')$. Les facteurs d'induction
$a$ et $a'$ sont obtenus en égalant, pour chaque tranche, les efforts sur la pale à la variation de
quantité de mouvement de l'air qui traverse l'anneau correspondant :

$$a = \frac{1}{1 + \dfrac{4\sin^2\varphi}{\sigma C_n}}, \qquad a' = \frac{1}{\dfrac{4\sin\varphi\cos\varphi}{\sigma C_t} - 1},$$

avec la solidité locale $\sigma = N b / (2\pi r)$, $C_n = C_L\cos\varphi + C_D\sin\varphi$ et
$C_t = C_L\sin\varphi - C_D\cos\varphi$. Ces équations sont résolues par itérations sous-relaxées
(`bem_relaxation` = 0,3), avec $a$ borné à [0 ; 0,95].

### 6. Dynamique de mise en rotation (`simulate`)

Avec un couple résistant $\tau_{\rm charge}$ (par exemple un frein), l'équation du mouvement est

$$I \frac{d\omega}{dt} = \tau_{\rm aéro}(\omega) - \tau_{\rm charge} .$$

Elle est intégrée par la méthode d'Euler explicite (pas `dt` = 0,01 s). Le moment d'inertie $I$
est calculé à partir de formes simples : moyeu (deux cylindres), tiges et pales en carton
(plaques), avec le théorème des axes parallèles :

$$I_{\rm cylindre} = \tfrac12 M R^2, \qquad I_{\rm plaque} = \tfrac1{12} M (a^2 + b^2) + M r_c^2 .$$

**Puissance normalisée (labo 3).** Pendant l'accélération sans frein, $\tau_{\rm aéro} = I\dot\omega$,
donc

$$\frac{P}{I} = \dot\omega\, \omega .$$

Comme $I$ ne dépend pas de l'angle β, on peut comparer les courbes $P/I(\omega)$ obtenues pour
différents angles sans connaître $I$. Avec `simulate`, on obtient $\dot\omega$ par
`np.gradient(res['omega'], res['time'])`.

### 7. Mesure au frein de Prony (labo 2)

Une corde frotte sur le moyeu, de rayon $R_p$. Une masse $m$ est suspendue d'un côté et un
dynamomètre mesure la tension $T_{\rm dyn}$ de l'autre. À vitesse constante, le couple
aérodynamique est égal au couple de frottement :

$$\tau_{\rm aéro} = \lvert T_{\rm dyn} - mg \rvert\, R_p .$$

> Le texte du labo écrit $(mg - T_{\rm dyn})R$. Dans le tableau d'exemple, on a pourtant
> $T_{\rm dyn} > mg$ : c'est le côté du dynamomètre qui est le plus tendu (cela dépend du sens de
> rotation). Les valeurs de τ du tableau correspondent à $R_p \approx 1{,}44$ cm, cohérent avec le
> petit cylindre du moyeu (Ø 31 mm) du modèle d'inertie.

**Puissance maximale.** La puissance est $P = \tau_{\rm aéro}\,\omega$. Aux vitesses suffisamment
grandes, le couple décroît à peu près linéairement :

$$\tau_{\rm aéro} \simeq \tau_0 - k\omega \quad\Rightarrow\quad P \simeq P_0 + \tau_0\,\omega - k\,\omega^2 ,$$

où $P_0$ absorbe l'écart au modèle linéaire. On ajuste une parabole sur les points $P(\omega)$
mesurés pour différentes masses. L'optimum ($dP/d\omega = 0$) est

$$\omega_{\rm opt} = \frac{\tau_0}{2k}, \qquad P_{\rm opt} = P_0 + \frac{\tau_0^2}{4k} .$$

Le modèle numérique fait la même chose sans ajustement : `load_curve` donne la vitesse d'équilibre
pour chaque couple de frein, et `performance_curve` la courbe $P(\omega) = \omega\,\tau_{\rm aéro}(\omega)$
complète. Le même ajustement linéaire $\tau \simeq \tau_0 - k\omega$ est fait sur le modèle simple
dans [`prototype.ipynb`](prototype.ipynb). La vitesse à vide vaut alors $\omega_0 = \tau_0 / k$
(`free_speed()` dans le code).

### 8. Puissance du vent et rendement (labo 3)

La puissance du vent qui traverse le disque balayé par les pales, $S = \pi R^2$, est

$$P_{\rm vent} = \tfrac12\, \rho\, \pi R^2 v^3$$

(`get_P_wind()`). On l'obtient à partir de la force du vent avec $P = F_w v$. Le rendement est

$$\eta = \frac{P_{\max}}{P_{\rm vent}} ,$$

et il ne peut pas dépasser la limite de Betz, $16/27 \approx 59\,\%$.

**Incertitude.** Si $P_{\max}$, $v$ et $R$ ont des incertitudes indépendantes, la propagation
des incertitudes relatives donne

$$\frac{\Delta\eta}{\eta} = \sqrt{\left(\frac{\Delta P_{\max}}{P_{\max}}\right)^2 + \left(3\,\frac{\Delta v}{v}\right)^2 + \left(2\,\frac{\Delta R}{R}\right)^2 } .$$

Le facteur 3 sur la vitesse du vent rend sa mesure particulièrement critique.

### 9. Lois d'échelle

Dans le modèle, $\eta$ et $\lambda = \omega R/v$ ne dépendent que de la géométrie ($a$, $b$, β, $N$,
$r_{\min}$). Multiplier $v$ par $k$ multiplie les vitesses ω par $k$, les couples par $k^2$ et les
puissances par $k^3$. **La géométrie optimale ne dépend donc pas de la vitesse du vent.**

## Les classes de `eollib`

| Classe / fonction | Description |
|---|---|
| `AirfoilPlateModel` | `Cl(alpha, AR)`, `Cd(alpha, AR)` (alpha en rad), `plot()`. |
| `Cylinder_model`, `Hub_model`, `Plate_model`, `CardBoardPlate_model` | Formes simples pour le moment d'inertie (`get_I()`). La pale en carton a une masse surfacique mesurée de 12,1 g / (28 × 6 cm²). |
| `WindTurbine_model` | Le modèle d'éolienne (voir ci-dessous). |
| `DynamicsResults` | Résultat de `simulate` : `time`, `omega`, `Q_aero`, `Q_load`, `Q_net`, `lambda_tip` ; `plot()`, `omega_final`. |
| `PerformanceResults` | Résultat de `performance_curve` : `omega`, `Q`, `P`, `eta`, `lambda_tip` ; `plot()`, `optimum_power`, `optimum_efficiency`. |
| `LoadCurveResults` | Résultat de `load_curve` : `Q_load`, `omega`, `P`, `eta` ; `plot()`, `optimum_power`, `optimum_efficiency`. |
| `Optimizer` | Balayage (b, β) ; `run()`, `show()`, `optimum`. |

Méthodes principales de `WindTurbine_model` :

| Méthode | Retourne |
|---|---|
| `aerodynamic_torque(omega)` | couple aérodynamique (N·m) |
| `free_speed()` | vitesse à vide, solution de Q(ω) = 0 (rad/s) |
| `simulate(tmax, dt, load_torque, autostop)` | `DynamicsResults` |
| `performance_curve(omega_min, omega_max, n)` | `PerformanceResults` (par défaut jusqu'à la vitesse à vide) |
| `load_curve(Q_load_min, Q_load_max, n)` | `LoadCurveResults` : vitesse d'équilibre pour chaque couple de frein |
| `solve_bem(omega)`, `plot_bem(omega)` | facteurs d'induction et angles le long de la pale |
| `get_I()`, `get_P_wind()`, `tip_speed_ratio(omega)` | inertie, puissance du vent, λ |

Les propriétés du moyeu (`hub`) et des tiges (`stick`) sont des attributs de classe de
`WindTurbine_model` qui décrivent le montage réel ; les modifier si le montage change.

### L'optimiseur

`Optimizer(turbine_class, B, Beta, objective, **turbine_kwargs)` construit une éolienne pour chaque
couple (b, β) et calcule les cartes :

* `omega_free_map` : vitesse à vide ;
* `P_opt_map`, `eta_opt_map`, `omega_opt_map`, `lambda_opt_map` : point de puissance maximale.

`objective` choisit le critère de `optimum` : `"power"`, `"efficiency"` (identiques, puisque
P_vent ne dépend pas de b ni de β) ou `"omega"` (vitesse à vide maximale).

## Les notebooks

### `simulation.ipynb` — simulation et optimisation

1. Données expérimentales (couple de freinage vs vitesse d'équilibre).
2. Tracé des coefficients $C_l$, $C_d$ des plaques.
3. Une éolienne de référence : mise en rotation, courbes Q/P/η, grandeurs BEM le long de la pale.
4. **Comparaison modèle / expérience**, avec ajustement de la vitesse du vent.
5. Optimisation de la **vitesse à vide** (pale de 15 cm, sans sillage).
6. Influence de la corde à calage fixé.
7. Optimisation de la **puissance / du rendement** (pale de 30 cm, modèle BEM) : avec les paramètres du
   notebook, l'optimum est vers β ≈ 20–25° et b ≈ 30–50 cm, pour η ≈ 14 %.

L'exécution complète prend environ 1 min 30.

### `prototype.ipynb` — modèle simplifié

Une version numérique du modèle du labo 1 : un modèle autonome avec $C_l = 1{,}2\sin 2\alpha$ et $C_d = 1{,}2\sin^2\alpha$, sans sillage :
mise en rotation, courbes de performance et estimation de la vitesse à vide. Une annexe
contient des brouillons sans lien direct avec l'éolienne.

## Limites du modèle

* Pas de correction de pertes en bout de pale (Prandtl) ni de Glauert pour les fortes
  inductions (`a > 0,4`) : le modèle BEM est approximatif pour les pales très larges.
* La table $C_l$/$C_d$ ne dépend pas du nombre de Reynolds.
* Frottements (roulements, frein) non modélisés.
* Moment d'inertie des pales calculé comme si elles étaient dans le plan du rotor.
* Les données expérimentales du notebook sont celles du tableau d'exemple du labo 2, qui utilise
  des pales de $a$ = 15 cm. La largeur et l'angle de ces pales ne sont pas connus ; la comparaison
  du notebook utilise la géométrie par défaut (28 × 6 cm, 15°) et doit être refaite avec la
  vraie géométrie.
* **Vitesse du vent par défaut (13 m/s)** : avec la géométrie par défaut, les couples mesurés
  sont reproduits pour V ≈ 3 m/s (voir la section 4 du notebook). Il faut donc passer la
  vitesse réelle du vent avec le paramètre `V`. Même ajusté, le modèle prédit un couple qui
  diminue plus vite avec ω que les mesures.

## Licence

Copyright © 2026 Thomas Martin

Ce programme est un logiciel libre : vous pouvez le redistribuer et/ou le modifier selon les
termes de la **Licence publique générale GNU (GNU GPL), version 3** ou (à votre choix) toute
version ultérieure, telle que publiée par la Free Software Foundation.

Ce programme est distribué dans l'espoir qu'il sera utile, mais **sans aucune garantie** ; sans
même la garantie implicite de qualité marchande ou d'adéquation à un usage particulier. Voir le
fichier [`LICENSE`](LICENSE) pour plus de détails.
