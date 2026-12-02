#  2020 Honda Passport Cabin Air-Exchange CFD Study (v5 Final)

## 1. Objective & Physical Domain

This study quantifies the clearance time $t_5$ required to achieve **5 complete air exchanges ($N = 5$)**—defined under continuous dilution as a $`99.33\%`$ reduction in initial cabin contaminant concentration ($C / C_0 \le e^{-5} \approx 0.00674$)—inside a **2020 Honda Passport** (moonroof trims: EX-L, Touring, Elite) with **all 4 side windows and the sunroof fully open**.

* **Interior Volume & Slice Geometry:**
  * Total EPA interior volume: $V = 156.1\text{ ft}^3 = 4.420\text{ m}^3$ (passenger volume $114.9\text{ ft}^3$ + rear cargo $41.2\text{ ft}^3$).
  * 2D longitudinal symmetry plane: length $L = 2.85\text{ m}$ (windshield cowl $x = 0$ to rear tailgate $x = 2.85\text{ m}$), mean interior height $H = 1.18\text{ m}$, effective cabin width $W_{\text{eff}} = V / (L \cdot H) = 1.314\text{ m}$.
* **Apertures (4 Windows + Moonroof Open):**
  * **Moonroof (ceiling, $z = 1.18\text{ m}$):** $x \in [0.95, 1.55]\text{ m}$, effective width $W_{\text{sun}} = 0.80\text{ m}$.
  * **Front side windows (doors, $z \in [0.55, 1.08]\text{ m}$):** $x \in [0.65, 1.30]\text{ m}$ (left and right sides).
  * **Rear side windows (doors, $z \in [0.55, 1.08]\text{ m}$):** $x \in [1.45, 2.08]\text{ m}$ (left and right sides).
  * **Rear body pressure-relief extractor flap:** $x \in [2.65, 2.85]\text{ m}$, $z \in [0.12, 0.36]\text{ m}$, one-way outflow above $1.5\text{ Pa}$ cracking pressure.
* **Interior Obstruction & Tracked Spatial Zones:**
  * **2nd-Row Seatback Baffle (default ON):** Impermeable no-slip beltline divider at $x = 2.08\text{ m}$, height $z \in [0, 0.62]\text{ m}$, leaving the upper cabin open above the seatback.
  * **Occupant Zone (`t_pass`):** $x \le 2.08\text{ m}$ (driver and 2nd-row passenger breathing volume).
  * **Full Cabin Mean (`t_mean`):** Entire cabin volume $x \in [0, 2.85]\text{ m}$.
  * **Rear Cargo Bay (`t_cargo`):** $x \gt 2.15\text{ m}$ (enclosed roof, sides, and tailgate behind the 2nd-row seatback).

---

## 2. Analytical Methodology & Modeling Decisions

### Solver Architecture (`passport_cabin_fvm_v5.c`)

Earlier 0D orifice/stack-effect calculations assumed instantaneous uniform mixing, while an initial R Chebyshev–Gauss–Lobatto spectral collocation prototype hit $O(N^3)$ dense LU bottlenecks and $O(N^{-2})$ wall-node CFL restrictions. The finalized solver is a pure C11 + OpenMP **2.5D depth-averaged Boussinesq Finite Volume Method (FVM)** on a uniform $72 \times 30$ Cartesian grid ($\Delta x \approx \Delta z \approx 3.9\text{ cm}$), completing all 90 transient runs in ~92 seconds wall-clock across 20 threads with $`100\%`$ convergence.

#### Governing Equations

Helmholtz velocity decomposition enforcing exact discrete continuity ($\nabla_h \cdot \mathbf{u} + q_{\text{lat}} + q_{\text{hvac}} \equiv 0$):

$$
\begin{aligned}
\mathbf{u} &= \nabla^\perp (\psi + \psi_{\text{ram}}) + \nabla \phi_{\text{pot}}, \qquad 
-\nabla^2 \psi &= \omega, \qquad -\nabla^2 \phi_{\text{pot}} = q_{\text{lat}} + q_{\text{hvac}} + q_{\text{sun}}
\end{aligned}
$$

Vorticity, thermal energy, and passive tracer transport ($\text{Pr} = 0.71$, $\text{Sc} = 0.75$, $\beta = 1 / T_{\text{amb}}$):

$$
\begin{aligned}
\frac{\partial \omega}{\partial t} + \nabla \cdot (\mathbf{u}\omega) &= \nabla \cdot (\nu_{\text{eff}} \nabla \omega) + \beta g \frac{\partial T}{\partial x} - \frac{\partial F_{x,\text{jet}}}{\partial z} \\
\frac{\partial T}{\partial t} + \nabla \cdot (\mathbf{u} T) &= \nabla \cdot (\alpha_{\text{eff}} \nabla T) + S_{\text{trim}} \\
\frac{\partial C}{\partial t} + \nabla \cdot (\mathbf{u} C) &= \nabla \cdot (D_{\text{eff}} \nabla C)
\end{aligned}
$$

* **Numerical Schemes:** One-time pre-factored banded Cholesky SPD Poisson solvers for $\psi$ and $\phi_{\text{pot}}$; 2nd-order Van Leer TVD advection with SSPRK2 time integration (strictly bounded $C \in [0, 1]$); variable-coefficient Backward-Euler LOD-ADI diffusion (Thomas tridiagonal sweeps); and exact Helmholtz no-slip Thom wall vorticity on outer walls and both seatback faces.

### Literature Calibration (Mathai, Das, & Breuer, *Phys. Fluids* 34, 021904, 2022)

* **Exterior Pressure Topology:** Surface pressure coefficients match Mathai et al. Fig. 4(a–b): rear windows $C_p = -0.12$ (primary inlet), front windows $C_p = -0.30$ (secondary exhaust), and streamwise-graded moonroof $C_p(x) \in [-0.54, -0.40]$ (primary roof exhaust).
* **Grazing-Flow Discharge Law:** Static orifice discharge $C_d = 0.62$ is preserved at $0\text{ mph}$ (pure stack effect), while a monotone grazing-flow attenuation factor reproduces Mathai et al.'s linear $\text{ACH} \propto U$ scaling while moving: $100\text{ ACH}$ at $20\text{ mph}$, $200\text{ ACH}$ at $40\text{ mph}$, $225\text{ ACH}$ at $45\text{ mph}$ (interpolating to $\sim 250\text{ ACH}$ at $50\text{ mph}$ vs. their $250\text{–}264\text{ ACH}$), and $400\text{ ACH}$ at $80\text{ mph}$.
* **Turbulence Closure:** 2D Smagorinsky SGS ($C_s = 0.14$ with Van Driest wall damping) augmented by a Richardson-damped 3D spanwise jet turbulence term to capture window-edge and HVAC blower mixing while preserving stable thermal stratification.

### Thermal, Environmental & HVAC Scenarios (90 Total Cases)

* **Seasons & Gradients ($`\Delta T \in \{10, 20, 30\}^\circ\text{F}`$):**
  * **Winter:** $T_{\text{amb}} = 32^\circ\text{F}$ ($273.15\text{ K}$), warm cabin $T_{\text{init}} = T_{\text{amb}} + \Delta T$.
  * **Summer:** $T_{\text{amb}} = 90^\circ\text{F}$ ($305.37\text{ K}$), A/C-cooled cabin $T_{\text{init}} = T_{\text{amb}} - \Delta T$.
* **Envelope & Ambient Coupling:** Lumped interior trim thermal mass ($C_{\text{trim}}/C_{\text{air}} = 18$, $h_{\text{trim}} = 4.0\text{ W/m}^2\text{K}$), exterior shell conduction ($U_{\text{shell}} = 6.0\text{ W/m}^2\text{K}$), and a calm Beaufort-0 outdoor micro-breeze ($0.35\text{ m/s} = 0.78\text{ mph}$ for turbulence/shear only, without grazing discharge penalty).
* **Three HVAC Regimes:**
  1. **`HVAC OFF`:** Passive 4-window + moonroof ventilation only.
  2. **`HVAC FRESH` (No Recirculation):** $65\text{ ACH}$ conditioned outside-air intake (matching Mathai et al. baseline) with seasonal vent routing—**floor/footwell vents** ($z \in [0.04, 0.22]\text{ m}$) for winter heating and **upper dashboard face vents** ($z \in [0.64, 0.88]\text{ m}$) for summer A/C—plus horizontal jet momentum.
  3. **`HVAC RECIRC` (Recirculation):** $65\text{ ACH}$ blower drawing from a disjoint front cowl intake ($z \in [0.24, 0.52]\text{ m}$) through a **$`35\%`$ efficiency OEM cabin air filter** and returning through the seasonal supply vents.

---

## 3. Key Physical Takeaways (For Infographic Callouts)

1. **Parked Summer Stratification Trap (`0 mph`, `HVAC OFF`):** Dense A/C air pools below the $0.55\text{ m}$ window beltline beneath $90^\circ\text{F}$ outdoor air. Unlike the 0D well-mixed estimate ($2.7\text{–}4.7\text{ min}$), the 2.5D PDE resolves **12.6–16.9 min** for occupant clearance and **13.3–17.9 min** cabin-wide (up to **20.6 min** in the rear cargo bay)—roughly $4\times\text{–}6\times$ slower than parked winter (**2.0–3.1 min** occupant; **2.2–4.4 min** cabin mean), where cold outside air plunges freely to the floor.
2. **HVAC Rescues Parked Summer Occupants:** Turning on **`HVAC FRESH`** at $0\text{ mph}$ in summer slashes occupant clearance by $3.6\times\text{–}5.7\times$ (**12.6–16.9 min** down to **2.2–4.7 min**), and **`HVAC RECIRC`** (35% OEM filter) cuts occupant clearance to **2.3–6.0 min** by actively lifting stagnant lower-cabin air into the window exchange plane.
3. **Parked Winter Nuance:** At $0\text{ mph}$ in winter, **`HVAC OFF`** (**2.2–4.4 min** cabin mean) clears faster than heated floor-vent operation (`FRESH`: **3.7–5.4 min**; `RECIRC`: **3.8–6.2 min**), because positive blower pressurization opposes cold outdoor air plunging over the 2nd-row seatback into the cargo bay.
4. **Speed Overwhelms Season & HVAC Above 40 mph:** At $20\text{ mph}$, summer still trails winter by $1.5\times\text{–}2.3\times$ (`HVAC OFF`: **5.0–6.5 min** vs. **2.8–3.3 min**). At $40\text{–}45\text{ mph}$, aerodynamic ram air ($200\text{–}269\text{ ACH}$) compresses cabin clearance to **1.5–2.4 min** across all modes. By **$80\text{ mph}$** ($400\text{–}444\text{ ACH}$), both seasons and all three HVAC modes converge to **0.8–1.0 min (49–61 s)** for occupants and **1.0–1.1 min (57–65 s)** cabin-wide.
5. **Rear Cargo Bay Lag:** Behind the 2nd-row seatback ($x \gt 2.15\text{ m}$), cargo clearance trails occupant clearance by $`+15\%`$ to $`+35\%`$ while driving (adding only **12–25 s** at $45\text{–}80\text{ mph}$), but can lag by **4–11 min** when parked in summer with HVAC running.

---

## 4. Complete Verified 90-Case Simulation Output

All clearance times represent $t_5$ ($C / C_0 \le e^{-5} \approx 0.00674$) formatted as **`Occupant (t_pass) / Full Cabin (t_mean) / Rear Cargo (t_cargo)`**.

### Table A — HVAC OFF (Passive 4 Windows + Moonroof Only)

| Season | Speed | 10°F Diff (`pass / mean / cargo`) | 20°F Diff (`pass / mean / cargo`) | 30°F Diff (`pass / mean / cargo`) | Avg ACH (10 / 20 / 30°F) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Winter | 0 mph | 3.1m (186s) / **4.4m (264s)** / 5.5m (331s) | 2.5m (150s) / **2.6m (157s)** / 3.4m (202s) | 2.0m (121s) / **2.2m (130s)** / 2.7m (162s) | 68.1 / 92.2 / 109.4 |
| Winter | 20 mph | 3.0m (180s) / **3.3m (195s)** / 3.7m (224s) | 2.7m (165s) / **2.8m (170s)** / 3.1m (184s) | 2.7m (164s) / **2.8m (168s)** / 2.9m (176s) | 100.0 / 100.2 / 100.3 |
| Winter | 40 mph | 1.8m (106s) / **1.9m (117s)** / 2.3m (136s) | 1.6m (97s) / **1.8m (107s)** / 2.1m (125s) | 1.5m (91s) / **1.6m (99s)** / 1.9m (114s) | 199.8 / 199.9 / 199.9 |
| Winter | 45 mph | 1.6m (96s) / **1.8m (105s)** / 2.0m (123s) | 1.5m (89s) / **1.6m (99s)** / 1.9m (115s) | 1.4m (84s) / **1.5m (92s)** / 1.8m (107s) | 224.8 / 224.8 / 224.9 |
| Winter | 80 mph | 0.9m (56s) / **1.0m (62s)** / 1.2m (71s) | 0.9m (55s) / **1.0m (60s)** / 1.2m (70s) | 0.9m (54s) / **1.0m (59s)** / 1.1m (69s) | 399.6 / 399.6 / 399.6 |
| Summer | 0 mph | 16.9m (1011s) / **17.9m (1075s)** / 20.6m (1238s) | 13.4m (802s) / **14.4m (867s)** / 16.7m (1002s) | 12.6m (759s) / **13.3m (795s)** / 14.7m (883s) | 41.3 / 54.1 / 63.4 |
| Summer | 20 mph | 4.8m (287s) / **5.0m (302s)** / 5.6m (333s) | 5.5m (328s) / **5.8m (349s)** / 6.5m (389s) | 5.9m (352s) / **6.5m (388s)** / 7.5m (448s) | 99.7 / 99.5 / 99.4 |
| Summer | 40 mph | 2.1m (123s) / **2.2m (133s)** / 2.5m (151s) | 2.2m (130s) / **2.3m (139s)** / 2.6m (156s) | 2.3m (136s) / **2.4m (145s)** / 2.7m (162s) | 199.7 / 199.7 / 199.6 |
| Summer | 45 mph | 1.8m (108s) / **1.9m (117s)** / 2.2m (133s) | 1.9m (113s) / **2.0m (121s)** / 2.3m (137s) | 2.0m (118s) / **2.1m (125s)** / 2.3m (141s) | 224.7 / 224.7 / 224.6 |
| Summer | 80 mph | 1.0m (59s) / **1.1m (64s)** / 1.2m (73s) | 1.0m (60s) / **1.1m (65s)** / 1.2m (74s) | 1.0m (61s) / **1.1m (65s)** / 1.2m (75s) | 399.6 / 399.5 / 399.5 |

### Table B — HVAC ON: Fresh Air / No Recirculation (65 ACH Outside Air, Auto Seasonal Vents)

| Season | Speed | 10°F Diff (`pass / mean / cargo`) | 20°F Diff (`pass / mean / cargo`) | 30°F Diff (`pass / mean / cargo`) | Avg ACH (10 / 20 / 30°F) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Winter | 0 mph | 4.3m (261s) / **5.4m (321s)** / 6.6m (397s) | 3.2m (193s) / **4.4m (261s)** / 5.5m (333s) | 2.8m (166s) / **3.7m (220s)** / 4.7m (280s) | 130.2 / 145.9 / 159.3 |
| Winter | 20 mph | 3.0m (178s) / **3.5m (211s)** / 4.3m (256s) | 2.8m (168s) / **3.1m (188s)** / 3.7m (221s) | 2.7m (165s) / **3.0m (180s)** / 3.5m (207s) | 143.7 / 143.9 / 144.1 |
| Winter | 40 mph | 1.6m (96s) / **1.9m (114s)** / 2.3m (139s) | 1.5m (92s) / **1.8m (107s)** / 2.2m (130s) | 1.5m (87s) / **1.7m (100s)** / 2.0m (120s) | 243.9 / 244.0 / 244.1 |
| Winter | 45 mph | 1.4m (87s) / **1.7m (103s)** / 2.1m (125s) | 1.4m (83s) / **1.6m (97s)** / 2.0m (118s) | 1.3m (79s) / **1.5m (92s)** / 1.8m (111s) | 269.0 / 269.0 / 269.1 |
| Winter | 80 mph | 0.9m (51s) / **1.0m (60s)** / 1.2m (72s) | 0.8m (50s) / **1.0m (59s)** / 1.2m (71s) | 0.8m (49s) / **1.0m (57s)** / 1.2m (70s) | 444.0 / 444.0 / 444.1 |
| Summer | 0 mph | 4.7m (280s) / **8.7m (523s)** / 11.1m (666s) | 3.2m (192s) / **9.7m (584s)** / 12.5m (752s) | 2.2m (133s) / **9.3m (557s)** / 12.4m (745s) | 100.4 / 117.2 / 128.4 |
| Summer | 20 mph | 3.7m (222s) / **4.4m (266s)** / 5.4m (323s) | 3.6m (215s) / **4.7m (281s)** / 5.8m (349s) | 3.0m (179s) / **4.1m (249s)** / 5.2m (310s) | 143.0 / 142.6 / 142.4 |
| Summer | 40 mph | 1.7m (104s) / **2.1m (125s)** / 2.5m (152s) | 1.8m (106s) / **2.1m (129s)** / 2.6m (157s) | 1.8m (106s) / **2.2m (132s)** / 2.7m (163s) | 243.7 / 243.6 / 243.3 |
| Summer | 45 mph | 1.5m (92s) / **1.8m (110s)** / 2.2m (134s) | 1.6m (94s) / **1.9m (113s)** / 2.3m (138s) | 1.6m (94s) / **1.9m (115s)** / 2.4m (142s) | 268.8 / 268.7 / 268.5 |
| Summer | 80 mph | 0.9m (52s) / **1.0m (61s)** / 1.2m (74s) | 0.9m (53s) / **1.0m (62s)** / 1.2m (75s) | 0.9m (53s) / **1.0m (62s)** / 1.3m (75s) | 443.9 / 443.9 / 443.9 |

### Table C — HVAC ON: Recirculation (65 ACH Blower, 35% OEM Cabin Filter, Auto Seasonal Vents)

| Season | Speed | 10°F Diff (`pass / mean / cargo`) | 20°F Diff (`pass / mean / cargo`) | 30°F Diff (`pass / mean / cargo`) | Avg ACH (10 / 20 / 30°F) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Winter | 0 mph | 4.5m (273s) / **6.2m (371s)** / 8.0m (479s) | 3.4m (206s) / **4.5m (271s)** / 5.7m (341s) | 2.8m (169s) / **3.8m (225s)** / 4.8m (288s) | 92.8 / 111.3 / 127.0 |
| Winter | 20 mph | 2.8m (168s) / **3.2m (191s)** / 3.8m (227s) | 2.6m (154s) / **2.8m (166s)** / 3.1m (188s) | 2.5m (151s) / **2.7m (159s)** / 2.9m (175s) | 123.0 / 123.1 / 123.2 |
| Winter | 40 mph | 1.6m (97s) / **1.9m (112s)** / 2.2m (135s) | 1.5m (90s) / **1.7m (104s)** / 2.1m (124s) | 1.4m (84s) / **1.6m (96s)** / 1.9m (114s) | 222.7 / 222.7 / 222.8 |
| Winter | 45 mph | 1.5m (88s) / **1.7m (101s)** / 2.0m (121s) | 1.4m (83s) / **1.6m (95s)** / 1.9m (114s) | 1.3m (78s) / **1.5m (89s)** / 1.8m (107s) | 247.6 / 247.7 / 247.7 |
| Winter | 80 mph | 0.9m (52s) / **1.0m (60s)** / 1.2m (71s) | 0.9m (51s) / **1.0m (59s)** / 1.2m (70s) | 0.8m (50s) / **1.0m (57s)** / 1.1m (69s) | 422.4 / 422.4 / 422.4 |
| Summer | 0 mph | 6.0m (361s) / **13.3m (795s)** / 17.1m (1027s) | 2.9m (171s) / **10.7m (640s)** / 14.9m (894s) | 2.3m (137s) / **7.9m (476s)** / 11.3m (680s) | 83.2 / 98.7 / 109.6 |
| Summer | 20 mph | 3.4m (203s) / **4.2m (251s)** / 5.1m (309s) | 3.7m (223s) / **4.7m (280s)** / 5.7m (344s) | 3.8m (231s) / **4.8m (290s)** / 5.9m (355s) | 122.4 / 122.0 / 121.8 |
| Summer | 40 mph | 1.7m (101s) / **2.0m (122s)** / 2.5m (148s) | 1.8m (106s) / **2.1m (126s)** / 2.6m (153s) | 1.8m (111s) / **2.2m (131s)** / 2.7m (159s) | 222.5 / 222.4 / 222.2 |
| Summer | 45 mph | 1.5m (90s) / **1.8m (108s)** / 2.2m (131s) | 1.6m (93s) / **1.9m (111s)** / 2.2m (135s) | 1.6m (97s) / **1.9m (115s)** / 2.3m (139s) | 247.5 / 247.4 / 247.3 |
| Summer | 80 mph | 0.9m (52s) / **1.0m (60s)** / 1.2m (73s) | 0.9m (53s) / **1.0m (61s)** / 1.2m (74s) | 0.9m (54s) / **1.0m (62s)** / 1.2m (74s) | 422.3 / 422.3 / 422.3 |

---
