/*
 * passport_cabin_fvm_v5.c
 *
 * Mathai-calibrated 2.5D FVM Boussinesq + 3D-augmented Smagorinsky PDE solver
 * for 2020 Honda Passport cabin 5-exchange clearance (C/C0 <= exp(-5)).
 *
 * v5 upgrades:
 *   - Realistic overlapping door side-window spans + beltline 2nd-row seatback (0.62 m)
 *   - Seasonal HVAC vent routing (winter floor heat vs. summer upper-dash A/C)
 *     and disjoint cowl recirculation intake; --hvac-temp auto|ambient
 *   - Calm outdoor micro-breeze default (--amb-breeze 0.35 m/s = 0.78 mph)
 *   - Three-zone clearance reporting: occupant zone (t_pass), full cabin (t_mean),
 *     and rear cargo bay (t_cargo)
 *   - Snapshot CSVs export combined rotational psi (psi + psi_ram) for plot_fvm_snapshots.R
 *
 * Build:
 *   gcc -O3 -march=native -fopenmp -std=c11 -Wall -Wextra passport_cabin_fvm_v5.c -lm -o passport_cabin_fvm_v5
 *
 * Run:
 *   ./passport_cabin_fvm_v5 --hvac off    --out-prefix passport_v5_off    --snapshots
 *   ./passport_cabin_fvm_v5 --hvac fresh  --out-prefix passport_v5_fresh  --snapshots
 *   ./passport_cabin_fvm_v5 --hvac recirc --hvac-filter 0.35 --out-prefix passport_v5_recirc --snapshots
 */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Physical constants (2020 Honda Passport: V = 156.1 cu ft = 4.420 m^3) */
static const double CABIN_L      = 2.85;       /* Cabin length [m] */
static const double CABIN_H      = 1.18;       /* Mean height [m] */
static const double CABIN_W_EFF  = 1.3143;     /* Effective width V/(L*H) [m] */
static const double CABIN_VOL    = 4.420;      /* Total cabin volume [m^3] */
static const double SUN_W_EFF    = 0.80;       /* Realistic moonroof width [m] */
static const double GRAV_G       = 9.81;       /* Gravity [m/s^2] */
static const double NU_MOL       = 1.5e-5;     /* Molecular viscosity [m^2/s] */
static const double NU_CAP_MAX   = 0.045;      /* Upper 3D turbulent eddy viscosity cap [m^2/s] */
static const double CS_SMAG      = 0.14;       /* 2D Smagorinsky constant */
static const double PR_AIR       = 0.71;       /* Prandtl number */
static const double SC_TRACER    = 0.75;       /* Schmidt number */
static const double D_WALL_L     = 0.04;       /* Van Driest damping scale [m] */
static const double RAM_DELTA    = 0.35;       /* Shear penetration depth [m] */
static const double CARGO_X      = 2.15;       /* Rear cargo dead-zone start [m] */
static const double SEAT_X       = 2.08;       /* 2nd-row seatback plane [m] */
static const double SEAT_H       = 0.62;       /* 2nd-row beltline seatback height [m] */
static const double CD_STATIC    = 0.62;       /* Static orifice discharge coeff */
static const double GRAZE_GAMMA  = 6.00;       /* Grazing-flow Cd attenuation (~257 ACH @ 50 mph) */
static const double WIN_Z_MIN    = 0.55;       /* Side window beltline sill [m] */
static const double WIN_Z_MAX    = 1.08;       /* Side window upper header [m] */
static const double TRIM_CAP_R   = 18.0;       /* Active interior trim C_trim / C_air ratio */
static const double SURF_VOL_R   = 4.0;        /* Interior A_surf / V [m^-1] */
static const double RHO_CP_AIR   = 1200.0;     /* Air volumetric heat cap [J/(m^3 K)] */
static const double DP_CRACK_EXT = 1.25;       /* Rear extractor flap cracking head (~1.5 Pa) [m^2/s^2] */
static const double THRESH_C     = 0.006737946999085467; /* exp(-5) */

/* Mathai et al. (2022) Fig. 4(a)-(b) calibrated exterior pressure coefficients */
static const double CP_REAR_WIN  = -0.12;      /* Rear side window (primary inlet) */
static const double CP_FRONT_WIN = -0.30;      /* Front side window (secondary exhaust) */
static const double CP_SUN_LEAD  = -0.54;      /* Moonroof leading edge (peak suction) */
static const double CP_SUN_TRAIL = -0.40;      /* Moonroof trailing edge (partial recovery) */
static const double CP_EXTRACTOR = -0.18;      /* Rear body pressure-relief flap */
static const double AREA_EXT_TOT = 0.04;       /* Rear extractor flap area [m^2] */

typedef enum {
    HVAC_OFF = 0,
    HVAC_FRESH = 1,
    HVAC_RECIRC = 2
} HvacMode;

typedef enum {
    HVAC_TEMP_AUTO = 0,     /* Season-appropriate climate setpoint + vent routing */
    HVAC_TEMP_AMBIENT = 1   /* Unconditioned fresh-air purge fan at T_amb (upper dash) */
} HvacTempMode;

typedef struct {
    int nx;
    int nz;
    int ntot;
    int stride;          /* nz + 1 */
    double dx;
    double dz;
    double inv_dx;
    double inv_dz;
    double inv_dx2;
    double inv_dz2;
    double *x;           /* [nx] */
    double *z;           /* [nz] */
    double *damp;        /* [ntot] Van Driest wall damping [0,1] */
    double *cs_d_sq;     /* [ntot] (Cs * damp * Delta)^2 */
    double *shelter;     /* [ntot] 3D turbulence shelter factor */
    uint8_t *is_sun;     /* [nx] sunroof [0.95, 1.55] */
    double *cp_sun;      /* [nx] streamwise-graded moonroof Cp(x) */
    uint8_t *win_type;   /* [ntot] 0=none, 1=front win, 2=rear win, 3=rear extractor */
    uint8_t *is_pass;    /* [nx] occupant zone x <= SEAT_X */
    uint8_t *is_cargo;   /* [nx] cargo zone x > CARGO_X */
    int n_pass_cols;
    int n_cargo_cols;
    uint8_t *is_sup_dash;/* [ntot] upper dashboard face vents */
    uint8_t *is_sup_flr; /* [ntot] lower floor heater vents */
    uint8_t *is_hvac_ret;/* [ntot] front cowl recirculation intake */
    int n_sup_dash;
    int n_sup_flr;
    int n_ret_cells;
    int n_ext_cells;
    bool has_baffle;
    int i_baffle;
    int j_baffle;
    double *L_psi;       /* [ntot * stride] Dirichlet -Lap(psi) Cholesky factor */
    double *L_phi;       /* [ntot * stride] Neumann -Lap(phi) Cholesky factor */
} Grid;

typedef struct {
    int season;          /* 0 = winter, 1 = summer */
    int v_mph;
    int dT_F;
    double t_pass_s;
    double t_mean_s;
    double t_cargo_s;
    double final_c_pass;
    double final_c_mean;
    double final_c_cargo;
    double ach_avg;
    long steps;
} CaseResult;

static inline int c_idx(int i, int j, int nz) { return i * nz + j; }
static inline int n_idx(int ic, int jc, int nz) { return ic * (nz + 1) + jc; }

static inline bool face_is_baffled(const Grid *g, int ic, int j) {
    return g->has_baffle && (ic == g->i_baffle) && (j < g->j_baffle);
}

static void *xmalloc(size_t bytes) {
    void *p = malloc(bytes);
    if (!p) { fprintf(stderr, "Fatal: OOM (%zu bytes)\n", bytes); exit(EXIT_FAILURE); }
    return p;
}

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n, sz);
    if (!p) { fprintf(stderr, "Fatal: OOM (%zu x %zu)\n", n, sz); exit(EXIT_FAILURE); }
    return p;
}

/* ============================================================================
 * 1. Banded Cholesky Factor & Solve
 * ============================================================================ */
static void cholesky_band_factor(double *L, int N, int b) {
    const int stride = b + 1;
    for (int row = 0; row < N; ++row) {
        int k_start = (row > b) ? (row - b) : 0;
        double *Lrow = &L[(size_t)row * stride];
        for (int col = k_start; col <= row; ++col) {
            const double *Lcol = &L[(size_t)col * stride];
            double sum = Lrow[row - col];
            for (int m = k_start; m < col; ++m) {
                sum -= Lrow[row - m] * Lcol[col - m];
            }
            if (col == row) {
                if (sum <= 0.0) {
                    fprintf(stderr, "Fatal: Cholesky breakdown at row %d (sum=%g)\n", row, sum);
                    exit(EXIT_FAILURE);
                }
                Lrow[0] = sqrt(sum);
            } else {
                Lrow[row - col] = sum / Lcol[0];
            }
        }
    }
}

static void cholesky_band_solve(const double * restrict L, int N, int b,
                                const double * restrict rhs, double * restrict x) {
    const int stride = b + 1;
    memcpy(x, rhs, (size_t)N * sizeof(double));
    for (int i = 0; i < N; ++i) {
        const double * restrict Lrow = &L[(size_t)i * stride];
        int d_max = (i < b) ? i : b;
        double sum = x[i];
        for (int d = 1; d <= d_max; ++d) sum -= Lrow[d] * x[i - d];
        x[i] = sum / Lrow[0];
    }
    for (int k = N - 1; k >= 0; --k) {
        const double * restrict Lrow = &L[(size_t)k * stride];
        double xk = x[k] / Lrow[0];
        x[k] = xk;
        int d_max = (k < b) ? k : b;
        for (int d = 1; d <= d_max; ++d) x[k - d] -= Lrow[d] * xk;
    }
}

static void grid_init(Grid *g, int nx, int nz, bool has_baffle) {
    g->nx = nx;
    g->nz = nz;
    g->ntot = nx * nz;
    g->stride = nz + 1;
    g->dx = CABIN_L / (double)nx;
    g->dz = CABIN_H / (double)nz;
    g->inv_dx = 1.0 / g->dx;
    g->inv_dz = 1.0 / g->dz;
    g->inv_dx2 = g->inv_dx * g->inv_dx;
    g->inv_dz2 = g->inv_dz * g->inv_dz;
    g->has_baffle = has_baffle;
    g->i_baffle = (int)llround(SEAT_X / g->dx);
    g->j_baffle = (int)llround(SEAT_H / g->dz);
    if (g->i_baffle < 2) g->i_baffle = 2;
    if (g->i_baffle > nx - 2) g->i_baffle = nx - 2;
    if (g->j_baffle < 1) g->j_baffle = 1;
    if (g->j_baffle > nz - 2) g->j_baffle = nz - 2;

    g->x           = (double *)xmalloc((size_t)nx * sizeof(double));
    g->z           = (double *)xmalloc((size_t)nz * sizeof(double));
    g->damp        = (double *)xmalloc((size_t)g->ntot * sizeof(double));
    g->cs_d_sq     = (double *)xmalloc((size_t)g->ntot * sizeof(double));
    g->shelter     = (double *)xmalloc((size_t)g->ntot * sizeof(double));
    g->is_sun      = (uint8_t *)xcalloc((size_t)nx, sizeof(uint8_t));
    g->cp_sun      = (double *)xcalloc((size_t)nx, sizeof(double));
    g->win_type    = (uint8_t *)xcalloc((size_t)g->ntot, sizeof(uint8_t));
    g->is_pass     = (uint8_t *)xcalloc((size_t)nx, sizeof(uint8_t));
    g->is_cargo    = (uint8_t *)xcalloc((size_t)nx, sizeof(uint8_t));
    g->is_sup_dash = (uint8_t *)xcalloc((size_t)g->ntot, sizeof(uint8_t));
    g->is_sup_flr  = (uint8_t *)xcalloc((size_t)g->ntot, sizeof(uint8_t));
    g->is_hvac_ret = (uint8_t *)xcalloc((size_t)g->ntot, sizeof(uint8_t));
    g->n_pass_cols  = 0;
    g->n_cargo_cols = 0;
    g->n_sup_dash   = 0;
    g->n_sup_flr    = 0;
    g->n_ret_cells  = 0;
    g->n_ext_cells  = 0;

    for (int i = 0; i < nx; ++i) {
        double xi = ((double)i + 0.5) * g->dx;
        g->x[i] = xi;
        if (xi >= 0.95 && xi <= 1.55) {
            g->is_sun[i] = 1u;
            double frac = (xi - 0.95) / (1.55 - 0.95);
            g->cp_sun[i] = CP_SUN_LEAD + (CP_SUN_TRAIL - CP_SUN_LEAD) * frac;
        }
        if (xi <= SEAT_X) {
            g->is_pass[i] = 1u;
            g->n_pass_cols++;
        }
        if (xi > CARGO_X) {
            g->is_cargo[i] = 1u;
            g->n_cargo_cols++;
        }
    }
    for (int j = 0; j < nz; ++j) {
        g->z[j] = ((double)j + 0.5) * g->dz;
    }

    double delta_sq = g->dx * g->dz;
    double x_baffle = (double)g->i_baffle * g->dx;
    for (int i = 0; i < nx; ++i) {
        double xi = g->x[i];
        double dx_w = fmin(xi, CABIN_L - xi);
        /* Full realistic side-door window spans (side walls overlap roof moonroof in x) */
        bool in_wf = (xi >= 0.65 && xi <= 1.30);
        bool in_wr = (xi >= 1.45 && xi <= 2.15 && (!has_baffle || i < g->i_baffle));

        for (int j = 0; j < nz; ++j) {
            int id = c_idx(i, j, nz);
            double zj = g->z[j];

            if (zj >= WIN_Z_MIN && zj <= WIN_Z_MAX) {
                if (in_wf) g->win_type[id] = 1u;
                else if (in_wr) g->win_type[id] = 2u;
            }
            /* Rear tailgate lower pressure-relief extractor flap */
            if (xi >= 2.65 && zj >= 0.12 && zj <= 0.36) {
                g->win_type[id] = 3u;
                g->n_ext_cells++;
            }
            /* Upper dashboard face vents (summer A/C & ambient purge) */
            if (xi >= 0.06 && xi <= 0.34 && zj >= 0.64 && zj <= 0.88) {
                g->is_sup_dash[id] = 1u;
                g->n_sup_dash++;
            }
            /* Lower floor heater vents (winter auto climate) */
            if (xi >= 0.22 && xi <= 0.54 && zj >= 0.04 && zj <= 0.22) {
                g->is_sup_flr[id] = 1u;
                g->n_sup_flr++;
            }
            /* Disjoint front under-dash/cowl recirculation intake */
            if (xi >= 0.04 && xi <= 0.20 && zj >= 0.24 && zj <= 0.52) {
                g->is_hvac_ret[id] = 1u;
                g->n_ret_cells++;
            }

            double dz_w = fmin(zj, CABIN_H - zj);
            double dist = fmin(dx_w, dz_w);
            if (has_baffle && j < g->j_baffle) {
                double db = fabs(xi - x_baffle);
                if (db < dist) dist = db;
            }
            double d_val = 1.0 - exp(-dist / D_WALL_L);
            g->damp[id] = d_val;
            double csd = CS_SMAG * d_val;
            g->cs_d_sq[id] = (csd * csd) * delta_sq;

            /* Spatial 3D turbulence shelter factor */
            double sh = 1.0;
            if (xi > x_baffle) {
                if (has_baffle && j < g->j_baffle) {
                    sh = 0.36 + 0.39 * (zj / SEAT_H);
                } else {
                    sh = 0.75;
                }
            } else if (xi < 0.60 && zj < 0.52) {
                sh = 0.55 + 0.45 * (zj / 0.52);
            }
            g->shelter[id] = sh;
        }
    }

    int N = g->ntot;
    int stride = g->stride;

    /* A_psi = -Laplacian with Dirichlet psi = 0 on outer walls & floor-anchored seatback */
    double *L_psi = (double *)xcalloc((size_t)N * (size_t)stride, sizeof(double));
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < nz; ++j) {
            int row = c_idx(i, j, nz);
            double diag = 0.0;
            bool blk_l = (i == 0) || face_is_baffled(g, i, j);
            bool blk_r = (i == nx - 1) || face_is_baffled(g, i + 1, j);

            if (!blk_l) {
                diag += g->inv_dx2;
                L_psi[(size_t)row * stride + (size_t)nz] = -g->inv_dx2;
            } else {
                diag += 2.0 * g->inv_dx2;
            }
            diag += (!blk_r) ? g->inv_dx2 : (2.0 * g->inv_dx2);

            if (j > 0) {
                diag += g->inv_dz2;
                L_psi[(size_t)row * stride + 1u] = -g->inv_dz2;
            } else {
                diag += 2.0 * g->inv_dz2;
            }
            diag += (j < nz - 1) ? g->inv_dz2 : (2.0 * g->inv_dz2);
            L_psi[(size_t)row * stride + 0u] = diag;
        }
    }
    cholesky_band_factor(L_psi, N, nz);
    g->L_psi = L_psi;

    /* A_phi = -Laplacian with Neumann BCs on walls & seatback baffle, pinned at node 0 */
    double *L_phi = (double *)xcalloc((size_t)N * (size_t)stride, sizeof(double));
    L_phi[0] = 1.0;
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < nz; ++j) {
            int row = c_idx(i, j, nz);
            if (row == 0) continue;
            double diag = 0.0;
            bool blk_l = (i == 0) || face_is_baffled(g, i, j);
            bool blk_r = (i == nx - 1) || face_is_baffled(g, i + 1, j);

            if (!blk_l) {
                diag += g->inv_dx2;
                if (c_idx(i - 1, j, nz) > 0) {
                    L_phi[(size_t)row * stride + (size_t)nz] = -g->inv_dx2;
                }
            }
            if (!blk_r) diag += g->inv_dx2;
            if (j > 0) {
                diag += g->inv_dz2;
                if (c_idx(i, j - 1, nz) > 0) {
                    L_phi[(size_t)row * stride + 1u] = -g->inv_dz2;
                }
            }
            if (j < nz - 1) diag += g->inv_dz2;
            L_phi[(size_t)row * stride + 0u] = diag;
        }
    }
    cholesky_band_factor(L_phi, N, nz);
    g->L_phi = L_phi;
}

static void grid_free(Grid *g) {
    free(g->x); free(g->z); free(g->damp); free(g->cs_d_sq); free(g->shelter);
    free(g->is_sun); free(g->cp_sun); free(g->win_type);
    free(g->is_pass); free(g->is_cargo);
    free(g->is_sup_dash); free(g->is_sup_flr); free(g->is_hvac_ret);
    free(g->L_psi); free(g->L_phi);
}

/* ============================================================================
 * 2. Upper-Cabin Grazing Shear Streamfunction (Passes Over Beltline Seatback)
 * ============================================================================ */
static double smoothstep(double edge0, double edge1, double x) {
    double t = (x - edge0) / (edge1 - edge0);
    if (t <= 0.0) return 0.0;
    if (t >= 1.0) return 1.0;
    return t * t * (3.0 - 2.0 * t);
}

static void precompute_psi_ram_corners(const Grid *g, double v_ms, double *psi_ram_c) {
    const int nx = g->nx;
    const int nz = g->nz;
    memset(psi_ram_c, 0, (size_t)(nx + 1) * (size_t)(nz + 1) * sizeof(double));
    if (v_ms <= 0.0) return;

    const double c_shear = -0.055 * CABIN_H * v_ms;
    const double x_baf = (double)g->i_baffle * g->dx;

    for (int ic = 1; ic < nx; ++ic) {
        double xc = (double)ic * g->dx;
        double env_x = smoothstep(0.45, 0.70, xc) * (1.0 - smoothstep(2.45, 2.80, xc));
        if (env_x <= 0.0) continue;
        double phase = sin(2.0 * M_PI * (xc - 0.50) / (2.75 - 0.50));
        double rear_atten = (xc > x_baf) ? 0.55 : 1.0;

        for (int jc = 1; jc < nz; ++jc) {
            if (g->has_baffle && ic == g->i_baffle && jc <= g->j_baffle) continue;
            double zc = (double)jc * g->dz;
            double z_mask = (g->has_baffle && xc >= x_baf - g->dx)
                          ? smoothstep(SEAT_H - 0.04, SEAT_H + 0.06, zc)
                          : 1.0;
            double zf = zc / CABIN_H;
            double pen = exp(-(CABIN_H - zc) / RAM_DELTA);
            psi_ram_c[n_idx(ic, jc, nz)] = c_shear * env_x * rear_atten * z_mask * phase * zf * (1.0 - zf) * pen;
        }
    }
}

/* ============================================================================
 * 3. Grazing-Flow Orifice Law & Pressure-Balanced Aperture + HVAC Exchange
 * ============================================================================ */
static inline double orifice_vel_grazing(double dp, double v_ms) {
    if (dp == 0.0) return 0.0;
    double sgn = (dp > 0.0) ? 1.0 : -1.0;
    double v_id = sqrt(2.0 * fabs(dp));
    double cd_eff = CD_STATIC;
    if (v_ms > 0.0) {
        cd_eff = CD_STATIC / (1.0 + GRAZE_GAMMA * v_ms / (v_id + 0.15 * v_ms));
    }
    return sgn * cd_eff * v_id;
}

static double eval_net_flux(
    const Grid *g,
    const double * restrict p_buoy,
    const double * restrict p_buoy_top,
    double v_ms,
    double q_dyn,
    double q_hvac_fresh,
    double p0
) {
    const int nx = g->nx;
    const int nz = g->nz;
    const double a_cell_lat = 2.0 * g->dx * g->dz;
    const double a_cell_sun = SUN_W_EFF * g->dx;
    const double a_cell_ext = (g->n_ext_cells > 0) ? (AREA_EXT_TOT / (double)g->n_ext_cells) : 0.0;
    double net = -q_hvac_fresh;

    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < nz; ++j) {
            int id = c_idx(i, j, nz);
            uint8_t wt = g->win_type[id];
            if (wt == 1u || wt == 2u) {
                double cp = (wt == 1u) ? CP_FRONT_WIN : CP_REAR_WIN;
                double dp = p0 + p_buoy[id] - cp * q_dyn;
                net += orifice_vel_grazing(dp, v_ms) * a_cell_lat;
            } else if (wt == 3u) {
                double dp = p0 + p_buoy[id] - CP_EXTRACTOR * q_dyn - DP_CRACK_EXT;
                if (dp > 0.0) net += orifice_vel_grazing(dp, v_ms) * a_cell_ext;
            }
        }
        if (g->is_sun[i]) {
            double dp = p0 + p_buoy_top[i] - g->cp_sun[i] * q_dyn;
            net += orifice_vel_grazing(dp, v_ms) * a_cell_sun;
        }
    }
    return net;
}

static void compute_aperture_and_hvac_exchange(
    const Grid *g,
    const double * restrict Temp,
    double T_amb,
    double beta_g,
    double v_ms,
    HvacMode hvac_mode,
    const uint8_t * restrict sup_mask,
    int n_sup_cells,
    double q_hvac_vol,
    double * restrict p_buoy,
    double * restrict p_buoy_top,
    double * restrict q_lat,
    double * restrict q_hvac,
    double * restrict w_sun,
    double * restrict rhs_phi,
    double *out_qmax,
    double *out_q_out_vol
) {
    const int nx = g->nx;
    const int nz = g->nz;
    const double q_dyn = 0.5 * v_ms * v_ms;
    const double dV_cell = CABIN_W_EFF * g->dx * g->dz;
    const double a_cell_lat = 2.0 * g->dx * g->dz;
    const double a_cell_ext = (g->n_ext_cells > 0) ? (AREA_EXT_TOT / (double)g->n_ext_cells) : 0.0;
    const double sun_w_ratio = SUN_W_EFF / CABIN_W_EFF;
    const double q_hvac_fresh = (hvac_mode == HVAC_FRESH) ? q_hvac_vol : 0.0;

    double p_min = 1e30, p_max = -1e30;
    for (int i = 0; i < nx; ++i) {
        double p_acc = 0.0;
        for (int j = 0; j < nz; ++j) {
            int id = c_idx(i, j, nz);
            double dpb = beta_g * (Temp[id] - T_amb) * g->dz;
            double p_mid = p_acc + 0.5 * dpb;
            p_buoy[id] = p_mid;
            p_acc += dpb;

            uint8_t wt = g->win_type[id];
            if (wt != 0u) {
                double cp = (wt == 1u) ? CP_FRONT_WIN : (wt == 2u ? CP_REAR_WIN : CP_EXTRACTOR);
                double p_eff = cp * q_dyn - p_mid;
                if (p_eff < p_min) p_min = p_eff;
                if (p_eff > p_max) p_max = p_eff;
            }
        }
        p_buoy_top[i] = p_acc;
        if (g->is_sun[i]) {
            double p_eff = g->cp_sun[i] * q_dyn - p_acc;
            if (p_eff < p_min) p_min = p_eff;
            if (p_eff > p_max) p_max = p_eff;
        }
    }

    double span = fmax(1.0, p_max - p_min);
    double lo = p_min - span;
    double hi = p_max + span;
    while (eval_net_flux(g, p_buoy, p_buoy_top, v_ms, q_dyn, q_hvac_fresh, lo) > 0.0) lo -= span, span *= 2.0;
    while (eval_net_flux(g, p_buoy, p_buoy_top, v_ms, q_dyn, q_hvac_fresh, hi) < 0.0) hi += span, span *= 2.0;

    for (int it = 0; it < 48; ++it) {
        double mid = 0.5 * (lo + hi);
        if (eval_net_flux(g, p_buoy, p_buoy_top, v_ms, q_dyn, q_hvac_fresh, mid) > 0.0) hi = mid;
        else lo = mid;
    }
    double p0 = 0.5 * (lo + hi);

    memset(q_lat, 0, (size_t)g->ntot * sizeof(double));
    memset(q_hvac, 0, (size_t)g->ntot * sizeof(double));
    memset(w_sun, 0, (size_t)nx * sizeof(double));
    memset(rhs_phi, 0, (size_t)g->ntot * sizeof(double));

    double qmax = 0.0;
    double q_out_vol = 0.0;
    double rhs_sum = 0.0;

    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < nz; ++j) {
            int id = c_idx(i, j, nz);
            uint8_t wt = g->win_type[id];
            if (wt == 1u || wt == 2u) {
                double cp = (wt == 1u) ? CP_FRONT_WIN : CP_REAR_WIN;
                double v_n = orifice_vel_grazing(p0 + p_buoy[id] - cp * q_dyn, v_ms);
                double q_cell = (v_n * a_cell_lat) / dV_cell;
                q_lat[id] = q_cell;
                rhs_phi[id] += q_cell;
                rhs_sum += q_cell;
                if (v_n > 0.0) q_out_vol += v_n * a_cell_lat;
            } else if (wt == 3u) {
                double dp = p0 + p_buoy[id] - CP_EXTRACTOR * q_dyn - DP_CRACK_EXT;
                if (dp > 0.0) {
                    double v_n = orifice_vel_grazing(dp, v_ms);
                    double q_cell = (v_n * a_cell_ext) / dV_cell;
                    q_lat[id] = q_cell;
                    rhs_phi[id] += q_cell;
                    rhs_sum += q_cell;
                    q_out_vol += v_n * a_cell_ext;
                }
            }
        }
        if (g->is_sun[i]) {
            double v_n = orifice_vel_grazing(p0 + p_buoy_top[i] - g->cp_sun[i] * q_dyn, v_ms);
            double ws = sun_w_ratio * v_n;
            w_sun[i] = ws;
            double qs = ws * g->inv_dz;
            rhs_phi[c_idx(i, nz - 1, nz)] += qs;
            rhs_sum += qs;
            if (v_n > 0.0) q_out_vol += v_n * (SUN_W_EFF * g->dx);
        }
    }

    if (hvac_mode != HVAC_OFF && q_hvac_vol > 0.0 && n_sup_cells > 0) {
        double q_sup = -(q_hvac_vol / ((double)n_sup_cells * dV_cell));
        double q_ret = (hvac_mode == HVAC_RECIRC && g->n_ret_cells > 0)
                     ? +(q_hvac_vol / ((double)g->n_ret_cells * dV_cell)) : 0.0;
        for (int k = 0; k < g->ntot; ++k) {
            if (sup_mask[k]) {
                q_hvac[k] += q_sup;
                rhs_phi[k] += q_sup;
                rhs_sum += q_sup;
            }
            if (q_ret > 0.0 && g->is_hvac_ret[k]) {
                q_hvac[k] += q_ret;
                rhs_phi[k] += q_ret;
                rhs_sum += q_ret;
            }
        }
    }

    for (int k = 0; k < g->ntot; ++k) {
        double aq = fabs(q_lat[k]) + fabs(q_hvac[k]);
        if (aq > qmax) qmax = aq;
    }

    double corr = rhs_sum / (double)g->ntot;
    for (int k = 0; k < g->ntot; ++k) rhs_phi[k] -= corr;
    rhs_phi[0] = 0.0;

    *out_qmax = qmax;
    *out_q_out_vol = q_out_vol;
}

/* ============================================================================
 * 4. Helmholtz Velocity Recovery (Respecting Beltline Seatback Baffle)
 * ============================================================================ */
static void compute_velocities(
    const Grid *g,
    const double * restrict psi,
    const double * restrict psi_ram_c,
    const double * restrict phi_pot,
    const double * restrict w_sun,
    double * restrict psi_c,
    double * restrict u_face,
    double * restrict w_face,
    double *out_umax,
    double *out_wmax
) {
    const int nx = g->nx;
    const int nz = g->nz;

    for (int ic = 0; ic <= nx; ++ic) {
        psi_c[n_idx(ic, 0, nz)]  = 0.0;
        psi_c[n_idx(ic, nz, nz)] = 0.0;
        if (ic == 0 || ic == nx) {
            for (int jc = 1; jc < nz; ++jc) psi_c[n_idx(ic, jc, nz)] = 0.0;
        } else {
            for (int jc = 1; jc < nz; ++jc) {
                if (g->has_baffle && ic == g->i_baffle && jc <= g->j_baffle) {
                    psi_c[n_idx(ic, jc, nz)] = 0.0;
                } else {
                    double p_avg = 0.25 * (
                        psi[c_idx(ic - 1, jc - 1, nz)] + psi[c_idx(ic, jc - 1, nz)] +
                        psi[c_idx(ic - 1, jc, nz)]     + psi[c_idx(ic, jc, nz)]
                    );
                    psi_c[n_idx(ic, jc, nz)] = p_avg + psi_ram_c[n_idx(ic, jc, nz)];
                }
            }
        }
    }

    double umax = 0.0, wmax = 0.0;

    for (int j = 0; j < nz; ++j) {
        u_face[0 * nz + j]  = 0.0;
        u_face[nx * nz + j] = 0.0;
    }
    for (int ic = 1; ic < nx; ++ic) {
        for (int j = 0; j < nz; ++j) {
            if (face_is_baffled(g, ic, j)) {
                u_face[ic * nz + j] = 0.0;
            } else {
                double u_rot = (psi_c[n_idx(ic, j + 1, nz)] - psi_c[n_idx(ic, j, nz)]) * g->inv_dz;
                double u_pot = (phi_pot[c_idx(ic, j, nz)] - phi_pot[c_idx(ic - 1, j, nz)]) * g->inv_dx;
                double u = u_rot + u_pot;
                u_face[ic * nz + j] = u;
                double au = fabs(u);
                if (au > umax) umax = au;
            }
        }
    }

    for (int i = 0; i < nx; ++i) {
        w_face[i * (nz + 1) + 0] = 0.0;
        for (int jc = 1; jc < nz; ++jc) {
            double w_rot = -(psi_c[n_idx(i + 1, jc, nz)] - psi_c[n_idx(i, jc, nz)]) * g->inv_dx;
            double w_pot = (phi_pot[c_idx(i, jc, nz)] - phi_pot[c_idx(i, jc - 1, nz)]) * g->inv_dz;
            double w = w_rot + w_pot;
            w_face[i * (nz + 1) + jc] = w;
            double aw = fabs(w);
            if (aw > wmax) wmax = aw;
        }
        double wt = g->is_sun[i] ? w_sun[i] : 0.0;
        w_face[i * (nz + 1) + nz] = wt;
        double aw = fabs(wt);
        if (aw > wmax) wmax = aw;
    }

    *out_umax = umax;
    *out_wmax = wmax;
}

/* ============================================================================
 * 5. 3D-Augmented Smagorinsky Turbulence Closure (with Richardson Damping)
 * ============================================================================ */
static void compute_turbulence(
    const Grid *g,
    double v_ms_eff,
    HvacMode hvac_mode,
    double hvac_ach,
    double beta_g,
    const double * restrict Temp,
    const double * restrict u_face,
    const double * restrict w_face,
    double * restrict u_cc,
    double * restrict w_cc,
    double * restrict nu_eff
) {
    const int nx = g->nx;
    const int nz = g->nz;
    const double l_mix = 0.17 * CABIN_H;
    const double inv_lm = 1.0 / l_mix;

    /* 3D spanwise window-jet & HVAC blower turbulence scales */
    double u_rms_ram  = 0.068 * v_ms_eff;
    double u_rms_hvac = (hvac_mode != HVAC_OFF) ? (0.36 * (hvac_ach / 65.0)) : 0.0;
    double u_rms_3d   = sqrt(u_rms_ram * u_rms_ram + u_rms_hvac * u_rms_hvac);

    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < nz; ++j) {
            int id = c_idx(i, j, nz);
            u_cc[id] = 0.5 * (u_face[i * nz + j] + u_face[(i + 1) * nz + j]);
            w_cc[id] = 0.5 * (w_face[i * (nz + 1) + j] + w_face[i * (nz + 1) + (j + 1)]);
        }
    }

    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < nz; ++j) {
            int id = c_idx(i, j, nz);
            double du_dx = (u_face[(i + 1) * nz + j] - u_face[i * nz + j]) * g->inv_dx;
            double dw_dz = (w_face[i * (nz + 1) + (j + 1)] - w_face[i * (nz + 1) + j]) * g->inv_dz;

            double u_bot = (j > 0) ? u_cc[c_idx(i, j - 1, nz)] : -u_cc[id];
            double u_top = (j < nz - 1) ? u_cc[c_idx(i, j + 1, nz)]
                                        : (g->is_sun[i] ? u_cc[id] : -u_cc[id]);
            double du_dz = 0.5 * (u_top - u_bot) * g->inv_dz;

            bool blk_l = (i == 0) || face_is_baffled(g, i, j);
            bool blk_r = (i == nx - 1) || face_is_baffled(g, i + 1, j);
            double w_l = (!blk_l) ? w_cc[c_idx(i - 1, j, nz)] : -w_cc[id];
            double w_r = (!blk_r) ? w_cc[c_idx(i + 1, j, nz)] : -w_cc[id];
            double dw_dx = 0.5 * (w_r - w_l) * g->inv_dx;

            double shear = du_dz + dw_dx;
            double s_sq  = 2.0 * (du_dx * du_dx + dw_dz * dw_dz) + shear * shear;
            double nu_sgs = g->cs_d_sq[id] * sqrt(s_sq);

            double nu_3d = 0.0;
            if (u_rms_3d > 0.0) {
                double u_loc = u_rms_3d * g->shelter[id];
                double nu_3d_0 = 0.045 * u_loc * g->damp[id] * l_mix;

                /* Stable stratification damping via gradient Richardson number */
                int jm = (j > 0) ? (j - 1) : 0;
                int jp = (j < nz - 1) ? (j + 1) : (nz - 1);
                double dT_dz = (Temp[c_idx(i, jp, nz)] - Temp[c_idx(i, jm, nz)])
                             / ((double)(jp - jm) * g->dz);
                double f_strat = 1.0;
                if (dT_dz > 0.0) {
                    double N_sq = beta_g * dT_dz;
                    double s_3d = u_loc * inv_lm;
                    double Ri_g = N_sq / (s_sq + s_3d * s_3d + 1e-4);
                    f_strat = 1.0 / (1.0 + 1.5 * Ri_g);
                }
                nu_3d = f_strat * nu_3d_0;
            }

            double nu = NU_MOL + nu_sgs + nu_3d;
            nu_eff[id] = (nu < NU_CAP_MAX) ? nu : NU_CAP_MAX;
        }
    }
}

/* ============================================================================
 * 6. 2nd-Order Van Leer TVD Advection + Window & HVAC Exchange
 * ============================================================================ */
static inline double van_leer(double num, double den) {
    if (fabs(den) < 1e-15) return 0.0;
    double r = num / den;
    if (r <= 0.0) return 0.0;
    return (2.0 * r) / (1.0 + r);
}

static void compute_tvd_advection(
    const Grid *g,
    const double * restrict phi,
    const double * restrict u_face,
    const double * restrict w_face,
    const double * restrict q_lat,
    const double * restrict q_hvac,
    double phi_ext,
    double phi_hvac_sup,
    double * restrict adv_out
) {
    const int nx = g->nx;
    const int nz = g->nz;
    memset(adv_out, 0, (size_t)g->ntot * sizeof(double));

    for (int i = 1; i < nx; ++i) {
        for (int j = 0; j < nz; ++j) {
            if (face_is_baffled(g, i, j)) continue;
            double u = u_face[i * nz + j];
            double pL = phi[c_idx(i - 1, j, nz)];
            double pR = phi[c_idx(i, j, nz)];
            double p_face;
            if (u >= 0.0) {
                bool can_l = (i >= 2) && !face_is_baffled(g, i - 1, j);
                double lim = can_l ? van_leer(pL - phi[c_idx(i - 2, j, nz)], pR - pL) : 0.0;
                p_face = pL + 0.5 * lim * (pR - pL);
            } else {
                bool can_r = (i <= nx - 2) && !face_is_baffled(g, i + 1, j);
                double lim = can_r ? van_leer(pR - phi[c_idx(i + 1, j, nz)], pL - pR) : 0.0;
                p_face = pR + 0.5 * lim * (pL - pR);
            }
            double flux = u * p_face * g->inv_dx;
            adv_out[c_idx(i - 1, j, nz)] -= flux;
            adv_out[c_idx(i, j, nz)]     += flux;
        }
    }

    for (int i = 0; i < nx; ++i) {
        for (int j = 1; j < nz; ++j) {
            double w = w_face[i * (nz + 1) + j];
            double pB = phi[c_idx(i, j - 1, nz)];
            double pT = phi[c_idx(i, j, nz)];
            double p_face;
            if (w >= 0.0) {
                double lim = (j >= 2) ? van_leer(pB - phi[c_idx(i, j - 2, nz)], pT - pB) : 0.0;
                p_face = pB + 0.5 * lim * (pT - pB);
            } else {
                double lim = (j <= nz - 2) ? van_leer(pT - phi[c_idx(i, j + 1, nz)], pB - pT) : 0.0;
                p_face = pT + 0.5 * lim * (pB - pT);
            }
            double flux = w * p_face * g->inv_dz;
            adv_out[c_idx(i, j - 1, nz)] -= flux;
            adv_out[c_idx(i, j, nz)]     += flux;
        }

        if (g->is_sun[i]) {
            double w_top = w_face[i * (nz + 1) + nz];
            double p_top = (w_top >= 0.0) ? phi[c_idx(i, nz - 1, nz)] : phi_ext;
            adv_out[c_idx(i, nz - 1, nz)] -= w_top * p_top * g->inv_dz;
        }
    }

    for (int k = 0; k < g->ntot; ++k) {
        double ql = q_lat[k];
        if (ql > 0.0)      adv_out[k] -= ql * phi[k];
        else if (ql < 0.0) adv_out[k] -= ql * phi_ext;

        double qh = q_hvac[k];
        if (qh > 0.0)      adv_out[k] -= qh * phi[k];
        else if (qh < 0.0) adv_out[k] -= qh * phi_hvac_sup;
    }
}

/* ============================================================================
 * 7. Variable-Coefficient LOD-ADI Diffusion (Baffle + Envelope Conduction)
 * ============================================================================ */
static void thomas_solve(int n, const double *a, const double *b, const double *c,
                         double *d, double *c_prime) {
    double inv = 1.0 / b[0];
    c_prime[0] = c[0] * inv;
    d[0] *= inv;
    for (int i = 1; i < n; ++i) {
        double denom = b[i] - a[i] * c_prime[i - 1];
        inv = 1.0 / denom;
        c_prime[i] = c[i] * inv;
        d[i] = (d[i] - a[i] * d[i - 1]) * inv;
    }
    for (int i = n - 2; i >= 0; --i) d[i] -= c_prime[i] * d[i + 1];
}

static void diffuse_adi(
    const Grid *g,
    double * restrict phi,
    const double * restrict nu_eff,
    const double * restrict w_sun,
    double inv_pr_sc,
    double dt,
    bool bc_wall_dirichlet,
    double phi_open,
    double u_shell_wall,
    const double * restrict w_left,
    const double * restrict w_right,
    const double * restrict w_bot,
    const double * restrict w_top,
    const double * restrict w_baf_l,
    const double * restrict w_baf_r,
    double * restrict a, double * restrict b, double * restrict c,
    double * restrict rhs, double * restrict cp
) {
    const int nx = g->nx;
    const int nz = g->nz;
    const double rx = dt * g->inv_dx2;
    const double rz = dt * g->inv_dz2;
    const double r_sh_x = (u_shell_wall > 0.0) ? (dt * u_shell_wall / (RHO_CP_AIR * g->dx)) : 0.0;
    const double r_sh_z = (u_shell_wall > 0.0) ? (dt * u_shell_wall / (RHO_CP_AIR * g->dz)) : 0.0;

    for (int j = 0; j < nz; ++j) {
        for (int i = 0; i < nx; ++i) {
            bool blk_l = (i == 0) || face_is_baffled(g, i, j);
            bool blk_r = (i == nx - 1) || face_is_baffled(g, i + 1, j);
            double k_c = nu_eff[c_idx(i, j, nz)] * inv_pr_sc;
            double k_l = (!blk_l) ? 0.5 * (k_c + nu_eff[c_idx(i - 1, j, nz)] * inv_pr_sc) : 0.0;
            double k_r = (!blk_r) ? 0.5 * (k_c + nu_eff[c_idx(i + 1, j, nz)] * inv_pr_sc) : 0.0;

            a[i] = -rx * k_l;
            c[i] = -rx * k_r;
            b[i] = 1.0 + rx * (k_l + k_r);
            rhs[i] = phi[c_idx(i, j, nz)];

            if (bc_wall_dirichlet) {
                double kw = 2.0 * rx * k_c;
                if (i == 0) { b[i] += kw; rhs[i] += kw * w_left[j]; }
                else if (face_is_baffled(g, i, j)) { b[i] += kw; rhs[i] += kw * w_baf_r[j]; }

                if (i == nx - 1) { b[i] += kw; rhs[i] += kw * w_right[j]; }
                else if (face_is_baffled(g, i + 1, j)) { b[i] += kw; rhs[i] += kw * w_baf_l[j]; }
            } else if (r_sh_x > 0.0) {
                if (i == 0 || i == nx - 1) {
                    b[i] += r_sh_x;
                    rhs[i] += r_sh_x * phi_open;
                }
            }
        }
        thomas_solve(nx, a, b, c, rhs, cp);
        for (int i = 0; i < nx; ++i) phi[c_idx(i, j, nz)] = rhs[i];
    }

    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < nz; ++j) {
            double k_c = nu_eff[c_idx(i, j, nz)] * inv_pr_sc;
            double k_b = (j > 0) ? 0.5 * (k_c + nu_eff[c_idx(i, j - 1, nz)] * inv_pr_sc) : 0.0;
            double k_t = (j < nz - 1) ? 0.5 * (k_c + nu_eff[c_idx(i, j + 1, nz)] * inv_pr_sc) : 0.0;

            a[j] = -rz * k_b;
            c[j] = -rz * k_t;
            b[j] = 1.0 + rz * (k_b + k_t);
            rhs[j] = phi[c_idx(i, j, nz)];

            if (j == 0) {
                if (bc_wall_dirichlet) {
                    double kw = 2.0 * rz * k_c;
                    b[j] += kw; rhs[j] += kw * w_bot[i];
                } else if (r_sh_z > 0.0) {
                    b[j] += r_sh_z; rhs[j] += r_sh_z * phi_open;
                }
            }
            if (j == nz - 1) {
                double kw = 2.0 * rz * k_c;
                if (g->is_sun[i]) {
                    if (bc_wall_dirichlet || w_sun[i] <= 0.0) {
                        b[j] += kw; rhs[j] += kw * phi_open;
                    }
                } else if (bc_wall_dirichlet) {
                    b[j] += kw; rhs[j] += kw * w_top[i];
                } else if (r_sh_z > 0.0) {
                    b[j] += r_sh_z; rhs[j] += r_sh_z * phi_open;
                }
            }
        }
        thomas_solve(nz, a, b, c, rhs, cp);
        for (int j = 0; j < nz; ++j) phi[c_idx(i, j, nz)] = rhs[j];
    }
}

/* ============================================================================
 * 8. Snapshot Export (Exact Schema for plot_fvm_snapshots.R) & Case Runner
 * ============================================================================ */
static void write_snapshot_csv(
    const Grid *g, const char *filename, double t_now,
    const double *psi, const double *psi_ram_c,
    const double *u_cc, const double *w_cc,
    const double *Temp, const double *Conc
) {
    FILE *fp = fopen(filename, "w");
    if (!fp) return;
    fprintf(fp, "t_s,x,z,psi,u,w,Temp,Conc\n");
    const int nz = g->nz;
    for (int i = 0; i < g->nx; ++i) {
        for (int j = 0; j < nz; ++j) {
            int id = c_idx(i, j, nz);
            double psi_ram_cc = 0.25 * (
                psi_ram_c[n_idx(i, j, nz)]     + psi_ram_c[n_idx(i + 1, j, nz)] +
                psi_ram_c[n_idx(i, j + 1, nz)] + psi_ram_c[n_idx(i + 1, j + 1, nz)]
            );
            double psi_tot = psi[id] + psi_ram_cc;
            fprintf(fp, "%.4f,%.5f,%.5f,%.6e,%.6e,%.6e,%.4f,%.6f\n",
                    t_now, g->x[i], g->z[j], psi_tot, u_cc[id], w_cc[id], Temp[id], Conc[id]);
        }
    }
    fclose(fp);
}

static inline double cell_u_pot(const Grid *g, const double *phi_pot, int i, int j) {
    const int nz = g->nz;
    double ul = (i > 0 && !face_is_baffled(g, i, j))
              ? (phi_pot[c_idx(i, j, nz)] - phi_pot[c_idx(i - 1, j, nz)]) * g->inv_dx : 0.0;
    double ur = (i < g->nx - 1 && !face_is_baffled(g, i + 1, j))
              ? (phi_pot[c_idx(i + 1, j, nz)] - phi_pot[c_idx(i, j, nz)]) * g->inv_dx : 0.0;
    return 0.5 * (ul + ur);
}

static inline double cell_w_pot(const Grid *g, const double *phi_pot, const double *w_sun, int i, int j) {
    const int nz = g->nz;
    double wb = (j > 0) ? (phi_pot[c_idx(i, j, nz)] - phi_pot[c_idx(i, j - 1, nz)]) * g->inv_dz : 0.0;
    double wt = (j < nz - 1) ? (phi_pot[c_idx(i, j + 1, nz)] - phi_pot[c_idx(i, j, nz)]) * g->inv_dz
                             : (g->is_sun[i] ? w_sun[i] : 0.0);
    return 0.5 * (wb + wt);
}

static CaseResult run_case(
    const Grid *g, int season, int v_mph, int dT_F,
    double t_max, double cfl_target, double dt_max,
    double h_trim, double u_shell, double amb_breeze,
    HvacMode hvac_mode, HvacTempMode hvac_tmode,
    double hvac_ach, double hvac_filter,
    bool dump_snaps, const char *out_prefix
) {
    const int nx = g->nx;
    const int nz = g->nz;
    const int N = g->ntot;
    const int nmax = (nx > nz) ? nx : nz;

    double dT_K       = fabs((double)dT_F) * (5.0 / 9.0);
    double T_amb      = (season == 0) ? 273.15 : 305.37;
    double T_init     = (season == 0) ? (T_amb + dT_K) : (T_amb - dT_K);
    double T_trim     = T_init;
    double beta_g     = GRAV_G / T_amb;
    double v_ms       = (double)v_mph * 0.44704;
    double v_ms_eff   = (v_ms > amb_breeze) ? v_ms : amb_breeze;
    double k_trim     = (h_trim > 0.0) ? (h_trim * SURF_VOL_R / RHO_CP_AIR) : 0.0;
    double q_hvac_vol = (hvac_mode != HVAC_OFF) ? (hvac_ach * CABIN_VOL / 3600.0) : 0.0;
    double u_jet_hvac = (hvac_mode != HVAC_OFF) ? (1.35 * (hvac_ach / 65.0)) : 0.0;

    /* Seasonal vent routing: winter auto -> floor vents; summer auto or ambient -> upper dash */
    bool use_floor_vents = (hvac_tmode == HVAC_TEMP_AUTO && season == 0);
    const uint8_t *sup_mask = use_floor_vents ? g->is_sup_flr : g->is_sup_dash;
    int n_sup_cells         = use_floor_vents ? g->n_sup_flr  : g->n_sup_dash;
    double T_hvac_sup       = (hvac_tmode == HVAC_TEMP_AUTO) ? T_init : T_amb;

    double *psi        = (double *)xcalloc((size_t)N, sizeof(double));
    double *phi_pot    = (double *)xcalloc((size_t)N, sizeof(double));
    double *omega      = (double *)xcalloc((size_t)N, sizeof(double));
    double *Temp       = (double *)xmalloc((size_t)N * sizeof(double));
    double *Conc       = (double *)xmalloc((size_t)N * sizeof(double));
    double *tmp1       = (double *)xmalloc((size_t)N * sizeof(double));
    double *adv1       = (double *)xmalloc((size_t)N * sizeof(double));
    double *adv2       = (double *)xmalloc((size_t)N * sizeof(double));
    double *src_om     = (double *)xmalloc((size_t)N * sizeof(double));
    double *fx_jet     = (double *)xcalloc((size_t)N, sizeof(double));
    double *nu_eff     = (double *)xmalloc((size_t)N * sizeof(double));
    double *u_cc       = (double *)xcalloc((size_t)N, sizeof(double));
    double *w_cc       = (double *)xcalloc((size_t)N, sizeof(double));
    double *p_buoy     = (double *)xmalloc((size_t)N * sizeof(double));
    double *p_buoy_top = (double *)xmalloc((size_t)nx * sizeof(double));
    double *q_lat      = (double *)xcalloc((size_t)N, sizeof(double));
    double *q_hvac     = (double *)xcalloc((size_t)N, sizeof(double));
    double *w_sun      = (double *)xcalloc((size_t)nx, sizeof(double));
    double *rhs_phi    = (double *)xcalloc((size_t)N, sizeof(double));

    double *psi_ram_c  = (double *)xmalloc((size_t)(nx + 1) * (size_t)(nz + 1) * sizeof(double));
    double *psi_c      = (double *)xmalloc((size_t)(nx + 1) * (size_t)(nz + 1) * sizeof(double));
    double *u_face     = (double *)xmalloc((size_t)(nx + 1) * (size_t)nz * sizeof(double));
    double *w_face     = (double *)xmalloc((size_t)nx * (size_t)(nz + 1) * sizeof(double));

    double *w_left     = (double *)xcalloc((size_t)nz, sizeof(double));
    double *w_right    = (double *)xcalloc((size_t)nz, sizeof(double));
    double *w_bot      = (double *)xcalloc((size_t)nx, sizeof(double));
    double *w_top      = (double *)xcalloc((size_t)nx, sizeof(double));
    double *w_baf_l    = (double *)xcalloc((size_t)nz, sizeof(double));
    double *w_baf_r    = (double *)xcalloc((size_t)nz, sizeof(double));

    double *ta = (double *)xmalloc((size_t)nmax * sizeof(double));
    double *tb = (double *)xmalloc((size_t)nmax * sizeof(double));
    double *tc = (double *)xmalloc((size_t)nmax * sizeof(double));
    double *trhs = (double *)xmalloc((size_t)nmax * sizeof(double));
    double *tcp = (double *)xmalloc((size_t)nmax * sizeof(double));

    precompute_psi_ram_corners(g, v_ms_eff, psi_ram_c);

    for (int i = 0; i < nx; ++i) {
        double sx = sin(M_PI * g->x[i] / CABIN_L);
        for (int j = 0; j < nz; ++j) {
            int id = c_idx(i, j, nz);
            Temp[id] = T_init + 0.05 * dT_K * sx * sin(M_PI * g->z[j] / CABIN_H);
            Conc[id] = 1.0;
        }
    }

    double t_now = 0.0, t_pass_s = -1.0, t_mean_s = -1.0, t_cargo_s = -1.0;
    double c_pass = 1.0, c_mean = 1.0, c_cargo = 1.0;
    double ach_integral = 0.0;
    long steps = 0;

    const double snap_t[2] = { (v_mph == 0) ? 60.0 : 30.0, (v_mph == 0) ? 180.0 : 60.0 };
    bool snap_done[2] = {false, false};

    while (t_now < t_max) {
        double qmax = 0.0, q_out_vol = 0.0;
	compute_aperture_and_hvac_exchange(
            g, Temp, T_amb, beta_g, v_ms, hvac_mode, sup_mask, n_sup_cells, q_hvac_vol,
            p_buoy, p_buoy_top, q_lat, q_hvac, w_sun, rhs_phi, &qmax, &q_out_vol
        );

        cholesky_band_solve(g->L_psi, N, nz, omega, psi);
        cholesky_band_solve(g->L_phi, N, nz, rhs_phi, phi_pot);

        double umax = 0.0, wmax = 0.0;
        compute_velocities(g, psi, psi_ram_c, phi_pot, w_sun, psi_c, u_face, w_face, &umax, &wmax);
        compute_turbulence(g, v_ms_eff, hvac_mode, hvac_ach, beta_g, Temp,
                           u_face, w_face, u_cc, w_cc, nu_eff);

        double rate = umax * g->inv_dx + wmax * g->inv_dz + qmax;
        double dt = (rate > 1e-12) ? (cfl_target / rate) : dt_max;
        if (dt > dt_max) dt = dt_max;
        if (t_now + dt > t_max) dt = t_max - t_now;

        double ach_step = (q_out_vol * 3600.0 / CABIN_VOL)
                        + ((hvac_mode == HVAC_RECIRC) ? (hvac_filter * hvac_ach) : 0.0);
        ach_integral += ach_step * dt;

        /* Exact Helmholtz no-slip Thom wall vorticity (including grad(phi_pot) slip) */
        const double relax = 0.30;
        for (int j = 0; j < nz; ++j) {
            double wp_l = cell_w_pot(g, phi_pot, w_sun, 0, j);
            double wp_r = cell_w_pot(g, phi_pot, w_sun, nx - 1, j);
            w_left[j]  = (1.0 - relax) * w_left[j]  + relax * (-8.0 * psi[c_idx(0, j, nz)] * g->inv_dx2 + 4.0 * wp_l * g->inv_dx);
            w_right[j] = (1.0 - relax) * w_right[j] + relax * (-8.0 * psi[c_idx(nx - 1, j, nz)] * g->inv_dx2 - 4.0 * wp_r * g->inv_dx);
            if (g->has_baffle && j < g->j_baffle) {
                double wp_bl = cell_w_pot(g, phi_pot, w_sun, g->i_baffle - 1, j);
                double wp_br = cell_w_pot(g, phi_pot, w_sun, g->i_baffle, j);
                w_baf_l[j] = (1.0 - relax) * w_baf_l[j] + relax * (-8.0 * psi[c_idx(g->i_baffle - 1, j, nz)] * g->inv_dx2 - 4.0 * wp_bl * g->inv_dx);
                w_baf_r[j] = (1.0 - relax) * w_baf_r[j] + relax * (-8.0 * psi[c_idx(g->i_baffle, j, nz)] * g->inv_dx2 + 4.0 * wp_br * g->inv_dx);
            }
        }
        for (int i = 0; i < nx; ++i) {
            double up_b = cell_u_pot(g, phi_pot, i, 0);
            w_bot[i] = (1.0 - relax) * w_bot[i] + relax * (-8.0 * psi[c_idx(i, 0, nz)] * g->inv_dz2 - 4.0 * up_b * g->inv_dz);
            if (g->is_sun[i]) {
                w_top[i] = 0.0;
            } else {
                double up_t = cell_u_pot(g, phi_pot, i, nz - 1);
                w_top[i] = (1.0 - relax) * w_top[i] + relax * (-8.0 * psi[c_idx(i, nz - 1, nz)] * g->inv_dz2 + 4.0 * up_t * g->inv_dz);
            }
        }

        /* HVAC horizontal jet forcing -> vorticity dipole -d(fx)/dz */
        if (hvac_mode != HVAC_OFF && u_jet_hvac > 0.0) {
            for (int k = 0; k < N; ++k) {
                fx_jet[k] = sup_mask[k] ? (fabs(q_hvac[k]) * (u_jet_hvac - u_cc[k])) : 0.0;
            }
        }

        /* Combined vorticity source: Boussinesq buoyancy + HVAC jet curl */
        for (int i = 0; i < nx; ++i) {
            for (int j = 0; j < nz; ++j) {
                int id = c_idx(i, j, nz);
                bool blk_l = (i == 0) || face_is_baffled(g, i, j);
                bool blk_r = (i == nx - 1) || face_is_baffled(g, i + 1, j);
                int im = blk_l ? i : (i - 1);
                int ip = blk_r ? i : (i + 1);
                double denom = (double)(ip - im) * g->dx;
                double dT_dx = (denom > 0.0)
                             ? (Temp[c_idx(ip, j, nz)] - Temp[c_idx(im, j, nz)]) / denom : 0.0;
                double s_val = beta_g * dT_dx;

                if (hvac_mode != HVAC_OFF && u_jet_hvac > 0.0) {
                    int jm = (j > 0) ? (j - 1) : 0;
                    int jp = (j < nz - 1) ? (j + 1) : (nz - 1);
                    double dfx_dz = (fx_jet[c_idx(i, jp, nz)] - fx_jet[c_idx(i, jm, nz)])
                                  / ((double)(jp - jm) * g->dz);
                    s_val -= dfx_dz;
                }
                src_om[id] = s_val;
            }
        }

        /* HVAC recirculation intake concentration */
        double c_hvac_sup = 0.0;
        if (hvac_mode == HVAC_RECIRC && g->n_ret_cells > 0) {
            double c_ret_sum = 0.0;
            for (int k = 0; k < N; ++k) {
                if (g->is_hvac_ret[k]) c_ret_sum += Conc[k];
            }
            c_hvac_sup = (1.0 - hvac_filter) * (c_ret_sum / (double)g->n_ret_cells);
        }

        /* 1. Vorticity transport */
        compute_tvd_advection(g, omega, u_face, w_face, q_lat, q_hvac, 0.0, 0.0, adv1);
        for (int k = 0; k < N; ++k) tmp1[k] = omega[k] + dt * (adv1[k] + src_om[k]);
        compute_tvd_advection(g, tmp1, u_face, w_face, q_lat, q_hvac, 0.0, 0.0, adv2);
        for (int k = 0; k < N; ++k) omega[k] = 0.5 * (omega[k] + tmp1[k] + dt * (adv2[k] + src_om[k]));
        diffuse_adi(g, omega, nu_eff, w_sun, 1.0, dt, true, 0.0, 0.0,
                    w_left, w_right, w_bot, w_top, w_baf_l, w_baf_r, ta, tb, tc, trhs, tcp);

        /* 2. Temperature transport + shell conduction + interior trim coupling */
        compute_tvd_advection(g, Temp, u_face, w_face, q_lat, q_hvac, T_amb, T_hvac_sup, adv1);
        for (int k = 0; k < N; ++k) tmp1[k] = Temp[k] + dt * adv1[k];
        compute_tvd_advection(g, tmp1, u_face, w_face, q_lat, q_hvac, T_amb, T_hvac_sup, adv2);
        for (int k = 0; k < N; ++k) Temp[k] = 0.5 * (Temp[k] + tmp1[k] + dt * adv2[k]);
        diffuse_adi(g, Temp, nu_eff, w_sun, 1.0 / PR_AIR, dt, false, T_amb, u_shell,
                    NULL, NULL, NULL, NULL, NULL, NULL, ta, tb, tc, trhs, tcp);

        if (k_trim > 0.0) {
            double alpha_t = dt * k_trim;
            double inv_den = 1.0 / (1.0 + alpha_t);
            double t_sum = 0.0;
            for (int k = 0; k < N; ++k) {
                Temp[k] = (Temp[k] + alpha_t * T_trim) * inv_den;
                t_sum += Temp[k];
            }
            T_trim += (alpha_t / TRIM_CAP_R) * (t_sum / (double)N - T_trim);
        }

        /* 3. Contaminant C transport */
        compute_tvd_advection(g, Conc, u_face, w_face, q_lat, q_hvac, 0.0, c_hvac_sup, adv1);
        for (int k = 0; k < N; ++k) tmp1[k] = Conc[k] + dt * adv1[k];
        compute_tvd_advection(g, tmp1, u_face, w_face, q_lat, q_hvac, 0.0, c_hvac_sup, adv2);
        for (int k = 0; k < N; ++k) Conc[k] = 0.5 * (Conc[k] + tmp1[k] + dt * adv2[k]);
        diffuse_adi(g, Conc, nu_eff, w_sun, 1.0 / SC_TRACER, dt, false, 0.0, 0.0,
                    NULL, NULL, NULL, NULL, NULL, NULL, ta, tb, tc, trhs, tcp);

        double sum_pass = 0.0, sum_all = 0.0, sum_cargo = 0.0;
        for (int i = 0; i < nx; ++i) {
            bool pass  = (g->is_pass[i] != 0);
            bool cargo = (g->is_cargo[i] != 0);
            for (int j = 0; j < nz; ++j) {
                int id = c_idx(i, j, nz);
                double val = Conc[id];
                if (val < 0.0) val = 0.0;
                else if (val > 1.0) val = 1.0;
                Conc[id] = val;
                sum_all += val;
                if (pass)  sum_pass  += val;
                if (cargo) sum_cargo += val;
            }
        }

        t_now += dt;
        steps++;
        c_pass  = sum_pass  / (double)(g->n_pass_cols * nz);
        c_mean  = sum_all   / (double)N;
        c_cargo = sum_cargo / (double)(g->n_cargo_cols * nz);

        if (t_pass_s  < 0.0 && c_pass  <= THRESH_C) t_pass_s  = t_now;
        if (t_mean_s  < 0.0 && c_mean  <= THRESH_C) t_mean_s  = t_now;
        if (t_cargo_s < 0.0 && c_cargo <= THRESH_C) t_cargo_s = t_now;

        if (dump_snaps) {
            for (int s = 0; s < 2; ++s) {
                if (!snap_done[s] && t_now >= snap_t[s]) {
                    char fname[256];
                    snprintf(fname, sizeof(fname), "%s_snap_%s_%dmph_%dF_t%ds.csv",
                             out_prefix, season == 0 ? "winter" : "summer",
                             v_mph, dT_F, (int)snap_t[s]);
                    write_snapshot_csv(g, fname, t_now, psi, psi_ram_c, u_cc, w_cc, Temp, Conc);
                    snap_done[s] = true;
                }
            }
        }

        bool snaps_ok = !dump_snaps || (snap_done[0] && snap_done[1]);
        if (t_pass_s >= 0.0 && t_mean_s >= 0.0 && t_cargo_s >= 0.0 && snaps_ok) break;
    }

    free(psi); free(phi_pot); free(omega); free(Temp); free(Conc);
    free(tmp1); free(adv1); free(adv2); free(src_om); free(fx_jet);
    free(nu_eff); free(u_cc); free(w_cc);
    free(p_buoy); free(p_buoy_top); free(q_lat); free(q_hvac); free(w_sun); free(rhs_phi);
    free(psi_ram_c); free(psi_c); free(u_face); free(w_face);
    free(w_left); free(w_right); free(w_bot); free(w_top); free(w_baf_l); free(w_baf_r);
    free(ta); free(tb); free(tc); free(trhs); free(tcp);

    CaseResult res = {
        .season = season, .v_mph = v_mph, .dT_F = dT_F,
        .t_pass_s = t_pass_s, .t_mean_s = t_mean_s, .t_cargo_s = t_cargo_s,
        .final_c_pass = c_pass, .final_c_mean = c_mean, .final_c_cargo = c_cargo,
        .ach_avg = (t_now > 0.0) ? (ach_integral / t_now) : 0.0,
        .steps = steps
    };
    return res;
}

/* ============================================================================
 * 9. Main: 30-Case OpenMP Sweep + JSON & CSV Export
 * ============================================================================ */
static void fmt_num(char *buf, size_t n, double val, int dec) {
    if (val < 0.0) snprintf(buf, n, "null");
    else snprintf(buf, n, "%.*f", dec, val);
}

static const char *hvac_name(HvacMode m) {
    if (m == HVAC_FRESH) return "fresh";
    if (m == HVAC_RECIRC) return "recirc";
    return "off";
}

static const char *hvac_temp_name(HvacTempMode m) {
    return (m == HVAC_TEMP_AMBIENT) ? "ambient" : "auto";
}

int main(int argc, char **argv) {
    int nx = 72;
    int nz = 30;
    double t_max = 900.0;
    double cfl = 0.35;
    double dt_max = 0.025;
    double h_trim = 4.0;
    double u_shell = 6.0;
    double amb_breeze = 0.35;  /* Calm outdoor micro-breeze (0.78 mph); 0.0 = sealed garage */
    bool seatback = true;
    HvacMode hvac_mode = HVAC_OFF;
    HvacTempMode hvac_tmode = HVAC_TEMP_AUTO;
    double hvac_ach = 65.0;
    double hvac_filter = 0.35;
    bool snapshots = false;
    const char *out_prefix = "passport_v5";

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--nx") == 0 && i + 1 < argc) nx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--nz") == 0 && i + 1 < argc) nz = atoi(argv[++i]);
        else if (strcmp(argv[i], "--tmax") == 0 && i + 1 < argc) t_max = atof(argv[++i]);
        else if (strcmp(argv[i], "--cfl") == 0 && i + 1 < argc) cfl = atof(argv[++i]);
        else if (strcmp(argv[i], "--dtmax") == 0 && i + 1 < argc) dt_max = atof(argv[++i]);
        else if (strcmp(argv[i], "--h-trim") == 0 && i + 1 < argc) h_trim = atof(argv[++i]);
        else if (strcmp(argv[i], "--u-shell") == 0 && i + 1 < argc) u_shell = atof(argv[++i]);
        else if (strcmp(argv[i], "--amb-breeze") == 0 && i + 1 < argc) amb_breeze = atof(argv[++i]);
        else if (strcmp(argv[i], "--no-seatback") == 0) seatback = false;
        else if (strcmp(argv[i], "--hvac") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "off") == 0) hvac_mode = HVAC_OFF;
            else if (strcmp(m, "fresh") == 0) hvac_mode = HVAC_FRESH;
            else if (strcmp(m, "recirc") == 0) hvac_mode = HVAC_RECIRC;
            else { fprintf(stderr, "Unknown --hvac mode '%s' (use off|fresh|recirc)\n", m); return 1; }
        }
        else if (strcmp(argv[i], "--hvac-temp") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "auto") == 0) hvac_tmode = HVAC_TEMP_AUTO;
            else if (strcmp(m, "ambient") == 0) hvac_tmode = HVAC_TEMP_AMBIENT;
            else { fprintf(stderr, "Unknown --hvac-temp '%s' (use auto|ambient)\n", m); return 1; }
        }
        else if (strcmp(argv[i], "--hvac-ach") == 0 && i + 1 < argc) hvac_ach = atof(argv[++i]);
        else if (strcmp(argv[i], "--hvac-filter") == 0 && i + 1 < argc) hvac_filter = atof(argv[++i]);
        else if (strcmp(argv[i], "--out-prefix") == 0 && i + 1 < argc) out_prefix = argv[++i];
        else if (strcmp(argv[i], "--snapshots") == 0) snapshots = true;
    }

    Grid grid;
    grid_init(&grid, nx, nz, seatback);

    const int speeds[5] = {0, 20, 40, 45, 80};
    const int dTs[3]    = {10, 20, 30};

    typedef struct { int season, v_mph, dT_F; } Job;
    Job jobs[30];
    CaseResult results[30];

    int n_jobs = 0;
    for (int v = 0; v < 5; ++v) {
        for (int d = 0; d < 3; ++d) {
            for (int s = 0; s < 2; ++s) {
                jobs[n_jobs++] = (Job){s, speeds[v], dTs[d]};
            }
        }
    }

#ifdef _OPENMP
    double t0 = omp_get_wtime();
    fprintf(stderr, "Running 30-case v5 FVM (%dx%d, seatback=%s[0.62m], hvac=%s/%s[%.0f ACH, eff=%.2f], breeze=%.2f m/s) on %d threads...\n",
            nx, nz, seatback ? "on" : "off", hvac_name(hvac_mode), hvac_temp_name(hvac_tmode),
            hvac_mode == HVAC_OFF ? 0.0 : hvac_ach,
            hvac_mode == HVAC_RECIRC ? hvac_filter : 0.0,
            amb_breeze, omp_get_max_threads());
#pragma omp parallel for schedule(dynamic)
#else
    fprintf(stderr, "Running 30-case v5 FVM (%dx%d, seatback=%s, hvac=%s/%s)...\n",
            nx, nz, seatback ? "on" : "off", hvac_name(hvac_mode), hvac_temp_name(hvac_tmode));
#endif
    for (int k = 0; k < n_jobs; ++k) {
        bool want_snap = snapshots && ((jobs[k].v_mph == 20 || jobs[k].v_mph == 0) && jobs[k].dT_F == 20);
        results[k] = run_case(&grid, jobs[k].season, jobs[k].v_mph, jobs[k].dT_F,
                              t_max, cfl, dt_max, h_trim, u_shell, amb_breeze,
                              hvac_mode, hvac_tmode, hvac_ach, hvac_filter,
                              want_snap, out_prefix);
#ifdef _OPENMP
#pragma omp critical
#endif
        fprintf(stderr, "  [%2d/30] %-6s | %2d mph | dT=%2d F -> pass=%6.1f s, mean=%6.1f s, cargo=%6.1f s | ACH=%5.1f (%ld steps, C=%.4f/%.4f)\n",
                k + 1, jobs[k].season == 0 ? "winter" : "summer",
                jobs[k].v_mph, jobs[k].dT_F,
                results[k].t_pass_s, results[k].t_mean_s, results[k].t_cargo_s,
                results[k].ach_avg, results[k].steps,
                results[k].final_c_mean, results[k].final_c_cargo);
    }

#ifdef _OPENMP
    fprintf(stderr, "Completed 30 cases in %.2f s wall-clock.\n", omp_get_wtime() - t0);
#endif

    char csv_path[256], json_path[256];
    snprintf(csv_path, sizeof(csv_path), "%s_summary.csv", out_prefix);
    snprintf(json_path, sizeof(json_path), "%s_results.json", out_prefix);

    FILE *fcsv = fopen(csv_path, "w");
    if (fcsv) {
        fprintf(fcsv, "season,v_mph,dT_F,t_pass_s,t_pass_min,t_mean_s,t_mean_min,t_cargo_s,t_cargo_min,ach_avg,final_c_pass,final_c_mean,final_c_cargo\n");
        for (int k = 0; k < n_jobs; ++k) {
            CaseResult r = results[k];
            char bp1[32], bp2[32], bm1[32], bm2[32], bc1[32], bc2[32];
            fmt_num(bp1, sizeof(bp1), r.t_pass_s, 2);
            fmt_num(bp2, sizeof(bp2), r.t_pass_s >= 0 ? r.t_pass_s / 60.0 : -1.0, 3);
            fmt_num(bm1, sizeof(bm1), r.t_mean_s, 2);
            fmt_num(bm2, sizeof(bm2), r.t_mean_s >= 0 ? r.t_mean_s / 60.0 : -1.0, 3);
            fmt_num(bc1, sizeof(bc1), r.t_cargo_s, 2);
            fmt_num(bc2, sizeof(bc2), r.t_cargo_s >= 0 ? r.t_cargo_s / 60.0 : -1.0, 3);
            fprintf(fcsv, "%s,%d,%d,%s,%s,%s,%s,%s,%s,%.1f,%.5f,%.5f,%.5f\n",
                    r.season == 0 ? "winter" : "summer", r.v_mph, r.dT_F,
                    bp1, bp2, bm1, bm2, bc1, bc2, r.ach_avg,
                    r.final_c_pass, r.final_c_mean, r.final_c_cargo);
        }
        fclose(fcsv);
    }

    FILE *fjson = fopen(json_path, "w");
    FILE *outs[2] = { fjson, stdout };
    for (int o = 0; o < 2; ++o) {
        FILE *fp = outs[o];
        if (!fp) continue;
        fprintf(fp, "{\n");
        fprintf(fp, "  \"vehicle\": \"2020 Honda Passport\",\n");
        fprintf(fp, "  \"cabin_volume_cuft\": 156.1,\n");
        fprintf(fp, "  \"cabin_volume_m3\": 4.42,\n");
        fprintf(fp, "  \"criterion\": \"5_exchanges_exp_minus_5_99.33_pct_clearance\",\n");
        fprintf(fp, "  \"hvac_mode\": \"%s\",\n", hvac_name(hvac_mode));
        fprintf(fp, "  \"hvac_temp_mode\": \"%s\",\n", hvac_temp_name(hvac_tmode));
        fprintf(fp, "  \"hvac_ach\": %.1f,\n", hvac_mode == HVAC_OFF ? 0.0 : hvac_ach);
        fprintf(fp, "  \"hvac_filter_eff\": %.2f,\n", hvac_mode == HVAC_RECIRC ? hvac_filter : 0.0);
        fprintf(fp, "  \"seatback_baffle\": %s,\n", seatback ? "true" : "false");
        fprintf(fp, "  \"amb_breeze_ms\": %.2f,\n", amb_breeze);
        fprintf(fp, "  \"solver_notes\": \"v5 Mathai-calibrated 2.5D FVM (%dx%d, seatback=%s[0.62m], hvac=%s/%s, breeze=%.2f m/s)\",\n",
                nx, nz, seatback ? "on" : "off", hvac_name(hvac_mode), hvac_temp_name(hvac_tmode), amb_breeze);
        fprintf(fp, "  \"records\": [\n");
        for (int k = 0; k < n_jobs; ++k) {
            CaseResult r = results[k];
            char bp1[32], bp2[32], bm1[32], bm2[32], bc1[32], bc2[32];
            fmt_num(bp1, sizeof(bp1), r.t_pass_s, 2);
            fmt_num(bp2, sizeof(bp2), r.t_pass_s >= 0 ? r.t_pass_s / 60.0 : -1.0, 3);
            fmt_num(bm1, sizeof(bm1), r.t_mean_s, 2);
            fmt_num(bm2, sizeof(bm2), r.t_mean_s >= 0 ? r.t_mean_s / 60.0 : -1.0, 3);
            fmt_num(bc1, sizeof(bc1), r.t_cargo_s, 2);
            fmt_num(bc2, sizeof(bc2), r.t_cargo_s >= 0 ? r.t_cargo_s / 60.0 : -1.0, 3);
            fprintf(fp, "    {\"season\": \"%s\", \"v_mph\": %d, \"dT_F\": %d, \"t_pass_s\": %s, \"t_pass_min\": %s, \"t_mean_s\": %s, \"t_mean_min\": %s, \"t_cargo_s\": %s, \"t_cargo_min\": %s, \"ach_avg\": %.1f}%s\n",
                    r.season == 0 ? "winter" : "summer", r.v_mph, r.dT_F,
                    bp1, bp2, bm1, bm2, bc1, bc2, r.ach_avg, (k + 1 < n_jobs) ? "," : "");
        }
        fprintf(fp, "  ]\n}\n");
    }
    if (fjson) fclose(fjson);

    grid_free(&grid);
    return 0;
}
