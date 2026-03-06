import numpy as np
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import matplotlib.pyplot as plt
from scipy.optimize import brentq

# SOME OF THE CODE AND FORMAT WAS ADAPTED FROM 
# https://github.com/eggls6/bplane/blob/main/opik_apophis_bplane_keyholes.ipynb

def semi_minor(a, e):
    return a * np.sqrt(1 - e**2)

def R_x(theta):
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([[1, 0, 0],
                     [0, c, -s],
                     [0, s, c]])

def R_z(theta):
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([[c, -s, 0],
                     [s, c, 0],
                     [0, 0, 1]])

def Q_0j(i, w, Omega):
    return R_z(Omega) @ R_x(i) @ R_z(w)

def wrap_0_2pi(angle):
    return angle % (2 * np.pi)

def q_to_a(q, e):
    return q / (1 - e)

def mean_motion(a, mu):
    return np.sqrt(mu / a**3)

def eccentric_anomaly(M, e, tol=1e-12, max_iter=1000):
    """
    Using Newton's method to solve Kepler's equation
    """
    M = wrap_0_2pi(M)
    E = M # guess

    for _ in range(max_iter):
        f = E - e * np.sin(E) - M
        f_prime = 1 - e * np.cos(E)

        dE = -f / f_prime
        E += dE

        if abs(dE) < tol:
            return E
        
    return E


def heliocentric_state(q, e, i, w, Omega, M0, t, mu):
    """
    q[au], e[], i[rad], w[rad], Omega[rad], M0[rad], t [days], mu[au^3/day^2]
    """
    a = q_to_a(q, e)
    n = mean_motion(a, mu) # rad/day
    M = wrap_0_2pi(M0 + n * t)
    E = eccentric_anomaly(M, e)
    b = semi_minor(a, e)

    # converting to perifocal coordinates
    x_p = a * (np.cos(E) - e)
    y_p = b * np.sin(E)
    z_p = 0

    r_p = np.array([x_p, y_p, z_p])

    # velocity for b plane in part 2
    # true anomaly f
    f = 2 * np.arctan2(np.sqrt(1+e) * np.sin(E/2), np.sqrt(1-e) * np.cos(E/2))

    p = a * (1 - e**2)
    # vel in perifocal
    v_p = np.sqrt(mu/p) * np.array([-np.sin(f), e + np.cos(f), 0])

    # Inertial coordinates
    Q = Q_0j(i, w, Omega)
    r_inertial = Q @ r_p
    v_inertial = Q @ v_p

    return r_inertial, v_inertial # in au and au/day

def get_impact_time(times, distances, impact_radius):
    """
    Linear interpolation to find the time when distance crosses earth radius.
    """
    # true at indexes where distance is <= earth radius
    below = distances <= impact_radius

    idx = np.argmax(below)

    t0, t1 = times[idx - 1], times[idx]
    d0, d1 = distances[idx - 1], distances[idx]

    # Interpolate if not exactly at impact radius
    if d1 == d0:
        return t1

    frac = (impact_radius - d0) / (d1 - d0)
    return t0 + frac * (t1 - t0)

def bplane_from_states(rE, vE, rFi, vFi, mu_earth_km3_s2, return_geom=False):
    """
    Compute b-plane coordinates from Earth and asteroid state vectors (km, km/s).
    """
    # Earth centered relative state in km and km/s
    rho = rFi - rE
    u = vFi - vE
    
    rho_norm = np.linalg.norm(rho)
    u_norm = np.linalg.norm(u)

    energy = 0.5 * u_norm**2 - mu_earth_km3_s2 / (rho_norm)
    v_inf = np.sqrt(2 * energy)

    h_vec = np.cross(rho, u)
    h = np.linalg.norm(h_vec)

    e_h = (np.cross(u, h_vec) / mu_earth_km3_s2) - (rho / rho_norm)
    e = np.linalg.norm(e_h)

    p_hat = e_h / e
    h_hat = h_vec / h
    q_hat = np.cross(h_hat, p_hat)

    f_inf = np.arccos(-1 / e)

    p_val = h**2 / mu_earth_km3_s2
    u_inf_pqw = np.sqrt(mu_earth_km3_s2/p_val) * np.array([np.sin(f_inf), e + np.cos(f_inf), 0.0])
    u_inf_minus = u_inf_pqw[0] * p_hat + u_inf_pqw[1] * q_hat

    # Check (from repo)
    assert np.allclose(np.linalg.norm(u_inf_minus), v_inf, rtol=0, atol=1e-8)

    s_hat = u_inf_minus / v_inf
    xi_hat = np.cross(vE, s_hat) / np.linalg.norm(np.cross(vE, s_hat))
    zeta_hat = np.cross(s_hat, xi_hat)

    b_vec = np.cross(u_inf_minus, h_vec) / (v_inf**2)
    b = np.linalg.norm(b_vec)

    xi = np.dot(b_vec, xi_hat)
    zeta = np.dot(b_vec, zeta_hat)

    b_coll = R_earth_km * np.sqrt(1.0 + 2.0 * mu_earth_km3_s2 / (R_earth_km * v_inf**2))
    sigma_coll = np.pi * b_coll**2
    
    geom = {
        "b_vec": b_vec,
        "xi_hat": xi_hat,
        "zeta_hat": zeta_hat,
        "s_hat": s_hat,
        "u_inf_minus": u_inf_minus,
        "b": b,
        "xi": xi,
        "zeta": zeta,
        "v_inf": v_inf,
        "b_coll": b_coll,
        "sigma_coll": sigma_coll,
    }

    if return_geom:
        return xi, zeta, b, v_inf, b_coll, sigma_coll, geom
    else:
        return xi, zeta, b, v_inf, b_coll, sigma_coll


def get_bplane_from_elements(encounter_time_days, earth_elements, fi2026_elements, mu_sun_au3_day2, mu_earth_km3_s2):
    """
    (Wrapper) Compute b-plane coordinates from orbital elements at a given encounter time.
    """
    rE_au, vE_au = heliocentric_state(*earth_elements, encounter_time_days, mu_sun_au3_day2)
    rFi_au, vFi_au = heliocentric_state(*fi2026_elements, encounter_time_days, mu_sun_au3_day2)

    rE = rE_au * au2km
    vE = vE_au * au2km / day2sec
    rFi = rFi_au * au2km
    vFi = vFi_au * au2km / day2sec

    return bplane_from_states(rE, vE, rFi, vFi, mu_earth_km3_s2)

def plot_bplane(xi, zeta, b, R_earth, b_coll=None, title=None):
    """
    Much of this plotting code was adapted from the repo
    """
    fig = plt.figure(figsize=(7.5, 7.0), dpi=150)
    ax = fig.add_subplot(111)
    
    th = np.linspace(0, 2*np.pi, 600)
    
    # Earth physical radius
    ax.plot(R_earth*np.cos(th), R_earth*np.sin(th), 'k--', linewidth=1.0, label=r'Earth physical radius ($R_\oplus$)')
    
    # Impact parameter circle
    ax.plot(b*np.cos(th), b*np.sin(th), 'g:', linewidth=1.5, label=rf'Impact parameter $b$ = {b:.0f} km')
    
    # Collision cross section w/ gravitational focusing
    if b_coll is not None:
        ax.plot(b_coll*np.cos(th), b_coll*np.sin(th), linewidth=1.5,
                label=r'Earth + Gravitational Focussing ($b_{coll}$)')
    
    # Encounter point
    ax.plot([xi], [zeta], 'o', markersize=8, label=r'Encounter point $(\xi,\zeta)$')
    
    ax.set_aspect('equal', 'box')
    ax.set_xlabel(r'$\xi$ [km]')
    ax.set_ylabel(r'$\zeta$ [km]')
    if title:
        ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(bbox_to_anchor=(1.1, 1.05))
    
    return fig, ax

def true_anomaly_from_E(E, e):
    return 2 * np.arctan2(np.sqrt(1+e) * np.sin(E/2), np.sqrt(1-e) * np.cos(E/2))

def gauss_equations(a, e, i, w, f, mu, a_R, a_T, a_N):
    """
    a: km
    e: []
    i: rad
    w: rad
    Omega: rad
    M: rad
    f: rad
    mu: km^3/s^2
    a_R: radial accel. km/s^2
    a_T: transverse accel. km/s^2
    a_N: normal accel. km/s^2
    """
    p = a * (1 - e**2)
    r = p / (1 + e * np.cos(f))
    h = np.sqrt(mu * p)
    n = np.sqrt(mu / a**3)
    
    sin_f = np.sin(f)
    cos_f = np.cos(f)
    sin_wf = np.sin(w + f)
    cos_wf = np.cos(w + f)
    sin_i = np.sin(i)
    cos_i = np.cos(i)

    if abs(sin_i) < 1e-30:
        sin_i = 1e-30
    if abs(e) < 1e-30:
        e = 1e-30

    dOmega_dt = (r*sin_wf / (h*sin_i)) * a_N

    di_dt = (r*cos_wf / h) * a_N

    dw_dt = (1.0 / (h*e)) * (-p*cos_f*a_R + (p+r) * sin_f*a_T) - (r*sin_wf*cos_i / (h*sin_i)) * a_N

    da_dt = (2.0 * a**2 / h) * (e*sin_f*a_R + (p/r) * a_T)

    de_dt = (1.0/h) * (p*sin_f*a_R + ((p+r) * cos_f + r*e) * a_T)

    b_over_ae = np.sqrt(1 - e**2) / e
    dM_dt = n + (b_over_ae / (a*h)) * ((p*cos_f - 2*r*e) * a_R - (p+r) * sin_f*a_T)

    return dOmega_dt, di_dt, dw_dt, da_dt, de_dt, dM_dt

def state_from_elements_M(q_au, e, i, w, Omega, M, mu_au3_day2):
    """
    Similar to heliocentric_state but takes M directly instead of time dependent.
    """
    a = q_to_a(q_au, e)
    E = eccentric_anomaly(M, e)
    b = semi_minor(a, e)

    r_p = np.array([a * (np.cos(E) - e), b * np.sin(E), 0.0])

    f = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    p = a * (1 - e**2)
    v_p = np.sqrt(mu_au3_day2 / p) * np.array([-np.sin(f), e + np.cos(f), 0.0])

    Q = Q_0j(i, w, Omega)
    return Q @ r_p, Q @ v_p

def propagate_constant_accel(dv_km_s, direction, times_days, fi2026, mu_sun_km3_s2, mu_sun_au3_day2, impact_time, au2km, day2sec):
    """
    Propagate FI2026 elements using Gauss equations under a constant acceleration.
    """
    times = np.asarray(times_days).reshape(-1)

    a_mag = dv_km_s / (impact_time * day2sec)  # km/s^2

    a_R0 = a_T0 = a_N0 = 0.0
    d = direction.upper()
    if d == "R":
        a_R0 = a_mag
    elif d == "T":
        a_T0 = a_mag
    elif d == "N":
        a_N0 = a_mag

    q, e, i, w, Omega, M = fi2026
    a_km = q_to_a(q, e) * au2km

    rFi_km = np.zeros((len(times), 3))
    vFi_km_s = np.zeros((len(times), 3))

    for k, t_day in enumerate(times):
        q_au = (a_km / au2km) * (1 - e)

        rFi_au, vFi_au_day = state_from_elements_M(q_au, e, i, w, Omega, M, mu_sun_au3_day2)
        rFi_km[k] = rFi_au * au2km
        vFi_km_s[k] = vFi_au_day * au2km / day2sec

        # Last point
        if k == len(times) - 1:
            break

        dt_sec = (times[k + 1] - t_day) * day2sec

        # Apply thrust until impact only
        if t_day <= impact_time:
            a_R, a_T, a_N = a_R0, a_T0, a_N0
        else:
            a_R = a_T = a_N = 0.0

        E = eccentric_anomaly(M, e)
        f = true_anomaly_from_E(E, e)

        dOmega_dt, di_dt, dw_dt, da_dt, de_dt, dM_dt = gauss_equations(a_km, e, i, w, f, mu_sun_km3_s2, a_R, a_T, a_N)

        Omega = wrap_0_2pi(Omega + dOmega_dt * dt_sec)
        i = i + di_dt * dt_sec
        w = wrap_0_2pi(w + dw_dt * dt_sec)
        a_km = a_km + da_dt * dt_sec
        e = e + de_dt * dt_sec
        M = wrap_0_2pi(M + dM_dt * dt_sec)

        # Make sure e is valid
        e = min(max(e, 1e-15), 0.9999)

    return times, rFi_km, vFi_km_s  # days, km, km/s


def b_for_dv(dv_m_s, direction="T", sign=1, times=None, rE_km=None, vE_km_s=None, return_geom=False):
    """
    Get miss distance for a continuous dV
    """
    dv_km_s = sign * dv_m_s / 1000.0

    times, rFi_km, vFi_km_s = propagate_constant_accel(dv_km_s, direction, times_days=times, fi2026=fi2026,
                                                       mu_sun_km3_s2=mu_sun_km3_s2, mu_sun_au3_day2=mu_sun_au3_day2,
                                                       impact_time=impact_time, au2km=au2km, day2sec=day2sec)

    # Search for new closest approach time within window around original
    mask = (times >= impact_time - window_days) & (times <= impact_time + window_days)
    dists = np.linalg.norm(rFi_km[mask] - rE_km[mask], axis=1)

    idx_min = int(np.argmin(dists))
    j = np.where(mask)[0][idx_min]

    # Back up until outside Earth's SOI to get b-plane
    while j > 0 and np.linalg.norm(rFi_km[j] - rE_km[j]) < r_soi:
        j -= 1

    if return_geom:
        xi_d, zeta_d, b_d, v_inf_d, b_coll_d, sigma_coll_d, geom_d = bplane_from_states(rE_km[j], vE_km_s[j], rFi_km[j], vFi_km_s[j], 
                                                                                        mu_earth_km3_s2, return_geom=True)
        return b_d, xi_d, zeta_d, v_inf_d, b_coll_d, sigma_coll_d, geom_d

    xi_d, zeta_d, b_d, v_inf_d, b_coll_d, sigma_coll_d = bplane_from_states(rE_km[j], vE_km_s[j], rFi_km[j], vFi_km_s[j], mu_earth_km3_s2)

    return b_d, xi_d, zeta_d, v_inf_d, b_coll_d, sigma_coll_d

def apply_impulse(fi2026, t_impact_days, dv_km_s, direction, sign, mu_sun_au3_day2, au2km):
    """
    Apply Kinetic impulse at t_impact_days.
    direction: "R", "T", or "N" for radial, transverse, or normal.
    """
    dv_km_s = sign * dv_km_s
    dt_proxy = 1.0  # s

    a_R = a_T = a_N = 0.0
    d = direction.upper()
    if d == "R":
        a_R = dv_km_s / dt_proxy
    elif d == "T":
        a_T = dv_km_s / dt_proxy
    elif d == "N":
        a_N = dv_km_s / dt_proxy

    q, e, i, w, Omega, M = fi2026
    a_au = q_to_a(q, e)
    n = mean_motion(a_au, mu_sun_au3_day2) # rad/day
    M_imp = wrap_0_2pi(M + n * t_impact_days)

    E = eccentric_anomaly(M_imp, e)
    f = true_anomaly_from_E(E, e)

    a_km = a_au * au2km

    dOmega_dt, di_dt, dw_dt, da_dt, de_dt, dM_dt = gauss_equations(a_km, e, i, w, f, mu_sun_km3_s2, a_R, a_T, a_N)

    n_sec = np.sqrt(mu_sun_km3_s2 / (a_km**3)) # rad/s

    # dM_dt has n + ... so we subtract n to get just the impulse change
    dM_no_n = dM_dt - n_sec

    # Propagate w/ Gauss equations
    Omega = wrap_0_2pi(Omega + dOmega_dt * dt_proxy)
    i = i + di_dt * dt_proxy
    w = wrap_0_2pi(w + dw_dt * dt_proxy)
    a_km = a_km + da_dt * dt_proxy
    e = e + de_dt * dt_proxy
    M = wrap_0_2pi(M_imp + dM_no_n * dt_proxy)

    # Make sure e is valid
    e = max(e, 1e-15)
    e = min(e, 0.9999)

    q_au = a_km / au2km * (1 - e)

    return (q_au, e, i, w, Omega, M)

def b_for_dv_kinetic(dv_m_s, t_impulse_days, direction="T", sign=1, times=None, rE_km=None, vE_km_s=None, return_geom=False):
    """
    Get miss distance for a kinetic impulse.
    """
    dv_km_s = dv_m_s / 1000.0

    fi_post = apply_impulse(fi2026, t_impulse_days, dv_km_s, direction, sign, mu_sun_au3_day2, au2km)

    rFi_km = np.zeros((len(times), 3))
    vFi_km_s = np.zeros((len(times), 3))

    for k, t in enumerate(times):
        if t <= t_impulse_days:
            r_au, v_au_day = heliocentric_state(*fi2026, t, mu_sun_au3_day2)

        else:
            r_au, v_au_day = heliocentric_state(*fi_post, t - t_impulse_days, mu_sun_au3_day2)

        rFi_km[k] = r_au * au2km
        vFi_km_s[k] = v_au_day * au2km / day2sec

    mask = (times >= impact_time - window_days) & (times <= impact_time + window_days)
    dists = np.linalg.norm(rFi_km[mask] - rE_km[mask], axis=1)

    idx_min = np.argmin(dists)
    j = np.where(mask)[0][idx_min]

    while j > 0 and np.linalg.norm(rFi_km[j] - rE_km[j]) < r_soi:
        j -= 1

    if return_geom:
        xi_d, zeta_d, b_d, v_inf_d, b_coll_d, sigma_coll_d, geom_d = bplane_from_states(rE_km[j], vE_km_s[j], rFi_km[j], vFi_km_s[j], 
                                                                                        mu_earth_km3_s2, return_geom=True)
        return b_d, xi_d, zeta_d, v_inf_d, b_coll_d, sigma_coll_d, geom_d

    xi_d, zeta_d, b_d, v_inf_d, b_coll_d, sigma_coll_d = bplane_from_states(rE_km[j], vE_km_s[j], rFi_km[j], vFi_km_s[j], mu_earth_km3_s2)
    return b_d, xi_d, zeta_d, v_inf_d, b_coll_d, sigma_coll_d

def solve_min_dv_with_sign(des_deflect_km, b_eval, dv_init=0.05, dv_max=1e6, xtol=1e-4, rtol=1e-8, maxiter=60):
    """
    Find minimum dV in m/s for b >= des_deflect_km
    """
    def solve_for_sign(sign):
        def goal(dv_m_s):
            return b_eval(dv_m_s, sign) - des_deflect_km

        low = 0.0
        g_low = goal(low)
        if g_low >= 0.0:
            return 0.0

        high = dv_init
        g_high = goal(high)
        while g_high < 0.0:
            high *= 2.0
            if high > dv_max:
                raise RuntimeError(f"Could not save (sign={sign}); dv grew to {high} m/s")
            g_high = goal(high)

        return brentq(goal, low, high, xtol=xtol, rtol=rtol, maxiter=maxiter)

    dv_pos = solve_for_sign(+1)
    dv_neg = solve_for_sign(-1)

    return (dv_pos, +1) if dv_pos <= dv_neg else (dv_neg, -1)

def build_piecewise_times(impact_time, window_days, dt_far=2.0, dt_mid=0.5, 
                          dt_near=0.1, mid_span=120.0, near_extra=10.0):
        
        t_end = impact_time + window_days
        t_near_start = max(0.0, impact_time - (window_days + near_extra))
        t_mid_start  = max(0.0, impact_time - mid_span)

        times = np.concatenate([np.arange(0.0, t_mid_start, dt_far),
                                np.arange(t_mid_start, t_near_start, dt_mid),
                                np.arange(t_near_start, t_end + dt_near, dt_near)])
        
        times = np.unique(np.clip(times, 0.0, t_end))
        times.sort()

        if times[-1] < t_end:
            times = np.append(times, t_end)
        return times

def theta_prime_for_resonance(p, q):
    v_c = np.sqrt(mu_sun_km3_s2 / r_enc)
    U_n = v_inf_enc / v_c
    a_res = a_earth_km * (p / q) ** (2.0 / 3.0)
    v_res2 = mu_sun_km3_s2 * (2.0 / r_enc - 1.0 / a_res)
    cos_thp = (v_res2 / (v_c * v_c) - 1.0 - U_n * U_n) / (2.0 * U_n)
    return a_res, cos_thp

def valsecchi_circle_params(theta, theta_p, c):
    denom = np.cos(theta_p) - np.cos(theta)
    D = c * np.sin(theta) / denom
    R = c * np.sin(theta_p) / denom
    return D, R

if __name__ == "__main__":
        
    # Orbital elements
    # (q[au], e[], i[rad], w[rad], Omega[rad], M[rad])
    earth = (9.78969676e-1, 1.83889630e-2, 7.55697209e-5, 5.34322623, 2.63906227,  1.88972281)
    fi2026 = (0.74161536, 0.19293483, 0.05877868, 2.22509624, 3.55784498, 3.64624167)

    au2km = 149597870.691 # km
    day2sec = 86400.0 # s

    R_earth_km = 6378.137 # km
    R_earth_au = R_earth_km / au2km
    mu_earth_km3_s2 = 398600.4418 # km^3/s^2

    mu_sun_m3_s2 = 1.32712440042e20 # m^3/s^2
    mu_sun_km3_s2 = mu_sun_m3_s2 / 1e9 # km^3/s^2
    mu_sun_au3_day2 = mu_sun_km3_s2 * (86400**2) / (au2km**3) # au^3/day^2

    ################ Part 1 ################
    max_days = 10000
    dt = 0.1 # days

    times = np.arange(0, max_days + dt, dt)

    rE_au = np.array([heliocentric_state(*earth, t, mu_sun_au3_day2)[0] for t in times])
    rFi_au = np.array([heliocentric_state(*fi2026, t, mu_sun_au3_day2)[0] for t in times])

    distances = np.linalg.norm(rE_au - rFi_au, axis=1)

    impact_time = get_impact_time(times, distances, R_earth_au)
    
    print(f"Part 1.\nImpact time: {impact_time:.4f} days, or around {impact_time:.0f} days.\n")

    ################ Part 2 ###############
    # Earth sphere of influence radius
    r_soi = 930e3 # km

    # Find the number of days before impact that the asteroid is outside Earth's sphere of influence
    for offset in np.linspace(0.0, 100.0, 1000):
        test_time = impact_time - offset # days
        rE_test_au, _ = heliocentric_state(*earth, test_time, mu_sun_au3_day2)
        rFi_test_au, _ = heliocentric_state(*fi2026, test_time, mu_sun_au3_day2)
        rho_test_km = np.linalg.norm((rFi_test_au - rE_test_au) * au2km)

        if rho_test_km > r_soi:
            encounter_time = test_time
            break

    print(f"Part 2.\nUsing encounter time of {impact_time - encounter_time:.0f} days before impact\n")

    xi, zeta, b, _, b_coll, _ = get_bplane_from_elements(encounter_time, earth, fi2026, mu_sun_au3_day2, mu_earth_km3_s2)

    plot_bplane(xi, zeta, b, R_earth_km, b_coll=b_coll, title='Part 2: Visualization of the impact encounter on the corresponding Öpik b-plane')
    plt.savefig('part2.png', bbox_inches='tight')

    ################ Part 3 ###############

    des_deflect_km = 4.0 * R_earth_km

    window_days = 20.0 # + or - search range from original impact time to find closest approach after deflection
    dt_defl_p3 = 0.1 # days

    times_p3 = build_piecewise_times(impact_time, window_days, dt_near=dt_defl_p3)

    # Get earth states
    rE_km_p3 = np.zeros((len(times_p3), 3))
    vE_km_s_p3 = np.zeros((len(times_p3), 3))

    for k, t in enumerate(times_p3):
        rE_au, vE_au_day = heliocentric_state(*earth, t, mu_sun_au3_day2)
        rE_km_p3[k] = rE_au * au2km
        vE_km_s_p3[k] = vE_au_day * au2km / day2sec

    deflected_p3 = {}
    deflected_p3_geom = {}

    for direction in ["R", "T", "N"]:

        # continuous thrust
        def b_eval_cont(dv_m_s, sign, _dir=direction):
            return b_for_dv(dv_m_s, direction=_dir, sign=sign, times=times_p3, 
                            rE_km=rE_km_p3, vE_km_s=vE_km_s_p3)[0]

        dv_min, sgn = solve_min_dv_with_sign(des_deflect_km, b_eval_cont)

        b_req, xi_req, zeta_req, _, b_coll_req, _, geom_req = b_for_dv(dv_min, direction=direction, sign=sgn,
                                                                       times=times_p3, rE_km=rE_km_p3, vE_km_s=vE_km_s_p3, 
                                                                       return_geom=True)
        deflected_p3[direction] = (xi_req, zeta_req)
        deflected_p3_geom[direction] = geom_req

        print(f"Part 3 ({direction}).\nMinimum delta V (direction {direction}, sign {sgn:+d}) required to deflect "
              f"at least 4 Earth radii away from Earth center on the b-plane:\n{dv_min:.6f} m/s\n")

        plot_bplane(xi=xi_req, zeta=zeta_req, b=b_req, R_earth=R_earth_km, b_coll=b_coll_req,
                    title=f'Part 3: B-plane deflected encounter with continuous acceleration (dV direction - {direction})')
        plt.gca().annotate(f'$\\Delta v$ = {sgn * dv_min:+.4f} m/s ({direction})',
                           xy=(0.02, 0.02), xycoords='axes fraction', fontsize=9,
                           bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))
        
        plt.savefig(f'part3_{direction}.png', bbox_inches='tight')

    ################ Part 4 ###############

    dt_defl_p4 = 1.0 # days

    # Keep impulse outside Earth's SOI
    lead_min = impact_time - encounter_time
    lead_max = impact_time

    # Precompute Earth states just around impact with buffer
    p4_extra_days = 30.0

    times_p4 = np.arange(impact_time - (window_days + p4_extra_days), 
                         impact_time + window_days + dt_defl_p4, dt_defl_p4)

    rE_km_p4 = np.zeros((len(times_p4), 3))
    vE_km_s_p4 = np.zeros((len(times_p4), 3))

    for k, t in enumerate(times_p4):
        rE_au, vE_au_day = heliocentric_state(*earth, t, mu_sun_au3_day2)
        rE_km_p4[k] = rE_au * au2km
        vE_km_s_p4[k] = vE_au_day * au2km / day2sec

    deflected_p4 = {}
    deflected_p4_geom = {}

    # Kinetic impulse
    for direction_kin in ["R", "T", "N"]:

        def dv_needed_for_impulse_time(t_impulse_days, _dir=direction_kin):
            def b_eval_kin(dv_m_s, sign):
                try:
                    val = b_for_dv_kinetic(dv_m_s, t_impulse_days, direction=_dir, sign=sign,
                                           times=times_p4, rE_km=rE_km_p4, vE_km_s=vE_km_s_p4)[0]
                    if np.isnan(val):
                        return 0.0
                    return val
                except Exception:
                    return 0.0
                
            return solve_min_dv_with_sign(des_deflect_km, b_eval_kin)

        # Figuring out best time for the impulse
        # First coarse sweep every 5 days
        best = None
        coarse_leads = np.arange(lead_min, lead_max + 1e-9, 5.0)

        for lead in coarse_leads:
            t_impulse_days = impact_time - lead
            try:
                dv_m_s, sgn = dv_needed_for_impulse_time(t_impulse_days)
            except Exception:
                continue

            if best is None or dv_m_s < best["dv_m_s"]:
                best = {"dv_m_s": dv_m_s, "sgn": sgn, "t_impulse_days": t_impulse_days, "lead": lead}

        # Next sweep every 1 day around best coarse result
        lead_center = best["lead"]
        mid_min = max(lead_min, lead_center - 10.0)
        mid_max = min(lead_max, lead_center + 10.0)
        mid_leads = np.arange(mid_min, mid_max + 1e-9, 1.0)

        for lead in mid_leads:
            t_impulse_days = impact_time - lead
            try:
                dv_m_s, sgn = dv_needed_for_impulse_time(t_impulse_days)
            except Exception:
                continue

            if dv_m_s < best["dv_m_s"]:
                best = {"dv_m_s": dv_m_s, "sgn": sgn, "t_impulse_days": t_impulse_days, "lead": lead}

        # Last sweep every 0.1 day around best mid result
        lead_center = best["lead"]
        fine_min = max(lead_min, lead_center - 2.0)
        fine_max = min(lead_max, lead_center + 2.0)
        fine_leads = np.round(np.arange(fine_min, fine_max + 1e-9, 0.1), 1)

        for lead in fine_leads:
            t_impulse_days = impact_time - lead
            try:
                dv_m_s, sgn = dv_needed_for_impulse_time(t_impulse_days)
            except Exception:
                continue

            if dv_m_s < best["dv_m_s"]:
                best = {"dv_m_s": dv_m_s, "sgn": sgn, "t_impulse_days": t_impulse_days, "lead": lead}

        t_impulse_days = best["t_impulse_days"]
        dv_kin_min = best["dv_m_s"]
        sign_kin = best["sgn"]

        b_req_k, xi_req_k, zeta_req_k, _, b_coll_k, _, geom_req_k = b_for_dv_kinetic(dv_kin_min, t_impulse_days, direction=direction_kin, sign=sign_kin,
                                                                                     times=times_p4, rE_km=rE_km_p4, vE_km_s=vE_km_s_p4, 
                                                                                     return_geom=True)
        deflected_p4[direction_kin] = (xi_req_k, zeta_req_k)
        deflected_p4_geom[direction_kin] = geom_req_k

        print(f"Part 4 ({direction_kin}).\n"
              f"Kinetic impact at t = {t_impulse_days:.4f} days "
              f"(lead time = {impact_time - t_impulse_days:.2f} days).\n"
              f"Minimum dV (direction {direction_kin}, sign {sign_kin:+d}) required "
              f"to deflect at least 4 Earth radii away from Earth center on the b-plane:\n{dv_kin_min:.6f} m/s\n")

        plot_bplane(xi=xi_req_k, zeta=zeta_req_k, b=b_req_k, R_earth=R_earth_km, b_coll=b_coll_k,
                    title=f"Part 4: B-plane deflected encounter with a Kinetic Impact (dV direction - ({direction_kin}, sign {sign_kin:+d})")
        plt.gca().annotate(f'$\\Delta v$ = {sign_kin * dv_kin_min:+.4f} m/s ({direction_kin})',
                           xy=(0.02, 0.02), xycoords='axes fraction', fontsize=9,
                           bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))
        
        plt.savefig(f"part4_{direction_kin}.png", bbox_inches="tight")

    ############### Part 6 ###############

    # Using the original encounter for the shared b-plane and Valsecchi angles
    rE_enc_au, vE_enc_au = heliocentric_state(*earth, encounter_time, mu_sun_au3_day2)
    rFi_enc_au, vFi_enc_au = heliocentric_state(*fi2026, encounter_time, mu_sun_au3_day2)

    rE_enc = rE_enc_au * au2km
    vE_enc = vE_enc_au * au2km / day2sec
    rFi_enc = rFi_enc_au * au2km
    vFi_enc = vFi_enc_au * au2km / day2sec

    _, _, _, v_inf_enc, b_coll_nom, _, geom_nom = bplane_from_states(rE_enc, vE_enc, rFi_enc, vFi_enc, mu_earth_km3_s2, return_geom=True)

    xi_hat_nom = geom_nom["xi_hat"]
    zeta_hat_nom = geom_nom["zeta_hat"]
    u_inf_minus_enc = geom_nom["u_inf_minus"]

    r_hat = rE_enc / np.linalg.norm(rE_enc)
    v_hat_raw = vE_enc / np.linalg.norm(vE_enc)

    y_hat = v_hat_raw - np.dot(v_hat_raw, r_hat) * r_hat
    y_hat = y_hat / np.linalg.norm(y_hat)
    z_hat = np.cross(r_hat, y_hat)
    z_hat = z_hat / np.linalg.norm(z_hat)
    x_hat = r_hat

    Ux = np.dot(u_inf_minus_enc, x_hat)
    Uy = np.dot(u_inf_minus_enc, y_hat)
    Uz = np.dot(u_inf_minus_enc, z_hat)
    U = np.linalg.norm(u_inf_minus_enc)

    theta_v = np.arccos(np.clip(Uy / U, -1.0, 1.0))
    phi_v = np.arctan2(Ux, Uz)
    c_v = mu_earth_km3_s2 / (v_inf_enc**2)

    a_earth_km = q_to_a(earth[0], earth[1]) * au2km
    r_enc = np.linalg.norm(rE_enc)

    res_list = [(7, 6), (6, 5), (5, 4), (4, 3), (3, 2), (2, 1)]
    circle_data = []

    for (p, q) in res_list:
        a_res, cos_thp = theta_prime_for_resonance(p, q)
        if abs(cos_thp) <= 1.0:
            thp = np.arccos(np.clip(cos_thp, -1.0, 1.0))
            D, R = valsecchi_circle_params(theta_v, thp, c_v)
            circle_data.append((p, q, a_res, thp, D, R))
        else:
            circle_data.append((p, q, a_res, np.nan, np.nan, np.nan))

    # Place the part 3-5 deflected points onto the shared b-plane
    p3_common = {}
    for d, geom in deflected_p3_geom.items():
        xi_common = np.dot(geom["b_vec"], xi_hat_nom)
        zeta_common = np.dot(geom["b_vec"], zeta_hat_nom)
        p3_common[d] = (xi_common, zeta_common)

    p4_common = {}
    for d, geom in deflected_p4_geom.items():
        xi_common = np.dot(geom["b_vec"], xi_hat_nom)
        zeta_common = np.dot(geom["b_vec"], zeta_hat_nom)
        p4_common[d] = (xi_common, zeta_common)

    # Plot
    fig = plt.figure(figsize=(8.6, 7.6), dpi=150)
    ax = fig.add_subplot(111)

    th = np.linspace(0.0, 2.0 * np.pi, 1000)
    psi = np.linspace(0.0, 2.0 * np.pi, 1000)
    R_earth = R_earth_km

    # Earth physical radius
    ax.plot(R_earth * np.cos(th), R_earth * np.sin(th), 'k--', linewidth=1.0, label=r'Earth physical radius')

    # Collision circle with gravitational focusing
    ax.plot(b_coll_nom * np.cos(th), b_coll_nom * np.sin(th), linewidth=2.5, label=r'Earth + gravitational focusing')

    # Part 3 points
    p3_markers = {"R": "v", "T": "s", "N": "o"}
    for d, (xi_d, zeta_d) in p3_common.items():
        ax.plot([xi_d], [zeta_d], p3_markers[d], markersize=7, label=f'Continuous ({d})')

    # Part 4 points
    p4_markers = {"R": "o", "T": "v", "N": "s"}
    for d, (xi_d, zeta_d) in p4_common.items():
        ax.plot([xi_d], [zeta_d], p4_markers[d], markersize=7, fillstyle='none', linewidth=1.5, label=f'P4 kinetic ({d})')

    # Valsecchi circles
    for (p, q, a_res, thp, D, R) in circle_data:
        if not np.isfinite(R):
            continue

        alpha = psi + phi_v
        xi_circle = D * np.sin(phi_v) + R * np.sin(alpha)
        zeta_circle = D * np.cos(phi_v) + R * np.cos(alpha)

        ax.plot(xi_circle, zeta_circle, linewidth=1.5, label=f"Valsecchi {p}:{q}")

    ax.set_aspect('equal', 'box')
    ax.set_xlabel(r'$\xi$ [km]')
    ax.set_ylabel(r'$\zeta$ [km]')
    ax.set_title('Part 6: Deflected encounters and Valsecchi circles on the original encounter\'s b-plane')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left', fontsize=8)

    plt.savefig('part6.png', bbox_inches='tight')