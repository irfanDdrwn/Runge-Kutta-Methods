"""Inti simulasi TA-10: solver RK4 buatan sendiri (tanpa scipy.integrate), Euler, model, dan metrik."""
import numpy as np
from scipy.optimize import least_squares


# ---------- Model (t, y, parameter...) ----------
def f_logistik(t, U, r, K):
    """Logistik: dU/dt = r U (1 - U/K)"""
    return r * U * (1 - U / K)


def f_terbatas(t, U, r, Umax):
    """Eksponensial terbatas (pembanding): dU/dt = r (Umax - U)"""
    return r * (Umax - U)


def solusi_logistik(t, U0, r, K):
    """Solusi eksak logistik, dipakai untuk mengukur galat metode numerik."""
    return K / (1 + (K / U0 - 1) * np.exp(-r * np.asarray(t)))


# ---------- Solver ----------
def _langkah(f, t_eval, y0, params, h, metode):
    y = np.atleast_1d(np.asarray(y0, dtype=float))
    hasil = np.zeros((len(t_eval), y.size))
    hasil[0] = y
    for i in range(1, len(t_eval)):
        t = t_eval[i - 1]
        dt = t_eval[i] - t
        n = max(1, int(np.ceil(dt / h - 1e-9)))   # bagi selang jadi n sub-langkah <= h
        hh = dt / n
        for _ in range(n):
            if metode == "euler":
                y = y + hh * np.asarray(f(t, y, *params))
            else:  # RK4
                k1 = hh * np.asarray(f(t, y, *params))
                k2 = hh * np.asarray(f(t + hh / 2, y + k1 / 2, *params))
                k3 = hh * np.asarray(f(t + hh / 2, y + k2 / 2, *params))
                k4 = hh * np.asarray(f(t + hh, y + k3, *params))
                y = y + (k1 + 2 * k2 + 2 * k3 + k4) / 6
            t += hh
        hasil[i] = y
    return hasil[:, 0] if hasil.shape[1] == 1 else hasil


def rk4_solver(f, y0, t_eval, params=(), h=0.25):
    """Runge-Kutta orde 4: y[n+1] = y[n] + (k1 + 2 k2 + 2 k3 + k4) / 6, dengan k = h * f(...)."""
    return _langkah(f, t_eval, y0, params, h, "rk4")


def euler_solver(f, y0, t_eval, params=(), h=0.25):
    """Euler maju: y[n+1] = y[n] + h f(t[n], y[n])."""
    return _langkah(f, t_eval, y0, params, h, "euler")


# ---------- Metrik dan kalibrasi ----------
def metrik(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
    mape = float(np.mean(np.abs((y - yhat) / y)) * 100)
    r2 = float(1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))
    return rmse, mape, r2


def kalibrasi(f, t, U, p0, batas, h=0.25, solver=rk4_solver):
    """Cari (r, K) yang meminimalkan galat data vs simulasi (least squares)."""
    hasil = least_squares(lambda p: solver(f, U[0], t, tuple(p), h) - U, p0, bounds=batas)
    return tuple(hasil.x), hasil
