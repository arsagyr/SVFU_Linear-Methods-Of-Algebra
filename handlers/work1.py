"""Работа 1: Аппроксимация задач методом конечных разностей (МКР)."""

import numpy as np


def solve_task1(nx_str="5", ny_str="5"):
    """Задача 1: -Δu = 1, u=0 на границе (уравнение Пуассона)."""
    try:
        Nx, Ny = int(nx_str), int(ny_str)
    except ValueError:
        return {"ok": False, "error": "Некорректные параметры сетки"}
    if Nx < 3 or Ny < 3:
        return {"ok": False, "error": "Сетка минимум 3x3"}
    nx, ny = Nx - 2, Ny - 2
    n = nx * ny
    if n > 1000:
        return {"ok": False, "error": "Слишком большая матрица (макс ~32x32). Уменьшите Nx/Ny."}

    hx, hy = 1.0 / (Nx - 1), 1.0 / (Ny - 1)

    A = np.zeros((n, n))
    b = np.ones(n)  # f = 1

    def idx(i, j): return i * ny + j
    for i in range(nx):
        for j in range(ny):
            k = idx(i, j)
            A[k, k] = 2/hx**2 + 2/hy**2
            if i > 0:    A[k, idx(i-1, j)] = -1/hx**2
            if i < nx-1: A[k, idx(i+1, j)] = -1/hx**2
            if j > 0:    A[k, idx(i, j-1)] = -1/hy**2
            if j < ny-1: A[k, idx(i, j+1)] = -1/hy**2

    U_inner = np.linalg.solve(A, b)
    U_full = np.zeros((Nx, Ny))
    for i in range(nx):
        for j in range(ny):
            U_full[i+1, j+1] = U_inner[idx(i, j)]

    blocks = [
        {
            "type": "table",
            "title": "Параметры",
            "columns": [{"key": "k", "label": "Параметр"}, {"key": "v", "label": "Значение"}],
            "rows": [
                {"k": "Сетка", "v": f"{Nx}×{Ny}"},
                {"k": "hx", "v": f"{hx:.4f}"},
                {"k": "hy", "v": f"{hy:.4f}"},
                {"k": "Размерность СЛАУ", "v": f"{n}×{n}"},
                {"k": "Max U", "v": f"{np.max(U_full):.4f}"},
            ]
        },
    ]

    if Nx <= 10 and Ny <= 10:
        blocks.append({
            "type": "matrix",
            "title": "Решение U (включая граничные узлы)",
            "matrices": [{"label": "U", "data": np.round(U_full, 4).tolist()}]
        })
    else:
        blocks.append({
            "type": "matrix",
            "title": "Матрица A (фрагмент 10×10)",
            "matrices": [{"label": "A (фрагмент)", "data": np.round(A[:10, :10], 2).tolist()}]
        })
    return {"ok": True, "blocks": blocks}


def solve_task2(nx_str="5", nt_str="10"):
    """Задача 2: u_t = Δu + 1, u=0 на границе, u=1 в начальный момент (чисто неявная схема)."""
    try:
        Nx, Nt = int(nx_str), int(nt_str)
    except ValueError:
        return {"ok": False, "error": "Некорректные параметры"}
    if Nx < 3 or Nx > 25:
        return {"ok": False, "error": "Nx должно быть от 3 до 25"}

    h = 1.0 / (Nx - 1)
    tau = 1.0 / Nt
    nx = ny = Nx - 2
    n = nx * ny

    A = np.zeros((n, n))
    def idx(i, j): return i * ny + j

    for i in range(nx):
        for j in range(ny):
            k = idx(i, j)
            A[k, k] = 1/tau + 4/h**2
            if i > 0:    A[k, idx(i-1, j)] = -1/h**2
            if i < nx-1: A[k, idx(i+1, j)] = -1/h**2
            if j > 0:    A[k, idx(i, j-1)] = -1/h**2
            if j < ny-1: A[k, idx(i, j+1)] = -1/h**2

    u = np.ones(n)  # начальное условие u(x,0)=1
    for _ in range(Nt):
        rhs = u / tau + 1.0  # + f(x) = 1
        u = np.linalg.solve(A, rhs)

    U_full = np.zeros((Nx, Nx))
    for i in range(nx):
        for j in range(ny):
            U_full[i+1, j+1] = u[idx(i, j)]

    blocks = [
        {
            "type": "table",
            "title": "Параметры",
            "columns": [{"key": "k", "label": "Параметр"}, {"key": "v", "label": "Значение"}],
            "rows": [
                {"k": "Сетка", "v": f"{Nx}×{Nx}"},
                {"k": "h", "v": f"{h:.4f}"},
                {"k": "τ", "v": f"{tau:.4f}"},
                {"k": "Шагов по времени", "v": Nt},
                {"k": "Max U", "v": f"{np.max(U_full):.4f}"},
            ]
        },
    ]
    if Nx <= 10:
        blocks.append({
            "type": "matrix",
            "title": f"Решение на момент T (сетка {Nx}×{Nx})",
            "matrices": [{"label": "U(T)", "data": np.round(U_full, 4).tolist()}]
        })
    return {"ok": True, "blocks": blocks}


def solve_task3(nx_str="10", scheme="central"):
    """Задача 3: -u'' + 100u' = 0, u(0)=0, u(1)=1 (конвекция-диффузия)."""
    try:
        Nx = int(nx_str)
    except ValueError:
        return {"ok": False, "error": "Некорректный Nx"}
    if Nx < 3 or Nx > 50:
        return {"ok": False, "error": "Nx должно быть от 3 до 50"}

    h = 1.0 / (Nx - 1)
    n = Nx - 2
    A = np.zeros((n, n))
    b = np.zeros(n)

    for i in range(n):
        if scheme == "central":
            a_low  = -1/h**2 - 100/(2*h)
            a_high = -1/h**2 + 100/(2*h)
            a_diag =  2/h**2
        else:  # upwind (направленные разности назад)
            a_low  = -1/h**2 - 100/h
            a_high = -1/h**2
            a_diag =  2/h**2 + 100/h

        A[i, i] = a_diag
        if i > 0:   A[i, i-1] = a_low
        if i < n-1: A[i, i+1] = a_high

    if n > 0:
        b[-1] = -a_high * 1.0  # u(1)=1

    U = np.linalg.solve(A, b)
    U_full = np.concatenate(([0.0], U, [1.0]))

    blocks = [
        {
            "type": "table",
            "title": "Параметры",
            "columns": [{"key": "k", "label": "Параметр"}, {"key": "v", "label": "Значение"}],
            "rows": [
                {"k": "Сетка", "v": f"{Nx} узлов"},
                {"k": "h", "v": f"{h:.4f}"},
                {"k": "Схема", "v": "Центральная" if scheme == "central" else "Направленная (upwind)"},
            ]
        },
        {
            "type": "table",
            "title": "Значения u(x)",
            "columns": [{"key": "x", "label": "x"}, {"key": "u", "label": "u(x)"}],
            "rows": [{"x": f"{i*h:.3f}", "u": f"{U_full[i]:.4f}"} for i in range(Nx)]
        },
        {
            "type": "chart",
            "title": f"Профиль решения u(x), схема: {scheme}",
            "chart_type": "line",
            "labels": [f"{i*h:.3f}" for i in range(Nx)],
            "datasets": [{
                "label": "u(x)",
                "data": [float(val) for val in U_full],
                "borderColor": "#2ecc71",
                "tension": 0.1
            }]
        }
    ]

    if Nx <= 15:
        blocks.insert(0, {
            "type": "matrix",
            "title": f"Матрица СЛАУ (схема: {scheme})",
            "matrices": [
                {"label": "A", "data": np.round(A, 2).tolist()},
                {"label": "b", "data": np.round(b.reshape(-1, 1), 2).tolist()}
            ]
        })
    return {"ok": True, "blocks": blocks}


def run(task="1", nx="5", ny="5", nt="10", scheme="central", **kwargs):
    try:
        if task == "1":
            return solve_task1(nx, ny)
        elif task == "2":
            return solve_task2(nx, nt)
        elif task == "3":
            return solve_task3(nx, scheme)
        return {"ok": False, "error": "Неизвестная задача"}
    except Exception as e:
        return {"ok": False, "error": f"Ошибка вычислений: {type(e).__name__}: {e}"}