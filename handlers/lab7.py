"""Lab7: СЛАУ методами скорейшего спуска и минимальных невязок."""

import numpy as np
import time


# ==========================================================
# 1. Построение систем
# ==========================================================

def build_hilbert(n):
    """Матрица Гильберта a_ij = 1/(i+j-1) (индексы с 1) и b_i = sum_j a_ij."""
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            A[i, j] = 1.0 / (i + j + 1)  # +1+1 -> (i+1)+(j+1)-1
    b = A.sum(axis=1)
    return A, b


def build_banded():
    """Матрица b) 9x9 с диагоналями -1 на расстояниях 1 и 3, b = (1,...,1)."""
    n = 9
    A = np.zeros((n, n))
    for i in range(n):
        A[i, i] = 4.0
        for d in (1, 3):
            if i + d < n:
                A[i, i + d] = -1.0
                A[i + d, i] = -1.0
    b = np.ones(n)
    return A, b


# ==========================================================
# 2. Методы
# ==========================================================

def steepest_descent(A, b, x0=None, eps=1e-6, max_iter=5000):
    """Метод скорейшего спуска для SPD-матрицы.

    Минимизирует f(x)=0.5*x^T A x - b^T x.
    r_k = b - A x_k;  alpha_k = (r_k . r_k) / (r_k . A r_k).
    Остановка: ||r_k|| / ||b|| < eps.
    """
    n = len(b)
    x = np.zeros(n) if x0 is None else x0.astype(float).copy()
    b_norm = np.linalg.norm(b) or 1.0

    history = []   # относительные невязки
    r = b - A @ x
    for k in range(max_iter):
        Ar = A @ r
        rAr = r @ Ar
        if rAr <= 1e-30:
            break
        alpha = (r @ r) / rAr
        x = x + alpha * r
        r = b - A @ x
        rel = np.linalg.norm(r) / b_norm
        history.append(rel)
        if rel < eps:
            return x, k + 1, history
    return x, max_iter, history


def minimal_residual(A, b, x0=None, eps=1e-6, max_iter=5000):
    """Метод минимальных невязок для SPD-матрицы.

    На шаге выбираем alpha_k = (r_k . A r_k) / (A r_k . A r_k),
    минимизируя ||r_{k+1}|| = ||r_k - alpha_k A r_k||.
    Остановка: ||r_k|| / ||b|| < eps.
    """
    n = len(b)
    x = np.zeros(n) if x0 is None else x0.astype(float).copy()
    b_norm = np.linalg.norm(b) or 1.0

    history = []
    r = b - A @ x
    for k in range(max_iter):
        Ar = A @ r
        ArAr = Ar @ Ar
        if ArAr <= 1e-30:
            break
        alpha = (r @ Ar) / ArAr
        x = x + alpha * r
        r = b - A @ x
        rel = np.linalg.norm(r) / b_norm
        history.append(rel)
        if rel < eps:
            return x, k + 1, history
    return x, max_iter, history


# ==========================================================
# 3. Вспомогательное
# ==========================================================

def _chart_data(history, max_points=120):
    """Прореживает историю до max_points, логарифмирует."""
    if not history:
        return [], []
    step = max(1, len(history) // max_points)
    idx = list(range(0, len(history), step))
    vals = [float(np.log10(max(h, 1e-300))) for h in history[::step]]
    return [str(i + 1) for i in idx], vals


def _run_methods(A, b, eps, max_iter, label, x_true=None):
    """Запускает оба метода, возвращает (table, chart, summary)."""
    t0 = time.perf_counter()
    x_sd, it_sd, hist_sd = steepest_descent(A, b, eps=eps, max_iter=max_iter)
    t_sd = time.perf_counter() - t0

    t0 = time.perf_counter()
    x_mr, it_mr, hist_mr = minimal_residual(A, b, eps=eps, max_iter=max_iter)
    t_mr = time.perf_counter() - t0

    b_norm = np.linalg.norm(b) or 1.0
    res_sd = np.linalg.norm(A @ x_sd - b) / b_norm
    res_mr = np.linalg.norm(A @ x_mr - b) / b_norm

    if x_true is not None:
        x_true_norm = np.linalg.norm(x_true) or 1.0
        err_sd = np.linalg.norm(x_sd - x_true) / x_true_norm
        err_mr = np.linalg.norm(x_mr - x_true) / x_true_norm
        err_sd_s = f"{err_sd:.2e}"
        err_mr_s = f"{err_mr:.2e}"
    else:
        err_sd_s = err_mr_s = "— (точное x неизвестно)"

    table = {
        "type": "table",
        "title": f"{label}: результаты",
        "columns": [
            {"key": "method",  "label": "Метод"},
            {"key": "iters",   "label": "Итераций"},
            {"key": "time",    "label": "Время, с"},
            {"key": "residual","label": "‖Ax−b‖/‖b‖"},
            {"key": "error",   "label": "‖x−x*‖/‖x*‖"},
        ],
        "rows": [
            {"method": "Скорейшего спуска",     "iters": it_sd,
             "time": f"{t_sd:.4f}", "residual": f"{res_sd:.2e}", "error": err_sd_s},
            {"method": "Минимальных невязок",   "iters": it_mr,
             "time": f"{t_mr:.4f}", "residual": f"{res_mr:.2e}", "error": err_mr_s},
        ],
    }

    labels_sd, vals_sd = _chart_data(hist_sd)
    labels_mr, vals_mr = _chart_data(hist_mr)
    # Чтобы Chart.js не ругался, длины labels/data должны совпадать;
    # у двух методов число точек разное — рисуем по "короткому" общему x.
    max_len = max(len(vals_sd), len(vals_mr))
    labels = [str(i + 1) for i in range(max_len)]
    vals_sd += [None] * (max_len - len(vals_sd))
    vals_mr += [None] * (max_len - len(vals_mr))

    chart = {
        "type": "chart",
        "title": f"{label}: сходимость (log10 относительной невязки)",
        "chart_type": "line",
        "labels": labels,
        "datasets": [
            {"label": "Скорейшего спуска",   "data": vals_sd,
             "borderColor": "#e74c3c", "tension": 0.1, "spanGaps": True},
            {"label": "Минимальных невязок", "data": vals_mr,
             "borderColor": "#3498db", "tension": 0.1, "spanGaps": True},
        ],
    }

    summary = (
        f"{label}: скорейший спуск — {it_sd} итер., невязка {res_sd:.2e}; "
        f"мин. невязок — {it_mr} итер., невязка {res_mr:.2e}."
    )
    return table, chart, summary


# ==========================================================
# 4. Главная функция — точка входа для app.py
# ==========================================================

def run(variant="a", n="5", eps="1e-6"):
    """variant: 'a' — матрица Гильберта, 'b' — ленточная 9x9.
       n: размерность (только для 'a'). eps: точность.
    """
    # --- разбор параметров ---
    try:
        eps_f = float(eps)
        if not (0 < eps_f < 1):
            raise ValueError
    except (TypeError, ValueError):
        return {"ok": False, "error": "eps должно быть числом из (0, 1), например 1e-6"}

    if variant == "a":
        try:
            n_i = int(n)
        except (TypeError, ValueError):
            return {"ok": False, "error": "n должно быть целым числом"}
        if not (2 <= n_i <= 12):
            return {"ok": False,
                    "error": "для матрицы Гильберта n лучше брать 2..12 "
                             "(при больших n она катастрофически плохо обусловлена)"}
        A, b = build_hilbert(n_i)
        x_true = np.ones(n_i)
        label = f"а) Матрица Гильберта, n={n_i}"
    elif variant == "b":
        A, b = build_banded()
        x_true = None
        label = "б) Ленточная матрица 9×9"
    else:
        return {"ok": False, "error": "variant должен быть 'a' или 'b'"}

    # --- проверка свойств матрицы ---
    try:
        eigvals = np.linalg.eigvalsh(A)
        lambda_min = float(eigvals[0])
        lambda_max = float(eigvals[-1])
        is_spd = lambda_min > 0
        cond = (lambda_max / lambda_min) if lambda_min > 0 else float("inf")
    except np.linalg.LinAlgError:
        lambda_min, lambda_max, is_spd, cond = 0.0, 0.0, False, float("inf")

    # --- итерации ---
    max_iter = 5000 if variant == "a" else 2000
    table, chart, summary = _run_methods(A, b, eps_f, max_iter, label, x_true)

    # --- блок свойств матрицы ---
    props = {
        "type": "table",
        "title": "Свойства матрицы",
        "columns": [
            {"key": "param", "label": "Параметр"},
            {"key": "value", "label": "Значение"},
        ],
        "rows": [
            {"param": "Размерность n",       "value": A.shape[0]},
            {"param": "λ_min",                "value": f"{lambda_min:.4e}"},
            {"param": "λ_max",                "value": f"{lambda_max:.4e}"},
            {"param": "Число обусловленности cond₂(A)", "value": f"{cond:.4e}"},
            {"param": "Симметричная?",        "value": "да" if np.allclose(A, A.T) else "нет"},
            {"param": "Положительно определённая?", "value": "да" if is_spd else "нет"},
        ],
    }

    # --- блок матрицы (фрагмент) ---
    preview = min(A.shape[0], 10)
    matrix_block = {
        "type": "matrix",
        "title": f"Матрица A (фрагмент {preview}×{preview})",
        "matrices": [
            {"label": "A", "data": np.round(A[:preview, :preview], 4).tolist(),
             "highlight": True},
            {"label": "b (столбец)", "data": np.round(b[:preview].reshape(-1, 1), 4).tolist()},
        ],
    }

    return {
        "ok": True,
        "blocks": [matrix_block, props, table, chart],
        "summary": summary,
    }