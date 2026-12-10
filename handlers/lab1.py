"""Lab1: Нормы векторов и матриц, число обусловленности."""

import numpy as np
from scipy.linalg import norm as scipy_norm
import numpy.linalg as npla

def run_lab(n="5", vector="1, -2, 3, 0, 5", matrix_mode="a_ij = min(i,j)", **kwargs):
    try:
        n = int(n)
    except ValueError:
        return {"ok": False, "error": "n должно быть целым числом"}

    if not (2 <= n <= 50):
        return {"ok": False, "error": "n должно быть в диапазоне 2..50"}

    try:
        vec_list = [float(x.strip()) for x in vector.split(",") if x.strip()]
        if len(vec_list) < n:
            vec_list += [0.0] * (n - len(vec_list))
        x = np.array(vec_list[:n])
    except ValueError:
        return {"ok": False, "error": "Вектор x должен содержать числа, разделенные запятыми"}

    norm_x_1 = np.sum(np.abs(x))
    norm_x_2 = np.sqrt(np.sum(x ** 2))
    norm_x_inf = np.max(np.abs(x))

    scipy_x_1 = scipy_norm(x, 1)
    scipy_x_2 = scipy_norm(x, 2)
    scipy_x_inf = scipy_norm(x, np.inf)

    blocks = []

    blocks.append({
        "type": "table",
        "title": "Нормы вектора x",
        "columns": [
            {"key": "norm", "label": "Норма"},
            {"key": "manual", "label": "Вычислено вручную"},
            {"key": "scipy", "label": "scipy.linalg.norm"},
            {"key": "match", "label": "Совпадает?"}
        ],
        "rows": [
            {"norm": "||x||_1", "manual": round(norm_x_1, 6), "scipy": round(scipy_x_1, 6), "match": bool(np.isclose(norm_x_1, scipy_x_1))},
            {"norm": "||x||_2", "manual": round(norm_x_2, 6), "scipy": round(scipy_x_2, 6), "match": bool(np.isclose(norm_x_2, scipy_x_2))},
            {"norm": "||x||_inf", "manual": round(norm_x_inf, 6), "scipy": round(scipy_x_inf, 6), "match": bool(np.isclose(norm_x_inf, scipy_x_inf))},
        ]
    })

    if matrix_mode == "a_ij = min(i,j)":
        A = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                A[i, j] = min(i + 1, j + 1)
    else:
        np.random.seed(42)
        A = np.random.rand(n, n) * 10 - 5

    norm_A_1 = np.max(np.sum(np.abs(A), axis=0))
    norm_A_inf = np.max(np.sum(np.abs(A), axis=1))
    norm_A_E = np.sqrt(np.sum(A ** 2))

    scipy_A_1 = scipy_norm(A, 1)
    scipy_A_inf = scipy_norm(A, np.inf)
    scipy_A_E = scipy_norm(A, 'fro')

    blocks.append({
        "type": "table",
        "title": "Нормы матрицы A",
        "columns": [
            {"key": "norm", "label": "Норма"},
            {"key": "manual", "label": "Вычислено вручную"},
            {"key": "scipy", "label": "scipy.linalg.norm"},
            {"key": "match", "label": "Совпадает?"}
        ],
        "rows": [
            {"norm": "||A||_1", "manual": round(norm_A_1, 6), "scipy": round(scipy_A_1, 6), "match": bool(np.isclose(norm_A_1, scipy_A_1))},
            {"norm": "||A||_inf", "manual": round(norm_A_inf, 6), "scipy": round(scipy_A_inf, 6), "match": bool(np.isclose(norm_A_inf, scipy_A_inf))},
            {"norm": "||A||_E", "manual": round(norm_A_E, 6), "scipy": round(scipy_A_E, 6), "match": bool(np.isclose(norm_A_E, scipy_A_E))},
        ]
    })

    sqrt_n = np.sqrt(n)
    ineq_1_left = (1/sqrt_n) * norm_A_1
    ineq_1_right = sqrt_n * norm_A_1
    check_1 = ineq_1_left <= norm_A_E <= ineq_1_right

    ineq_inf_left = (1/sqrt_n) * norm_A_inf
    ineq_inf_right = sqrt_n * norm_A_inf
    check_inf = ineq_inf_left <= norm_A_E <= ineq_inf_right

    blocks.append({
        "type": "list",
        "title": "Проверка неравенства",
        "items": [
            f"Для alpha=1: {ineq_1_left:.4f} <= {norm_A_E:.4f} <= {ineq_1_right:.4f} -> {'✅ Выполняется' if check_1 else '❌ Не выполняется'}",
            f"Для alpha=inf: {ineq_inf_left:.4f} <= {norm_A_E:.4f} <= {ineq_inf_right:.4f} -> {'✅ Выполняется' if check_inf else '❌ Не выполняется'}"
        ]
    })

    A_display = A
    mat_warning = ""
    if n > 10:
        A_display = A[:10, :10]
        mat_warning = " (показаны первые 10x10)"

    blocks.append({
        "type": "matrix",
        "title": f"Матрица A (n={n}){mat_warning}",
        "matrices": [
            {
                "label": "A",
                "data": np.round(A_display, 2).tolist(),
                "highlight": matrix_mode == "a_ij = min(i,j)"
            }
        ]
    })

    cond_1 = np.linalg.cond(A, 1)
    cond_inf = np.linalg.cond(A, np.inf)
    cond_E = np.linalg.cond(A, 'fro')
    cond_np = npla.cond(A)

    blocks.append({
        "type": "table",
        "title": "Число обусловленности cond(A) = ||A|| * ||A^-1||",
        "columns": [
            {"key": "norm", "label": "Норма"},
            {"key": "cond_val", "label": "Число обусловленности"}
        ],
        "rows": [
            {"norm": "||A||_1 * ||A^-1||_1", "cond_val": f"{cond_1:.4e}"},
            {"norm": "||A||_inf * ||A^-1||_inf", "cond_val": f"{cond_inf:.4e}"},
            {"norm": "||A||_E * ||A^-1||_E", "cond_val": f"{cond_E:.4e}"},
            {"norm": "numpy.linalg.cond (2-норма)", "cond_val": f"{cond_np:.4e}"}
        ]
    })

    return {"ok": True, "blocks": blocks}