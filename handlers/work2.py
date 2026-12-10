"""Работа 2: Итерационные методы СЛАУ. Безопасный вывод."""

import numpy as np

def get_matrix_51(n=5):
    A = np.diag(np.full(n, 4.0)) + np.diag(np.full(n-1, -1.0), 1) + np.diag(np.full(n-1, -1.0), -1)
    b = np.ones(n)
    return A, b

def get_matrix_52(n=5):
    A = np.diag(np.full(n, 2.0)) + np.diag(np.full(n-1, -1.0), 1) + np.diag(np.full(n-1, -1.0), -1)
    b = np.sin(np.linspace(0, np.pi, n)) + 1.0
    return A, b

def jacobi(A, b, tol=1e-5, max_iter=1000):
    D = np.diag(A)
    R = A - np.diag(D)
    x = np.zeros_like(b, dtype=float)
    hist = []
    for k in range(max_iter):
        x_new = (b - R @ x) / D
        res = np.linalg.norm(x_new - x)
        hist.append(res)
        if res < tol: return x_new, k + 1, hist
        x = x_new
    return x, max_iter, hist

def seidel(A, b, tol=1e-5, max_iter=1000):
    n = len(b)
    x = np.zeros(n)
    hist = []
    for k in range(max_iter):
        x_old = x.copy()
        for i in range(n):
            s1 = np.dot(A[i, :i], x[:i])
            s2 = np.dot(A[i, i+1:], x_old[i+1:])
            x[i] = (b[i] - s1 - s2) / A[i, i]
        res = np.linalg.norm(x - x_old)
        hist.append(res)
        if res < tol: return x, k + 1, hist
    return x, max_iter, hist

def relaxation(A, b, tau, tol=1e-5, max_iter=1000):
    n = len(b)
    x = np.zeros(n)
    hist = []
    for k in range(max_iter):
        x_old = x.copy()
        for i in range(n):
            s1 = np.dot(A[i, :i], x[:i])
            s2 = np.dot(A[i, i+1:], x_old[i+1:])
            x_seidel = (b[i] - s1 - s2) / A[i, i]
            x[i] = (1 - tau) * x_old[i] + tau * x_seidel
        res = np.linalg.norm(x - x_old)
        hist.append(res)
        if res < tol: return x, k + 1, hist
    return x, max_iter, hist

def run(task="5.1", n="5", tau="0.1", omega="1.2", max_iter="1000"):
    try:
        n = int(n)
        tau = float(tau)
        omega = float(omega)
        max_iter = int(max_iter)
    except ValueError:
        return {"ok": False, "error": "Некорректные параметры"}
        
    if n > 20: return {"ok": False, "error": "Для вывода матрицы n должно быть <= 20"}
    
    tol = 1e-5
    blocks = []

    try:
        if task == "5.1":
            A, b = get_matrix_51(n)
            x_jac, it_jac, _ = jacobi(A, b, tol, max_iter)
            x_sei, it_sei, _ = seidel(A, b, tol, max_iter)
            
            blocks.append({"type": "matrix", "title": "Матрица A", "matrices": [{"label": "A", "data": A.tolist()}]})
            blocks.append({
                "type": "table", "title": "Сравнение Якоби и Зейделя",
                "columns": [{"key": "m", "label": "Метод"}, {"key": "it", "label": "Итераций"}],
                "rows": [{"m": "Якоби", "it": it_jac}, {"m": "Зейделя", "it": it_sei}]
            })

        elif task == "5.2":
            A, b = get_matrix_51(n)
            x_rel, it_rel, _ = relaxation(A, b, tau, tol, max_iter)
            x_exact = np.linalg.solve(A, b)
            
            blocks.append({"type": "matrix", "title": "Матрица A", "matrices": [{"label": "A", "data": A.tolist()}]})
            blocks.append({
                "type": "table", "title": f"Метод релаксации (tau={tau})",
                "columns": [{"key": "m", "label": "Параметр"}, {"key": "v", "label": "Значение"}],
                "rows": [
                    {"m": "Итераций", "v": it_rel},
                    {"m": "Ошибка", "v": f"{np.linalg.norm(x_rel - x_exact):.2e}"}
                ]
            })

        elif task in ["5.3", "5.4"]:
            A, b = get_matrix_52(n) if task == "5.3" else get_matrix_51(n)
            x_exact = np.linalg.solve(A, b)
            if task == "5.3":
                x_sol, it, _ = relaxation(A, b, tau, tol, max_iter)
            else:
                x_sol, it, _ = relaxation(A, b, omega, tol, max_iter)
                
            blocks.append({"type": "matrix", "title": "Матрица A", "matrices": [{"label": "A", "data": A.tolist()}]})
            blocks.append({
                "type": "table", "title": f"Результат (задача {task})",
                "columns": [{"key": "m", "label": "Параметр"}, {"key": "v", "label": "Значение"}],
                "rows": [{"m": "Итераций", "v": it}, {"m": "Ошибка", "v": f"{np.linalg.norm(x_sol - x_exact):.2e}"}]
            })
            
        return {"ok": True, "blocks": blocks}
    except Exception as e:
        return {"ok": False, "error": f"Ошибка: {str(e)}"}