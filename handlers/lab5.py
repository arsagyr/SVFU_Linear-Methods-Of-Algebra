"""Lab5: Разреженные матрицы (CSR и CSIR) и их умножение на вектор."""

import numpy as np
import time

class CSRMatrix:
    def __init__(self, data, indices, indptr, shape):
        self.data = data
        self.indices = indices
        self.indptr = indptr
        self.shape = shape
        self.nnz = len(data)

    @classmethod
    def from_dense(cls, A):
        n, m = A.shape
        data, indices, indptr = [], [], [0]
        for i in range(n):
            row = A[i]
            nz = np.nonzero(row)[0]
            for j in nz:
                data.append(row[j])
                indices.append(j)
            indptr.append(len(data))
        return cls(np.array(data, dtype=float), np.array(indices, dtype=int), np.array(indptr, dtype=int), A.shape)

    def dot(self, x):
        n = self.shape[0]
        res = np.zeros(n)
        for i in range(n):
            start = self.indptr[i]
            end = self.indptr[i + 1]
            for k in range(start, end):
                res[i] += self.data[k] * x[self.indices[k]]
        return res

class CSIRMatrix:
    def __init__(self, data, indices, indptr, shape):
        self.data = data
        self.indices = indices
        self.indptr = indptr
        self.shape = shape
        self.nnz = len(data) * 2 - shape[0]

    @classmethod
    def from_dense(cls, A):
        n = A.shape[0]
        data, indices, indptr = [], [], [0]
        for i in range(n):
            row = A[i]
            nz = np.nonzero(row[i:])[0] + i
            for j in nz:
                data.append(row[j])
                indices.append(j)
            indptr.append(len(data))
        return cls(np.array(data, dtype=float), np.array(indices, dtype=int), np.array(indptr, dtype=int), A.shape)

    def dot(self, x):
        n = self.shape[0]
        res = np.zeros(n)
        for i in range(n):
            start = self.indptr[i]
            end = self.indptr[i + 1]
            for k in range(start, end):
                j = self.indices[k]
                val = self.data[k]
                res[i] += val * x[j]
                if i != j:
                    res[j] += val * x[i]
        return res

def generate_sparse_unsymmetric(n):
    A = np.zeros((n, n))
    nnz_per_row = max(1, int(n * 0.03))
    for i in range(n):
        A[i, i] = np.random.rand() * 10
        cols = np.random.choice(n, size=nnz_per_row, replace=False)
        for j in cols:
            if i != j: A[i, j] = np.random.rand() * 10 - 5
    return A

def generate_sparse_symmetric(n):
    A = np.zeros((n, n))
    nnz_per_row = max(1, int(n * 0.03))
    for i in range(n):
        A[i, i] = np.random.rand() * 10 + 1.0
        cols = np.random.choice(n, size=nnz_per_row, replace=False)
        for j in cols:
            if i != j:
                val = np.random.rand() * 10 - 5
                A[i, j] = val
                A[j, i] = val
    return A

def run_lab(n="500", **kwargs):
    try: n = int(n)
    except ValueError: return {"ok": False, "error": "n должно быть целым числом"}
    if not (100 <= n <= 5000): return {"ok": False, "error": "n должно быть от 100 до 5000"}

    blocks = []
    np.random.seed(42)
    x = np.random.rand(n)
    
    A_dense = generate_sparse_unsymmetric(n)
    csr = CSRMatrix.from_dense(A_dense)
    
    t0 = time.perf_counter()
    res_dense = A_dense @ x
    t_dense = time.perf_counter() - t0
    
    t0 = time.perf_counter()
    res_csr = csr.dot(x)
    t_csr = time.perf_counter() - t0
    
    B_dense = generate_sparse_symmetric(n)
    csir = CSIRMatrix.from_dense(B_dense)
    
    t0 = time.perf_counter()
    res_dense_b = B_dense @ x
    t_dense_b = time.perf_counter() - t0
    
    t0 = time.perf_counter()
    res_csir = csir.dot(x)
    t_csir = time.perf_counter() - t0

    err_csr = np.linalg.norm(res_dense - res_csr)
    err_csir = np.linalg.norm(res_dense_b - res_csir)

    blocks.append({
        "type": "table",
        "title": f"Время умножения матрицы на вектор (n={n})",
        "columns": [
            {"key": "method", "label": "Формат / Матрица"},
            {"key": "nnz", "label": "Ненулевых элементов (nnz)"},
            {"key": "time", "label": "Время (сек)"},
            {"key": "error", "label": "Ошибка (норма разности)"}
        ],
        "rows": [
            {"method": "Плотная (A)", "nnz": n*n, "time": f"{t_dense:.5f}", "error": "0 (эталон)"},
            {"method": "CSR (A)", "nnz": csr.nnz, "time": f"{t_csr:.5f}", "error": f"{err_csr:.2e}"},
            {"method": "Плотная (B)", "nnz": n*n, "time": f"{t_dense_b:.5f}", "error": "0 (эталон)"},
            {"method": "CSIR (B)", "nnz": csir.nnz, "time": f"{t_csir:.5f}", "error": f"{err_csir:.2e}"}
        ]
    })

    num_points = 10
    ns = np.linspace(100, n, num_points, dtype=int)
    ns = np.unique(ns)
    
    times_dense = []
    times_csr = []
    times_csir = []
    
    for size in ns:
        np.random.seed(42)
        x_loop = np.random.rand(size)
        A_l = generate_sparse_unsymmetric(size)
        B_l = generate_sparse_symmetric(size)
        csr_l = CSRMatrix.from_dense(A_l)
        csir_l = CSIRMatrix.from_dense(B_l)
        
        t0 = time.perf_counter()
        A_l @ x_loop
        times_dense.append(time.perf_counter() - t0)
        
        t0 = time.perf_counter()
        csr_l.dot(x_loop)
        times_csr.append(time.perf_counter() - t0)
        
        t0 = time.perf_counter()
        csir_l.dot(x_loop)
        times_csir.append(time.perf_counter() - t0)

    blocks.append({
        "type": "chart",
        "title": "Зависимость времени умножения от размера матрицы",
        "chart_type": "line",
        "labels": [str(size) for size in ns],
        "datasets": [
            {"label": "Плотная матрица", "data": times_dense, "borderColor": "#e74c3c", "tension": 0.1},
            {"label": "CSR (несимметр.)", "data": times_csr, "borderColor": "#3498db", "tension": 0.1},
            {"label": "CSIR (симметр.)", "data": times_csir, "borderColor": "#2ecc71", "tension": 0.1}
        ]
    })

    blocks.append({
        "type": "list",
        "title": "Примечание",
        "items": [
            "Формат CSR хранит только ненулевые элементы (values), их индексы столбцов (indices) и указатели на начало строк (indptr).",
            "Формат CSIR (модификация) хранит только верхний треугольник (включая диагональ) для симметричных матриц, что экономит память в 2 раза.",
            "Плотная матрица тратит время на умножение нулевых элементов, поэтому на больших n разреженные форматы работают в разы быстрее."
        ]
    })

    return {"ok": True, "blocks": blocks}