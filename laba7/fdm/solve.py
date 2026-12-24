import numpy as np
from mpi4py import MPI
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from dolfinx import fem, mesh
from dolfinx.io import VTKFile

N = 100
h = 1.0 / N
R = 0.25

k_square, k_circle = 1.0, 10.0
g_L, g_R = 0.0, 1.0
alpha, g_B = 5.0, 0.5
beta, u_T = 10.0, 0.2

c = (np.arange(N) + 0.5) * h
xc, yc = np.meshgrid(c, c, indexing="ij")
cell_marker = np.where((xc - 0.5)**2 + (yc - 0.5)**2 <= R**2, 2, 1)
k = np.where(cell_marker == 2, k_circle, k_square)
kp = np.pad(k, 1)

n = N + 1
A = lil_matrix((n * n, n * n))
b = np.zeros(n * n)

for i in range(n):
    for j in range(n):
        p = i * n + j

        # Дирихле: левая и правая границы
        if i == 0 or i == N:
            A[p, p] = 1.0
            b[p] = g_L if i == 0 else g_R
            continue

        # Потоки к соседям: (смещение по i, по j, коэффициент)
        neighbors = [
            (1, 0, 0.5 * (kp[i+1, j] + kp[i+1, j+1])),
            (-1, 0, 0.5 * (kp[i, j] + kp[i, j+1])),
            (0, 1, 0.5 * (kp[i, j+1] + kp[i+1, j+1])),
            (0, -1, 0.5 * (kp[i, j] + kp[i+1, j])),
        ]
        for di, dj, a in neighbors:
            if 0 <= j + dj <= N:
                A[p, p] += a
                A[p, (i + di) * n + (j + dj)] -= a

        # Условия Робина: нижняя и верхняя границы
        if j == 0:
            A[p, p] += alpha * h
            b[p] += alpha * h * g_B
        if j == N:
            A[p, p] += beta * h
            b[p] += beta * h * u_T

U = spsolve(A.tocsr(), b).reshape(n, n)

# Перенос решения в функцию dolfinx
domain = mesh.create_unit_square(MPI.COMM_SELF, N, N)
V = fem.functionspace(domain, ("Lagrange", 1))
uh = fem.Function(V, name="u")
coords = V.tabulate_dof_coordinates()
ix = np.rint(coords[:, 0] / h).astype(int)
iy = np.rint(coords[:, 1] / h).astype(int)
uh.x.array[:] = U[ix, iy]

with VTKFile(domain.comm, "./result/solution_fdm.pvd", "w") as vtk:
    vtk.write_function(uh)