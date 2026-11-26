import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem
from dolfinx.fem import petsc
import ufl

# ---------- Параметры ----------
k_val = 80.0
N = 5                      # число ячеек (для наглядности небольшое)
L = 1.0

# ---------- Сетка и пространство ----------
domain = mesh.create_interval(MPI.COMM_WORLD, N, [0.0, L])
V = fem.functionspace(domain, ("Lagrange", 1))

# ---------- Автоматическая сборка ----------
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
k = fem.Constant(domain, k_val)

a = fem.form(k * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx)
A_auto = petsc.assemble_matrix(a)      # без граничных условий
A_auto.assemble()

n = V.dofmap.index_map.size_global
A_auto_np = np.zeros((n, n))
for i in range(n):
    cols, vals = A_auto.getRow(i)
    A_auto_np[i, cols] = vals

# ---------- Ручная сборка ----------
# Координаты степеней свободы и связь ячейка -> dof
x_dofs = V.tabulate_dof_coordinates()[:, 0]
cell_dofs = V.dofmap.list                  # shape (num_cells, 2)

A_manual = np.zeros((n, n))
num_cells = domain.topology.index_map(1).size_local
for c in range(num_cells):
    dofs = cell_dofs[c]
    h = abs(x_dofs[dofs[1]] - x_dofs[dofs[0]])
    Ke = (k_val / h) * np.array([[ 1.0, -1.0],
                                 [-1.0,  1.0]])
    for i_loc in range(2):
        for j_loc in range(2):
            A_manual[dofs[i_loc], dofs[j_loc]] += Ke[i_loc, j_loc]

# ---------- Сравнение ----------
np.set_printoptions(precision=2, linewidth=150, suppress=True)
print("Координаты dof:", x_dofs)
print("\nМатрица dolfinx (автоматически):\n", A_auto_np)
print("\nМатрица, собранная вручную:\n", A_manual)

diff = np.linalg.norm(A_auto_np - A_manual)
print(f"\n||A_auto - A_manual|| = {diff:.3e}")
print("Матрицы совпадают:", np.allclose(A_auto_np, A_manual))