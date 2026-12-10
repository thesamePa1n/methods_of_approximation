import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem, io
import ufl

N = 8
k = 1.0
r = 0.1
f = 1.0
g = 0.0

s = np.linspace(0.0, 1.0, N + 1)
nodes = np.array([[x, y] for y in s for x in s])

cells = []
for j in range(N):
    for i in range(N):
        n0 = j * (N + 1) + i      # левый нижний
        n1 = n0 + 1               # правый нижний
        n2 = n0 + (N + 1)         # левый верхний
        n3 = n2 + 1               # правый верхний
        cells.append([n0, n1, n3])
        cells.append([n0, n2, n3])

n = len(nodes)
AA = np.zeros((n, n))
bb = np.zeros(n)

for dofs in cells:
    x0, y0 = nodes[dofs[0]]
    x1, y1 = nodes[dofs[1]]
    x2, y2 = nodes[dofs[2]]
    area = abs((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)) / 2

    bx = np.array([y1 - y2, y2 - y0, y0 - y1])
    by = np.array([x2 - x1, x0 - x2, x1 - x0])

    K = k / (4 * area) * (np.outer(bx, bx) + np.outer(by, by))
    M = r * area / 12 * (np.ones((3, 3)) + np.eye(3))
    F = f * area / 3 * np.ones(3)

    AA[np.ix_(dofs, dofs)] += K + M
    bb[dofs] += F

# условие Дирихле
for i in range(n):
    x, y = nodes[i]
    if np.isclose(x, 0) or np.isclose(x, 1) or np.isclose(y, 0) or np.isclose(y, 1):
        bb -= AA[:, i] * g
        AA[i, :] = 0.0
        AA[:, i] = 0.0
        AA[i, i] = 1.0
        bb[i] = g

u_manual = np.linalg.solve(AA, bb)


domain = mesh.create_unit_square(MPI.COMM_WORLD, N, N)
V = fem.functionspace(domain, ("Lagrange", 1))
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
kk = fem.Constant(domain, k)
rr = fem.Constant(domain, r)
ff = fem.Constant(domain, f)

a = fem.form(ufl.inner(kk * ufl.grad(u), ufl.grad(v)) * ufl.dx
             + rr * u * v * ufl.dx)
L = fem.form(ff * v * ufl.dx)

coords = V.tabulate_dof_coordinates()
boundary = []
for i in range(len(coords)):
    x, y = coords[i, 0], coords[i, 1]
    if np.isclose(x, 0) or np.isclose(x, 1) or np.isclose(y, 0) or np.isclose(y, 1):
        boundary.append(i)
bcs = [fem.dirichletbc(np.float64(g), np.array(boundary, dtype=np.int32), V)]

A = fem.assemble_matrix(a, bcs=bcs)
A.scatter_reverse()
b = fem.assemble_vector(L)
fem.apply_lifting(b.array, [a], [bcs])
for bc in bcs:
    bc.set(b.array)

uh = fem.Function(V, name="u_dolfinx")
uh.x.array[:] = np.linalg.solve(A.to_dense(), b.array)

# переставляем ручное решение в порядок узлов dolfinx
um = fem.Function(V, name="u_manual")
for i in range(len(coords)):
    col = round(coords[i, 0] * N)
    row = round(coords[i, 1] * N)
    um.x.array[i] = u_manual[row * (N + 1) + col]

print("max u (ручное): ", um.x.array.max())
print("max u (dolfinx):", uh.x.array.max())
print("Макс. разница:  ", np.max(np.abs(um.x.array - uh.x.array)))

with io.VTKFile(domain.comm, "task1.pvd", "w") as vtk:
    vtk.write_function([uh, um], 0.0)