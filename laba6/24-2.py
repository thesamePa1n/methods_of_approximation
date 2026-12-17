import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem
import ufl

N = 5
k = 7.0
r = 0.1
f = 3.0

x_nodes = np.linspace(0.0, 1.0, N + 1)
AA = np.zeros((N + 1, N + 1))
bb = np.zeros(N + 1)

for ci in range(N):
    dof0, dof1 = ci, ci + 1
    h = abs(x_nodes[dof1] - x_nodes[dof0])
    AA[dof0, dof0] += k / h + r * h / 6 * 2
    AA[dof0, dof1] += -k / h + r * h / 6
    AA[dof1, dof0] += -k / h + r * h / 6
    AA[dof1, dof1] += k / h + r * h / 6 * 2
    bb[dof0] += f * h / 2
    bb[dof1] += f * h / 2

g = 5.0
# bb -= AA[:, 0] * g
AA[0, :] = 0.0
# AA[:, 0] = 0.0
AA[0, 0] = 1.0
bb[0] = g

print(AA)
u_manual = np.linalg.solve(AA, bb)

print("Ручное решение:")
print(u_manual)
print()

domain = mesh.create_unit_interval(MPI.COMM_WORLD, N)
V = fem.functionspace(domain, ("Lagrange", 1))
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
kk = fem.Constant(domain, k)
rr = fem.Constant(domain, r)
ff = fem.Constant(domain, f)

a = fem.form(ufl.inner(kk * ufl.grad(u), ufl.grad(v)) * ufl.dx
             + rr * u * v * ufl.dx)
L = fem.form(ff * v * ufl.dx)

dofs_left = fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[0], 0.0))
bcs = [fem.dirichletbc(np.float64(5.0), dofs_left, V)]

A = fem.assemble_matrix(a, bcs=bcs)
b = fem.assemble_vector(L)
fem.apply_lifting(b.array, [a], [bcs])
fem.set_bc(b.array, bcs)
print(A.to_dense())
u_fem = np.linalg.solve(A.to_dense(), b.array)

perm = np.argsort(V.tabulate_dof_coordinates()[:, 0])
u_fem = u_fem[perm]

print("Решение dolfinx:")
print(u_fem)
print()
print("Макс. разница:", np.max(np.abs(u_manual - u_fem)))