import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem
import ufl

N = 5
k = 7.0
r = 0.1

x_nodes = np.linspace(0.0, 1.0, N + 1)
NN = N + 1
AA = np.zeros((NN, NN))

for ci in range(N):
    dof0, dof1 = ci, ci + 1
    h = abs(x_nodes[dof1] - x_nodes[dof0])
    AA[dof0, dof0] += k / h + r * h / 6 * 2
    AA[dof0, dof1] += -k / h + r * h / 6
    AA[dof1, dof0] += -k / h + r * h / 6
    AA[dof1, dof1] += k / h + r * h / 6 * 2

print("Ручная матрица:")
print(AA)
print()

domain = mesh.create_unit_interval(MPI.COMM_WORLD, N)
V = fem.functionspace(domain, ("Lagrange", 1))
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
kk = fem.Constant(domain, k)
rr = fem.Constant(domain, r)

a = fem.form(ufl.inner(kk * ufl.grad(u), ufl.grad(v)) * ufl.dx + rr * u * v * ufl.dx)
A = fem.assemble_matrix(a)
A_dense = A.to_dense()

print("Матрица dolfinx:")
print(A_dense)
print()