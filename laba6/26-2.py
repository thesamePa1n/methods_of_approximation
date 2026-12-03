import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem, io
import ufl

k = 0.3
f = 1.0

domain = mesh.create_unit_square(MPI.COMM_WORLD, 32, 32)
V = fem.functionspace(domain, ("Lagrange", 1))
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)

kk = fem.Constant(domain, k)
ff = fem.Constant(domain, f)

a = fem.form(ufl.inner(kk * ufl.grad(u), ufl.grad(v)) * ufl.dx)
L = fem.form(ff * v * ufl.dx)

def on_gamma1(x):
    return np.isclose(x[0], 0.0) | np.isclose(x[1], 0.0)

fdim = domain.topology.dim - 1
facets = mesh.locate_entities_boundary(domain, fdim, on_gamma1)
dofs = fem.locate_dofs_topological(V, fdim, facets)
bcs = [fem.dirichletbc(np.float64(0.0), dofs, V)]

A = fem.assemble_matrix(a, bcs=bcs)
b = fem.assemble_vector(L)
fem.apply_lifting(b.array, [a], [bcs])
fem.set_bc(b.array, bcs)

uh = fem.Function(V)
uh.x.array[:] = np.linalg.solve(A.to_dense(), b.array)

print("min u =", uh.x.array.min())
print("max u =", uh.x.array.max())

with io.XDMFFile(domain.comm, "solution_2.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(uh)