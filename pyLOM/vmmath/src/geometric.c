/*
	Geometric and mesh operations

	Last rev: 14/12/2026
*/
#include <stdlib.h>
#include <math.h>
#include "mpi.h"

#include "geometric.h"

#define AC_MAT(A,n,i,j) *((A)+(n)*(i)+(j))


void scellCenters(float *xyzc, float *xyz, int *conec, const int nel, const int ndim, const int ncon) {
	/*
		Compute the cell centers given a list of elements.
	*/
	int ielem, icon, idim, cc, c;

	for(ielem=0; ielem<nel; ++ielem) {
		// Zero centers array
		for(idim=0; idim<ndim; ++idim)
			AC_MAT(xyzc,ndim,ielem,idim) = 0.;
		cc = 0;
		// Get the values of the field and the positions of the element
		for(icon=0; icon<ncon; ++icon) {
			c = AC_MAT(conec,ncon,ielem,icon);
			if (c < 0) break; // Control multi-element
			// Accumulate
			for(idim=0; idim<ndim; ++idim)
				AC_MAT(xyzc,ndim,ielem,idim) += AC_MAT(xyz,ndim,c,idim);
			++cc;
		}
		// Average
		for(idim=0; idim<ndim; ++idim)
			AC_MAT(xyzc,ndim,ielem,idim) /= (float)(cc);
	}
}

void dcellCenters(double *xyzc, double *xyz, int *conec, const int nel, const int ndim, const int ncon) {
	/*
		Compute the cell centers given a list of elements.
	*/
	int ielem, icon, idim, cc, c;

	for(ielem=0; ielem<nel; ++ielem) {
		// Zero centers array
		for(idim=0; idim<ndim; ++idim)
			AC_MAT(xyzc,ndim,ielem,idim) = 0.;
		cc = 0;
		// Get the values of the field and the positions of the element
		for(icon=0; icon<ncon; ++icon) {
			c = AC_MAT(conec,ncon,ielem,icon);
			if (c < 0) break; // Control multi-element
			// Accumulate
			for(idim=0; idim<ndim; ++idim)
				AC_MAT(xyzc,ndim,ielem,idim) += AC_MAT(xyz,ndim,c,idim);
			++cc;
		}
		// Average
		for(idim=0; idim<ndim; ++idim)
			AC_MAT(xyzc,ndim,ielem,idim) /= (double)(cc);
	}
}

void snormals(float *normals, float *xyz, int *conec, const int nel, const int ndim, const int ncon) {
	/*
		Compute the cell centers given a list of elements.
	*/
	int ielem, icon, idim, c, cc;
	float *cen, *u, *v;
	// Allocate memory buffers
	cen = (float*)malloc(ndim*sizeof(float));
	u   = (float*)malloc(3*sizeof(float));
	v   = (float*)malloc(3*sizeof(float));

	for(ielem=0; ielem<nel; ++ielem) {
		// Zero arrays
		for(idim=0; idim<ndim; ++idim)  {
			cen[idim] = 0.;
			AC_MAT(normals,ndim,ielem,idim) = 0.;
		}
		// Compute centroid
		cc = 0;
		for(icon=0; icon<ncon; ++icon) {
			c = AC_MAT(conec,ncon,ielem,icon);
			if (c < 0) break;
			// Accumulate
			for(idim=0; idim<ndim; ++idim)
				cen[idim] += AC_MAT(xyz,ndim,c,idim);
			++cc;
		}
		// Average
		for(idim=0; idim<ndim; ++idim)
			cen[idim] /= (float)(cc);
		// Compute normal
		// Compute u, v
		icon = cc - 1;
		c    = AC_MAT(conec,ncon,ielem,0);
		cc   = AC_MAT(conec,ncon,ielem,icon);
		for(idim=0; idim<ndim; ++idim) {
			u[idim] = AC_MAT(xyz,ndim,c,idim)  - cen[idim];
			v[idim] = AC_MAT(xyz,ndim,cc,idim) - cen[idim];
		}
		// Cross product
		AC_MAT(normals,3,ielem,0) += 0.5*(u[1]*v[2] - u[2]*v[1]);
		AC_MAT(normals,3,ielem,1) += 0.5*(u[2]*v[0] - u[0]*v[2]);
		AC_MAT(normals,3,ielem,2) += 0.5*(u[0]*v[1] - u[1]*v[0]);
		for(icon=1; icon<ncon; ++icon) {
			c  = AC_MAT(conec,ncon,ielem,icon);
			cc = AC_MAT(conec,ncon,ielem,icon-1);
			if (c < 0) break; // Control multi-element
			// Compute u, v
			for(idim=0; idim<ndim; ++idim) {
				u[idim] = AC_MAT(xyz,ndim,c,idim)  - cen[idim];
				v[idim] = AC_MAT(xyz,ndim,cc,idim) - cen[idim];
			}
			// Cross product
			AC_MAT(normals,3,ielem,0) += 0.5*(u[1]*v[2] - u[2]*v[1]);
			AC_MAT(normals,3,ielem,1) += 0.5*(u[2]*v[0] - u[0]*v[2]);
			AC_MAT(normals,3,ielem,2) += 0.5*(u[0]*v[1] - u[1]*v[0]);
		}
	}
	// Free memory buffers
	free(cen);
	free(u);
	free(v);
}

void dnormals(double *normals, double *xyz, int *conec, const int nel, const int ndim, const int ncon) {
	/*
		Compute the cell centers given a list of elements.
	*/
	int ielem, idim, icon, c, cc;
	double *cen, *u, *v;
	// Allocate memory buffers
	cen = (double*)malloc(ndim*sizeof(double));
	u   = (double*)malloc(3*sizeof(double));
	v   = (double*)malloc(3*sizeof(double));

	for(ielem=0; ielem<nel; ++ielem) {
		// Zero arrays
		for(idim=0; idim<ndim; ++idim)  {
			cen[idim] = 0.;
			AC_MAT(normals,ndim,ielem,idim) = 0.;
		}
		// Compute centroid
		cc = 0;
		for(icon=0; icon<ncon; ++icon) {
			c = AC_MAT(conec,ncon,ielem,icon);
			if (c < 0) break;
			// Accumulate
			for(idim=0; idim<ndim; ++idim)
				cen[idim] += AC_MAT(xyz,ndim,c,idim);
			++cc;
		}
		// Average
		for(idim=0; idim<ndim; ++idim)
			cen[idim] /= (double)(cc);
		// Compute normal
		// Compute u, v
		icon = cc - 1;
		c    = AC_MAT(conec,ncon,ielem,0);
		cc   = AC_MAT(conec,ncon,ielem,icon);
		for(idim=0; idim<ndim; ++idim) {
			u[idim] = AC_MAT(xyz,ndim,c,idim)  - cen[idim];
			v[idim] = AC_MAT(xyz,ndim,cc,idim) - cen[idim];
		}
		// Cross product
		AC_MAT(normals,3,ielem,0) += 0.5*(u[1]*v[2] - u[2]*v[1]);
		AC_MAT(normals,3,ielem,1) += 0.5*(u[2]*v[0] - u[0]*v[2]);
		AC_MAT(normals,3,ielem,2) += 0.5*(u[0]*v[1] - u[1]*v[0]);
		for(icon=1; icon<ncon; ++icon) {
			c  = AC_MAT(conec,ncon,ielem,icon);
			cc = AC_MAT(conec,ncon,ielem,icon-1);
			if (c < 0) break; // Control multi-element
			// Compute u, v
			for(idim=0; idim<ndim; ++idim) {
				u[idim] = AC_MAT(xyz,ndim,c,idim)  - cen[idim];
				v[idim] = AC_MAT(xyz,ndim,cc,idim) - cen[idim];
			}
			// Cross product
			AC_MAT(normals,3,ielem,0) += 0.5*(u[1]*v[2] - u[2]*v[1]);
			AC_MAT(normals,3,ielem,1) += 0.5*(u[2]*v[0] - u[0]*v[2]);
			AC_MAT(normals,3,ielem,2) += 0.5*(u[0]*v[1] - u[1]*v[0]);
		}
	}
	// Free memory buffers
	free(cen);
	free(u);
	free(v);
}

void seuclidean_d(float *D, float *X, const int m, const int n){
	/*
		Compute the Euclidean distance matrix

		In:
			- X: MxN Data matrix with N points in the mesh for M simulations
		Returns:
			- D: NxN distance matrix
	*/
	float d, d2;

	// Local squared distances on the partition (D is zero on entry)
	for (int i = 0; i < n; i++) {
		for (int j = i+1; j < n; j++) {
			d2 = 0.;
			for (int k = 0; k<m; k++) {
				d = AC_MAT(X,n,k,i) - AC_MAT(X,n,k,j);
				d2 += d*d;
			}
			AC_MAT(D,n,i,j) = d2;
			AC_MAT(D,n,j,i) = d2;
		}
	}
	// Global sum over the partitions, all the pairs at once
	MPI_Allreduce(MPI_IN_PLACE,D,n*n,MPI_FLOAT,MPI_SUM,MPI_COMM_WORLD);
	for (int i = 0; i < n*n; i++)
		D[i] = sqrt(D[i]);
}

void deuclidean_d(double *D, double *X, const int m, const int n){
	/*
		Compute the Euclidean distance matrix

		In:
			- X: MxN Data matrix with N points in the mesh for M simulations
		Returns:
			- D: NxN distance matrix
	*/
	double d, d2;

	// Local squared distances on the partition (D is zero on entry)
	for (int i = 0; i < n; i++) {
		for (int j = i+1; j < n; j++) {
			d2 = 0.;
			for (int k = 0; k<m; k++) {
				d = AC_MAT(X,n,k,i) - AC_MAT(X,n,k,j);
				d2 += d*d;
			}
			AC_MAT(D,n,i,j) = d2;
			AC_MAT(D,n,j,i) = d2;
		}
	}
	// Global sum over the partitions, all the pairs at once
	MPI_Allreduce(MPI_IN_PLACE,D,n*n,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
	for (int i = 0; i < n*n; i++)
		D[i] = sqrt(D[i]);
}

void swall_normals(float *wnormals, float *xyz, int *conec, float *normals, const int nel, const int ndim, const int ncon) {
	/*
		Unitary normals to the walls of every cell (2D cells in 3D space, ndim = 3).
		Wall i joins nodes i and i+1 of the cell. Its normal is the cross product of the
		wall vector and the cell normal, normalized, and pointing outwards: it is inverted
		when it points towards node i+2 (assumes convex cells). Same as wall_normals for
		a single cell.

		wnormals(nel,3*ncon) is the output matrix that must have been previously allocated:
		the 3 components of the normal of wall i of cell e are wnormals[e,3*i:3*i+3].
	*/
	int ielem, icon, idim, c1, c2, c3;
	float e[3], w[3], nrm, dot;
	#ifdef USE_OMP
	#pragma omp parallel for private(ielem,icon,idim,c1,c2,c3,e,w,nrm,dot) shared(wnormals,xyz,conec,normals) firstprivate(nel,ndim,ncon)
	#endif
	for(ielem=0; ielem<nel; ++ielem) {
		for(icon=0; icon<ncon; ++icon) {
			c1 = AC_MAT(conec,ncon,ielem,icon);
			c2 = AC_MAT(conec,ncon,ielem,(icon+1)%ncon);
			c3 = AC_MAT(conec,ncon,ielem,(icon+2)%ncon);
			// Wall vector
			for(idim=0; idim<3; ++idim)
				e[idim] = AC_MAT(xyz,ndim,c2,idim) - AC_MAT(xyz,ndim,c1,idim);
			// Wall normal: wall vector x cell normal, normalized
			w[0] = e[1]*AC_MAT(normals,3,ielem,2) - e[2]*AC_MAT(normals,3,ielem,1);
			w[1] = e[2]*AC_MAT(normals,3,ielem,0) - e[0]*AC_MAT(normals,3,ielem,2);
			w[2] = e[0]*AC_MAT(normals,3,ielem,1) - e[1]*AC_MAT(normals,3,ielem,0);
			nrm  = sqrtf(w[0]*w[0] + w[1]*w[1] + w[2]*w[2]);
			// Outwards: (midpoint of the wall - node i+2) . w must not be negative
			dot = 0.;
			for(idim=0; idim<3; ++idim) {
				w[idim] /= nrm;
				dot += (0.5*(AC_MAT(xyz,ndim,c1,idim) + AC_MAT(xyz,ndim,c2,idim)) - AC_MAT(xyz,ndim,c3,idim))*w[idim];
			}
			for(idim=0; idim<3; ++idim)
				AC_MAT(wnormals,3*ncon,ielem,3*icon+idim) = (dot < 0) ? -w[idim] : w[idim];
		}
	}
}

void dwall_normals(double *wnormals, double *xyz, int *conec, double *normals, const int nel, const int ndim, const int ncon) {
	/*
		Unitary normals to the walls of every cell (2D cells in 3D space, ndim = 3).
		Wall i joins nodes i and i+1 of the cell. Its normal is the cross product of the
		wall vector and the cell normal, normalized, and pointing outwards: it is inverted
		when it points towards node i+2 (assumes convex cells). Same as wall_normals for
		a single cell.

		wnormals(nel,3*ncon) is the output matrix that must have been previously allocated:
		the 3 components of the normal of wall i of cell e are wnormals[e,3*i:3*i+3].
	*/
	int ielem, icon, idim, c1, c2, c3;
	double e[3], w[3], nrm, dot;
	#ifdef USE_OMP
	#pragma omp parallel for private(ielem,icon,idim,c1,c2,c3,e,w,nrm,dot) shared(wnormals,xyz,conec,normals) firstprivate(nel,ndim,ncon)
	#endif
	for(ielem=0; ielem<nel; ++ielem) {
		for(icon=0; icon<ncon; ++icon) {
			c1 = AC_MAT(conec,ncon,ielem,icon);
			c2 = AC_MAT(conec,ncon,ielem,(icon+1)%ncon);
			c3 = AC_MAT(conec,ncon,ielem,(icon+2)%ncon);
			// Wall vector
			for(idim=0; idim<3; ++idim)
				e[idim] = AC_MAT(xyz,ndim,c2,idim) - AC_MAT(xyz,ndim,c1,idim);
			// Wall normal: wall vector x cell normal, normalized
			w[0] = e[1]*AC_MAT(normals,3,ielem,2) - e[2]*AC_MAT(normals,3,ielem,1);
			w[1] = e[2]*AC_MAT(normals,3,ielem,0) - e[0]*AC_MAT(normals,3,ielem,2);
			w[2] = e[0]*AC_MAT(normals,3,ielem,1) - e[1]*AC_MAT(normals,3,ielem,0);
			nrm  = sqrt(w[0]*w[0] + w[1]*w[1] + w[2]*w[2]);
			// Outwards: (midpoint of the wall - node i+2) . w must not be negative
			dot = 0.;
			for(idim=0; idim<3; ++idim) {
				w[idim] /= nrm;
				dot += (0.5*(AC_MAT(xyz,ndim,c1,idim) + AC_MAT(xyz,ndim,c2,idim)) - AC_MAT(xyz,ndim,c3,idim))*w[idim];
			}
			for(idim=0; idim<3; ++idim)
				AC_MAT(wnormals,3*ncon,ielem,3*icon+idim) = (dot < 0) ? -w[idim] : w[idim];
		}
	}
}
