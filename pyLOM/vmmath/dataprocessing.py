import numpy as np

from ..utils.mpi import MPI_RANK, mpi_bcast, mpi_reduce
from ..utils     import raiseError, raiseWarning, is_rank_or_serial


def data_splitting(Nt:int, ptrain:int, mode:str, seed:int=-1, root:int=0):
	r'''
	Random training, validation and test indices for a dataset of Nt samples.

	The indices are drawn on the root rank and broadcast, so every rank gets the
	same split. Validation and test take half of the remaining samples each.

	The mode selects how the samples are split.

	- ``'reconstruct'``: the three sets sample the whole range; the first and last samples always go to training.
	- ``'latest'``: the test set takes the last samples of the range.

	Args:
		Nt (int): Number of samples.
		ptrain (float): Fraction of samples used for training.
		mode (str): Splitting mode, ``'reconstruct'`` or ``'latest'``.
		seed (int, optional): Seed of the random generator; -1 picks a random seed (default: ``-1``).
		root (int, optional): Rank that draws the split (default: ``0``).

	Returns:
		tuple[np.ndarray, np.ndarray, np.ndarray]: Indices of the training, validation and test samples.
	'''
	pval = (1. - ptrain)/2.
	ptes = (1. - ptrain)/2.
	# Setup seed
	rng = np.random.default_rng(None if seed == -1 else seed)

	# Mask should be the same for all ranks, we thus generate it at rank=0
	tridx, vaidx, teidx = [], [], []
	if mode =='reconstruct':
		if is_rank_or_serial(root):
			# Here we explicitly avoid the start and end of the mask
			tridx       = np.sort(rng.choice(Nt-2, size=int(ptrain*Nt)-2, replace=False)+1)
			mask        = np.ones(Nt,dtype=bool)
			mask[tridx] = 0
			mask[0]     = 0
			mask[-1]    = 0
			tridx       = np.argwhere(mask==0)[:,0]
			vate_idx    = np.arange(0, Nt)[np.where(mask!=0)[0]]
			vaidx       = vate_idx[::2]
			teidx       = vate_idx[1::2]
	elif mode =='latest':
		if is_rank_or_serial(root):
			Ntest          = int(ptes*Nt)
			Nother         = Nt - Ntest
			# Here we explicitly avoid the start and end of the mask
			tridx          = np.sort(rng.choice(Nother-2, size=int(ptrain*Nt)-2, replace=False)+1)
			mask           = np.ones(Nt,dtype=bool)
			mask[tridx]    = 0
			mask[0]        = 0
			mask[Nother-1] = 0
			tridx          = np.argwhere(mask==0)[:,0]
			vaidx          = np.argwhere(mask!=0)[:Ntest,0]
			teidx          = np.argwhere(mask!=0)[Ntest:,0]
	else:
		raiseError(f'Data split mode <{mode}> not implemented yet!')
	# Broadcast to all ranks
	tridx = mpi_bcast(tridx,root=root)
	vaidx = mpi_bcast(vaidx,root=root)
	teidx = mpi_bcast(teidx,root=root)
	# Return
	return tridx, vaidx, teidx

def time_delay_embedding(X, dimension=50):
	r'''
<<<<<<< HEAD
	Extract time-series of lenght equal to lag from longer time series in data, whose dimension is (number of time series, sequence length, data shape)

	Args:
		X (np.ndarray) : Shape is [Points, Time].
		dimension (int, optional) : Default is 50.

	Returns:
		np.ndarray: Shape is [Points, Time, Delays]
=======
	Time delay embedding of time series.

	Entry [i,j,:] holds the last ``dimension`` values of series i up to instant j;
	the first instants are padded with zeros.

	Args:
		X (np.ndarray): Time series (npoints,nt).
		dimension (int, optional): Number of delays (default: ``50``).

	Returns:
		np.ndarray: Embedded series (npoints,nt,dimension).
>>>>>>> a367b3267a99dcae5d9d8f42dac866d30ec66c35
	'''
	
	X_delay = np.zeros((X.shape[0], X.shape[1], dimension), dtype=X.dtype)
	for i in range(X.shape[0]):
		for j in range(1,X.shape[1]+1):
			if j < dimension:
				X_delay[i,j-1,-j:] = X[i,:j]
			else:
				X_delay[i,j-1,:] = X[i,j-dimension:j]

	return X_delay

def find_random_sensors(bounds:np.ndarray, xyz:np.ndarray, nsensors:int, seed:int=-1, root:int=0):
	r'''
	Random sensors inside a box, moved to the closest point of a distributed mesh.

	The random positions are drawn on the root rank and broadcast. Each one is
	assigned to the rank that holds the closest point. If the bounds and the
	points have a different number of dimensions (e.g. 2D bounds on points
	stored with a z coordinate), a warning is printed and only the first
	coordinates are compared.

	Args:
		bounds (np.ndarray): Box as [xmin, xmax, ymin, ymax] or [xmin, xmax, ymin, ymax, zmin, zmax].
		xyz (np.ndarray): Local point coordinates (npoints,ndim).
		nsensors (int): Number of sensors.
		seed (int, optional): Seed of the random generator; -1 picks a random seed (default: ``-1``).
		root (int, optional): Rank that draws the positions (default: ``0``).

	Returns:
		tuple[np.ndarray, np.ndarray]: Local index of the closest point of each sensor found on this rank, and the rank that holds it.
	'''
	rng = np.random.default_rng(None if seed == -1 else seed)
	# Generate random points using numpy's uniform distribution
	# Here we build the random points at a global domain box in a single processor
	# that is later broadcasted to every rank
	xyz_sensors = []
	if is_rank_or_serial(root):
		x = rng.uniform(bounds[0], bounds[1], nsensors)
		y = rng.uniform(bounds[2], bounds[3], nsensors)
		z = rng.uniform(bounds[4], bounds[5], nsensors) if len(bounds) > 4 else None
		# Stack them into an Nxndim
		xyz_sensors = np.vstack((x,y,z)).T if z is not None else np.vstack((x,y)).T
	# Broadcast to all ranks
	xyz_sensors = mpi_bcast(xyz_sensors,root=root)
	# Every rank (also an empty one, with xyz of shape (0,ndim)) sees the same
	# dimensions, so all take the same path: compare the coordinates they share
	ndim = min(xyz_sensors.shape[1],xyz.shape[1])
	if xyz_sensors.shape[1] != xyz.shape[1]:
		raiseWarning(f'find_random_sensors: the bounds give {xyz_sensors.shape[1]}D sensors but the points have {xyz.shape[1]} coordinates, only the first {ndim} are compared')
		xyz_sensors, xyz = xyz_sensors[:,:ndim], xyz[:,:ndim]

	# At this point all ranks should have xyz_sensors, now find which rank contains
	# the point and relate it with the closest point
	ranklist, idxlist = [], []
	for ii, xyz_sensor in enumerate(xyz_sensors):
		# Find the square of the distance
		# If the partition is empty, i.e., doesn't have any xyz assign
		# a randomly high value
		dist2      = np.sum((xyz_sensor-xyz)**2,axis=1) if xyz.shape[0] > 0 else 1e99
		mindist    = np.min(dist2)
		# Now find which rank has the minimum distance
		_,minrank  = mpi_reduce((mindist,MPI_RANK),all=True,op='argmin')
		if is_rank_or_serial(minrank):
			ranklist.append(minrank)
			idxlist.append(np.argmin(dist2))
	
	# Return arrays ensuring correct integer type
	return np.array(idxlist,np.int32), np.array(ranklist,np.int32)
