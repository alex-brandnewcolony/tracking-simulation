#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda.h>
#include "kernel.cu"
#include "parameters.h"
#include <ctime>

int seed;
int total_size;

// host side random number generation (box-muller transform)
__host__ float Uniform()
{
	seed ^= MASK;
	int k = seed/IQ;
	seed = IA*(seed - k * IQ) - IR * k;
	if (seed<0)
		seed += IM;
	float ans = (float)(AM * seed);
	seed ^= MASK;

	return ans;
}

__host__ float Normal()
{
	static bool iset = true;
	static float gset = 0;
	float v1, v2;
	float r = 2.0;

	if(iset) {
		do {
			v1= (float)(2.0*Uniform()-1.0);
			v2= (float)(2.0*Uniform()-1.0);
			r = v1*v1 + v2*v2;
		} while (r>=1);

		float fac = (float)sqrt(-2.0*log(r)/r);

		gset = v1 * fac;
		iset = false;
		return v2 * fac;
	}
	else {
		iset = true;
		return gset;
	}

}


/* generate normally distributed set of numbers for a given mean 
   and standard deviation in host memory and copy to device memory */

__host__ void generate_gaussian(float *host_array, float *device_array, size_t array_size, float mean, float sigma)
{
	int iter = (int)array_size/sizeof(float);
	for(int i=0;i<iter;i++)	{host_array[i] = mean + sigma*Normal();}
	cudaMemcpy(device_array, host_array, array_size, cudaMemcpyHostToDevice);
	total_size += int(array_size);
}

// initialise an array of integers in host memory and copy it to the device

__host__ void initialise_int(int *host_array, int *device_array, size_t array_size)
{
	int iter = (int)array_size/sizeof(float);
	for(int i=0;i<iter;i++)	{host_array[i] = 0;}
	cudaMemcpy(device_array, host_array, array_size, cudaMemcpyHostToDevice);
	total_size += int(array_size);
}

// initialise an array of floats in host memory and copy it to the device

__host__ void initialise_float(float *host_array, float *device_array, size_t array_size)
{
	int iter = (int)array_size/sizeof(float);
	for(int i=0;i<iter;i++) {host_array[i] = 0.0;}
	cudaMemcpy(device_array, host_array, array_size, cudaMemcpyHostToDevice);
	total_size += int(array_size);
}

// find number of blocks required for reduction kernel invocation

__host__ void findblocks(int n, int &reduction_num_blocks, int &reduction_block_size)
{
	if (n < 512) {reduction_block_size = n;}
	else {reduction_block_size = 512;}

	reduction_num_blocks = n/reduction_block_size;
}

// calculates the sum of an array by recursive reduction kernel invocations

__host__ void addarray(float *source_data, float *result_data, int blocks, int blocksize, size_t shared_block)
{
    reduce<<<blocks, blocksize, shared_block>>>(source_data, result_data);
	int blocksize_reduce;
	int blocks_reduce;
	int s = blocks;
	
	do {
		blocksize_reduce = 0;
		blocks_reduce = 0;
		findblocks(s,blocks_reduce,blocksize_reduce);
		reduce<<<blocks_reduce,blocksize_reduce,shared_block>>>(result_data,result_data);
		s = s / blocksize_reduce;
	} while (s > 1);
}

// calculate the statistics of the bunch for a given iteration number and store them on the device

__host__ void calculate_statistics(float *bunch_ct_gpu, float *bunch_dp_gpu, float *ctsum_gpu, float *dpsum_gpu, float *ctsquared_gpu, float *dpsquared_gpu, float *ctsquaredsum_gpu, float *dpsquaredsum_gpu, float *statsdata_gpu, float *dpvar_gpu, float *dpvarsum_gpu,  int x, dim3 block_size, dim3 num_blocks)
{
	int reduction_block_size = (512);
	int reduction_num_blocks = (particle_size)/512;
	
	size_t smem = reduction_block_size*sizeof(float);
	
	addarray(dpvar_gpu, dpvarsum_gpu, reduction_num_blocks, reduction_block_size, smem);
	addarray(bunch_ct_gpu, ctsum_gpu, reduction_num_blocks, reduction_block_size, smem);
    addarray(bunch_dp_gpu, dpsum_gpu, reduction_num_blocks, reduction_block_size, smem);

	squared<<<num_blocks, block_size>>>(bunch_ct_gpu, ctsquared_gpu);
    squared<<<num_blocks, block_size>>>(bunch_dp_gpu, dpsquared_gpu);

	addarray(ctsquared_gpu,ctsquaredsum_gpu,reduction_num_blocks, reduction_block_size, smem);
    addarray(dpsquared_gpu,dpsquaredsum_gpu,reduction_num_blocks, reduction_block_size, smem);

	calcstats<<<1,1>>>(statsdata_gpu, ctsquaredsum_gpu, dpsquaredsum_gpu, ctsum_gpu, dpsum_gpu, dpvarsum_gpu, x);
}

extern "C" __host__ void runTest(float *wakefield, int wakelines, float *final_ct_distribution, float *final_ct, float *final_dp, float *final_bunchstats, float N0)
{
	
	// initialise global variables

	total_size = 0;
	seed = 654321;
	
	// determine z co-ordinate extent of wakefield data for use in subsequent kernel invocations

	float wake_z_maximum = -1*wakefield[wakelines - 1];

	// define block size and determine number of blocks required to assign a thread to each macroparticle

	int block_size = 512;
	int num_blocks = particle_size/block_size;

	// declare pointers for host and device memory allocations

	float *initial_bunch_ct, *bunch_ct_gpu;
	float *initial_bunch_dp, *bunch_dp_gpu;
	
	int *hist_ct, *hist_ct_gpu;
	int *bin_numbers, *bin_numbers_gpu;
	int *hist_tempadd, *hist_tempadd_gpu;

	float *minmax_params, *minmax_params_gpu,*hist_param, *hist_param_gpu, *wakefield_gpu;
	float *minmaxes, *minmaxes_gpu;
	float *norm_area, *norm_area_gpu;
	
	float *integral_ct, *integral_ct_gpu;
	float *wakeforce, *wakeforce_gpu;
	float *wakeforce_tempadd, *wakeforce_tempadd_gpu;
	float *rnds, *rnds_gpu;
	int   *seeds, *seeds_gpu;

	float *ctsquared, *ctsquared_gpu;
	float *dpsquared, *dpsquared_gpu;
	float *ctsum, *ctsum_gpu;
	float *dpsum, *dpsum_gpu;
	float *ctsquaredsum, *ctsquaredsum_gpu;
	float *dpsquaredsum, *dpsquaredsum_gpu;
	float *dpvar, *dpvarsum, *dpvar_gpu, *dpvarsum_gpu;
	float *statsdata, *statsdata_gpu;

	// define physical parameters for simulation

	float      E0 =     5.000*GeV;
	float     Vrf =    (float)(21.110*MeV / E0 / ndiv);
	float     wrf =   (float)(650.000*MHz * 2. * pi);
	float      C0 =  (float)(ring_circumference*metre/ ndiv);

	float      I1 =    (float)(1.1181 / ndiv);
	float      I2 =    (float)(1.1698 / ndiv); 
	float      I3 =    (float)(0.10291 / ndiv);
	float      I4 =    (float)(2.6871e-4 / ndiv);
	
	float   gamma = (float)(E0 / ElectronMass);
	float      u0 = (float)((Cg/2./pi) * pow(E0,3) * I2);
	float sigmaU0 = (float)(gamma*sqrt(2.*Cq*u0*I3/(I2-I4)));
	float     ct0 = (float)((SpeedOfLight / wrf) * asin(u0 / Vrf));
	
	float      jz = (float)(2. + I4/I2);
	float  sigdp0 = (float)(sqrt(Cq * gamma * gamma * I3 / jz / I2));
	
	float      ws = (float)(sqrt(wrf * SpeedOfLight * I1 * sqrt(Vrf*Vrf - u0*u0)) / C0);
	float  sigct0 = (float)((SpeedOfLight * I1 * sigdp0 / ws / C0));
	
	// allocate and initialise device/gpu memory, populate each with normally distributed phase space co-ordinates
	
	size_t size = particle_size * sizeof(float);
	initial_bunch_ct = (float *)malloc(size);
	cudaMalloc((void **) &bunch_ct_gpu, size);
	generate_gaussian(initial_bunch_ct, bunch_ct_gpu, size, ct0, sigct0);

	size = particle_size * sizeof(float);
	initial_bunch_dp = (float *)malloc(size);
	cudaMalloc((void **) &bunch_dp_gpu, size);
	generate_gaussian(initial_bunch_dp, bunch_dp_gpu, size, 0, sigdp0);

	// allocate memory on the device for imported wakefield and copy it to the device

	size = 2 * wakelines * sizeof(float);
	cudaMalloc((void **) &wakefield_gpu, size);
	cudaMemcpy(wakefield_gpu, wakefield, size, cudaMemcpyHostToDevice);

	/* allocation/initiliaisation of device/host memory for all other supporting arrays */

	// - ct populated bins
	size = NUM_BINS * sizeof(int);
	hist_ct = (int *)malloc(size);
	cudaMalloc((void **) &hist_ct_gpu, size);
	initialise_int(hist_ct, hist_ct_gpu, size);
	
	// - particle bin numbers
	size = particle_size * sizeof(int);
	bin_numbers = (int *)malloc(size);
	cudaMalloc((void **) &bin_numbers_gpu, size);
	initialise_int(bin_numbers, bin_numbers_gpu, size);

	// - intermediate histogram summation array
	size = VERTICAL_BLOCK_SIZE * NUM_BINS * sizeof(int);
	hist_tempadd = (int *)malloc(size);
	cudaMalloc((void **) &hist_tempadd_gpu, size);
	initialise_int(hist_tempadd, hist_tempadd_gpu, size);

	// - normalisation area
	size = sizeof(float);
	norm_area = (float *)malloc(size);
	cudaMalloc((void **) &norm_area_gpu, size);
	initialise_float(norm_area, norm_area_gpu, size);

	// - one random number stream per macroparticle
	size = particle_size * sizeof(float);
	rnds = (float *)malloc(size);
	cudaMalloc((void **) &rnds_gpu, size);
	initialise_float(rnds, rnds_gpu, size);

	// - wakeforce histogram
	size = 2 * NUM_BINS * sizeof(float);
	wakeforce = (float *)malloc(size);
	cudaMalloc((void **) &wakeforce_gpu, size);
	initialise_float(wakeforce, wakeforce_gpu, size);

	// - ct histogram with z values
	size = 2 * NUM_BINS * sizeof(float);
	integral_ct = (float *)malloc(size);
	cudaMalloc((void **) &integral_ct_gpu, size);
	initialise_float(integral_ct, integral_ct_gpu, size);

	// - integration grid
	size = INTEGRATION_STEPS * NUM_BINS * sizeof(float);
	wakeforce_tempadd = (float *)malloc(size);
	cudaMalloc((void **) &wakeforce_tempadd_gpu, size);
	initialise_float(wakeforce_tempadd, wakeforce_tempadd_gpu, size);

	// - random number state storage (1 seed per macroparticle)
	size = particle_size * sizeof(int);
	seeds = (int *)malloc(size);
	for (int i=0;i<particle_size;i++){seeds[i] = (int)(Uniform()*1000000);}
	cudaMalloc((void **) &seeds_gpu, size);
	cudaMemcpy(seeds_gpu, seeds, size, cudaMemcpyHostToDevice);
	total_size += int(size);

	// - min/max intermediate array
	size = 2 * VERTICAL_BLOCK_SIZE * sizeof(float);
	minmax_params = (float *)malloc(size);
	cudaMalloc((void **) &minmax_params_gpu, size);	
	
	for (int i=0;i<VERTICAL_BLOCK_SIZE;i++)
	{
		minmax_params[2*i] = 1e10;
		minmax_params[2*i + 1] = (float)1e-10;
	}
	cudaMemcpy(minmax_params_gpu, minmax_params, size, cudaMemcpyHostToDevice);
	total_size += int(size);

	// - final min/max array
	size = 2 * sizeof(float);
	minmaxes = (float *)malloc(size);
	cudaMalloc((void **) &minmaxes_gpu, size);
	minmaxes[0] = 1e10;
	minmaxes[1] = (float)1e-10;
	cudaMemcpy(minmaxes_gpu, minmaxes, size, cudaMemcpyHostToDevice);
	total_size += int(size);

	// - miscellaneous histogram parameters for storage on device
	size = 6 * sizeof(float);
	hist_param = (float *)malloc(size);
	cudaMalloc((void **) &hist_param_gpu, size);
	hist_param[0] = 0;
	hist_param[1] = 0;
	hist_param[2] = 0;
	hist_param[3] = NUM_BINS;
	hist_param[4] = 0;
	hist_param[5] = INTEGRATION_STEPS;
	cudaMemcpy(hist_param_gpu, hist_param, size, cudaMemcpyHostToDevice);
	total_size += int(size);
	
	// - statistics array, enough space for 5 columns per iteration (mean_ct, mean_dp, sig_ct, sig_dp, average_dp_kick)
	size = iterations * 5 * sizeof(float);
	statsdata = (float *)malloc(size);
	cudaMalloc((void **) &statsdata_gpu, size);
	initialise_float(statsdata, statsdata_gpu, size);
	
	/* intermediate arrays for calculating statistics parameters */

	size = particle_size * sizeof(float);
	ctsquared = (float *)malloc(size);
	cudaMalloc((void **) &ctsquared_gpu, size);
	initialise_float(ctsquared, ctsquared_gpu, size);

	size = particle_size * sizeof(float);
	dpsquared = (float *)malloc(size);
	cudaMalloc((void **) &dpsquared_gpu, size);
	initialise_float(dpsquared, dpsquared_gpu, size);

	size = particle_size/512 * sizeof(float);
	dpsquaredsum = (float *)malloc(size);
	cudaMalloc((void **) &dpsquaredsum_gpu, size);
	initialise_float(dpsquaredsum, dpsquaredsum_gpu, size);

	size = particle_size/512 * sizeof(float);
	ctsquaredsum = (float *)malloc(size);
	cudaMalloc((void **) &ctsquaredsum_gpu, size);
	initialise_float(ctsquaredsum, ctsquaredsum_gpu, size);

	size = particle_size/512 * sizeof(float);
	ctsum = (float *)malloc(size);
	cudaMalloc((void **) &ctsum_gpu, size);
	initialise_float(ctsum, ctsum_gpu, size);

	size = particle_size/512 * sizeof(float);
	dpsum = (float *)malloc(size);
	cudaMalloc((void **) &dpsum_gpu, size);
	initialise_float(dpsum, dpsum_gpu, size);

	size = particle_size * sizeof(float);
	dpvar = (float *)malloc(size);
	cudaMalloc((void **) &dpvar_gpu, size);
	initialise_float(dpvar, dpvar_gpu, size);

	size = particle_size * sizeof(float);
	dpvarsum = (float *)malloc(size);
	cudaMalloc((void **) &dpvarsum_gpu, size);
	initialise_float(dpvarsum, dpvarsum_gpu, size);

	printf("\nTotal memory allocated on device: %iMB\n", (int)total_size/1048576);
	printf("Bunch popuation: %g\n", N0);
	printf("Executing kernel\n");
	
	// set timer
	clock_t starttime = clock();

	// launch kernels for various tracking simulation stages over pre-defined number of iterations

	for(int i=0;i<iterations;i++)
	{
		generate_rnd<<<num_blocks,block_size>>>(seeds_gpu, rnds_gpu);
		apply_rf_kick<<<num_blocks,block_size>>>(bunch_ct_gpu, bunch_dp_gpu, rnds_gpu, Vrf, wrf, I1, u0, sigmaU0);
		reset_minmax<<<VERTICAL_BLOCK_SIZE, 1>>>(minmax_params_gpu);
		minmax<<<VERTICAL_BLOCK_SIZE,1>>>(bunch_ct_gpu, bunch_dp_gpu, minmax_params_gpu);
		minmax_final<<<1,1>>>(minmax_params_gpu, minmaxes_gpu, hist_param_gpu);
		clear_bins<<<1,NUM_BINS>>>(hist_tempadd_gpu);
		findbins<<<num_blocks,block_size>>>(bunch_ct_gpu, bunch_dp_gpu, bin_numbers_gpu, minmaxes_gpu, NUM_BINS);
		fillhist<<<VERTICAL_BLOCK_SIZE, 1>>>(bin_numbers_gpu, hist_tempadd_gpu, NUM_BINS);
		sumhist<<<1, NUM_BINS>>>(hist_ct_gpu, hist_tempadd_gpu);
		hist_normalise<<<1,1>>>(hist_ct_gpu, minmaxes_gpu, norm_area_gpu);
		construct_array<<<1,NUM_BINS>>>(integral_ct_gpu, hist_ct_gpu, hist_param_gpu, norm_area_gpu, NUM_BINS);
		construct_wakeforce<<<1, NUM_BINS>>>(wakeforce_gpu, hist_param_gpu, integral_ct_gpu, wakefield_gpu, NUM_BINS, wakelines, wake_z_maximum);
		fillwake<<<INTEGRATION_STEPS, NUM_BINS>>>(wakeforce_tempadd_gpu, wakeforce_gpu, integral_ct_gpu, wakefield_gpu, hist_param_gpu,wakelines,wake_z_maximum);
		sumwake<<<1,NUM_BINS>>>(wakeforce_gpu, wakeforce_tempadd_gpu, hist_param_gpu);
		apply_wakefield<<<num_blocks,block_size>>>(bunch_ct_gpu, bunch_dp_gpu, wakeforce_gpu, N0*C0/gamma, (float)ElectronRadius, hist_param_gpu, dpvar_gpu);
		calculate_statistics(bunch_ct_gpu, bunch_dp_gpu, ctsum_gpu, dpsum_gpu, ctsquared_gpu, dpsquared_gpu, ctsquaredsum_gpu, dpsquaredsum_gpu, statsdata_gpu, dpvar_gpu, dpvarsum_gpu, i, block_size, num_blocks);
		printf("%i turns, %f turns/second \r", i, (float)(i + 1)/((clock()-starttime)/CLOCKS_PER_SEC));
	}


	// copy longitudinal distribution, phase space data and bunch statistics back from the device to the host
	cudaMemcpy(final_ct_distribution, integral_ct_gpu,2*NUM_BINS*sizeof(float), cudaMemcpyDeviceToHost);
	cudaMemcpy(final_ct, bunch_ct_gpu,particle_size*sizeof(float), cudaMemcpyDeviceToHost);
	cudaMemcpy(final_dp, bunch_dp_gpu,particle_size*sizeof(float), cudaMemcpyDeviceToHost);
	cudaMemcpy(final_bunchstats, statsdata_gpu,5*iterations*sizeof(float), cudaMemcpyDeviceToHost);

	// free all device memory
	cudaFree(minmax_params_gpu);
	cudaFree(hist_param_gpu); 
	cudaFree(wakefield_gpu);
	cudaFree(minmaxes_gpu);
	cudaFree(norm_area_gpu);
	cudaFree(integral_ct_gpu);
	cudaFree(wakeforce_gpu);
	cudaFree(wakeforce_tempadd_gpu);
	cudaFree(rnds_gpu);
	cudaFree(seeds_gpu);
	cudaFree(ctsquared_gpu);
	cudaFree(dpsquared_gpu);
	cudaFree(ctsum_gpu);
	cudaFree(dpsum_gpu);
	cudaFree(ctsquaredsum_gpu);
	cudaFree(dpsquaredsum_gpu);
	cudaFree(statsdata_gpu);
	cudaFree(hist_ct_gpu);
	cudaFree(bin_numbers_gpu);
	cudaFree(hist_tempadd_gpu);
	cudaFree(bunch_ct_gpu); 
	cudaFree(bunch_dp_gpu); 
	cudaFree(dpvar_gpu);
	cudaFree(dpvarsum_gpu);

	// free all host memory
	free(initial_bunch_ct); 
	free(hist_ct); 
	free(initial_bunch_dp); 
	free(bin_numbers); 
	free(hist_tempadd); 
	free(minmax_params); 
	free(hist_param); 
	free(minmaxes); 
	free(norm_area); 
	free(integral_ct); 
	free(wakeforce); 
	free(wakeforce_tempadd);
	free(rnds);
	free(seeds); 
	free(ctsquared); 
	free(dpsquared); 
	free(ctsum);
	free(dpsum);
	free(ctsquaredsum); 
	free(dpsquaredsum); 
	free(statsdata); 
	free(dpvar);
	free(dpvarsum);
}


