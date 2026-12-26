#include "parameters.h"

// device side random number generation

__device__ float Uniform(int *seeds, int threadid)
{
	int seed = seeds[threadid];
    seed ^= MASK;

	int k = seed/IQ;
	seed = IA*(seed - k * IQ) - IR * k;
	if (seed<0)
		seed += IM;
	float ans = AM * seed;
	seed ^= MASK;
    seeds[threadid] = seed;

	return ans;
};

__device__ float Normal(int *seeds, int threadid)
{
	float v1, v2;
	float r = 2.0;
		do {
			v1= 2.0*Uniform(seeds, threadid)-1.0;
			v2= 2.0*Uniform(seeds, threadid)-1.0;
			r = v1*v1 + v2*v2;
		} while (r>=1);

		float fac = sqrt(-2.0*log(r)/r);
		return v2 * fac;
};

// normalise a histogram such that its area is 1

__global__ void hist_normalise(int *hist_ct, float *parameters, float *final_area)
{
      
      final_area[0] = 0;
      float stepsize = (parameters[1] - parameters[0])/NUM_BINS	;

      for(int i=0;i<NUM_BINS;i++)
      {
        final_area[0] += hist_ct[i]*stepsize;
      }

        
}
// reset intermediate histogram array

__global__ void clear_bins(int *hist_temp)
{
      int idx = (blockIdx.x * blockDim.x + threadIdx.x);

      for (int i=0; i<VERTICAL_BLOCK_SIZE; i++) {hist_temp[NUM_BINS*i+idx] = 0;}

}

// device-side interpolation of an array
__device__ float ValueLookup(float value, float *data_array, int lines)
{
	int low = 0;
    int linecount = lines;
	int high = lines;
	int mid;
	while (high - low > 1)
	   {
		mid = (low + high) / 2;
		if (value > data_array[mid]) {low = mid;}
		else {high = mid;}
		}

	{return data_array[linecount + low] + (value - data_array[low])*((data_array[high+linecount] - data_array[low+linecount])/(data_array[high] - data_array[low]));}
}

// device-side interpolation of wakefunction, returns 0 if z is out of the dataset's range.
__device__ float WakeFunction(float z, float *wakefield, int wakelines, float wake_maximum)
{

	if (z > 0 || z < wake_maximum)
	{
		return 0;}
	
	// wakefunction coefficients should be changed in parameters.h

    float w = (num_bpms/ring_circumference)*ValueLookup(-1*z,wakefield, wakelines);
    return w;

}

// integrand used in convolution, charge_density*wakefunction in this case.

__device__ float g(float c, float d, float *hist_ct, float *wakefield, int wakelines, float wake_maximum)
{

float answer = ValueLookup(c, hist_ct, NUM_BINS)*WakeFunction(-(c-d), wakefield, wakelines, wake_maximum);
return answer;

}

// apply RF kick, synchotron radiation effects and quantum emission effects to phase space co-ordinates, one thread per macroparticle

__global__ void apply_rf_kick(float *bunchct, float *bunchdp, float *rnd_numbers, float Vrf, float wrf, float I1, float u0, float sigmaU0)
{
      int idx = (blockIdx.x * blockDim.x + threadIdx.x);
      float dE = 1.0 + bunchdp[idx];
      bunchdp[idx] += Vrf*sin(wrf*bunchct[idx]/SpeedOfLight) - u0*dE*dE - rnd_numbers[idx]*sigmaU0*dE;
      bunchct[idx] -= I1 * bunchdp[idx];
}

// creation of histogram array for interpolation routine based on data provided

__device__ void populatearray(float min, float binwidth, float *histo, float size) {for (int i=0;i<(int)size;i++){histo[i] = min +i*binwidth;}}

// populate an array with the bin number of each macroparticle for a given phase space co-ordinate

__global__ void findbins(float *bunchct, float *bunchdp, int *bins, float *parameters, int number_bins)
{
    float ct_binwidth = (parameters[1] - parameters[0])/number_bins;
    int offset = parameters[0]/ct_binwidth;
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x);
    int bin = (int)(bunchct[idx]/ct_binwidth) - offset;
    if (bin > (number_bins - 1)) {bins[idx] = (number_bins - 1);}
    else {bins[idx] = bin;}   
}

// populate sub-histograms from blocks of the source dataset with a single thread

__global__ void fillhist(int *bins, int *hist_temp, int number_bins)
{
    int idx = (blockIdx.x * blockDim.x + threadIdx.x);
	for (int i=0; i<HORIZONTAL_BLOCK_SIZE; i++) {hist_temp[idx*number_bins+bins[idx*HORIZONTAL_BLOCK_SIZE+i]]++;}
}

// populate final histogram from subhistograms

__global__ void sumhist(int *hist_ct, int *hist_temp)
{
    int idx = (blockIdx.x * blockDim.x + threadIdx.x);
    hist_ct[idx] = 0;
    for (int i=0; i<VERTICAL_BLOCK_SIZE; i++)
    {hist_ct[idx] += hist_temp[NUM_BINS*i+idx];}
}

// process dataset in blocks to find maximum/minimum values for each block

__global__ void minmax(float *bunchct, float *bunchdp, float *minmax_params)
{
    int idx = (blockIdx.x * blockDim.x + threadIdx.x);

    for (int i=0; i<HORIZONTAL_BLOCK_SIZE; i++) {
        if (bunchct[idx*HORIZONTAL_BLOCK_SIZE+i] < minmax_params[idx*2])
            minmax_params[idx*2] = bunchct[idx*HORIZONTAL_BLOCK_SIZE+i];
        if (bunchct[idx*HORIZONTAL_BLOCK_SIZE+i] > minmax_params[idx*2+1])
            minmax_params[idx*2+1] = bunchct[idx*HORIZONTAL_BLOCK_SIZE+i];
    }
}

// use maximum/minimum values determined from previous processing to determine overall minimum/maximum for the dataset
__global__ void minmax_final(float *minmax_params, float *minmaxes, float *hist_parameters)
{
    minmaxes[0]=1e10;
    minmaxes[1]=1e-10;
    for (int i=0; i<VERTICAL_BLOCK_SIZE; i++)
    {
        if (minmax_params[2*i] < minmaxes[0])
            minmaxes[0] = minmax_params[2*i];
        if (minmax_params[2*i+1] > minmaxes[1])
            minmaxes[1] = minmax_params[2*i+1];
    }
    hist_parameters[0] = minmaxes[0];
    hist_parameters[1] = minmaxes[1];
    hist_parameters[2] = (minmaxes[1] - minmaxes[0])/hist_parameters[3];
}
// construct generic dataset for use in interpolation routine
__global__ void construct_array(float *array, int *source_data, float *source_parameters, float *normalise_answer, int elements)
{
    int idx = (blockIdx.x * blockDim.x + threadIdx.x);
    float stepsize = (source_parameters[1] - source_parameters[0])/elements;
    array[idx] = source_parameters[0] + idx*stepsize;
    array[idx+elements] = source_data[idx]/normalise_answer[0];
}

// construct wakeforce dataset for use in interpolation routine
__global__ void construct_wakeforce(float *wakeforce, float *histogram_parameters, float *integralct_gpu, float *wakefield, int elements, int wakelines, float wake_maximum)
{
    int idx = (blockIdx.x * blockDim.x + threadIdx.x);
    float stepsize = histogram_parameters[2];
    wakeforce[idx] = histogram_parameters[0] + idx*stepsize;
    wakeforce[idx+elements] = ValueLookup(wakeforce[idx], integralct_gpu, NUM_BINS)*WakeFunction(-wakeforce[idx], wakefield, wakelines, wake_maximum);
}   

// apply the energy kick from the wakefield to the particle bunch

__global__ void apply_wakefield(float *bunchct, float *bunchdp, float *wakeforce_gpu, float NCdg, float electronradius, float *source_parameters, float *dpvar)
{
int idx = (blockIdx.x * blockDim.x + threadIdx.x);
float stepsize = (source_parameters[1] - source_parameters[0])/INTEGRATION_STEPS;
float dp_kick = -stepsize*NCdg*electronradius*ValueLookup(bunchct[idx],wakeforce_gpu, NUM_BINS);
bunchdp[idx] += dp_kick;
dpvar[idx] = dp_kick;
}

// reset minimum/maximum default values
__global__ void reset_minmax(float *minmax_params)
{
    int idx = (blockIdx.x * blockDim.x + threadIdx.x);

    for (int i=0; i<HORIZONTAL_BLOCK_SIZE; i++) {
            minmax_params[idx*2] = 1e10;
            minmax_params[idx*2+1] = 1e-10;
    }

}

// populate integration grid with convolution values
__global__ void fillwake(float *wakeforcegpu, float *wake_z, float *hist_ct, float *wakefield, float *source_parameters, int wakelines, float wake_maximum)
{
    int idx = (blockIdx.x * blockDim.x + threadIdx.x);
    int idy = threadIdx.x;
    wakeforcegpu[idx] = 0;
    float step = (source_parameters[1] - source_parameters[0])/INTEGRATION_STEPS;
    float z = wake_z[idy];
    float zp = source_parameters[0] + blockIdx.x * step;
    wakeforcegpu[idx] = g(zp, z, hist_ct, wakefield, wakelines, wake_maximum);
}

// sum convolution of wakefield and charge distribution for each bin
__global__ void sumwake(float *wake_ct, float *wake_temp, float *source_parameters)
{
    int idx = (blockIdx.x * blockDim.x + threadIdx.x);
    wake_ct[idx+NUM_BINS] = 0;
    for (int i=0; i<INTEGRATION_STEPS; i++)
    {wake_ct[idx+NUM_BINS] += wake_temp[NUM_BINS*i+idx];}
}

// generate a random number for each macroparticle from the previously stored state of each number stream
__global__ void generate_rnd(int *seeds, float *rnd_numbers)
{
    int idx = (blockIdx.x * blockDim.x + threadIdx.x);
    rnd_numbers[idx] = Normal(seeds, idx);
}

// parallel reduction routine taken from NVIDIA CUDA SDK.
__global__ void reduce(float *g_idata, float *g_odata)
{
	extern __shared__ float sdata[];
	unsigned int tid = threadIdx.x;
	unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x);
	sdata[tid] = g_idata[i];
	__syncthreads();

	for (unsigned int s=1; s < blockDim.x; s *= 2)
    {
        int index = 2 * s * tid;
        if (index < blockDim.x) {sdata[index] += sdata[index + s];}
        __syncthreads();
    }

if (tid == 0) g_odata[blockIdx.x] = sdata[0];
}

// square each element in an array

__global__ void squared(float *input, float *output)
{
    int idx = (blockIdx.x * blockDim.x + threadIdx.x);
    output[idx] = input[idx]*input[idx];

}

// calculate statistics of the bunch from previously calculated data
__global__ void calcstats(float *statistics_data, float *ct_squaredsum, float *dp_squaredsum, float *ct_sum, float *dp_sum, float *dpvarsum, int iteration)
{
  
  float mean_ct = ct_sum[0]/particle_size;
  float mean_dp = dp_sum[0]/particle_size;
  float dpvar = dpvarsum[0]/particle_size;
  
  statistics_data[5*iteration] = mean_ct;
  statistics_data[5*iteration + 1] = mean_dp;
  statistics_data[5*iteration + 2] = sqrt((ct_squaredsum[0]/particle_size) - (mean_ct*mean_ct));
  statistics_data[5*iteration + 3] = sqrt((dp_squaredsum[0]/particle_size) - (mean_dp*mean_dp));
  statistics_data[5*iteration + 4] = dpvar;

}
