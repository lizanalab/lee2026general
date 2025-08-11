//*************			1D Ornstein-Uhlenbeck Process with CUDA v.1.0 , 29th Jul. 2025			**************//
//												Seong-Gyu Yang
//							   Integrated Science Lab, Umea University, Sweden 
//
//									dx = - k * x * dt + sqrt(2.*D) * dW
//*************************************************************************************************************//
#include<stdio.h>
#include<stdlib.h>
#include<math.h>
#include<time.h>
#include<cuda.h>
#include<cuda_runtime.h>
#include<curand.h>
#include<curand_kernel.h>
//-----------------------------------------------------------------------------------------------------------

//-----------------------------------------------------------------------------------------------------------
#define gpuErrorCheck(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
	if(code!=cudaSuccess){
		fprintf(stderr,"GPUassert : %s\t%s\t%d\n", cudaGetErrorString(code), file, line);
		if(abort)
			exit(code);
	}
}
//-----------------------------------------------------------------------------------------------------------
__global__ void Init_cuRand(int n, unsigned int Seed, curandState *state)
{
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	while(tid < n){
		curand_init(Seed, tid, 0, &state[tid]);
		tid += blockDim.x * gridDim.x;
	}
}
//-----------------------------------------------------------------------------------------------------------
__global__ void GetRand(int MAX_TIME, double *rand, unsigned int Seed, curandState *state)
{
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	while(tid < MAX_TIME){
		rand[tid] = curand_uniform_double(&state[tid]);
		tid += blockDim.x * gridDim.x;
	}
}
//-----------------------------------------------------------------------------------------------------------
__global__ void OU(double dt, int N, double k, double fluc_str, double *x, unsigned int Seed, curandState *state)
{
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	while(tid < N){
		double dW = curand_normal_double(&state[tid]);
		x[tid] = (1. - k * dt) * x[tid] + fluc_str * dW;
		tid += blockDim.x * gridDim.x;
	}
}
//-----------------------------------------------------------------------------------------------------------
//
///////////////////////////////////////////////////////////////////////////////////////////////////////////////
int main(int argc,char **argv)
{
	if(argc!=8){
		printf("Argument Error!!!\n");
		printf("1 : n, group size\n2 : r, resetting rate\n3 : k, spring constant\n4 : D, noise strength\n5 : MaxTimeStep\n6 : time step size\n7 : Ens\n");
		return 0;
	}
	int N = atoi(argv[1]);
	double r, k, D;
	r = atof(argv[2]);
	k = atof(argv[3]);
	D = atof(argv[4]);
	int MAX_TIME = atoi(argv[5]);
	double dt = atof(argv[6]);
	int Ens = atoi(argv[7]);
	MAX_TIME += 1;
	//--------------
	int th = 256;				// Thread per Block.
	int bl = (N + th - 1) / th;		// Block per Grid.

	unsigned int Seed = time(NULL) + Ens;

	int i, Time;

	MAX_TIME += 1;
	int n  = (N < MAX_TIME) ? MAX_TIME : N;

	int MemSize = N * sizeof(double);

	double fluc_str = sqrt(2. * D * dt);

	int *reset;
	reset = (int *)calloc(MAX_TIME,sizeof(int));

	double *rand, *x;
	cudaMallocManaged(&rand, MAX_TIME * sizeof(double));
	cudaMallocManaged(&x, MemSize);

	curandState *state;
	cudaMalloc(&state, n * sizeof(curandState));

	FILE *st;
	char s_st[50];

	double x0 = 1., max_x, x_cm;
	//--------------

	for(i=0;i<N;i++) x[i] = x0;

	Init_cuRand<<<bl,th>>>(n, Seed, state);
	GetRand<<<bl,th>>>(MAX_TIME, rand, Seed, state);
	cudaDeviceSynchronize();
	//--------------
	for(Time = 0; Time < MAX_TIME; Time++)
		reset[Time] = (rand[Time] < r*dt) ? 1 : 0;
	//--------------
	for(Time = 0; Time < MAX_TIME; Time++){
		//--------------
		if(reset[Time]==0)		// OU
			OU<<<bl,th>>>(dt, N, k, fluc_str, x, Seed, state);
		else{					// Reset
			cudaDeviceSynchronize();
			max_x = x[0];
			for(i = 1; i < N; i++){ if(max_x < x[i]){ max_x = x[i]; } }
			for(i = 0; i < N; i++){ x[i] = max_x; }
			cudaDeviceSynchronize();
		}
		//--------------
	}
	//--------------
	sprintf(s_st, "./Group/N%d.txt", N);
	st = fopen(s_st, "a");
	x_cm = 0.;
	cudaDeviceSynchronize();
	for(i = 0; i < N; i++){ x_cm += x[i]; }
	x_cm /= N;
	fprintf(st, "%.16le\n", x_cm);

	//--------------
	fclose(st);

	free(reset);

	cudaFree(x);
	cudaFree(rand);
	cudaFree(state);

	cudaDeviceReset();
	return 0;
}
///////////////////////////////////////////////////////////////////////////////////////////////////////////////
//
