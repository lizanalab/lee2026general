//*************			1D Ornstein-Uhlenbeck Process v.1.0 , 29th Jul. 2025			**************//
//												Seong-Gyu Yang
//							   Integrated Science Lab, Umea University, Sweden 
//
//									dx = - k * x * dt + sqrt(2.*D) * dW
//*************************************************************************************************************//
#include<stdio.h>
#include<stdlib.h>
#include<math.h>
#include<time.h>
#include<gsl/gsl_rng.h>
#include<gsl/gsl_randist.h>
#include<gsl/gsl_cdf.h>

//-----------------------------------------------------------------------------------------------------------
//
///////////////////////////////////////////////////////////////////////////////////////////////////////////////
int main(int argc,char **argv)
{
	if(argc!=7){
		printf("Argument Error!!!\n");
		printf("1 : n, group size\n2 : r, resetting rate\n3 : k, spring constant\n4 : D, noise strength\n5 : Ens\n6 : run\n");
		return 0;
	}
	int N = atoi(argv[1]);
	double r, k, D;
	r = atof(argv[2]);
	k = atof(argv[3]);
	D = atof(argv[4]);
	int Ens = atoi(argv[5]);
	int run = atoi(argv[6]);
	//--------------

	unsigned int Seed = time(NULL) + Ens;
	const gsl_rng_type *MT;
	gsl_rng *random;
	gsl_rng_env_setup();
	MT=gsl_rng_mt19937;
	random=gsl_rng_alloc(MT);
	gsl_rng_set(random, Seed);


	int i, Time, MAX_TIME;
	double dt = 0.01;
	dt = 0.01;

	MAX_TIME = 100000;
	if(r < 1)
		MAX_TIME = (int)(10000./r);
	else if(r >= 10){
		dt = (0.1/r);
		MAX_TIME = (int)(1000*r);
	}

	MAX_TIME += 1;
	double fluc_str = sqrt(2. * D * dt);

	int *reset;
	reset = (int *)calloc(MAX_TIME, sizeof(int));
	double *x;
	x = (double *)calloc(N, sizeof(double));

	FILE *st;
	char s_st[50];

	double x0 = 1., max_x, x_cm;
	//--------------

	for(i=0;i<N;i++){ x[i] = x0; }
	//--------------
	for(Time = 0; Time < MAX_TIME; Time++)
		reset[Time] = (gsl_rng_uniform_pos(random) < r*dt) ? 1 : 0;
	//--------------
	for(Time = 0; Time < MAX_TIME; Time++){
		//--------------
		if(reset[Time]==0)		// OU
			for(i = 0; i < N; i++)
				x[i] += - k * dt * x[i] + fluc_str * gsl_ran_gaussian( random, 1.0 );

		else{					// Reset
			max_x = x[0];
			for(i = 1; i < N; i++){ if(max_x < x[i]){ max_x = x[i]; } }
			for(i = 0; i < N; i++){ x[i] = max_x; }
		}
		//--------------
	}
	//--------------
	sprintf(s_st, "./GroupC/r%.2le_%d.txt", r, run);
	st = fopen(s_st, "a");
	x_cm = 0.;
	for(i = 0; i < N; i++){ x_cm += x[i]; }
	x_cm /= N;
	fprintf(st, "%.16le\n", x_cm);

	//--------------
	fclose(st);

	free(reset);
	free(x);
	return 0;
}
///////////////////////////////////////////////////////////////////////////////////////////////////////////////
//
