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
#include<gsl/gsl_rng.h>
#include<gsl/gsl_randist.h>
#include<gsl/gsl_cdf.h>
//-----------------------------------------------------------------------------------------------------------

//-----------------------------------------------------------------------------------------------------------
//-----------------------------------------------------------------------------------------------------------
void OU(double dt, int N, double k, double fluc_str, double *x, double *dW)
{
}
//-----------------------------------------------------------------------------------------------------------
//
///////////////////////////////////////////////////////////////////////////////////////////////////////////////
int main(int argc,char **argv)
{
	if(argc!=7){
		printf("Argument Error!!!\n");
		printf("1 : n, group size\n2 : r, resetting rate\n3 : k, spring constant\n4 : D, noise strength\n5 : MaxTimeStep\n6 : Ens\n");
		return 0;
	}
	int N = atoi(argv[1]);
	double r, k, D;
	r = atof(argv[2]);
	k = atof(argv[3]);
	D = atof(argv[4]);
	int MAX_TIME = atoi(argv[5]);
	int Ens = atoi(argv[6]);
	MAX_TIME += 1;
	//--------------

	unsigned int Seed = time(NULL) + Ens;
	const gsl_rng_type *MT;
	gsl_rng *random;
	gsl_rng_env_setup();
	MT=gsl_rng_mt19937;
	random=gsl_rng_alloc(MT);
	gsl_rng_set(random, Seed);

	int check, reset_cnt=0, Time, prev_reset_time;


	double dt = 0.01;
	double fluc_str = sqrt(2. * D * dt / N);

	int *reset;
	reset = (int *)calloc(MAX_TIME, sizeof(int));
	double *tau;
	tau = (double *)calloc(MAX_TIME, sizeof(double));

	FILE *st;
	char s_st[50];

	double zeta = 0., zeta0 = 1., prev_reset_zeta;
	double ttau, sig, mu, beta, an, bn;
	bn = gsl_cdf_gaussian_Pinv(1. - 1./N, 1.0);
	an = 1. / bn;
	//--------------

	zeta = zeta0;
	//--------------
	prev_reset_time = 0;
	reset_cnt = 0;
	for(Time = 0; Time < MAX_TIME; Time++){
		check = (gsl_rng_uniform_pos(random) < r*dt) ? 1 : 0;
		reset[Time] = check;
		if(check == 1){
			tau[reset_cnt] = (Time - prev_reset_time) * dt;
			prev_reset_time = Time;
			reset_cnt ++;
		}
	}
	//--------------
	reset_cnt = 0;
	prev_reset_zeta = zeta0;
	for(Time = 0; Time < MAX_TIME; Time++){
		//--------------
		if(reset[Time]==0)		// OU
			zeta += - k * dt * zeta + fluc_str * gsl_ran_gaussian( random, 1.0 );
		else{					// Reset
			ttau = tau[reset_cnt];
			sig = sqrt( D / k * (1. - exp(-2.* k * ttau)) );

			mu = prev_reset_zeta * exp(-k * ttau) + sig * bn;
			beta = sig * an;

			zeta = gsl_ran_gumbel1(random, 1./beta, 1.0) + mu;
			prev_reset_zeta = zeta;
			reset_cnt ++;
		}
		//--------------
	}
	//--------------
	sprintf(s_st, "./Eff/N%d.txt", N);
	st = fopen(s_st, "a");
	fprintf(st, "%.16le\n", zeta);

	//--------------
	fclose(st);


	free(reset);
	free(tau);
	gsl_rng_free(random);
	return 0;
}
///////////////////////////////////////////////////////////////////////////////////////////////////////////////
//
