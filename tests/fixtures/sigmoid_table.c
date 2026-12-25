/* SPDX-License-Identifier: BSD-3-Clause */
/* Write inputs and results of sigmoid_train as JSON. The function and its
 * macro come unchanged from svm.cpp of LIBSVM; THIRD-PARTY-NOTICES holds the
 * licence. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#define Malloc(type,n) (type *)malloc((n)*sizeof(type))
static void info(const char *) {}

static void sigmoid_train(
	int l, const double *dec_values, const double *labels,
	double& A, double& B)
{
	double prior1=0, prior0 = 0;
	int i;

	for (i=0;i<l;i++)
		if (labels[i] > 0) prior1+=1;
		else prior0+=1;

	int max_iter=100;	// Maximal number of iterations
	double min_step=1e-10;	// Minimal step taken in line search
	double sigma=1e-12;	// For numerically strict PD of Hessian
	double eps=1e-5;
	double hiTarget=(prior1+1.0)/(prior1+2.0);
	double loTarget=1/(prior0+2.0);
	double *t=Malloc(double,l);
	double fApB,p,q,h11,h22,h21,g1,g2,det,dA,dB,gd,stepsize;
	double newA,newB,newf,d1,d2;
	int iter;

	// Initial Point and Initial Fun Value
	A=0.0; B=log((prior0+1.0)/(prior1+1.0));
	double fval = 0.0;

	for (i=0;i<l;i++)
	{
		if (labels[i]>0) t[i]=hiTarget;
		else t[i]=loTarget;
		fApB = dec_values[i]*A+B;
		if (fApB>=0)
			fval += t[i]*fApB + log(1+exp(-fApB));
		else
			fval += (t[i] - 1)*fApB +log(1+exp(fApB));
	}
	for (iter=0;iter<max_iter;iter++)
	{
		// Update Gradient and Hessian (use H' = H + sigma I)
		h11=sigma; // numerically ensures strict PD
		h22=sigma;
		h21=0.0;g1=0.0;g2=0.0;
		for (i=0;i<l;i++)
		{
			fApB = dec_values[i]*A+B;
			if (fApB >= 0)
			{
				p=exp(-fApB)/(1.0+exp(-fApB));
				q=1.0/(1.0+exp(-fApB));
			}
			else
			{
				p=1.0/(1.0+exp(fApB));
				q=exp(fApB)/(1.0+exp(fApB));
			}
			d2=p*q;
			h11+=dec_values[i]*dec_values[i]*d2;
			h22+=d2;
			h21+=dec_values[i]*d2;
			d1=t[i]-p;
			g1+=dec_values[i]*d1;
			g2+=d1;
		}

		// Stopping Criteria
		if (fabs(g1)<eps && fabs(g2)<eps)
			break;

		// Finding Newton direction: -inv(H') * g
		det=h11*h22-h21*h21;
		dA=-(h22*g1 - h21 * g2) / det;
		dB=-(-h21*g1+ h11 * g2) / det;
		gd=g1*dA+g2*dB;


		stepsize = 1;		// Line Search
		while (stepsize >= min_step)
		{
			newA = A + stepsize * dA;
			newB = B + stepsize * dB;

			// New function value
			newf = 0.0;
			for (i=0;i<l;i++)
			{
				fApB = dec_values[i]*newA+newB;
				if (fApB >= 0)
					newf += t[i]*fApB + log(1+exp(-fApB));
				else
					newf += (t[i] - 1)*fApB +log(1+exp(fApB));
			}
			// Check sufficient decrease
			if (newf<fval+0.0001*stepsize*gd)
			{
				A=newA;B=newB;fval=newf;
				break;
			}
			else
				stepsize = stepsize / 2.0;
		}

		if (stepsize < min_step)
		{
			info("Line search fails in two-class probability estimates\n");
			break;
		}
	}

	if (iter>=max_iter)
		info("Reaching maximal iterations in two-class probability estimates\n");
	free(t);
}

static double uniform() { return rand() / (RAND_MAX + 1.0); }

/* Fit one curve, and print the input and the result. */
static void entry(int l, const double *dec, const double *y)
{
	static const char *between = "";
	double A, B;
	sigmoid_train(l, dec, y, A, B);
	printf("%s\n{\"scores\":[", between);
	between = ",";
	for (int i = 0; i < l; i++) printf("%s%.17g", i ? "," : "", dec[i]);
	printf("],\"own\":[");
	for (int i = 0; i < l; i++) printf("%s%d", i ? "," : "", y[i] > 0);
	printf("],\"slope\":%.17g,\"offset\":%.17g}", A, B);
}

/* One row against many, with four far scores. The first full steps are too
 * long. With these seeds the result depends on the test for a sufficient
 * decrease: two seeds for each of its three terms. */
static void long_step(int seed)
{
	double dec[60], y[60];
	srand(seed);
	int l = 8 + rand() % 50, same = uniform() < 0.5;
	for (int i = 0; i < l; i++) {
		y[i] = i == 0 ? 1 : -1;
		dec[i] = i < 4 ? 10 * uniform() - 5 : same ? 0 : uniform() * 0.1;
	}
	if (uniform() < 0.5)
		for (int i = 0; i < l; i++) y[i] = -y[i];
	entry(l, dec, y);
}

int main()
{
	printf("[");
	for (int c = 0; c < 200; c++) {
		int l = 2 + rand() % 60;
		double *dec = Malloc(double,l), *y = Malloc(double,l);
		/* Overlapping, separable, reversed and constant scores of many sizes. */
		double scale = pow(10, 6 * uniform() - 3), gap = 4 * uniform() - 1;
		int kind = c % 5;
		for (int i = 0; i < l; i++) {
			y[i] = i == 0 ? 1 : i == 1 ? -1 : uniform() < 0.3 ? 1 : -1;
			double noise = kind == 1 ? 0.1 * uniform() : 2 * uniform() - 1;
			dec[i] = kind == 3 ? scale : scale * (y[i] * gap + noise);
		}
		entry(l, dec, y);
		free(dec);
		free(y);
	}
	const int seeds[] = {1173, 7551, 41640, 55009, 41094, 48796};
	for (int seed : seeds) long_step(seed);
	/* The first gradient is exactly 1e-5, the stop limit. */
	const double dec[] = {6.0000000000000015e-05, 0}, y[] = {1, -1};
	entry(2, dec, y);
	printf("\n]\n");
	return 0;
}
