/* Toy benchmark for the finetune tests.
 * T0=1: fastest, wrong output. T0=2: correct. T0=3: does not compile. */
#include <stdio.h>
#include "toy.h" /* quoted include next to the source: needs -iquote */

#ifndef T0
#define T0 1
#endif
#if T0 == 3
#error "T0=3 does not build"
#endif

int main(void)
{
	double a[N];
	for (int i = 0; i < N; i++)
		a[i] = i * 0.5;
#if T0 == 1
	a[N - 1] += 1.0;
#endif
	printf("%0.6f\n", 0.001 * T0);
#ifdef DUMP
	for (int i = 0; i < N; i++)
		fprintf(stderr, "%0.2f ", a[i]);
	fprintf(stderr, "\n");
#endif
	return 0;
}
