/* Reference version of toy.c, used as the output baseline. */
#include <stdio.h>
#include "toy.h"

int main(void)
{
	double a[N];
	for (int i = 0; i < N; i++)
		a[i] = i * 0.5;
	printf("%0.6f\n", 1.0);
#ifdef DUMP
	for (int i = 0; i < N; i++)
		fprintf(stderr, "%0.2f ", a[i]);
	fprintf(stderr, "\n");
#endif
	return 0;
}
