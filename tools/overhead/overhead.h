/* overhead.h: time spent in the Trahrhe functions of a Pesto code.
 *
 * tools/overhead/instrument.py wraps the calls of the benchmark source in
 * PESTO_OVH(...). Each wrapped call is timed with the TSC and added to the
 * counters of its thread. A "[overhead-json] {...}" line is written on stderr
 * when the program ends.
 *
 * The TSC reads are fenced, so a call cannot overlap the surrounding code as it
 * does in the normal program: the times are an upper bound of the real cost.
 * The cost of an empty measurement is measured at the end of the program and
 * reported (timer_cycles), to be subtracted from every call.
 *
 * x86 only (invariant TSC), GNU C (statement expressions).
 */
#ifndef PESTO_OVERHEAD_H
#define PESTO_OVERHEAD_H

#include <omp.h>
#include <stdio.h>
#include <time.h>
#include <x86intrin.h>

#define OVH_MAXTH 1024
#define OVH_SAMPLES 1001

/* one cache line per thread */
static struct {
	unsigned long long cycles, calls;
	char pad[64 - 2 * sizeof(unsigned long long)];
} ovh_threads[OVH_MAXTH] __attribute__((aligned(64)));
static unsigned long long ovh_tsc0;
static struct timespec ovh_wall0;

static inline unsigned long long ovh_start(void) {
	unsigned long long t;
	_mm_lfence();
	t = __rdtsc();
	_mm_lfence();
	return t;
}

static inline unsigned long long ovh_stop(void) {
	unsigned int aux;
	unsigned long long t = __rdtscp(&aux);
	_mm_lfence();
	return t;
}

static inline void ovh_add(unsigned long long cycles) {
	int me = omp_get_thread_num();
	if (me < OVH_MAXTH) {
		ovh_threads[me].cycles += cycles;
		ovh_threads[me].calls++;
	}
}

#define PESTO_OVH(call)                                                        \
	__extension__({                                                            \
		unsigned long long ovh_t = ovh_start();                                \
		__typeof__(call) ovh_r = (call);                                       \
		ovh_add(ovh_stop() - ovh_t);                                           \
		ovh_r;                                                                 \
	})

/* median cost of an empty measurement */
static unsigned long long ovh_timer_cycles(void) {
	static unsigned long long s[OVH_SAMPLES];
	int i, j;
	for (i = 0; i < OVH_SAMPLES; i++) {
		unsigned long long t = ovh_start();
		t = ovh_stop() - t;
		for (j = i; j > 0 && s[j - 1] > t; j--) {
			s[j] = s[j - 1];
		}
		s[j] = t;
	}
	return s[OVH_SAMPLES / 2];
}

__attribute__((constructor)) static void ovh_init(void) {
	clock_gettime(CLOCK_MONOTONIC, &ovh_wall0);
	ovh_tsc0 = ovh_start();
}

__attribute__((destructor)) static void ovh_report(void) {
	struct timespec now;
	unsigned long long tsc = ovh_stop();
	double wall;
	int k, n = omp_get_max_threads();
	clock_gettime(CLOCK_MONOTONIC, &now);
	wall = (double)(now.tv_sec - ovh_wall0.tv_sec) +
		   1e-9 * (double)(now.tv_nsec - ovh_wall0.tv_nsec);
	if (n > OVH_MAXTH) {
		n = OVH_MAXTH;
	}
	fprintf(stderr,
			"\n[overhead-json] {\"tsc_hz\": %.1f, \"timer_cycles\": %llu, "
			"\"threads\": [",
			(double)(tsc - ovh_tsc0) / wall, ovh_timer_cycles());
	for (k = 0; k < n; k++) {
		fprintf(stderr, "%s[%llu, %llu]", k ? ", " : "", ovh_threads[k].cycles,
				ovh_threads[k].calls);
	}
	fprintf(stderr, "]}\n");
}

#endif
