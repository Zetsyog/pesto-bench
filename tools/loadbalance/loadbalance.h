/* loadbalance.h: load-balance instrumentation of Pesto and Pluto codes.
 *
 * Derived from pesto/utilities/load-balance-evaluation/loadbalance.h, with the
 * same macros, so the code instrumented by instrument_omp.awk compiles with
 * either header. Additions:
 *   - util64: busy work / (region max x omp_get_max_threads()), summed region
 *     by region. Pesto's num_threads() clause can run a region on fewer threads
 *     than OMP_NUM_THREADS: balance (avg/max over the team) does not see the
 *     idle cores, util64 does.
 *   - uncounted regions: regions with time but no counted point, i.e. the
 *     instrumentation missed an innermost loop (only without
 * PESTO_LB_TIME_ONLY).
 *   - thread_time: busy time of each thread over the run (0 for the cores that
 *     no region used), for box plots; only with PESTO_LB_TIME_ONLY.
 *   - a machine-readable report line "[loadbalance-json] {...}" on stderr.
 *
 * Every macro is a no-op without -DPESTO_LOADBALANCE. With
 * -DPESTO_LB_TIME_ONLY the point counter is off (it disturbs vectorization)
 * and only the timers are kept.
 *
 * Indicators, summed region by region (an imbalance that reverses between two
 * regions would cancel in a global total although it costs at every barrier):
 *   volume: iteration points (entries into an innermost loop body) per thread
 *   time:   wall time spent by each thread in the region's iterations
 * balance = sum(avg over team) / sum(max): 1 is perfect.
 */
#ifndef PESTO_LOADBALANCE_H
#define PESTO_LOADBALANCE_H

#ifdef PESTO_LOADBALANCE
#include <omp.h>
#include <stdio.h>

#define __LB_MAXTH 1024
static long __lb_work[__LB_MAXTH];
static double __lb_time[__LB_MAXTH];
static double __lb_thread_time[__LB_MAXTH]; /* sum of __lb_time over the regions */
static long __lb_wmax_sum = 0, __lb_wavg_sum = 0, __lb_wtot_sum = 0;
static double __lb_tmax_sum = 0.0, __lb_tavg_sum = 0.0, __lb_ttot_sum = 0.0;
/* sums of max x P, for util64 */
static double __lb_wcap_sum = 0.0, __lb_tcap_sum = 0.0;
static int __lb_nreg = 0, __lb_uncounted = 0;
static int __lb_team = 1; /* written by every thread of the team: same value */
static int __lb_team_min = 1 << 30, __lb_team_max = 0;
static int __lb_pmax = 1; /* omp_get_max_threads() outside the region */
/* regions split by parity: the two fronts of Pesto's trapezoidal tiling
 * alternate */
static long __lb_wmax_f[2] = {0, 0}, __lb_wavg_f[2] = {0, 0};
static int __lb_nreg_f[2] = {0, 0};

static void __lb_begin(void) {
	int k;
	for (k = 0; k < __LB_MAXTH; k++) {
		__lb_work[k] = 0;
		__lb_time[k] = 0.0;
	}
	__lb_team = 0;
	__lb_pmax = omp_get_max_threads();
	if (__lb_pmax < 1) {
		__lb_pmax = 1;
	}
}

static void __lb_end(void) {
	long wmax = 0, wsum = 0;
	double tmax = 0.0, tsum = 0.0;
	int k, f;
	int nth = __lb_team > 0 ? __lb_team : 1;
	int p = __lb_pmax > nth ? __lb_pmax : nth;
	if (nth > __LB_MAXTH) {
		nth = __LB_MAXTH;
	}
	for (k = 0; k < nth; k++) {
		if (__lb_work[k] > wmax) {
			wmax = __lb_work[k];
		}
		wsum += __lb_work[k];
		if (__lb_time[k] > tmax) {
			tmax = __lb_time[k];
		}
		tsum += __lb_time[k];
		__lb_thread_time[k] += __lb_time[k];
	}
	/* a region without work (empty bounds) says nothing about balance */
	if (wmax == 0 && tmax == 0.0) {
		return;
	}
#ifndef PESTO_LB_TIME_ONLY
	if (wmax == 0) {
		__lb_uncounted++;
	}
#endif
	if (nth < __lb_team_min) {
		__lb_team_min = nth;
	}
	if (nth > __lb_team_max) {
		__lb_team_max = nth;
	}
	f = __lb_nreg & 1;
	__lb_wmax_f[f] += wmax;
	__lb_wavg_f[f] += wsum / nth;
	__lb_nreg_f[f]++;
	__lb_wmax_sum += wmax;
	__lb_wavg_sum += wsum / nth;
	__lb_wtot_sum += wsum;
	__lb_wcap_sum += (double)wmax * p;
	__lb_tmax_sum += tmax;
	__lb_tavg_sum += tsum / (double)nth;
	__lb_ttot_sum += tsum;
	__lb_tcap_sum += tmax * p;
	__lb_nreg++;
}

static double __lb_ratio(double num, double den) {
	return den > 0.0 ? num / den : 1.0;
}

static void __lb_report(void) {
#ifdef PESTO_LB_TIME_ONLY
	int k, ncores;
#endif
	int tmin = __lb_team_max ? __lb_team_min : 0;
	double bvol = __lb_ratio((double)__lb_wavg_sum, (double)__lb_wmax_sum);
	double btime = __lb_ratio(__lb_tavg_sum, __lb_tmax_sum);
	double uvol = __lb_ratio((double)__lb_wtot_sum, __lb_wcap_sum);
	double utime = __lb_ratio(__lb_ttot_sum, __lb_tcap_sum);
	double bf0 = __lb_ratio((double)__lb_wavg_f[0], (double)__lb_wmax_f[0]);
	double bf1 = __lb_ratio((double)__lb_wavg_f[1], (double)__lb_wmax_f[1]);
	fprintf(stderr,
			"[loadbalance] regions=%d  team=%d..%d  P=%d  mean_points=%ld  "
			"total_points=%ld  "
			"balance_volume=%.4f  balance_time=%.4f  util64_volume=%.4f  "
			"util64_time=%.4f  "
			"uncounted=%d\n"
			"[loadbalance] front0: regions=%d balance=%.4f   front1: "
			"regions=%d balance=%.4f\n",
			__lb_nreg, tmin, __lb_team_max, __lb_pmax, __lb_wavg_sum,
			__lb_wtot_sum, bvol, btime, uvol, utime, __lb_uncounted,
			__lb_nreg_f[0], bf0, __lb_nreg_f[1], bf1);
#ifdef PESTO_LB_TIME_ONLY
	fprintf(stderr,
			"[loadbalance-json] {\"time_only\": true, \"regions\": %d, "
			"\"team_min\": %d, "
			"\"team_max\": %d, \"P\": %d, \"balance_time\": %.6f, "
			"\"util64_time\": %.6f, "
			"\"time_max_sum\": %.9f, \"time_total\": %.9f, \"thread_time\": [",
			__lb_nreg, tmin, __lb_team_max, __lb_pmax, btime, utime,
			__lb_tmax_sum, __lb_ttot_sum);
	ncores = __lb_pmax > __lb_team_max ? __lb_pmax : __lb_team_max;
	if (ncores > __LB_MAXTH) {
		ncores = __LB_MAXTH;
	}
	for (k = 0; k < ncores; k++) {
		fprintf(stderr, "%s%.9f", k ? ", " : "", __lb_thread_time[k]);
	}
	fprintf(stderr, "]}\n");
#else
	fprintf(stderr,
			"[loadbalance-json] {\"time_only\": false, \"regions\": %d, "
			"\"team_min\": %d, "
			"\"team_max\": %d, \"P\": %d, \"mean_points\": %ld, "
			"\"total_points\": %ld, "
			"\"balance_volume\": %.6f, \"balance_time\": %.6f, "
			"\"util64_volume\": %.6f, "
			"\"util64_time\": %.6f, \"uncounted\": %d, \"front0_regions\": %d, "
			"\"front0_balance\": %.6f, \"front1_regions\": %d, "
			"\"front1_balance\": %.6f}\n",
			__lb_nreg, tmin, __lb_team_max, __lb_pmax, __lb_wavg_sum,
			__lb_wtot_sum, bvol, btime, uvol, utime, __lb_uncounted,
			__lb_nreg_f[0], bf0, __lb_nreg_f[1], bf1);
#endif
}

#define LB_BEGIN() __lb_begin()
#define LB_END() __lb_end()
#define LB_REPORT() __lb_report()
#define LB_DECL()                                                              \
	int __lb_me = omp_get_thread_num();                                        \
	double __lb_t0 = omp_get_wtime();                                          \
	__lb_team = omp_get_num_threads()
#define LB_ACC() __lb_time[__lb_me] += omp_get_wtime() - __lb_t0
#ifdef PESTO_LB_TIME_ONLY
#define LB_ADD(n)                                                              \
	do {                                                                       \
	} while (0)
#else
#define LB_ADD(n)                                                              \
	do {                                                                       \
		long __n = (long)(n);                                                  \
		if (__n > 0)                                                           \
			__lb_work[__lb_me] += __n;                                         \
	} while (0)
#endif

#else /* instrumentation off */

#define LB_BEGIN()                                                             \
	do {                                                                       \
	} while (0)
#define LB_END()                                                               \
	do {                                                                       \
	} while (0)
#define LB_REPORT()                                                            \
	do {                                                                       \
	} while (0)
#define LB_DECL()                                                              \
	do {                                                                       \
	} while (0)
#define LB_ACC()                                                               \
	do {                                                                       \
	} while (0)
#define LB_ADD(n)                                                              \
	do {                                                                       \
	} while (0)

#endif
#endif /* PESTO_LOADBALANCE_H */
