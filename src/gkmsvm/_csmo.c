/*
 * _csmo.c — WSS3 SMO solver with kernel column callback.
 *
 * Pure C implementation of LIBSVM-style serial SMO (Fan et al. 2005)
 * with second-order working set selection, LRU kernel column cache,
 * and shrinking.  Kernel columns are provided by an external callback,
 * allowing Python/Numba/CuPy kernels to drive the solver.
 *
 * Built as a Python extension module (for setuptools install) but the
 * solver function is called via ctypes, not the Python C API.
 *
 * Contains no LIBSVM code; the algorithm is reimplemented from
 * Fan, Chen & Lin (2005).
 */

#include <Python.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <float.h>
#include <time.h>

#ifdef _WIN32
  #define EXPORT __declspec(dllexport)
static double monotonic_seconds(void) {
    return (double)clock() / (double)CLOCKS_PER_SEC;
}
#else
  #define EXPORT __attribute__((visibility("default")))
static double monotonic_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

/* Callback: fill out[0..N-1] with normalized K(idx, :) over the N training
 * sequences. `cache` is the solver's column cache, so the callback may add
 * extra (prefetched) columns with csmo_cache_insert(). */
typedef void (*column_callback_t)(int idx, int N, double *out, void *cache);

/* ------------------------------------------------------------------ */
/* LRU kernel column cache (float32 storage, as LIBSVM Qfloat)        */
/* ------------------------------------------------------------------ */

typedef struct {
    int capacity;
    int N;
    int *col_index;      /* which training index is in each slot (-1 = empty) */
    float **data;        /* float32 column data for each slot (2x capacity) */
    double *cb_buf;      /* reusable float64 buffer for Python callback */
    long *last_used;     /* access counter for LRU eviction */
    long timer;
    column_callback_t callback;
    long hits;
    long misses;
    int *slot_of;        /* slot holding each training index (-1 = not cached) */
    int *prefetched;     /* per slot: 1 if inserted by prefetch and not yet requested */
    double *in_cache;    /* caller-visible [N] flags: 1.0 if cached */
    int n_free;          /* empty slots (O(1) tracking) */
    int n_prefetched;    /* slots holding unrequested prefetches (O(1) tracking) */
} ColumnCache;

static ColumnCache *cache_create(int capacity, int N,
                                  column_callback_t cb,
                                  double *in_cache) {
    ColumnCache *c = (ColumnCache *)malloc(sizeof(ColumnCache));
    c->capacity = capacity;
    c->N = N;
    c->col_index = (int *)malloc(capacity * sizeof(int));
    c->data = (float **)malloc(capacity * sizeof(float *));
    c->cb_buf = (double *)malloc(N * sizeof(double));
    c->last_used = (long *)calloc(capacity, sizeof(long));
    c->timer = 0;
    c->callback = cb;
    c->hits = 0;
    c->misses = 0;
    c->in_cache = in_cache;
    c->prefetched = (int *)calloc(capacity, sizeof(int));
    c->slot_of = (int *)malloc(N * sizeof(int));
    c->n_free = capacity;
    c->n_prefetched = 0;
    for (int i = 0; i < N; i++) {
        c->slot_of[i] = -1;
        in_cache[i] = 0.0;
    }
    for (int i = 0; i < capacity; i++) {
        c->col_index[i] = -1;
        c->data[i] = (float *)malloc(N * sizeof(float));
    }
    return c;
}

static void cache_destroy(ColumnCache *c) {
    for (int i = 0; i < c->capacity; i++)
        free(c->data[i]);
    free(c->data);
    free(c->cb_buf);
    free(c->col_index);
    free(c->last_used);
    free(c->slot_of);
    free(c->prefetched);
    free(c);
}

static float *cache_get(ColumnCache *c, int idx) {
    c->timer++;
    int s = c->slot_of[idx];
    if (s >= 0) {
        c->last_used[s] = c->timer;
        if (c->prefetched[s]) {
            c->prefetched[s] = 0;
            c->n_prefetched--;
        }
        c->hits++;
        return c->data[s];
    }
    /* Cache miss — find LRU slot */
    c->misses++;
    int lru_slot = 0;
    long lru_time = c->last_used[0];
    for (int k = 1; k < c->capacity; k++) {
        if (c->last_used[k] < lru_time) {
            lru_time = c->last_used[k];
            lru_slot = k;
        }
    }
    /* Fill slot via callback */
    int old = c->col_index[lru_slot];
    if (old >= 0) {
        c->slot_of[old] = -1;
        c->in_cache[old] = 0.0;
        if (c->prefetched[lru_slot]) c->n_prefetched--;
    } else {
        c->n_free--;
    }
    c->slot_of[idx] = lru_slot;
    c->in_cache[idx] = 1.0;
    c->col_index[lru_slot] = idx;
    c->last_used[lru_slot] = c->timer;
    c->prefetched[lru_slot] = 0;
    c->callback(idx, c->N, c->cb_buf, c);
    float *dst = c->data[lru_slot];
    for (int k = 0; k < c->N; k++)
        dst[k] = (float)c->cb_buf[k];
    return dst;
}

/* A slot a prefetched column may use: a free one, else the least recently
 * used slot whose column was prefetched and never requested. Never a column
 * the solver asked for. -1 if none. */
static int insert_slot(ColumnCache *c) {
    int best = -1;
    for (int s = 0; s < c->capacity; s++) {
        if (c->col_index[s] < 0) return s;
        if (c->prefetched[s] && (best < 0 || c->last_used[s] < c->last_used[best]))
            best = s;
    }
    return best;
}

/* Number of columns csmo_cache_insert() can currently place (O(1)). */
EXPORT int csmo_cache_room(void *cache) {
    ColumnCache *c = (ColumnCache *)cache;
    return c->n_free + c->n_prefetched;
}

/* Number of completely empty cache slots (O(1)). */
EXPORT int csmo_cache_free_slots(void *cache) {
    ColumnCache *c = (ColumnCache *)cache;
    return c->n_free;
}

/* Add a prefetched column K(idx, :) from float64. Returns 1 if stored, 0 if idx is
 * already cached or there is no slot (see insert_slot). */
EXPORT int csmo_cache_insert(void *cache, int idx, const double *col) {
    ColumnCache *c = (ColumnCache *)cache;
    if (idx < 0 || idx >= c->N || c->slot_of[idx] >= 0) return 0;
    int s = insert_slot(c);
    if (s < 0) return 0;
    int old = c->col_index[s];
    if (old >= 0) {
        c->slot_of[old] = -1;
        c->in_cache[old] = 0.0;
        if (c->prefetched[s]) c->n_prefetched--;
    } else {
        c->n_free--;
    }
    float *dst = c->data[s];
    for (int k = 0; k < c->N; k++)
        dst[k] = (float)col[k];
    c->col_index[s] = idx;
    c->slot_of[idx] = s;
    c->in_cache[idx] = 1.0;
    c->last_used[s] = c->timer;
    c->prefetched[s] = 1;
    c->n_prefetched++;
    return 1;
}

/* Add a prefetched column K(idx, :) directly from float32 (memcpy). */
EXPORT int csmo_cache_insert_f32(void *cache, int idx, const float *col) {
    ColumnCache *c = (ColumnCache *)cache;
    if (idx < 0 || idx >= c->N || c->slot_of[idx] >= 0) return 0;
    int s = insert_slot(c);
    if (s < 0) return 0;
    int old = c->col_index[s];
    if (old >= 0) {
        c->slot_of[old] = -1;
        c->in_cache[old] = 0.0;
        if (c->prefetched[s]) c->n_prefetched--;
    } else {
        c->n_free--;
    }
    memcpy(c->data[s], col, (size_t)c->N * sizeof(float));
    c->col_index[s] = idx;
    c->slot_of[idx] = s;
    c->in_cache[idx] = 1.0;
    c->last_used[s] = c->timer;
    c->prefetched[s] = 1;
    c->n_prefetched++;
    return 1;
}

/* ------------------------------------------------------------------ */
/* WSS3 SMO solver                                                    */
/* ------------------------------------------------------------------ */

/*
 * Solves min 1/2 a'Qa + p'a, y'a = 0, 0 <= a_t <= C_t over n dual
 * variables, Q_st = y_s y_t K(s mod N, t mod N) (LIBSVM's form): C-SVC is
 * n = N with p = -1; epsilon-SVR is n = 2N, y = (+1, -1), p = (eps - z,
 * eps + z), so variable t and t + N share sequence t's kernel column.
 *
 * Returns: number of iterations performed.
 *   alpha_out[0..n-1] = y[t] * alpha[t]  (signed dual coefficients)
 *   *rho_out = bias  (score = K*coef + bias)
 */


EXPORT int csmo_solve(
    int n,
    int N,
    const double *y,
    const double *p,
    double Cp,
    double Cn,
    double tol,
    int max_iter,
    int cache_columns,
    column_callback_t get_column,
    double *alpha_out,
    double *rho_out,
    int verbose,
    double *state
) {
    /* state is caller-owned [2n + N]: the solver keeps alpha in state[0:n]
     * and the gradient G in state[n:2n], and flags cached columns in
     * state[2n:2n+N], so the column callback can see them (to prefetch
     * columns the solver will likely need). */
    double *alpha = state;
    double *G     = state + n;
    /* Upper bound of alpha[t]: Cp for positives, Cn for negatives (LS-GKM -w) */
#define C_OF(t) (y[t] > 0 ? Cp : Cn)
    /* Active-set permutation: active_idx[0..n_active-1] are active variables;
     * active_idx[n_active..n-1] are shrunk. G is updated eagerly over all n
     * variables (microseconds in C) so unshrinking requires zero kernel column
     * recomputations (milliseconds each in gkm-SVM). */
    int *active_idx = (int *)malloc(n * sizeof(int));
    unsigned char *status = (unsigned char *)calloc(n, sizeof(unsigned char));
    /* Bit 0: in I_up, bit 1: in I_low (avoids per-element branches in scans) */
    unsigned char *flags = (unsigned char *)malloc(n * sizeof(unsigned char));
    double *neg_yG = (double *)malloc(n * sizeof(double));
    int n_active = n;

    for (int i = 0; i < n; i++) {
        alpha[i] = 0.0;
        G[i] = p[i];
        neg_yG[i] = -y[i] * p[i];
        active_idx[i] = i;
        /* status[i] = 0 (LOWER: alpha == 0) */
        flags[i] = (y[i] > 0) ? 1 : 2;
    }

    ColumnCache *cache = cache_create(cache_columns, N, get_column, state + 2 * n);

    int shrink_interval = n > 1000 ? n : 1000;
    int unshrink_needed = 0;

    double gap = INFINITY;
    double m_val = INFINITY;
    double M_val = -INFINITY;

    double t_start = monotonic_seconds();

    int iteration;
    for (iteration = 0; iteration < max_iter; iteration++) {
        /* Compute m(alpha) and M(alpha) over active set */
        m_val = -INFINITY;
        M_val = INFINITY;
        int i_best = -1;

        for (int k = 0; k < n_active; k++) {
            int t = active_idx[k];
            unsigned char fl = flags[t];
            double g = neg_yG[t];
            if ((fl & 1) && g > m_val) {
                m_val = g;
                i_best = t;
            }
            if ((fl & 2) && g < M_val) {
                M_val = g;
            }
        }

        if (i_best < 0 || (m_val - M_val) < tol) {
            gap = (i_best < 0) ? 0.0 : (m_val - M_val);
            if (unshrink_needed) {
                for (int t = 0; t < n; t++) active_idx[t] = t;
                n_active = n;
                unshrink_needed = 0;
                continue;
            }
            break;
        }

        gap = m_val - M_val;

        if (verbose && iteration % 1000 == 0) {
            int n_sv = 0;
            for (int t = 0; t < n; t++)
                if (alpha[t] > 1e-10) n_sv++;
            double elapsed = monotonic_seconds() - t_start;
            long total = cache->hits + cache->misses;
            double hr = total > 0 ? 100.0 * cache->hits / total : 0.0;
            fprintf(stderr,
                "  iter %8d  gap=%.4e  SVs=%d  active=%d/%d  "
                "cache hit=%.0f%%  %.1fs\n",
                iteration, gap, n_sv, n_active, n, hr, elapsed);
            fflush(stderr);
        }

        /* Shrinking: compact active_idx in place to keep indices ascending
         * for sequential prefetching on flags, neg_yG, and K_col_i. */
        if (iteration > 0 && iteration % shrink_interval == 0) {
            int keep = 0;
            for (int k = 0; k < n_active; k++) {
                int t = active_idx[k];
                unsigned char st = status[t];
                int do_shrink = 0;
                if (st == 0 || st == 2) {
                    double g = neg_yG[t];
                    if (st == 0 && y[t] > 0 && g < M_val) do_shrink = 1;
                    else if (st == 0 && y[t] < 0 && g > m_val) do_shrink = 1;
                    else if (st == 2 && y[t] > 0 && g > m_val) do_shrink = 1;
                    else if (st == 2 && y[t] < 0 && g < M_val) do_shrink = 1;
                }
                if (!do_shrink) {
                    active_idx[keep++] = t;
                }
            }
            int shrunk = n_active - keep;
            if (shrunk > 0) {
                n_active = keep;
                unshrink_needed = 1;
                if (verbose) {
                    fprintf(stderr, "  shrink: removed %d, active=%d/%d\n",
                            shrunk, n_active, n);
                    fflush(stderr);
                }
                continue;
            }
        }

        /* WSS3: select j by second-order gain over active set.
         * Replace per-element division b*b/a > best_gain with b*b > best_gain*a
         * (dividing only on O(log n) record-breakers). */
        const float *K_col_i = cache_get(cache, i_best < N ? i_best : i_best - N);

        int j_best = -1;
        double best_gain = -1.0;

        if (n == N) {
            for (int k = 0; k < n_active; k++) {
                int t = active_idx[k];
                if (!(flags[t] & 2)) continue;
                double g = neg_yG[t];
                if (g >= m_val) continue;

                double b = m_val - g;
                double a = 2.0 - 2.0 * (double)K_col_i[t];
                if (a < 1e-12) a = 1e-12;
                double b2 = b * b;
                if (b2 > best_gain * a) {
                    best_gain = b2 / a;
                    j_best = t;
                }
            }
        } else {
            for (int k = 0; k < n_active; k++) {
                int t = active_idx[k];
                if (!(flags[t] & 2)) continue;
                double g = neg_yG[t];
                if (g >= m_val) continue;

                double b = m_val - g;
                double a = 2.0 - 2.0 * (double)K_col_i[t < N ? t : t - N];
                if (a < 1e-12) a = 1e-12;
                double b2 = b * b;
                if (b2 > best_gain * a) {
                    best_gain = b2 / a;
                    j_best = t;
                }
            }
        }

        if (j_best < 0) {
            if (unshrink_needed) {
                for (int t = 0; t < n; t++) active_idx[t] = t;
                n_active = n;
                unshrink_needed = 0;
                continue;
            }
            break;
        }

        const float *K_col_j = cache_get(cache, j_best < N ? j_best : j_best - N);

        /* Compute step */
        int i = i_best, j = j_best;
        double K_ij = (double)K_col_i[j < N ? j : j - N];
        double a = 1.0 + 1.0 - 2.0 * K_ij;
        if (a <= 0) a = 1e-12;

        double s = y[i] * y[j];
        double b = -s * G[i] + G[j];
        double d_j = -b / a;

        /* Box constraints: 0 <= alpha[i] + d_i <= C_i, 0 <= alpha[j] + d_j <= C_j */
        double lo, hi;
        double C_i = C_OF(i), C_j = C_OF(j);
        if (s > 0) {
            lo = (alpha[i] - C_i > -alpha[j]) ? alpha[i] - C_i : -alpha[j];
            hi = (C_j - alpha[j] < alpha[i]) ? C_j - alpha[j] : alpha[i];
        } else {
            lo = (-alpha[i] > -alpha[j]) ? -alpha[i] : -alpha[j];
            hi = (C_i - alpha[i] < C_j - alpha[j]) ? C_i - alpha[i] : C_j - alpha[j];
        }
        if (d_j < lo) d_j = lo;
        if (d_j > hi) d_j = hi;
        double d_i = -s * d_j;

        double old_i = alpha[i], old_j = alpha[j];
        alpha[i] += d_i;
        alpha[j] += d_j;
        if (alpha[i] <= 0.0) alpha[i] = 0.0;
        else if (alpha[i] >= C_i) alpha[i] = C_i;
        if (alpha[j] <= 0.0) alpha[j] = 0.0;
        else if (alpha[j] >= C_j) alpha[j] = C_j;
        d_i = alpha[i] - old_i;
        d_j = alpha[j] - old_j;

        /* Update G and neg_yG eagerly on all variables (sequential, SIMD-friendly).
         * For SVR (n == 2N), fuse both halves so K_col_i and K_col_j are read once. */
        double di_yi = d_i * y[i];
        double dj_yj = d_j * y[j];
        if (n == N) {
            for (int t = 0; t < N; t++) {
                double dk = di_yi * (double)K_col_i[t]
                          + dj_yj * (double)K_col_j[t];
                G[t] += y[t] * dk;
                neg_yG[t] -= dk;
            }
        } else if (n == 2 * N) {
            double *G2 = G + N;
            double *ng2 = neg_yG + N;
            const double *y2 = y + N;
            for (int t = 0; t < N; t++) {
                double dk = di_yi * (double)K_col_i[t]
                          + dj_yj * (double)K_col_j[t];
                G[t] += y[t] * dk;
                neg_yG[t] -= dk;
                G2[t] += y2[t] * dk;
                ng2[t] -= dk;
            }
        } else {
            for (int t = 0; t < N; t++) {
                double dk = di_yi * (double)K_col_i[t]
                          + dj_yj * (double)K_col_j[t];
                G[t] += y[t] * dk;
                neg_yG[t] -= dk;
            }
            for (int t = N; t < n; t++) {
                double dk = di_yi * (double)K_col_i[t - N]
                          + dj_yj * (double)K_col_j[t - N];
                G[t] += y[t] * dk;
                neg_yG[t] -= dk;
            }
        }

        unsigned char sti = (alpha[i] <= 0.0) ? 0 : (alpha[i] >= C_i ? 2 : 1);
        unsigned char stj = (alpha[j] <= 0.0) ? 0 : (alpha[j] >= C_j ? 2 : 1);
        status[i] = sti;
        status[j] = stj;
        flags[i] = (sti == 1) ? 3 : ((sti == 0) == (y[i] > 0) ? 1 : 2);
        flags[j] = (stj == 1) ? 3 : ((stj == 0) == (y[j] > 0) ? 1 : 2);
    }

    if (verbose) {
        int n_sv = 0;
        for (int t = 0; t < n; t++)
            if (alpha[t] > 1e-10) n_sv++;
        double elapsed = monotonic_seconds() - t_start;
        long total = cache->hits + cache->misses;
        double hr = total > 0 ? 100.0 * cache->hits / total : 0.0;
        fprintf(stderr,
            "  SMO done: %d iters, %d SVs, gap=%.2e, "
            "cache hit=%.1f%%, %.1fs\n",
            iteration, n_sv, gap, hr, elapsed);
        fflush(stderr);
    }

    /* Compute bias */
    double rho;
    int n_free = 0;
    double sum_free = 0.0;
    for (int t = 0; t < n; t++) {
        if (alpha[t] > 1e-10 && alpha[t] < C_OF(t) - 1e-10) {
            sum_free += y[t] * G[t];
            n_free++;
        }
    }
    if (n_free > 0)
        rho = sum_free / n_free;
    else
        rho = -(m_val + M_val) / 2.0;

    /* Output: signed coefficients */
    for (int t = 0; t < n; t++)
        alpha_out[t] = alpha[t] * y[t];
    *rho_out = -rho;

    cache_destroy(cache);
    free(active_idx);
    free(status);
    free(flags);
    free(neg_yG);

    return iteration;
#undef C_OF
}

/* Python extension module — allows setuptools to compile and install
   this shared library.  The solver is called via ctypes. */

static PyModuleDef _csmo_module = {
    PyModuleDef_HEAD_INIT, "_csmo", NULL, -1, NULL,
};

PyMODINIT_FUNC PyInit__csmo(void) {
    return PyModule_Create(&_csmo_module);
}
