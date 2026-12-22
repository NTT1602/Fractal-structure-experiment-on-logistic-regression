#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline uint64_t rnd(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline double unif(uint64_t *s) { return (double)(rnd(s) >> 11) * (1.0 / 9007199254740992.0); }
static inline double dot(int d, const double *x, const double *y) { double r = 0; for (int k = 0; k < d; k++) r += x[k] * y[k]; return r; }

static inline double step(int d, const double *z, double a, double eta, double *w, double *u, double *s_out) {
    double p = 1.0 / (1.0 + exp(dot(d, w, z))), s = p * (1 - p), zu = dot(d, z, u);
    for (int k = 0; k < d; k++) { u[k] = a * u[k] - eta * s * zu * z[k]; w[k] = a * w[k] + eta * p * z[k]; }
    double r = sqrt(dot(d, u, u));
    for (int k = 0; k < d; k++) u[k] /= r;
    *s_out = s;
    return log(r);
}

void sim(int n, int d, const double *Z, double eta, double lam, const double *w0, const double *v1,
         int chains, int64_t burn, int64_t T, int64_t L, uint64_t seed, int nsnap,
         double *blockY, double *ldet, double *lop, double *Yidx, double *cnt, double *phi, double *phimax, double *wsnap)
{
    double a = 1 - eta * lam, loga = log(a), s;
    double *zz = malloc(sizeof(double) * n), *w = malloc(sizeof(double) * d), *u = malloc(sizeof(double) * d);
    for (int i = 0; i < n; i++) zz[i] = dot(d, Z + (int64_t)i * d, Z + (int64_t)i * d);
    int64_t nb = T / L, every = T / nsnap;
    for (int c = 0; c < chains; c++) {
        uint64_t st = seed + 7919ULL * (uint64_t)(c + 1);
        memcpy(w, w0, sizeof(double) * d);
        for (int k = 0; k < d; k++) u[k] = unif(&st) - 0.5;
        double r = sqrt(dot(d, u, u)); for (int k = 0; k < d; k++) u[k] /= r;
        for (int64_t t = -burn; t < T; t++) {
            int i = (int)(rnd(&st) % (uint64_t)n);
            if (t >= 0 && t % every == 0 && t / every < nsnap) memcpy(wsnap + ((int64_t)c * nsnap + t / every) * d, w, sizeof(double) * d);
            double Y = loga - step(d, Z + (int64_t)i * d, a, eta, w, u, &s);
            if (t < 0) continue;
            blockY[(int64_t)c * nb + t / L] += Y; Yidx[i] += Y; cnt[i] += 1;
            double other = fabs(a - eta * s * zz[i]);
            ldet[c] += log(other / a); lop[c] += log(other > a ? other : a);
            double uv = dot(d, u, v1), f = 1 - uv * uv;
            phi[c] += f; if (f > phimax[c]) phimax[c] = f;
        }
    }
    free(zz); free(w); free(u);
}

void escape(int n, int d, const double *Z, double eta, double lam, const double *w0, const double *v1, const double *v2,
            int64_t burn, int reps, uint64_t seed, double *out)
{
    double a = 1 - eta * lam, s, *w = malloc(sizeof(double) * d), *u = malloc(sizeof(double) * d);
    uint64_t st = seed * 7919ULL + 17;
    memcpy(w, w0, sizeof(double) * d); memcpy(u, v2, sizeof(double) * d);
    for (int64_t t = 0; t < burn; t++) step(d, Z + (int64_t)(rnd(&st) % (uint64_t)n) * d, a, eta, w, u, &s);
    for (int r = 0; r < reps; r++) {
        memcpy(u, v2, sizeof(double) * d); int64_t t = 0;
        do { step(d, Z + (int64_t)(rnd(&st) % (uint64_t)n) * d, a, eta, w, u, &s); t++; } while (dot(d, u, v1) * dot(d, u, v1) < 0.5);
        out[r] = (double)t;
    }
    free(w); free(u);
}
