// Component-wise MH diagnostics. State order: U[1:p], V[1:p], tau.
#define R_NO_REMAP
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include <R.h>
#include <Rinternals.h>
#include <R_ext/Random.h>

namespace {
double log_likelihood(const std::vector<double>& eta, const double* y,
                      int family, double sigma2) {
    double result = 0.0;
    for (size_t i = 0; i < eta.size(); ++i) {
        const double q = eta[i];
        if (family == 0) {
            const double residual = y[i] - q;
            result -= residual * residual;
        } else if (family == 1) {
            result += y[i]*q - std::max(q, 0.0) - std::log1p(std::exp(-std::abs(q)));
        } else {
            result += y[i]*q - std::exp(q);
        }
    }
    return family == 0 ? result/(2.0*sigma2) : result;
}

void add_column(std::vector<double>& eta, const double* x, double multiplier) {
    for (size_t i = 0; i < eta.size(); ++i) eta[i] += x[i]*multiplier;
}
}

extern "C" SEXP run_segment(SEXP x_, SEXP y_, SEXP init_, SEXP scale_,
                            SEXP family_, SEXP sigma_, SEXP path_,
                            SEXP start_, SEXP length_) {
    const int start = INTEGER(start_)[0], length = INTEGER(length_)[0];
    const double* x = REAL(x_);
    const double* y = REAL(y_);
    SEXP shape = Rf_getAttrib(x_, R_DimSymbol);
    const int n = INTEGER(shape)[0], p = INTEGER(shape)[1], d = 2*p+1;
    const int family = INTEGER(family_)[0];
    const double sigma2 = REAL(sigma_)[0];
    const double* init = REAL(init_);
    std::vector<double> b(init, init+d), sd(REAL(scale_), REAL(scale_) + d), eta(n), candidate(n);
    std::vector<int> adapt(d, 0);
    std::vector<int> counts(d, 0);
    FILE* file = std::fopen(CHAR(STRING_ELT(path_,0)), "wb");
    if (!file) Rf_error("Cannot create the MH segment");
    double ll = 0.0;
    GetRNGstate();
    bool write_ok = true;
    for (int sweep = start + 1; sweep <= start + length; ++sweep) {
        // Rebuild eta each sweep to bound round-off from column updates.
        std::fill(eta.begin(), eta.end(), 0.0);
        for (int j = 0; j < p; ++j) {
            if (b[p+j] > b[2*p]) add_column(eta, x+j*n, b[j]);
        }
        ll = log_likelihood(eta, y, family, sigma2);
        for (int k = 0; k < d; ++k) {
            const double old = b[k], proposed = old + sd[k]*norm_rand();
            bool changed = false;
            if (k < 2*p) {
                const int j = k < p ? k : k-p;
                const bool included = b[p+j] > b[2*p];
                const double delta = k < p
                    ? (included ? proposed-old : 0.0)
                    : b[j]*(static_cast<int>(proposed > b[2*p])-static_cast<int>(included));
                if (delta != 0.0) {
                    candidate = eta;
                    add_column(candidate, x+j*n, delta);
                    changed = true;
                }
            } else {
                for (int j = 0; j < p; ++j) {
                    const int delta = static_cast<int>(b[p+j] > proposed)
                                    - static_cast<int>(b[p+j] > old);
                    if (delta == 0) continue;
                    if (!changed) candidate = eta;
                    changed = true;
                    add_column(candidate, x+j*n, b[j]*delta);
                }
            }
            const double next_ll = changed ? log_likelihood(candidate, y, family, sigma2) : ll;
            const double delta_logpost = next_ll - ll - 0.5*(proposed-old)*(proposed+old);
            if (std::isfinite(next_ll) && std::log(unif_rand()) < delta_logpost) {
                b[k] = proposed;
                ++adapt[k];
                ++counts[k];
                if (changed) {
                    candidate.swap(eta);
                    ll = next_ll;
                }
            }
        }
        if (std::fwrite(b.data(), sizeof(double), d, file) != static_cast<size_t>(d)) {
            write_ok = false;
            break;
        }
        if (sweep <= 10000 && sweep % 100 == 0) {
            const double weight = 0.5/std::sqrt(sweep/100.0);
            for (int j = 0; j < d; ++j) {
                sd[j] = std::min(2.0, std::max(1e-4, sd[j]*std::exp(weight*(adapt[j]/100.0-0.44))));
                adapt[j] = 0;
            }
        }
    }
    PutRNGstate();
    if (std::fclose(file) != 0 || !write_ok) Rf_error("Incomplete MH chain output");
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 3));
    SEXP state = PROTECT(Rf_allocVector(REALSXP, d));
    SEXP scales = PROTECT(Rf_allocVector(REALSXP, d));
    SEXP accepted = PROTECT(Rf_allocVector(INTSXP, d));
    std::copy(b.begin(), b.end(), REAL(state));
    std::copy(sd.begin(), sd.end(), REAL(scales));
    std::copy(counts.begin(), counts.end(), INTEGER(accepted));
    SET_VECTOR_ELT(result, 0, state);
    SET_VECTOR_ELT(result, 1, scales);
    SET_VECTOR_ELT(result, 2, accepted);
    UNPROTECT(4);
    return result;
}
