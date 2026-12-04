/* Cancellation-resistant scalar Leaver fraction, M=1, e^(-i omega t+i m phi).
 * The polynomial coefficients specialize the general-spin r2 fractions.c;
 * this implementation propagates the small deviation of the ratio from 1.
 */
#include <complex.h>
#include <math.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

typedef long double complex cwide;

EXPORT void scalar_radial(double eps_in, int m, int n, double yr, double yi,
        double ar, double ai, int depth, double out[2]) {
    long double eps = eps_in;
    long double rp = 1.L + eps;
    long double a = sqrtl((1.L - eps)*(1.L + eps));
    cwide y = (long double)yr + I * (long double)yi;
    cwide w = .5L*m + eps*y;
    cwide sig = y + .5L*m*eps/(1.L+a) + w;
    cwide lambda = (long double)ar + I*(long double)ai + a*w*(a*w-2.L*m);
    cwide d0 = 1.L - 2.L*I*sig;
    cwide d1 = -4.L + 4.L*I*(sig+rp*w);
    cwide d2 = 3.L - 2.L*I*sig - 4.L*I*w;
    cwide e0 = -1.L + 2.L*I*(sig+w*rp) + 8.L*sig*w*rp - lambda;
    cwide e1 = (1.L-2.L*I*sig)*(1.L-4.L*I*w);
    cwide sum0 = d0 + e0 + 2.L - d2 + e1;
    cwide sum1 = 4.L*I*eps*w;
    cwide ab0 = e0 + d0, ab1 = d0 + d1 + 3.L;
    cwide v = -csqrtl(-4.L*I*w*eps/depth) + (-.75L-2.L*I*w*rp)/depth;
    /* alpha+beta is O(j^2); alpha+beta+gamma is O(eps*j+1). */
    for (int k=depth; k>n; --k) {
        long double j=k;
        cwide av = (j+1.L)*(j+d0)*v;
        v = -(sum0+j*sum1+av)/(ab0+j*(ab1-j)+av);
    }
    cwide left = 0.L;
    for (int k=0; k<n; ++k) {
        long double j=k;
        cwide b = -2.L*j*(j-1.L)+d1*j+e0;
        cwide g = (j-1.L)*(j-2.L+d2)+e1;
        left = -(j+1.L)*(j+d0)/(b+g*left);
    }
    long double j=n;
    cwide val = ab0+j*(ab1-j) + (j+1.L)*(j+d0)*v +
                ((j-1.L)*(j-2.L+d2)+e1)*left;
    out[0]=(double)creall(val);
    out[1]=(double)cimagl(val);
}

