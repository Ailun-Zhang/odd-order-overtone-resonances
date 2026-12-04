/* Leaver fractions, M=1, exp(-i omega t), spin weight s=-2.
   Real arguments at the ABI permit Python to use portable ctypes calls. */
#include <complex.h>
#include <math.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

#ifdef QUAD
#include <quadmath.h>
typedef __complex128 number;
#define SQRT_COMPLEX csqrtq
#define REAL_PART crealq
#define IMAG_PART cimagq
#elif defined(WIDE)
typedef long double complex number;
#define SQRT_COMPLEX csqrtl
#define REAL_PART creall
#define IMAG_PART cimagl
#else
typedef double complex number;
#define SQRT_COMPLEX csqrt
#define REAL_PART creal
#define IMAG_PART cimag
#endif
static const int spin = -2;

/* Coefficients of x(1-x)^2 f'' + (d0+d1*x+d2*x^2) f'
   + (e0+e1*x) f=0, x=(r-r_plus)/(r-r_minus). */
API void radial(double wr, double wi, double ar, double ai,
                double chi, double eps, int m, int inversion, int depth,
                double *out) {
    number omega=wr+I*wi, A=ar+I*ai;
    double rp=1.+eps;
    number sigma=((omega-.5*m)+.5*m*(1.-chi))/eps+omega;
    number lambda=A+chi*omega*(chi*omega-2.*m);
    number d0=1.-spin-2.*I*sigma;
    number d1=-4.+4.*I*(sigma+rp*omega);
    number d2=3.+spin-2.*I*sigma-4.*I*omega;
    number e0=-1.-spin+2.*I*(sigma+omega*rp)+8.*sigma*omega*rp-lambda;
    number e1=(1.+spin-2.*I*sigma)*(1.-4.*I*omega);

    /* Nollert asymptotic minimal ratio a_(j+1)/a_j through j^-1. */
    number u=-SQRT_COMPLEX(-4.*I*omega*eps);
    number v=spin-.75-2.*I*omega*rp;
    number ratio=1.+u/sqrt((double)depth)+v/depth;
    number left=0.;
    for (int j=depth;j>inversion;--j) {
        number alpha=(j+1.)*(j+d0);
        number beta=-2.*j*(j-1.)+d1*j+e0;
        number gamma=(j-1.)*(j-2.+d2)+e1;
        ratio=-gamma/(beta+alpha*ratio);
    }
    /* left=a_(j-1)/a_j, accumulated forward from gamma_0 a_-1=0. */
    for (int j=0;j<inversion;++j) {
        number alpha=(j+1.)*(j+d0);
        number beta=-2.*j*(j-1.)+d1*j+e0;
        number gamma=(j-1.)*(j-2.+d2)+e1;
        left=-alpha/(beta+gamma*left);
    }
    int j=inversion;
    number val=(j+1.)*(j+d0)*ratio-2.*j*(j-1.)+d1*j+e0
               +((j-1.)*(j-2.+d2)+e1)*left;
    out[0]=REAL_PART(val);
    out[1]=IMAG_PART(val);
}

/* Expand the regular spheroidal function as
   exp(c*x)(1+x)^p(1-x)^q sum_j a_j (1+x)^j. */
API void angular_cf(double cr,double ci,double ar,double ai,int m,
                    int inversion,int depth,double *out) {
    number c=cr+I*ci, A=ar+I*ai;
    double p=.5*fabs(m-spin), q=.5*fabs(m+spin), h=p+q;
    number b0=A+spin*(spin+1.)-h*(h+1.)+c*c+2.*c*(2.*p+1.+spin);
    number ratio=0.,left=0.;
    for (int j=depth;j>inversion;--j) {
        double alpha=2.*(j+1.)*(j+2.*p+1.);
        number beta=b0+j*(4.*c-j-2.*h-1.);
        number gamma=-2.*c*(j+h+spin);
        ratio=-gamma/(beta+alpha*ratio);
    }
    for (int j=0;j<inversion;++j) {
        double alpha=2.*(j+1.)*(j+2.*p+1.);
        number beta=b0+j*(4.*c-j-2.*h-1.);
        number gamma=-2.*c*(j+h+spin);
        left=-alpha/(beta+gamma*left);
    }
    int j=inversion;
    number val=b0+j*(4.*c-j-2.*h-1.)+2.*(j+1.)*(j+2.*p+1.)*ratio
               -2.*c*(j+h+spin)*left;
    out[0]=REAL_PART(val);
    out[1]=IMAG_PART(val);
}
