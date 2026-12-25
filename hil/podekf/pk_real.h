/* Floating-point type of the C port of the POD-EKF: double by default, float with -DPK_FLOAT (then also compile
   the generated model with -Dcasadi_real=float). */
#ifndef PK_REAL_H
#define PK_REAL_H
#ifdef PK_FLOAT
typedef float pk_real;
#else
typedef double pk_real;
#endif
#endif
