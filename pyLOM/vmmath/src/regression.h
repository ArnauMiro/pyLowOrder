/*
	Regression operations
*/
// Float version
int sleast_squares(float *out, float *A, float *b, const int m, const int n);
int sridge_regression(float *out, float *A, float *b, float lam, const int m, const int n);
// Double version
int dleast_squares(double *out, double *A, double *b, const int m, const int n);
int dridge_regression(double *out, double *A, double *b, double lam, const int m, const int n);