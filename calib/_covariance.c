#include <stddef.h>

/* Match axis-1 mean and centered.T @ centered in input order.
   Compile with -ffp-contract=off so products round before addition. */
void covariance18(const double (*points)[3], const ptrdiff_t (*ids)[18],
                  size_t count, double (*out)[3][3])
{
    for (size_t i = 0; i < count; ++i) {
        double near[18][3], mean[3] = {0};
        for (int k = 0; k < 18; ++k) {
            const double *p = points[ids[i][k]];
            for (int j = 0; j < 3; ++j) {
                near[k][j] = p[j];
                mean[j] += p[j];
            }
        }
        for (int j = 0; j < 3; ++j)
            mean[j] /= 18.0;

        double xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
        for (int k = 0; k < 18; ++k) {
            double x = near[k][0] - mean[0];
            double y = near[k][1] - mean[1];
            double z = near[k][2] - mean[2];
            xx += x*x;
            xy += x*y;
            xz += x*z;
            yy += y*y;
            yz += y*z;
            zz += z*z;
        }
        out[i][0][0] = xx / 18.0;
        out[i][1][1] = yy / 18.0;
        out[i][2][2] = zz / 18.0;
        out[i][0][1] = out[i][1][0] = xy / 18.0;
        out[i][0][2] = out[i][2][0] = xz / 18.0;
        out[i][1][2] = out[i][2][1] = yz / 18.0;
    }
}
