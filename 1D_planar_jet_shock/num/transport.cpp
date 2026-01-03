#include "omp.h"
#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <cmath>
#include <sys/time.h>
using namespace std;

constexpr double pi = 3.1415926;
constexpr double yr = 31536000.0;
constexpr double Msun = 1.98847e33;
constexpr double me = 9.1e-28;
constexpr double mp = 1.673e-24;
constexpr double mH = 1.674e-24;
constexpr double c = 3.0e10;
constexpr double e = 4.8e-10;
constexpr double eV = 1.602e-12; // erg
constexpr double keV = 1.602e-9;
constexpr double MeV = 1.602e-6;
constexpr double GeV = 1.602e-3;
constexpr double TeV = 1.602;
constexpr double PeV = 1.602e3;
constexpr double mec2 = 0.511*MeV;
constexpr double mpc2 = 938.27*MeV;
constexpr double mpi0c2 = 135*MeV;
constexpr double Eth = 1.22*GeV; // threshold enrgy of pion production via pp interaction (GeV)
constexpr double alpha = 1.0/137.0;
constexpr double r0 = e*e/mec2;
constexpr double a = 7.56e-15;
constexpr double kB = 1.38e-16;
constexpr double sigmaT = 6.65e-25;
constexpr double mb = 1e-27; // millibarn
constexpr double pc = 3.08e18;
constexpr double h = 6.626e-27;
constexpr double hbar = h/2.0/pi;
constexpr int ni1 = 5001; // upstream
constexpr int ni2 = 6101; // downstream
constexpr int nj = 7001;
constexpr int nj0 = 17001;

double Interpol(double* x_dat, double* y_dat, int num_dat, double xx);
void TDMA(double* AA, double* BA, double* CA, double* DA, double* X, int nA);

int main(){

    struct timeval start, end;
    gettimeofday(&start, NULL);
    cout << "wait..." <<endl;

    // Cygnus OB2 Cocoon

    double vw = 0.26*c; // cm s^-1
    double Mdot = 1.0e-5*Msun/yr; // Msun/yr
    double Tage = 0.2e6; // yr
    double nISM = 1.0; // cm^-3
    double ngas = 0.0; // cm^-3
    double etaB = 0.01;
    double xi = 0.1;
    double Lc = 1.0*pc; // coherence scale, pc
    double Lw;
    double Rjet = 3.0*pc; // jet radius
    double zs = 25.0*pc; // position of the termination shock
    double zb = 100.0*pc; // position of the forward shock
    
    cout << "zs = " << zs/pc << "\t" << "zb = " << zb/pc << endl;

    int i, j, k, l;

    // create meshgrid (z, E)

    double z1[ni1], s1[ni1]; // upstream, s1 = ln(1-z1/zs)
    double ds1 = -5.0/(ni1-1);
    for(i=0; i<ni1; ++i){
        s1[i] = -i*5.0/(ni1-1); // (0, -5)
        z1[i] = (1.0-exp(s1[i]))*zs; // (0, zs)
    }

    double z2[ni2], s2[ni2]; // downstream, s2 = ln(-1+z2/zs)
    double ds2 = 6.1/(ni2-1);
    int iRb = 6100;
    for(i=0; i<ni2; ++i){
        s2[i] = i*6.1/(ni2-1)-5.0; // (-5, 1.1)
        z2[i] = (1.0+exp(s2[i]))*zs; // (zs, zb)
    }

    double Ep[nj], tp[nj], Ep0[nj0]; // tp = ln(Ep)
    double dtp = 7.0/(nj-1)*log(10.0);
    for(j=0; j<nj; ++j){
        Ep[j] = pow(10, j*7.0/(nj-1)+1.0) * GeV; // kinetic energy, 10 GeV - 100 PeV 
        tp[j] = log(Ep[j]);
    }
    
    for(j=0; j<nj0; ++j){
        Ep0[j] = pow(10, j*17.0/(nj0-1)-9.0) * GeV; // kinetic energy, 1 eV - 100 PeV 
    }

    // advection, diffusion and energy losses
    
    // advection

    double R = 4.0, Reff; // compression ratio
    double eta1 = 0.0, eta2 = 0.0;
    double u1 = vw, u2 = u1/R; // flow velocity immediately upstream and downstream
    double vA1 = vw*sqrt(etaB), vA2 = vw*sqrt(etaB) * (sqrt(11.0)/2.0); // Alfven speed immediately upstream and downstream
    double ueff1 = u1 + eta1*vA1; // effective velocity immediately upstream 
    double ueff2 = u2 + eta2*vA2; // effective velocity immediately downstream 
    Reff = ueff1/ueff2; // effective compression ratio

    double uu[ni1], ud[ni2]; // advection velocity upstream and downstream
    for(i=0; i<ni1; ++i){
        uu[i] = ueff1;
    }
    for(i=0; i<ni2; ++i){
        ud[i] = ueff2;
    }

    // spatial diffusion

    double delta = 1.0/2.0;
    double Ds1[nj], Ds2[nj]; // spatial diffusion coefficient immediately upstream and downstream the TS
    for(j=0; j<nj; ++j){
        Ds1[j] = 2.6e24 * pow(Lc/(1.0*pc), 1.0/2.0) * pow(etaB/0.1, -1.0/4.0) * pow(vw/(0.26*c), -1.0/4.0) \
                * pow(Rjet/(3.0*pc), 1.0/2.0) * pow(Mdot/(1.0e-5*Msun/yr), -1.0/4.0) * pow(Ep[j]/GeV, 1.0/3.0); // Kraichnan turbulence
        Ds2[j] = Ds1[j] * pow(11.0, -delta/2.0);
    }

    cout << "Dzz: " << Ds1[0] << "," << Ds2[0] << endl;

    double Dzz1[ni1][nj], Dzz2[ni2][nj];
    for(i=0; i<ni1; ++i){
        for(j=0; j<nj; ++j){
            Dzz1[i][j] = Ds1[j];
        }
    }
    for(i=0; i<ni2; ++i){
        for(j=0; j<nj; ++j){
            Dzz2[i][j] = Ds2[j];
        }
    }

    // energy loss

    double Kpi = 0.13; 
    double L[nj], b[nj], bp[nj];
    for(j=0; j<nj; ++j){
        L[j] = log(Ep[j]/1e3/GeV);
        b[j] = -5.1e-15 * Kpi * ngas *(Ep[j]/GeV) * (1.0+5.5e-2*L[j]+7.3e-3*pow(L[j], 2.0)) * GeV; // erg s^-1
        bp[j] = -5.1e-15 * Kpi * ngas * (1.0+5.5e-2*L[j]+7.3e-3*pow(L[j], 2.0)); // s^-1
    }

    // ansatz on the solution n0(E)

    double n0[nj], n1[ni1][nj], n2[ni2][nj]; // unit: cm^-3 erg^-1
    for(j=0; j<nj; ++j){
        n0[j] = pow(Ep[j], -2.0);
        // n0[j] = pow(Ep[j], -2.0) * exp(-Ep[j]/PeV);
    }

    for(k=0; k<10; ++k){ // number of iterations

        // 1. solution to the transport equation upstream

        for(i=0; i<ni1; ++i){
            for(j=0; j<nj; ++j){
                n1[i][j] = 1e-100;
            }
        }

        for(j=0; j<nj; ++j){
            n1[ni1-1][j] = n0[j];
        }

        double alphaz1[ni1], alphazp1[ni1], betaz1[ni1][nj], betazp1[ni1][nj];
        double c11[ni1][nj], c12[ni1][nj], c13[ni1][nj], c14[ni1][nj];

        for(i=0; i<ni1; ++i){
            alphaz1[i] = uu[i];
            alphazp1[i] = 0.0;
            for(j=0; j<nj; ++j){
                betaz1[i][j] = Dzz1[i][j];
                betazp1[i][j] = 0.0;
            }
        }

        for(i=0; i<ni1; ++i){
            for(j=0; j<nj; ++j){
                c11[i][j] = -betaz1[i][j]*exp(-2.0*s1[i])/pow(zs, 2.0);
                c12[i][j] = betaz1[i][j]*exp(-2.0*s1[i])/pow(zs, 2.0) - (alphaz1[i]-betazp1[i][j])*exp(-s1[i])/zs;
                c13[i][j] = 2.0/3.0*alphazp1[i] + bp[j];
                c14[i][j] = - 1.0/3.0*alphazp1[i] + b[j]/exp(tp[j]);
            }
        }

        // 1. construction of tridiagonal matrix

        int nA1 = ni1-2;
        double aA1[ni1-2], bA1[ni1-2], cA1[ni1-2], dA1[ni1-2], X1[ni1-2];
        for(j=nj-2; j>0; j--){
            
            // the first row of the matrix

            aA1[0] = 0.0;
            bA1[0] = -2.0*c11[1][j-1] + pow(ds1, 2.0)*c13[1][j-1] - pow(ds1, 2.0)/dtp*c14[1][j-1] \
                    + (c11[1][j-1]-ds1/2.0*c12[1][j-1])/(1.0-ds1*zs*uu[0]/Dzz1[0][j-1]);
            cA1[0] = c11[1][j-1] + ds1/2.0*c12[1][j-1];
            dA1[0] = - pow(ds1, 2.0)/dtp*c14[1][j-1]*n1[1][j];

            // the last row of the matrix

            aA1[ni1-3] = c11[ni1-2][j-1] - ds1/2.0*c12[ni1-2][j-1];
            bA1[ni1-3] = -2.0*c11[ni1-2][j-1] + pow(ds1, 2.0)*c13[ni1-2][j-1] - pow(ds1, 2.0)/dtp*c14[ni1-2][j-1];
            cA1[ni1-3] = 0.0; 
            dA1[ni1-3] = - pow(ds1, 2.0)/dtp*c14[ni1-2][j-1]*n1[ni1-2][j] - (c11[ni1-2][j-1]+ds1/2.0*c12[ni1-2][j-1])*n1[ni1-1][j-1];

            // the rest of the matrix

            for(i=1; i<ni1-3; ++i){
                aA1[i] = c11[i+1][j-1] - ds1/2.0*c12[i+1][j-1]; 
                bA1[i] = -2.0*c11[i+1][j-1] + pow(ds1, 2.0)*c13[i+1][j-1] - pow(ds1, 2.0)/dtp*c14[i+1][j-1];
                cA1[i] = c11[i+1][j-1] + ds1/2.0*c12[i+1][j-1];
                dA1[i] = - pow(ds1, 2.0)/dtp*c14[i+1][j-1]*n1[i+1][j];
            }

            TDMA(aA1, bA1, cA1, dA1, X1, nA1);

            for(i=1; i<ni1-1; ++i){
                n1[i][j-1] = X1[i-1];
            }

            n1[0][j-1] = 1.0/(1.0-ds1*zs*uu[0]/Dzz1[0][j-1]) * n1[1][j-1];

        }

        // 2. solution to the transport equation downstream

        for(i=0; i<ni2; ++i){
            for(j=0; j<nj; ++j){
                n2[i][j] = 1e-100;
            }
        }

        for(j=0; j<nj; ++j){
            n2[0][j] = n0[j];
        }

        double alphaz2[ni2], alphazp2[ni2], betaz2[ni2][nj], betazp2[ni2][nj];
        double c21[ni2][nj], c22[ni2][nj], c23[ni2][nj], c24[ni2][nj];

        for(i=0; i<ni2; ++i){
            alphaz2[i] = ud[i];
            alphazp2[i] = 0.0;
            for(j=0; j<nj; ++j){
                betaz2[i][j] = Dzz2[i][j];
                betazp2[i][j] = 0.0;
            }
        }

        for(i=0; i<ni2; ++i){
            for(j=0; j<nj; ++j){
                c21[i][j] = -betaz2[i][j]*exp(-2.0*s2[i])/pow(zs, 2.0);
                c22[i][j] = betaz2[i][j]*exp(-2.0*s2[i])/pow(zs, 2.0) + (alphaz2[i]-betazp2[i][j])*exp(-s2[i])/zs;
                c23[i][j] = 2.0/3.0*alphazp2[i] + bp[j];
                c24[i][j] = - 1.0/3.0*alphazp2[i] + b[j]/exp(tp[j]);
            }
        }

        // 2. construction of tridiagonal matrix

        int nA2 = iRb-2;
        double aA2[iRb-2], bA2[iRb-2], cA2[iRb-2], dA2[iRb-2], X2[iRb-2];
        for(j=nj-2; j>0; j--){
            
            // the first row of the matrix

            aA2[0] = 0.0;
            bA2[0] = -2.0*c21[1][j-1] + pow(ds2, 2.0)*c23[1][j-1] - pow(ds2, 2.0)/dtp*c24[1][j-1];
            cA2[0] = c21[1][j-1] + ds2/2.0*c22[1][j-1];
            dA2[0] = - pow(ds2, 2.0)/dtp*c24[1][j-1]*n2[1][j] - (c21[1][j-1] - ds2/2.0*c22[1][j-1])*n2[0][j-1];

            // the last row of the matrix

            aA2[iRb-3] = c21[iRb-2][j-1] - ds2/2.0*c22[iRb-2][j-1];
            bA2[iRb-3] = -2.0*c21[iRb-2][j-1] + pow(ds2, 2.0)*c23[iRb-2][j-1] - pow(ds2, 2.0)/dtp*c24[iRb-2][j-1];
            cA2[iRb-3] = 0.0;
            dA2[iRb-3] = - pow(ds2, 2.0)/dtp*c24[iRb-2][j-1]*n2[iRb-2][j];

            // the rest of the matrix

            for(i=1; i<iRb-3; ++i){
                aA2[i] = c21[i+1][j-1] - ds2/2.0*c22[i+1][j-1]; 
                bA2[i] = -2.0*c21[i+1][j-1] + pow(ds2, 2.0)*c23[i+1][j-1] - pow(ds2, 2.0)/dtp*c24[i+1][j-1];
                cA2[i] = c21[i+1][j-1] + ds2/2.0*c22[i+1][j-1];
                dA2[i] = - pow(ds2, 2.0)/dtp*c24[i+1][j-1]*n2[i+1][j];
            }

            TDMA(aA2, bA2, cA2, dA2, X2, nA2);

            for(i=1; i<iRb-1; ++i){
                n2[i][j-1] = X2[i-1];
            }

        }

        // update solution of n0(E)
        
        double Dc1[nj], Dc2[nj];
        for(j=0; j<nj; ++j){
            Dc1[j] = Dzz1[ni1-1][j] * (n1[ni1-1][j]-n1[ni1-2][j])/(z1[ni1-1]-z1[ni1-2]) / uu[ni1-1] / n0[j];
            Dc2[j] = Dzz2[0][j] * (n2[1][j]-n2[0][j])/(z2[1]-z2[0]) / ud[0] / n0[j];
        }

        double Int[nj] = {0.0};
        #pragma omp parallel for private(i) shared(Reff, Ep, Dc1, Dc2, Int) num_threads(30)
        for(j=0; j<nj; ++j){
            for(i=0; i<j; ++i){
                Int[j] += (-3.0/(1.0-Reff)*Dc2[i] + 3.0*Reff/(1.0-Reff)*(Dc1[i]-1.0)) / Ep[i] * (Ep[i+1]-Ep[i]);
            }
        }

        for(j=0; j<nj; ++j){
            n0[j] = pow(Ep[j], -(Reff+2.0)/(Reff-1.0)) * exp(Int[j]);
        }

    }

    // calculate the normalization, P_particle = xi * P_ram

    double Ppar = 0.0; // nonthermal pressure
    double Pram = Mdot * vw / (pi*pow(Rjet, 2.0)); // ram pressure
    double p[nj0], v[nj0], f0[nj0]; // momentum and velocity of particle, particle distribution in momentum space
    for(j=nj0-1; j>=0; j--){
        p[j] = sqrt((pow(Ep0[j], 2.0) + 2.0*mpc2*Ep0[j]) / pow(c, 2.0));
        v[j] = p[j]*c / sqrt(pow(mp*c, 2.0) + pow(p[j], 2.0));
        if(j>=10000){
            f0[j] = n0[j-10000] / (4.0*pi*pow(p[j], 2.0)) * c*sqrt(pow(Ep0[j], 2.0)+2.0*mpc2*Ep0[j])/(Ep0[j]+mpc2);
            // f0[j] = n0[j-10000] / (4.0*pi*pow(p[j], 2.0)) * c;
        }
        else{
            f0[j] = f0[10000]*pow(p[10000]/p[j], 4.0);
        }
    }

    for(j=0; j<nj0-1; ++j){ // integrte from 1 eV
        Ppar += 1.0/3.0 * 4.0*pi*pow(p[j], 2.0) *  f0[j] * p[j] * v[j] * (p[j+1]-p[j]);
    }

    double norm = xi * Pram / Ppar;

    // update n0, n1 and n2

    for(j=0; j<nj; ++j){
        n0[j] = norm * n0[j];
        for(i=0; i<ni1; ++i){
            n1[i][j] = norm * n1[i][j];
        }
        for(i=0; i<ni2; ++i){
            n2[i][j] = norm * n2[i][j];
        }
    }

    // output to files

    ofstream fout;

    fout.open("z1.csv");
    for(i=0; i<ni1; ++i)
        fout << z1[i]/pc << endl;
    fout.close();

    fout.open("z2.csv");
    for(i=0; i<ni2; ++i)
        fout << z2[i]/pc << endl;
    fout.close();
    
    fout.open("Ep.csv");
    for(j=0; j<nj; ++j)
        fout << Ep[j]/GeV << endl;
    fout.close();

    fout.open("n0.csv");
    for(j=0; j<nj; ++j)
        fout << n0[j] << endl;
    fout.close();

    fout.open("n1.csv");
    for(i=0; i<ni1; ++i){
        for(j=0; j<nj; ++j){
            fout << n1[i][j];
            if(j<nj-1) fout << ",";
            else fout << endl;
        }
    }
    fout.close();

    fout.open("n2.csv");
    for(i=0; i<ni2; ++i){
        for(j=0; j<nj; ++j){
            fout << n2[i][j];
            if(j<nj-1) fout << ",";
            else fout << endl;
        }
    }
    fout.close();

    gettimeofday(&end, NULL);
    cout << setiosflags(ios::fixed) << "running time: " << ((end.tv_sec - start.tv_sec) + (double)(end.tv_usec - start.tv_usec)/1000000.0)/60.0 << " mins" << endl << resetiosflags(ios::fixed);
    cout << "done!" << endl;

}

////////////////////////////FUNCTION////////////////////////////

double Interpol(double* x_dat, double* y_dat, int num_dat, double xx){
    double yy;
    int num = 0;
    for(int i=0; i<num_dat; ++i){
        if(xx > x_dat[i])
            num += 1;
    }
    
    if(num == 0)
        yy = (y_dat[1]-y_dat[0])/(x_dat[1]-x_dat[0])*(xx-x_dat[0]) + y_dat[0];
    if(num > 0 && num < num_dat)
        yy = (y_dat[num]-y_dat[num-1])/(x_dat[num]-x_dat[num-1])*(xx-x_dat[num-1]) + y_dat[num-1];
    if(num == num_dat)
        yy = (y_dat[num_dat-1]-y_dat[num_dat-2])/(x_dat[num_dat-1]-x_dat[num_dat-2])*(xx-x_dat[num_dat-1]) + y_dat[num_dat-1];
    
    return(yy);
}

void TDMA(double* AA, double* BA, double* CA, double* DA, double* X, int nA){
    double EA[nA], FA[nA], YA[nA];
    FA[0] = BA[0];
    for(int i=1; i<nA; ++i){
        EA[i] = AA[i]/FA[i-1];
        FA[i] = BA[i] - EA[i]*CA[i-1];
    }
    
    YA[0] = DA[0];
    for(int i=1; i<nA; ++i)
        YA[i] = DA[i] - EA[i]*YA[i-1];

    X[nA-1] = YA[nA-1]/FA[nA-1];
    for(int i=nA-2; i>=0; i--)
        X[i] = (YA[i]-CA[i]*X[i+1])/FA[i];
}