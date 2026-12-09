function [Y] = taizsysimpson_k(A1,B1,eps,S,m1,m2,VR,VL,m,J,V_L,h_bar,K_B,T,E_f,b,varargin)
%TAIZSYSIMPSON_K Adaptive Simpson integration in k-space.
% Compared with the original routine, endpoint integrand values are reused
% across recursive calls so expensive wave-function solves are not repeated.

if numel(varargin) >= 3
    fA = varargin{1};
    fM = varargin{2};
    fB = varargin{3};
else
    fA = density_integrand_k(A1,m1,m2,VR,VL,m,J,V_L,h_bar,K_B,T,E_f,b);
    fM = density_integrand_k((A1+B1)/2,m1,m2,VR,VL,m,J,V_L,h_bar,K_B,T,E_f,b);
    fB = density_integrand_k(B1,m1,m2,VR,VL,m,J,V_L,h_bar,K_B,T,E_f,b);
end
Y = adaptive_simpson_k(A1,B1,eps,S,fA,fM,fB,m1,m2,VR,VL,m,J,V_L,h_bar,K_B,T,E_f,b);
end

function Y = adaptive_simpson_k(A1,B1,eps,S,fA,fM,fB,m1,m2,VR,VL,m,J,V_L,h_bar,K_B,T,E_f,b)
h = (B1-A1)/2;
kLM = A1 + h/2;
kRM = A1 + 3*h/2;

fLM = density_integrand_k(kLM,m1,m2,VR,VL,m,J,V_L,h_bar,K_B,T,E_f,b);
fRM = density_integrand_k(kRM,m1,m2,VR,VL,m,J,V_L,h_bar,K_B,T,E_f,b);

S1 = (fA + 4*fLM + fM)/6*h;
S2 = (fM + 4*fRM + fB)/6*h;

temp = abs(S-S1-S2);
if (max(temp)/15 < eps) || (eps < 1e-8)
    Y = S1 + S2 + temp/15;
else
    Y = adaptive_simpson_k(A1,A1+h,eps/2,S1,fA,fLM,fM,m1,m2,VR,VL,m,J,V_L,h_bar,K_B,T,E_f,b) + ...
        adaptive_simpson_k(A1+h,B1,eps/2,S2,fM,fRM,fB,m1,m2,VR,VL,m,J,V_L,h_bar,K_B,T,E_f,b);
end
end

function value = density_integrand_k(k,m1,m2,VR,VL,m,J,V_L,h_bar,K_B,T,E_f,b)
if k > 0
    E = k*k*h_bar*h_bar/2/m1;
    gxm_psi = sequation(m1,m2,E,VR,VL,m,J,V_L,h_bar,b);
    value = log(1+exp((E_f-E)/K_B/T))*(abs(gxm_psi).^2);
elseif k == 0
    value = zeros(J+1,1);
else
    E = k*k*h_bar*h_bar/2/m1;
    gxm_psi_inv = sequationrl(m1,m2,E+VR(end),VR,VL,m,J,V_L,h_bar,b);
    value = log(1+exp((E_f-E+V_L-VR(end))/K_B/T))*(abs(gxm_psi_inv).^2);
end
end
