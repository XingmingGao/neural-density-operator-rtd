function [T_k]= sequation2(m1,m2,E,VR,VL,m,J,V_L,h_bar,b)
%SEQUATION2 Fast transfer-matrix transmission calculation.
% This keeps the original formula but avoids per-energy cell allocation,
% temporary 2-by-2 matrices, and generic matrix division.

unused_vl = V_L; %#ok<NASGU>

m = m(:);
b = b(:);
VR = VR(:);
VL = VL(:);
k0 = sqrt(2*m1*E)/h_bar;
kN = sqrt(2*m2*(E-VR(end)))/h_bar;
k = sqrt(2*m(1:J).*(E-(VL(2:J+1)+VR(1:J))/2))/h_bar;

MS11 = 1;
MS12 = 0;
MS21 = 0;
MS22 = 1;

for j = 1:J+1
    if j == 1
        [x11,x12,x21,x22] = left_divide_2x2_values( ...
            1,1,1i*k0,-1i*k0, ...
            1,1,1i*k(1),-1i*k(1));
    elseif j == J+1
        phase_left = exp(1i*k(j-1)*b(j-1));
        phase_left_inv = exp(-1i*k(j-1)*b(j-1));
        phase_right = exp(1i*kN*b(j-1));
        phase_right_inv = exp(-1i*kN*b(j-1));
        [x11,x12,x21,x22] = left_divide_2x2_values( ...
            phase_left,phase_left_inv, ...
            1i*k(j-1)*phase_left, ...
            -1i*k(j-1)*phase_left_inv, ...
            phase_right,phase_right_inv, ...
            1i*kN*phase_right, ...
            -1i*kN*phase_right_inv);
    else
        phase_left = exp(1i*k(j-1)*b(j-1));
        phase_left_inv = exp(-1i*k(j-1)*b(j-1));
        phase_right = exp(1i*k(j)*b(j-1));
        phase_right_inv = exp(-1i*k(j)*b(j-1));
        [x11,x12,x21,x22] = left_divide_2x2_values( ...
            phase_left,phase_left_inv, ...
            1i*k(j-1)*phase_left/m(j-1), ...
            -1i*k(j-1)*phase_left_inv/m(j-1), ...
            phase_right,phase_right_inv, ...
            1i*k(j)*phase_right/m(j), ...
            -1i*k(j)*phase_right_inv/m(j));
    end

    t11 = MS11*x11 + MS12*x21;
    t12 = MS11*x12 + MS12*x22;
    t21 = MS21*x11 + MS22*x21;
    t22 = MS21*x12 + MS22*x22;
    MS11 = t11;
    MS12 = t12;
    MS21 = t21;
    MS22 = t22;
end

T_amp = 1/MS11;
T_k = abs(T_amp)^2;
end

function [x11,x12,x21,x22] = left_divide_2x2_values(a11,a12,a21,a22,b11,b12,b21,b22)
detA = a11*a22 - a12*a21;
x11 = ( a22*b11 - a12*b21)/detA;
x12 = ( a22*b12 - a12*b22)/detA;
x21 = (-a21*b11 + a11*b21)/detA;
x22 = (-a21*b12 + a11*b22)/detA;
end
