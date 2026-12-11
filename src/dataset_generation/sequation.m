function [gxm_psi]= sequation(m1,m2,E,VR,VL,m,J,V_L,h_bar,b)
%SEQUATION Fast left-to-right wave-function transfer calculation.
% The formula is kept identical to the original implementation, but the
% cell array and repeated 2-by-2 backslash solves are replaced by explicit
% scalar operations for speed.

unused_vl = V_L; %#ok<NASGU>

m = m(:);
b = b(:);
VR = VR(:);
VL = VL(:);
k0 = sqrt(2*m1*E)/h_bar;
kN = sqrt(2*m2*(E-VR(end)))/h_bar;
k = sqrt(2*m(1:J).*(E-(VL(2:J+1)+VR(1:J))/2))/h_bar;

nM = J + 1;
M11 = zeros(nM,1);
M12 = zeros(nM,1);
M21 = zeros(nM,1);
M22 = zeros(nM,1);

for j = 1:nM
    if j == 1
        [M11(j),M12(j),M21(j),M22(j)] = left_divide_2x2_values( ...
            1,1,1i*k0/m1,-1i*k0/m1, ...
            1,1,1i*k(1)/m(1),-1i*k(1)/m(1));
    elseif j == nM
        phase_left = exp(1i*k(j-1)*b(j-1));
        phase_left_inv = exp(-1i*k(j-1)*b(j-1));
        phase_right = exp(1i*kN*b(j-1));
        phase_right_inv = exp(-1i*kN*b(j-1));
        [M11(j),M12(j),M21(j),M22(j)] = left_divide_2x2_values( ...
            phase_left,phase_left_inv, ...
            1i*k(j-1)*phase_left/m(j-1), ...
            -1i*k(j-1)*phase_left_inv/m(j-1), ...
            phase_right,phase_right_inv, ...
            1i*kN*phase_right/m2, ...
            -1i*kN*phase_right_inv/m2);
    else
        phase_left = exp(1i*k(j-1)*b(j-1));
        phase_left_inv = exp(-1i*k(j-1)*b(j-1));
        phase_right = exp(1i*k(j)*b(j-1));
        phase_right_inv = exp(-1i*k(j)*b(j-1));
        [M11(j),M12(j),M21(j),M22(j)] = left_divide_2x2_values( ...
            phase_left,phase_left_inv, ...
            1i*k(j-1)*phase_left/m(j-1), ...
            -1i*k(j-1)*phase_left_inv/m(j-1), ...
            phase_right,phase_right_inv, ...
            1i*k(j)*phase_right/m(j), ...
            -1i*k(j)*phase_right_inv/m(j));
    end
end

MS11 = 1;
MS12 = 0;
MS21 = 0;
MS22 = 1;
for j = 1:nM
    t11 = MS11*M11(j) + MS12*M21(j);
    t12 = MS11*M12(j) + MS12*M22(j);
    t21 = MS21*M11(j) + MS22*M21(j);
    t22 = MS21*M12(j) + MS22*M22(j);
    MS11 = t11;
    MS12 = t12;
    MS21 = t21;
    MS22 = t22;
end

T_k = 1/MS11;
R_k = MS21*T_k;

A1 = zeros(J,1);
B1 = zeros(J,1);
A2 = zeros(J,1);
B2 = zeros(J,1);

for j = 1:J
    if j == 1
        [A1(j),B1(j)] = solve_2x2_values(M11(j),M12(j),M21(j),M22(j),1,R_k);
        idx = nM;
        A2(J) = M11(idx)*T_k;
        B2(J) = M21(idx)*T_k;
    else
        [A1(j),B1(j)] = solve_2x2_values(M11(j),M12(j),M21(j),M22(j),A1(j-1),B1(j-1));
        idx = J + 2 - j;
        A2(J+1-j) = M11(idx)*A2(J+2-j) + M12(idx)*B2(J+2-j);
        B2(J+1-j) = M21(idx)*A2(J+2-j) + M22(idx)*B2(J+2-j);
    end
end

[temp11,temp12] = solve_2x2_values(M11(nM),M12(nM),M21(nM),M22(nM),A2(J),B2(J));
temp21 = M11(1)*A2(1) + M12(1)*B2(1);
temp22 = M21(1)*A2(1) + M22(1)*B2(1);
[temp31,temp32] = solve_2x2_values(M11(nM),M12(nM),M21(nM),M22(nM),A1(J),B1(J));
temp41 = M11(1)*A1(1) + M12(1)*B1(1);
temp42 = M21(1)*A1(1) + M22(1)*B1(1);

errmo1 = abs(temp31-T_k)^2 + abs(temp32)^2 + abs(temp41-1)^2 + abs(temp42-R_k)^2;
errmo2 = abs(temp11-T_k)^2 + abs(temp12)^2 + abs(temp21-1)^2 + abs(temp22-R_k)^2;
if errmo1 < errmo2
    A = A1;
    B = B1;
else
    A = A2;
    B = B2;
end

gxm_psi = zeros(J+1,1);
gxm_psi(1) = (1 + R_k + A(1) + B(1))/2;

if J > 1
    idx = (1:J-1).';
    phase_left = exp(1i*k(idx).*b(idx));
    phase_left_inv = exp(-1i*k(idx).*b(idx));
    phase_right = exp(1i*k(idx+1).*b(idx));
    phase_right_inv = exp(-1i*k(idx+1).*b(idx));
    gxm_psi(2:J) = (A(idx).*phase_left + B(idx).*phase_left_inv + ...
        A(idx+1).*phase_right + B(idx+1).*phase_right_inv)/2;
end

phase_left = exp(1i*k(J)*b(J));
phase_left_inv = exp(-1i*k(J)*b(J));
phase_right = exp(1i*kN*b(J));
gxm_psi(J+1) = (A(J)*phase_left + B(J)*phase_left_inv + T_k*phase_right)/2;
end

function [x11,x12,x21,x22] = left_divide_2x2_values(a11,a12,a21,a22,b11,b12,b21,b22)
detA = a11*a22 - a12*a21;
x11 = ( a22*b11 - a12*b21)/detA;
x12 = ( a22*b12 - a12*b22)/detA;
x21 = (-a21*b11 + a11*b21)/detA;
x22 = (-a21*b12 + a11*b22)/detA;
end

function [x1,x2] = solve_2x2_values(a11,a12,a21,a22,b1,b2)
detA = a11*a22 - a12*a21;
x1 = ( a22*b1 - a12*b2)/detA;
x2 = (-a21*b1 + a11*b2)/detA;
end
