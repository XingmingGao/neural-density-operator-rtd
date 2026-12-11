function u = make_bias_potential(device, V_L)
%MAKE_BIAS_POTENTIAL Linear bias drop across the lightly doped region.

J = device.J;
JJ1 = device.JJ1;
JJ2 = device.JJ2;
u = zeros(J+1,1);

for j = 1:J+1
    if (j < JJ2) && (j > JJ1)
        u(j) = V_L * (j-JJ1-1) / (JJ2-JJ1-1);
    elseif j >= JJ2
        u(j) = V_L;
    else
        u(j) = 0;
    end
end
end
