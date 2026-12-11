function J_b = compute_current_density_fast(m1,m2,m,J,VR,VL,V_L,h_bar,b,E_max,E_f,K_B,T)
%COMPUTE_CURRENT_DENSITY_FAST Vectorized current quadrature weights.

delta_E = E_max/5000;
E_values = delta_E*(1:4999);
fermi_weights = 2*log((1+exp((E_f-E_values)/K_B/T))./(1+exp((E_f-E_values+V_L)/K_B/T)));

J_b = 0;
for enum = 1:numel(E_values)
    T1 = sequation2(m1,m2,E_values(enum),VR,VL,m,J,V_L,h_bar,b);
    J_b = J_b + T1*fermi_weights(enum);
end

T1 = sequation2(m1,m2,E_max,VR,VL,m,J,V_L,h_bar,b);
endpoint_weight = log((1+exp((E_f-E_max)/K_B/T))/(1+exp((E_f-E_max+V_L)/K_B/T)));
J_b = delta_E/2 * (J_b + T1*endpoint_weight);
end
