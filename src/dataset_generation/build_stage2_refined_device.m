function device = build_stage2_refined_device(bcxs, E_f, cfg)
%BUILD_STAGE2_REFINED_DEVICE Create refined-grid RTD device parameters.

if abs(bcxs - round(bcxs)) > 1e-12 || bcxs < 1
    error('Grid factor bcxs must be a positive integer. Got %.6g.', bcxs);
end
bcxs = round(bcxs);

nm = 1;
h_bar = 1.05467;
ev = 1.60218;
q = 1.60218;
me = 9.10938;
K_B = 1.380650524e-4;
T = 300;
epsilon = 0.08854187817;

L = cfg.LengthNm;
delta_x = 1 / bcxs * nm;
J = L * bcxs;

J1 = 60*bcxs + 1;
J2 = 65*bcxs + 1;
J3 = 70*bcxs + 1;
J4 = 75*bcxs + 1;
JJ1 = 50*bcxs + 1;
JJ2 = 85*bcxs + 1;

m = 0.067 * me * ones(J,1);
m1 = 0.067 * me;
m2 = 0.067 * me;
varepsilon = 11.4 * epsilon * ones(J+1,1);

V_intal = zeros(J+1,1);
for j = 1:J+1
    if (j < J2 && j > J1) || (j < J4 && j > J3)
        V_intal(j) = cfg.BarrierHeight * ev;
    end
end

VL_intal = zeros(J+1,1);
VR_intal = zeros(J+1,1);
for j = 1:J+1
    if (j ~= J1) && (j ~= J2) && (j ~= J3) && (j ~= J4)
        VL_intal(j) = V_intal(j);
        VR_intal(j) = V_intal(j);
    end
end
VL_intal(J1) = 0;
VR_intal(J1) = cfg.BarrierHeight * ev;
VL_intal(J2) = cfg.BarrierHeight * ev;
VR_intal(J2) = 0;
VL_intal(J3) = 0;
VR_intal(J3) = cfg.BarrierHeight * ev;
VL_intal(J4) = cfg.BarrierHeight * ev;
VR_intal(J4) = 0;

b = (1:J).' * delta_x;
E_max = (0.5 + 1i*1e-10) * ev;

u0 = zeros(J+1,1);
nx0 = dznd_k(m1,m2,m,J,VR_intal,VL_intal,b,0,h_bar,u0,E_f,E_max,K_B,T);
F0 = real(nx0(1));

NX = zeros(J+1,1);
for j = 1:J+1
    if j < JJ1 || j > JJ2
        NX(j) = F0;
    else
        NX(j) = 1e-3 * F0;
    end
end

device = struct();
device.bcxs = bcxs;
device.delta_x = delta_x;
device.J = J;
device.J1 = J1;
device.J2 = J2;
device.J3 = J3;
device.J4 = J4;
device.JJ1 = JJ1;
device.JJ2 = JJ2;
device.x = (0:J).' * delta_x;
device.x_over_L = ((0:J).'/J);
device.m = m;
device.m1 = m1;
device.m2 = m2;
device.varepsilon = varepsilon;
device.V_intal = V_intal;
device.VL_intal = VL_intal;
device.VR_intal = VR_intal;
device.b = b;
device.E_max = E_max;
device.E_f = E_f;
device.F0 = F0;
device.NX = NX;
device.h_bar = h_bar;
device.ev = ev;
device.q = q;
device.me = me;
device.K_B = K_B;
device.T = T;
end
