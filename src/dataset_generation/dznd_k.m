function [Nx] = dznd_k(m1,m2,m,J,VR,VL,b,V_L,h_bar,u,E_f,E_MAX,K_B,T)
%UNTITLED2 此处显示有关此函数的摘要
% ev = 1.60218e-19;
% K_B =  1.380650524e-23;
% T = 300;%温度

% ev = 1.60218;%
% K_B = 1.380650524e-4;%e-23
% T = 300;%温度

% Nx = zeros(J+1,1) ; %n(x)
%E_MAX = (1+1i*1e-10)*ev;
VR = VR+u;
VL = VL+u;
% beta =m1*K_B*T/pi/h_bar/h_bar*sqrt(2*m1)/2/h_bar/2/pi;

% delta_E = E_MAX/5000;
% for num = 1:5000
%     E = (delta_E-1)*num;
%     gxm_psi = sequation(m1,m2,E,VR,VL,m,J,V_L,h_bar,b);
%     gxm_psi_inv =sequationrl(m1,m2,E+V_L,VR,VL,m,J,V_L,h_bar,b);
%     gxm_mo_1 = abs(gxm_psi).*abs(gxm_psi);
%     gxm_mo_2 = abs(gxm_psi_inv).*abs(gxm_psi_inv);
%     temp = log(1+exp((E_f-E)/K_B/T))*gxm_mo_1/sqrt(E);
%     temp = temp+log(1+exp((E_f-E)/K_B/T))*gxm_mo_2/sqrt(E);
%     Nx = Nx + 2*temp;
% end 
% E = E_MAX;
% gxm_psi = sequation(m1,m2,E,VR,VL,m,J,V_L,h_bar,b);
% gxm_psi_inv =sequationrl(m1,m2,E+V_L,VR,VL,m,J,V_L,h_bar,b);
% gxm_mo_1 = abs(gxm_psi).*abs(gxm_psi);
% gxm_mo_2 =abs(gxm_psi_inv).*abs(gxm_psi_inv);
% temp = log(1+exp((E_f-E)/K_B/T))*gxm_mo_1/sqrt(E);
% temp = temp+log(1+exp((E_f-E)/K_B/T))*gxm_mo_2/sqrt(E);
% Nx = Nx + temp;
% Nx = delta_E / 2 * Nx * beta;

% %%%自适应辛普森
% E = E_MAX/2;
% gxm_psi = sequation(m1,m2,E,VR,VL,m,J,V_L,h_bar,b);
% gxm_psi_inv =sequationrl(m1,m2,E+VR(end),VR,VL,m,J,V_L,h_bar,b);
% gxm_mo_1 = abs(gxm_psi).*abs(gxm_psi);
% gxm_mo_2 =abs(gxm_psi_inv).*abs(gxm_psi_inv);
% temp = log(1+exp((E_f-E)/K_B/T))*gxm_mo_1/sqrt(E);
% temp = temp+log(1+exp((E_f-E+V_L-VR(end))/K_B/T))*gxm_mo_2/sqrt(E);
% Nx =4*temp/6*E_MAX;
% 
% E = E_MAX;
% gxm_psi = sequation(m1,m2,E,VR,VL,m,J,V_L,h_bar,b);
% gxm_psi_inv =sequationrl(m1,m2,E+VR(end),VR,VL,m,J,V_L,h_bar,b);
% gxm_mo_1 = abs(gxm_psi).*abs(gxm_psi);
% gxm_mo_2 =abs(gxm_psi_inv).*abs(gxm_psi_inv);
% temp = log(1+exp((E_f-E)/K_B/T))*gxm_mo_1/sqrt(E);
% temp = temp+log(1+exp((E_f-E+V_L-VR(end))/K_B/T))*gxm_mo_2/sqrt(E);
% Nx =  Nx + temp/6*E_MAX;
% 
% Nx = taizsysimpson(eps,E_MAX,1e-4,Nx,m1,m2,VR,VL,m,J,V_L,h_bar,K_B,T,E_f,b);
% Nx = Nx*beta;

k_MAX = sqrt(2*m1*E_MAX)/h_bar;
beta_1 =m1*K_B*T/pi/h_bar/h_bar/pi/2;

%%%自适应辛普森
k = -k_MAX;
E = k*k*h_bar*h_bar/2/m1;
gxm_psi_inv =sequationrl(m1,m2,E+VR(end),VR,VL,m,J,V_L,h_bar,b);
gxm_mo_2 =abs(gxm_psi_inv).*abs(gxm_psi_inv);
temp = log(1+exp((E_f-E+V_L-VR(end))/K_B/T))*gxm_mo_2;
fA = temp;
Nx = temp/6*k_MAX*2;

fM = zeros(J+1,1);

k = k_MAX;
E = k*k*h_bar*h_bar/2/m1;
gxm_psi = sequation(m1,m2,E,VR,VL,m,J,V_L,h_bar,b);
gxm_mo_1 = abs(gxm_psi).*abs(gxm_psi);
temp = log(1+exp((E_f-E)/K_B/T))*gxm_mo_1;
fB = temp;
Nx =  Nx + temp/6*k_MAX*2;

Nx = taizsysimpson_k(-k_MAX,k_MAX,1e-4,Nx,m1,m2,VR,VL,m,J,V_L,h_bar,K_B,T,E_f,b,fA,fM,fB);
Nx = real(Nx*beta_1);
end
