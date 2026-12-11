function [u,J_b]=func(m1,m2,m,J,VR_intal,VL_intal,V_L,h_bar,b,u,q,K_B,T,error,num,E_max,E_f,delta_x,varepsilon,NX,bcxs,F0,output_dir,run_id)
warning('off');
total_timer = tic;
% u = gummel(m1,m2,m,J,VR_intal,VL_intal,V_L,h_bar,delta_x,b,u,q,K_B,T,error,varepsilon,NX,E_f,E_max);
% save(sprintf('NT1_JX%d_outputuv%d.mat',bcxs,num),'u');
[u,u_history,n_history,du_history,strategy_diagnostics]= gummel(m1,m2,m,J,VR_intal,VL_intal,V_L,h_bar,delta_x,b,u,q,K_B,T,error,varepsilon,NX,E_f,E_max,F0);
% save(sprintf('NT1_test.mat'),'u','u_history','n_history','du_history');
% % FileName = ['NT1_JX8_outputuv' num2str(num)];
% % u=load(FileName).u;
VL = VL_intal+u;
VR = VR_intal+u;
J_b = compute_current_density_fast(m1,m2,m,J,VR,VL,V_L,h_bar,b,E_max,E_f,K_B,T);
total_time_sec = toc(total_timer);
bias_index = num;
bias_voltage = -V_L/q;
strategy_diagnostics.total_time_sec = total_time_sec;
strategy_diagnostics.current_density = J_b;
strategy_diagnostics.bias_index = bias_index;
strategy_diagnostics.bias_voltage = bias_voltage;
strategy_diagnostics.V_L = V_L;
strategy_diagnostics.E_f = E_f;
strategy_diagnostics.tolerance = error;
strategy_diagnostics.NX_left = NX(1);
strategy_diagnostics.run_id = run_id;
strategy_diagnostics.timestamp = char(datetime("now", ...
    "Format", "yyyy-MM-dd'T'HH:mm:ss"));

strategy = 'MLP_pure_operator_uniform_1e6';
checkpoint_role = strategy_diagnostics.checkpoint_role;
checkpoint_path = strategy_diagnostics.checkpoint_path;
checkpoint_sha256 = strategy_diagnostics.checkpoint_sha256;
checkpoint_seed = strategy_diagnostics.checkpoint_seed;
model_class = strategy_diagnostics.model_class;
model_config = strategy_diagnostics.model_config;
dataset_path_or_digest = strategy_diagnostics.dataset_path_or_digest;
timestamp = strategy_diagnostics.timestamp;

% beta=1e10*q*m1*K_B*T/2/pi/pi/h_bar/h_bar/h_bar;
% % E = E_max/2;
% % T1 = sequation2(m1,m2,E,VR,VL,m,J,V_L,h_bar,b);
% % T1 = abs(T1)*abs(T1);
% % J_b = 4*T1*log((1+exp((E_f-E)/K_B/T))/(1+exp((E_f-E+V_L)/K_B/T)))/6*E_max;
% % E = E_max;
% % T1 = sequation2(m1,m2,E,VR,VL,m,J,V_L,h_bar,b);
% % T1 = abs(T1)*abs(T1);
% % J_b =J_b+T1*log((1+exp((E_f-E)/K_B/T))/(1+exp((E_f-E+V_L)/K_B/T)))/6*E_max;
% % J_b = currentzsysimpson(0,E_max,1e-8,J_b,m1,m2,VR,VL,m,J,V_L,h_bar,b,K_B,T,E_f,q);
% % J_b= 1e-4*q*m1*K_B*T/2/pi/pi/h_bar/h_bar/h_bar*J_b;
% J_b= beta*J_b;
% save(sprintf('NT1_JX%d_output%d.mat',bcxs,num),'J_b');
save(fullfile(output_dir,sprintf('NT1_Ef%f_outputuv%d.mat',E_f,num)), ...
    'u','u_history','n_history','du_history','E_f','NX','J_b','V_L', ...
    'bias_voltage','bias_index','total_time_sec','strategy_diagnostics', ...
    'run_id','strategy','checkpoint_role','checkpoint_path', ...
    'checkpoint_sha256','checkpoint_seed','model_class','model_config', ...
    'dataset_path_or_digest','timestamp');
save(fullfile(output_dir,sprintf('NT1_Ef%f_output%d.mat',E_f,num)), ...
    'J_b','V_L','bias_voltage','bias_index','total_time_sec', ...
    'strategy_diagnostics','run_id','strategy','checkpoint_role', ...
    'checkpoint_path','checkpoint_sha256','checkpoint_seed','model_class', ...
    'model_config','dataset_path_or_digest','timestamp');
end

function J_b = compute_current_density_fast(m1,m2,m,J,VR,VL,V_L,h_bar,b,E_max,E_f,K_B,T)
delta_E = E_max/5000;
E_values = delta_E*(1:4999);
fermi_weights = 2*log((1+exp((E_f-E_values)/K_B/T))./(1+exp((E_f-E_values+V_L)/K_B/T)));

J_b = 0;
for enum = 1:numel(E_values)
    T1 = sequation2(m1,m2,E_values(enum),VR,VL,m,J,V_L,h_bar,b);
    J_b = J_b + T1*fermi_weights(enum);
end

E = E_max;
T1 = sequation2(m1,m2,E,VR,VL,m,J,V_L,h_bar,b);
fermi_weight = log((1+exp((E_f-E)/K_B/T))/(1+exp((E_f-E+V_L)/K_B/T)));
J_b = delta_E / 2 * (J_b + T1*fermi_weight);
end

