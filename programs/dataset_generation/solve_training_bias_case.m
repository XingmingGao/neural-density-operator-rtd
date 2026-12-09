function [u, J_b, diagnostics] = solve_training_bias_case(device, cfg, u, V_L, bias_voltage, bias_index, output_dir)
%SOLVE_TRAINING_BIAS_CASE Solve and save one traditional refined-grid case.

case_timer = tic;

[u,u_history,n_history,du_history, gummel_diag] = traditional_gummel_training( ...
    device.m1, device.m2, device.m, device.J, device.VR_intal, device.VL_intal, V_L, ...
    device.h_bar, device.delta_x, device.b, u, device.q, device.K_B, device.T, ...
    cfg.ErrorTolerance, device.varepsilon, device.NX, device.E_f, device.E_max, device.F0, cfg);

if cfg.ComputeCurrent
    VR = device.VR_intal + u;
    VL = device.VL_intal + u;
    J_b = compute_current_density_fast(device.m1,device.m2,device.m,device.J,VR,VL,V_L, ...
        device.h_bar,device.b,device.E_max,device.E_f,device.K_B,device.T);
else
    J_b = nan;
end

total_time_sec = toc(case_timer);
diagnostics = gummel_diag;
diagnostics.total_time_sec = total_time_sec;
diagnostics.current_density = J_b;
diagnostics.bias_voltage = bias_voltage;
diagnostics.bias_index = bias_index;
diagnostics.V_L = V_L;
diagnostics.E_f = device.E_f;
diagnostics.F0 = device.F0;
diagnostics.bcxs = device.bcxs;
diagnostics.delta_x = device.delta_x;

E_f = device.E_f;
NX = device.NX;
F0 = device.F0;
bcxs = device.bcxs;
delta_x = device.delta_x;
J = device.J;
x = device.x;
x_over_L = device.x_over_L;
strategy_diagnostics = diagnostics;

outputuv_file = fullfile(output_dir, sprintf('NT1_Ef%f_outputuv%d.mat', E_f, bias_index));
save(outputuv_file, 'u','u_history','n_history','du_history','E_f','NX','F0', ...
    'bcxs','delta_x','J','x','x_over_L','J_b','V_L','bias_voltage','bias_index', ...
    'total_time_sec','strategy_diagnostics');

if cfg.SaveOutputSummary
    output_file = fullfile(output_dir, sprintf('NT1_Ef%f_output%d.mat', E_f, bias_index));
    save(output_file, 'J_b','V_L','bias_voltage','bias_index','total_time_sec','strategy_diagnostics');
end

diagnostics.outputuv_file = outputuv_file;
fprintf('  bias %02d, Ub=%.4f, iter=%d, residual=%.3e, time=%.3fs\n', ...
    bias_index, bias_voltage, diagnostics.iterations, diagnostics.final_residual, total_time_sec);
end
