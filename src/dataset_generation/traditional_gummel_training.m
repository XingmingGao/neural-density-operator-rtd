function [u,u_history,n_history,du_history,diagnostics] = traditional_gummel_training( ...
    m1,m2,m,J,VR,VL,V_L,h_bar,delta_x,b,u,q,K_B,T,error,varepsilon,NX,E_f,E_MAX,F0,cfg)
%TRADITIONAL_GUMMEL_TRAINING Traditional density solver for training trajectories.
% The saved histories follow the original training dataset convention:
% u_history(:,k), n_history(:,k), and du_history(:,k) describe the same
% pre-update iteration state.

unused_f0 = F0; %#ok<NASGU>
gummel_timer = tic;
max_updates = cfg.MaxUpdates;
history_capacity = min(max_updates,1024);

u_history = zeros(J+1,history_capacity);
n_history = zeros(J+1,history_capacity);
du_history = zeros(J+1,history_capacity);
residual_history = nan(max_updates,1);
damping_history = nan(max_updates,1);

A = build_poisson_matrix(J, varepsilon, delta_x);
Dwx = zeros(J-1,1);
Dwx(1) = varepsilon(1)/delta_x/delta_x * u(1);
Dwx(J-1) = varepsilon(J)/delta_x/delta_x * u(J+1);

save_num = 1;
converged = false;
final_residual = nan;

for update_idx = 1:max_updates
    if save_num > size(u_history,2)
        [u_history,n_history,du_history] = grow_histories(u_history,n_history,du_history,max_updates);
    end

    nx = dznd_k(m1,m2,m,J,VR,VL,b,V_L,h_bar,u,E_f,E_MAX,K_B,T);
    nx = real(nx(:));

    u_history(:,save_num) = u(:);
    n_history(:,save_num) = nx(:);

    u_old = u;
    D1 = A*u(2:J) - q*q*NX(2:J) + q*q*nx(2:J) + Dwx;
    D2 = A - diag(q*q/K_B/T*nx(2:J));
    du = purse(D2,D1);
    du_history(:,save_num) = [0;du;0];

    if update_idx == 1
        damping = cfg.FirstDamping;
    elseif cfg.UseRandomDamping
        damping = 0.3 + rand/2;
    else
        damping = cfg.Damping;
    end
    damping_history(update_idx) = damping;

    u(2:J) = u(2:J) - damping*du;
    final_residual = max(abs(u-u_old))/q;
    residual_history(update_idx) = final_residual;

    save_num = save_num + 1;
    if update_idx > 1 && final_residual < error
        converged = true;
        break;
    end
end

iteration_count = save_num - 1;
u_history = u_history(:,1:iteration_count);
n_history = n_history(:,1:iteration_count);
du_history = du_history(:,1:iteration_count);
residual_history = residual_history(1:iteration_count);
damping_history = damping_history(1:iteration_count);

diagnostics = struct();
diagnostics.strategy = 'traditional_training_generation';
diagnostics.iterations = iteration_count;
diagnostics.traditional_calls = iteration_count;
diagnostics.nn_calls = 0;
diagnostics.final_residual = final_residual;
diagnostics.converged = converged;
diagnostics.tolerance = error;
diagnostics.max_updates = max_updates;
diagnostics.residual_history = residual_history;
diagnostics.damping_history = damping_history;
diagnostics.gummel_time_sec = toc(gummel_timer);
if converged
    diagnostics.break_reason = 'tolerance';
elseif iteration_count >= max_updates
    diagnostics.break_reason = 'max_updates';
else
    diagnostics.break_reason = 'stopped';
end
end

function A = build_poisson_matrix(J, varepsilon, delta_x)
A = zeros(J-1,J-1);
for j = 1:J-1
    if j == 1
        A(j,j) = -varepsilon(j+1)/delta_x/delta_x - varepsilon(j)/delta_x/delta_x;
        A(j,j+1) = varepsilon(j+1)/delta_x/delta_x;
    elseif j == J-1
        A(j,j-1) = varepsilon(j)/delta_x/delta_x;
        A(j,j) = -varepsilon(j)/delta_x/delta_x - varepsilon(j+1)/delta_x/delta_x;
    else
        A(j,j-1) = varepsilon(j)/delta_x/delta_x;
        A(j,j) = -varepsilon(j)/delta_x/delta_x - varepsilon(j+1)/delta_x/delta_x;
        A(j,j+1) = varepsilon(j+1)/delta_x/delta_x;
    end
end
end

function [u_history,n_history,du_history] = grow_histories(u_history,n_history,du_history,max_columns)
current_columns = size(u_history,2);
new_columns = min(max_columns,max(current_columns+1,2*current_columns));
u_history(:,new_columns) = 0;
n_history(:,new_columns) = 0;
du_history(:,new_columns) = 0;
end
