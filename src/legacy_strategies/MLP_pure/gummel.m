function [u,u_history,n_history,du_history,strategy_diagnostics] = gummel(m1,m2,m,J,VR,VL,V_L,h_bar,delta_x,b,u,q,K_B,T,error,varepsilon,NX,E_f,E_MAX,F0)
%GUMMEL Pure neural-operator self-consistent solve at a caller-specified tolerance.
% Density is always predicted by predict_n_operator.

max_updates = 20001;
gummel_timer = tic;

history_capacity = min(max_updates+1,1024);
u_history = zeros(J+1,history_capacity);
n_history = zeros(J+1,history_capacity);
du_history = zeros(J+1,history_capacity);
source_history = cell(max_updates,1);
residual_history = nan(max_updates,1);
damping_history = nan(max_updates,1);
save_num = 1;
u_history(:,save_num) = u(:);

A = build_poisson_matrix(J, varepsilon, delta_x);
Dwx = zeros(J-1,1);
Dwx(1) = varepsilon(1)/delta_x/delta_x * u(1);
Dwx(J-1) = varepsilon(J)/delta_x/delta_x * u(J+1);

for update_idx = 1:max_updates
    nx = predict_n_operator(u,F0);
    source_history{update_idx} = 'nn';
    nx = real(nx(:));
    n_history(:,save_num) = nx(:);

    u_old = u;
    D1 = A*u(2:J) - q*q*NX(2:J) + q*q*nx(2:J) + Dwx;
    D2 = A - diag(q*q/K_B/T*nx(2:J));
    du = purse(D2,D1);
    du_history(:,save_num) = [0;du;0];

    if update_idx == 1
        damping = 1.0;
    else
        damping = 0.5;
    end
    damping_history(update_idx) = damping;
    u(2:J) = u(2:J) - damping*du;

    save_num = save_num + 1;
    if save_num > size(u_history,2)
        [u_history,n_history,du_history] = grow_histories(u_history,n_history,du_history,max_updates+1);
    end
    u_history(:,save_num) = u(:);

    error1 = max(abs(u-u_old))/q;
    residual_history(update_idx) = error1;
    if update_idx > 1
        if error1 < error
            break;
        end
    end
end

iteration_count = save_num - 1;
source_history = source_history(1:iteration_count);
residual_history = residual_history(1:iteration_count);
damping_history = damping_history(1:iteration_count);
final_residual = residual_history(end);
converged = isfinite(final_residual) && final_residual < error;
if converged
    break_reason = 'tolerance';
elseif iteration_count >= max_updates
    break_reason = 'max_updates';
else
    break_reason = 'stopped';
end
strategy_diagnostics = struct();
strategy_diagnostics.strategy = 'pure_operator';
strategy_diagnostics.iterations = iteration_count;
strategy_diagnostics.saved_updates = iteration_count;
strategy_diagnostics.traditional_calls = sum(strcmp(source_history,'traditional'));
strategy_diagnostics.nn_calls = sum(strcmp(source_history,'nn'));
strategy_diagnostics.final_residual = final_residual;
strategy_diagnostics.converged = converged;
strategy_diagnostics.break_reason = break_reason;
strategy_diagnostics.source_history = source_history;
strategy_diagnostics.residual_history = residual_history;
strategy_diagnostics.damping_history = damping_history;
strategy_diagnostics.max_updates = max_updates;
strategy_diagnostics.tolerance = error;
strategy_diagnostics.gummel_time_sec = toc(gummel_timer);
checkpoint_metadata = p0_checkpoint_metadata();
strategy_diagnostics.checkpoint_role = checkpoint_metadata.checkpoint_role;
strategy_diagnostics.checkpoint_path = checkpoint_metadata.checkpoint_path;
strategy_diagnostics.checkpoint_sha256 = checkpoint_metadata.checkpoint_sha256;
strategy_diagnostics.checkpoint_seed = checkpoint_metadata.checkpoint_seed;
strategy_diagnostics.model_class = checkpoint_metadata.model_class;
strategy_diagnostics.model_config = checkpoint_metadata.model_config;
strategy_diagnostics.dataset_path_or_digest = ...
    checkpoint_metadata.dataset_path_or_digest;

u_history = u_history(:,1:save_num);
n_history = n_history(:,1:save_num-1);
du_history = du_history(:,1:save_num-1);
end

function [u_history,n_history,du_history] = grow_histories(u_history,n_history,du_history,max_columns)
current_columns = size(u_history,2);
new_columns = min(max_columns,max(current_columns+1,2*current_columns));
u_history(:,new_columns) = 0;
n_history(:,new_columns) = 0;
du_history(:,new_columns) = 0;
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
