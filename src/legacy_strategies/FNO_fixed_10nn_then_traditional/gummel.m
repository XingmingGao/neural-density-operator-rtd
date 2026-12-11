function [u,u_history,n_history,du_history,strategy_diagnostics] = gummel(m1,m2,m,J,VR,VL,V_L,h_bar,delta_x,b,u,q,K_B,T,error,varepsilon,NX,E_f,E_MAX,F0)
%GUMMEL Ten fixed FNO warm-start updates followed by traditional completion.

WarmupSteps = 10;
max_traditional_calls = 2001;
max_saved_updates = WarmupSteps + max_traditional_calls;
gummel_timer = tic;

u_history = zeros(J+1,max_saved_updates+1);
n_history = zeros(J+1,max_saved_updates);
du_history = zeros(J+1,max_saved_updates);
source_history = cell(max_saved_updates,1);
residual_history = nan(max_saved_updates,1);
damping_history = nan(max_saved_updates,1);
save_num = 1;
u_history(:,save_num) = u(:);

A = build_poisson_matrix(J, varepsilon, delta_x);
Dwx = zeros(J-1,1);
Dwx(1) = varepsilon(1)/delta_x/delta_x * u(1);
Dwx(J-1) = varepsilon(J)/delta_x/delta_x * u(J+1);

traditional_calls = 0;
nn_calls = 0;
break_reason = 'stopped';
last_traditional_residual = inf;

for warmup_idx = 1:WarmupSteps
    nx = real(predict_n_operator(u,F0));
    nn_calls = nn_calls + 1;
    if warmup_idx == 1
        damping = 1.0;
    else
        damping = 0.5;
    end
    [u,du,residual] = poisson_update(u,nx,A,Dwx,NX,q,K_B,T,damping,J);
    [u_history,n_history,du_history,source_history,residual_history,damping_history,save_num] = ...
        save_update(u_history,n_history,du_history,source_history,residual_history,damping_history, ...
        save_num,u,nx,du,'nn_warmup',residual,damping);
    if ~isfinite(residual) || any(~isfinite(u)) || any(~isfinite(nx))
        break_reason = 'nonfinite_nn_warmup';
        break;
    end
end

if strcmp(break_reason,'stopped')
    while traditional_calls < max_traditional_calls
        nx = real(dznd_k(m1,m2,m,J,VR,VL,b,V_L,h_bar,u,E_f,E_MAX,K_B,T));
        traditional_calls = traditional_calls + 1;
        damping = 0.5;
        [u,du,residual] = poisson_update(u,nx,A,Dwx,NX,q,K_B,T,damping,J);
        last_traditional_residual = residual;
        [u_history,n_history,du_history,source_history,residual_history,damping_history,save_num] = ...
            save_update(u_history,n_history,du_history,source_history,residual_history,damping_history, ...
            save_num,u,nx,du,'traditional_completion',residual,damping);
        if ~isfinite(residual) || any(~isfinite(u)) || any(~isfinite(nx))
            break_reason = 'nonfinite_traditional_completion';
            break;
        end
        if residual < error
            break_reason = 'traditional_tolerance';
            break;
        end
    end
end

if strcmp(break_reason,'stopped') && traditional_calls >= max_traditional_calls
    break_reason = 'max_traditional_calls';
end
converged = strcmp(break_reason,'traditional_tolerance') && isfinite(last_traditional_residual);
iteration_count = save_num - 1;

strategy_diagnostics = struct();
strategy_diagnostics.strategy = 'fixed_10nn_then_traditional';
strategy_diagnostics.WarmupSteps = WarmupSteps;
strategy_diagnostics.iterations = iteration_count;
strategy_diagnostics.saved_updates = iteration_count;
strategy_diagnostics.traditional_calls = traditional_calls;
strategy_diagnostics.nn_calls = nn_calls;
strategy_diagnostics.final_residual = last_traditional_residual;
strategy_diagnostics.converged = converged;
strategy_diagnostics.break_reason = break_reason;
strategy_diagnostics.source_history = source_history(1:iteration_count);
strategy_diagnostics.residual_history = residual_history(1:iteration_count);
strategy_diagnostics.damping_history = damping_history(1:iteration_count);
strategy_diagnostics.max_updates = max_traditional_calls;
strategy_diagnostics.tolerance = error;
strategy_diagnostics.gummel_time_sec = toc(gummel_timer);

u_history = u_history(:,1:save_num);
n_history = n_history(:,1:iteration_count);
du_history = du_history(:,1:iteration_count);
end

function [u,du,residual] = poisson_update(u,nx,A,Dwx,NX,q,K_B,T,damping,J)
u_old = u;
D1 = A*u(2:J) - q*q*NX(2:J) + q*q*nx(2:J) + Dwx;
D2 = A - diag(q*q/K_B/T*nx(2:J));
du = purse(D2,D1);
u(2:J) = u(2:J) - damping*du;
residual = max(abs(u-u_old))/q;
end

function [u_history,n_history,du_history,source_history,residual_history,damping_history,save_num] = save_update(u_history,n_history,du_history,source_history,residual_history,damping_history,save_num,u,nx,du,source,residual,damping)
n_history(:,save_num) = nx(:);
du_history(:,save_num) = [0;du;0];
source_history{save_num} = source;
residual_history(save_num) = residual;
damping_history(save_num) = damping;
save_num = save_num + 1;
u_history(:,save_num) = u(:);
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
