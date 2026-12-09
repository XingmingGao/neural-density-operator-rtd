function [u,u_history,n_history,du_history,strategy_diagnostics] = gummel(m1,m2,m,J,VR,VL,V_L,h_bar,delta_x,b,u,q,K_B,T,error,varepsilon,NX,E_f,E_MAX,F0)
%GUMMEL Bias-continuation initial state with short NN correction.
% The outer dlmd.m already provides a continuation initial guess along the
% bias sweep. This strategy applies only a few NN-Poisson correction steps
% from that initial state, then validates the corrected state with one
% traditional density solve. Final convergence is always traditional.

max_updates = 2001;
gummel_timer = tic;

CorrectionSteps = 10;
AcceptRatio = 0.98;
BaseProbeDamping = 1.0;
ValidationDamping = 1.0;
TraditionalDamping = 0.50;
NNDamping = 0.50;
UseCorrectionAtFirstBias = true;
ClipDensity = true;
DensityFloor = 0.0;

max_history_columns = max_updates + CorrectionSteps + 4;
history_capacity = min(max_history_columns,1024);
u_history = zeros(J+1,history_capacity);
n_history = zeros(J+1,history_capacity);
du_history = zeros(J+1,history_capacity);
save_num = 1;
u_history(:,save_num) = u(:);

A = build_poisson_matrix(J, varepsilon, delta_x);
Dwx = zeros(J-1,1);
Dwx(1) = varepsilon(1)/delta_x/delta_x * u(1);
Dwx(J-1) = varepsilon(J)/delta_x/delta_x * u(J+1);

max_diag_steps = max_updates + CorrectionSteps + 4;
source_history = cell(max_diag_steps,1);
residual_history = nan(max_diag_steps,1);
damping_history = nan(max_diag_steps,1);
saved_step_count = 0;
solver_source_history = cell(max_diag_steps,1);
solver_residual_history = nan(max_diag_steps,1);
solver_damping_history = nan(max_diag_steps,1);
solver_step_count = 0;

diagnostics = init_diagnostics(CorrectionSteps,AcceptRatio,BaseProbeDamping,ValidationDamping,TraditionalDamping,NNDamping,UseCorrectionAtFirstBias,ClipDensity,DensityFloor);

u0 = u;

nx_base = dznd_k(m1,m2,m,J,VR,VL,b,V_L,h_bar,u0,E_f,E_MAX,K_B,T);
nx_base = real(nx_base(:));
[u_base_next,du_base,r_base] = poisson_update(u0,nx_base,A,Dwx,NX,J,q,K_B,T,BaseProbeDamping);

diagnostics.traditional_calls = diagnostics.traditional_calls + 1;
diagnostics.traditional_base_calls = diagnostics.traditional_base_calls + 1;
diagnostics.base_probe_residual = r_base;
solver_step_count = solver_step_count + 1;
solver_source_history{solver_step_count} = 'traditional_base_probe';
solver_residual_history(solver_step_count) = r_base;
solver_damping_history(solver_step_count) = BaseProbeDamping;

try_correction = UseCorrectionAtFirstBias || norm(u0) > 0;
accepted = false;
accepted_validation = struct('u_next',[],'nx',[],'du',[],'residual',nan);
tmp_u = zeros(J+1,CorrectionSteps);
tmp_n = zeros(J+1,CorrectionSteps);
tmp_du = zeros(J+1,CorrectionSteps);
tmp_res = nan(CorrectionSteps,1);
u_nn = u0;
actual_correction_steps = 0;

if try_correction && isfinite(r_base) && r_base >= error
    for nn_step = 1:CorrectionSteps
        nx_nn = predict_n_operator(u_nn,F0);
        nx_nn = real(nx_nn(:));
        if ClipDensity
            nx_nn = max(nx_nn,DensityFloor);
        end
        [u_next,du_nn,r_nn] = poisson_update(u_nn,nx_nn,A,Dwx,NX,J,q,K_B,T,NNDamping);

        diagnostics.nn_calls = diagnostics.nn_calls + 1;
        solver_step_count = solver_step_count + 1;
        solver_source_history{solver_step_count} = 'nn_short_correction';
        solver_residual_history(solver_step_count) = r_nn;
        solver_damping_history(solver_step_count) = NNDamping;

        actual_correction_steps = nn_step;
        tmp_n(:,nn_step) = nx_nn(:);
        tmp_du(:,nn_step) = [0;du_nn;0];
        tmp_u(:,nn_step) = u_next(:);
        tmp_res(nn_step) = r_nn;
        u_nn = u_next;
    end

    diagnostics.correction_steps_used = actual_correction_steps;
    diagnostics.proposal_norm = norm(u_nn-u0);

    nx_validation = dznd_k(m1,m2,m,J,VR,VL,b,V_L,h_bar,u_nn,E_f,E_MAX,K_B,T);
    nx_validation = real(nx_validation(:));
    [u_validation_next,du_validation,validation_residual] = poisson_update(u_nn,nx_validation,A,Dwx,NX,J,q,K_B,T,ValidationDamping);

    diagnostics.traditional_calls = diagnostics.traditional_calls + 1;
    diagnostics.traditional_validation_calls = diagnostics.traditional_validation_calls + 1;
    diagnostics.validation_residual = validation_residual;
    solver_step_count = solver_step_count + 1;
    solver_source_history{solver_step_count} = 'traditional_validation';
    solver_residual_history(solver_step_count) = validation_residual;
    solver_damping_history(solver_step_count) = ValidationDamping;

    accepted = isfinite(validation_residual) && validation_residual <= AcceptRatio*r_base;
    if accepted
        accepted_validation.u_next = u_validation_next;
        accepted_validation.nx = nx_validation;
        accepted_validation.du = du_validation;
        accepted_validation.residual = validation_residual;
    end
end

diagnostics.accepted_correction = accepted;

if accepted
    diagnostics.accepted_correction_steps = actual_correction_steps;
    for nn_step = 1:actual_correction_steps
        n_history(:,save_num) = tmp_n(:,nn_step);
        du_history(:,save_num) = tmp_du(:,nn_step);
        saved_step_count = saved_step_count + 1;
        source_history{saved_step_count} = 'nn_short_correction';
        residual_history(saved_step_count) = tmp_res(nn_step);
        damping_history(saved_step_count) = NNDamping;
        save_num = save_num + 1;
        if save_num > size(u_history,2)
            [u_history,n_history,du_history] = grow_histories(u_history,n_history,du_history,max_history_columns);
        end
        u_history(:,save_num) = tmp_u(:,nn_step);
    end

    n_history(:,save_num) = accepted_validation.nx(:);
    du_history(:,save_num) = [0;accepted_validation.du;0];
    saved_step_count = saved_step_count + 1;
    source_history{saved_step_count} = 'traditional_validation_accepted';
    residual_history(saved_step_count) = accepted_validation.residual;
    damping_history(saved_step_count) = ValidationDamping;
    u = accepted_validation.u_next;
    save_num = save_num + 1;
    if save_num > size(u_history,2)
        [u_history,n_history,du_history] = grow_histories(u_history,n_history,du_history,max_history_columns);
    end
    u_history(:,save_num) = u(:);
    current_residual = accepted_validation.residual;
else
    diagnostics.rejected_correction_steps = actual_correction_steps;
    n_history(:,save_num) = nx_base(:);
    du_history(:,save_num) = [0;du_base;0];
    saved_step_count = saved_step_count + 1;
    source_history{saved_step_count} = 'traditional_base_reused';
    residual_history(saved_step_count) = r_base;
    damping_history(saved_step_count) = BaseProbeDamping;
    u = u_base_next;
    save_num = save_num + 1;
    if save_num > size(u_history,2)
        [u_history,n_history,du_history] = grow_histories(u_history,n_history,du_history,max_history_columns);
    end
    u_history(:,save_num) = u(:);
    current_residual = r_base;
end

if isfinite(current_residual) && current_residual < error
    diagnostics.converged_after_initial_phase = true;
else
    while diagnostics.traditional_calls < max_updates
        nx = dznd_k(m1,m2,m,J,VR,VL,b,V_L,h_bar,u,E_f,E_MAX,K_B,T);
        nx = real(nx(:));
        [u_next,du,error1] = poisson_update(u,nx,A,Dwx,NX,J,q,K_B,T,TraditionalDamping);

        diagnostics.traditional_calls = diagnostics.traditional_calls + 1;
        diagnostics.traditional_finish_calls = diagnostics.traditional_finish_calls + 1;
        solver_step_count = solver_step_count + 1;
        solver_source_history{solver_step_count} = 'traditional_finish';
        solver_residual_history(solver_step_count) = error1;
        solver_damping_history(solver_step_count) = TraditionalDamping;

        n_history(:,save_num) = nx(:);
        du_history(:,save_num) = [0;du;0];
        saved_step_count = saved_step_count + 1;
        source_history{saved_step_count} = 'traditional_finish';
        residual_history(saved_step_count) = error1;
        damping_history(saved_step_count) = TraditionalDamping;
        u = u_next;
        save_num = save_num + 1;
        if save_num > size(u_history,2)
            [u_history,n_history,du_history] = grow_histories(u_history,n_history,du_history,max_history_columns);
        end
        u_history(:,save_num) = u(:);

        current_residual = error1;
        if isfinite(error1) && error1 < error
            break;
        end
    end
end

diagnostics.final_residual = current_residual;
diagnostics.saved_updates = save_num - 1;
diagnostics.iterations = save_num - 1;
diagnostics.converged = isfinite(current_residual) && current_residual < error;
if diagnostics.converged && diagnostics.converged_after_initial_phase
    diagnostics.break_reason = 'tolerance_after_initial_phase';
elseif diagnostics.converged
    diagnostics.break_reason = 'tolerance';
elseif diagnostics.traditional_calls >= max_updates
    diagnostics.break_reason = 'max_updates';
else
    diagnostics.break_reason = 'stopped';
end
diagnostics.source_history = source_history(1:saved_step_count);
diagnostics.residual_history = residual_history(1:saved_step_count);
diagnostics.damping_history = damping_history(1:saved_step_count);
diagnostics.solver_source_history = solver_source_history(1:solver_step_count);
diagnostics.solver_residual_history = solver_residual_history(1:solver_step_count);
diagnostics.solver_damping_history = solver_damping_history(1:solver_step_count);
diagnostics.solver_call_count = solver_step_count;
diagnostics.tolerance = error;
diagnostics.max_updates = max_updates;
diagnostics.gummel_time_sec = toc(gummel_timer);
strategy_diagnostics = diagnostics;

u_history = u_history(:,1:save_num);
n_history = n_history(:,1:save_num-1);
du_history = du_history(:,1:save_num-1);
end

function diagnostics = init_diagnostics(CorrectionSteps,AcceptRatio,BaseProbeDamping,ValidationDamping,TraditionalDamping,NNDamping,UseCorrectionAtFirstBias,ClipDensity,DensityFloor)
diagnostics.strategy = 'continuation_short_nn_correction';
diagnostics.CorrectionSteps = CorrectionSteps;
diagnostics.AcceptRatio = AcceptRatio;
diagnostics.BaseProbeDamping = BaseProbeDamping;
diagnostics.ValidationDamping = ValidationDamping;
diagnostics.TraditionalDamping = TraditionalDamping;
diagnostics.NNDamping = NNDamping;
diagnostics.UseCorrectionAtFirstBias = UseCorrectionAtFirstBias;
diagnostics.ClipDensity = ClipDensity;
diagnostics.DensityFloor = DensityFloor;
diagnostics.traditional_calls = 0;
diagnostics.traditional_base_calls = 0;
diagnostics.traditional_validation_calls = 0;
diagnostics.traditional_finish_calls = 0;
diagnostics.nn_calls = 0;
diagnostics.base_probe_residual = nan;
diagnostics.validation_residual = nan;
diagnostics.accepted_correction = false;
diagnostics.correction_steps_used = 0;
diagnostics.accepted_correction_steps = 0;
diagnostics.rejected_correction_steps = 0;
diagnostics.proposal_norm = nan;
diagnostics.converged_after_initial_phase = false;
diagnostics.final_residual = nan;
diagnostics.saved_updates = 0;
end

function [u_history,n_history,du_history] = grow_histories(u_history,n_history,du_history,max_columns)
current_columns = size(u_history,2);
new_columns = min(max_columns,max(current_columns+1,2*current_columns));
u_history(:,new_columns) = 0;
n_history(:,new_columns) = 0;
du_history(:,new_columns) = 0;
end

function [u_next,du,residual] = poisson_update(u,nx,A,Dwx,NX,J,q,K_B,T,damping)
D1 = A*u(2:J) - q*q*NX(2:J) + q*q*nx(2:J) + Dwx;
D2 = A - diag(q*q/K_B/T*nx(2:J));
du = purse(D2,D1);
u_next = u;
u_next(2:J) = u(2:J) - damping*du;
residual = max(abs(u_next-u))/q;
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
