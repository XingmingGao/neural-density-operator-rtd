function [u,u_history,n_history,du_history,strategy_diagnostics] = gummel(m1,m2,m,J,VR,VL,V_L,h_bar,delta_x,b,u,q,K_B,T,error,varepsilon,NX,E_f,E_MAX,F0)
%GUMMEL Defect-corrected NN burst with traditional validation.
% A traditional density solve anchors each cycle. The local density defect
% n_T(U_anchor)-n_NN(U_anchor) defines a corrected NN density for a short
% candidate burst:
%
%   n_corr(U) = n_NN(U) + n_T(U_anchor) - n_NN(U_anchor).
%
% The burst is accepted only if a high-fidelity traditional probe at the
% burst endpoint improves the traditional residual relative to one ordinary
% traditional step from the same anchor. Thus the NN never defines the final
% convergence criterion and cannot permanently move the solution toward its
% own fixed point unless traditional residual validation agrees.

max_updates = 2001;
gummel_timer = tic;

BurstSteps = 5;
AcceptRatio = 0.98;
TraditionalDamping = 0.50;
NNDamping = 0.50;
ValidationDamping = 0.50;
BurstResidualThresholdFactor = 20;
TrialGrowthLimit = 5.0;
ClipDensity = true;
DensityFloor = 0.0;

burst_residual_threshold = BurstResidualThresholdFactor*error;
max_history_columns = max_updates*(BurstSteps+1) + 4;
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

diagnostics = init_diagnostics(BurstSteps,AcceptRatio,TraditionalDamping,NNDamping,ValidationDamping,BurstResidualThresholdFactor,TrialGrowthLimit,ClipDensity,DensityFloor);
max_diag_steps = max_history_columns + max_updates + 4;
source_history = cell(max_diag_steps,1);
residual_history = nan(max_diag_steps,1);
damping_history = nan(max_diag_steps,1);
saved_step_count = 0;
solver_source_history = cell(max_diag_steps,1);
solver_residual_history = nan(max_diag_steps,1);
solver_damping_history = nan(max_diag_steps,1);
solver_step_count = 0;
defect_norm_history = nan(max_updates,1);
base_residual_history = nan(max_updates,1);
validation_residual_history = nan(max_updates,1);

last_traditional_residual = nan;

while diagnostics.traditional_calls < max_updates
    diagnostics.anchor_count = diagnostics.anchor_count + 1;
    anchor_idx = diagnostics.anchor_count;
    u_anchor = u;

    nx_traditional = dznd_k(m1,m2,m,J,VR,VL,b,V_L,h_bar,u_anchor,E_f,E_MAX,K_B,T);
    nx_traditional = real(nx_traditional(:));
    diagnostics.traditional_calls = diagnostics.traditional_calls + 1;
    diagnostics.traditional_anchor_calls = diagnostics.traditional_anchor_calls + 1;

    [u_base,du_base,base_residual] = poisson_update(u_anchor,nx_traditional,A,Dwx,NX,J,q,K_B,T,TraditionalDamping);
    last_traditional_residual = base_residual;
    base_residual_history(anchor_idx) = base_residual;

    solver_step_count = solver_step_count + 1;
    solver_source_history{solver_step_count} = 'traditional_base';
    solver_residual_history(solver_step_count) = base_residual;
    solver_damping_history(solver_step_count) = TraditionalDamping;

    if isfinite(base_residual) && base_residual < error
        [u,save_num,saved_step_count] = save_update(u_base,nx_traditional,du_base,'traditional_base',base_residual,TraditionalDamping, ...
            u_history,n_history,du_history,source_history,residual_history,damping_history,save_num,saved_step_count,max_history_columns);
        [u_history,n_history,du_history,source_history,residual_history,damping_history] = fetch_histories();
        break;
    end

    should_try_burst = isfinite(base_residual) && base_residual > burst_residual_threshold && diagnostics.traditional_calls < max_updates;

    if should_try_burst
        nx_anchor_nn = predict_n_operator(u_anchor,F0);
        nx_anchor_nn = real(nx_anchor_nn(:));
        diagnostics.nn_calls = diagnostics.nn_calls + 1;
        diagnostics.nn_anchor_calls = diagnostics.nn_anchor_calls + 1;
        density_defect = nx_traditional - nx_anchor_nn;
        defect_norm_history(anchor_idx) = relative_norm(density_defect,nx_traditional);

        [proposal,solver_step_count,diagnostics] = build_corrected_burst(u_anchor,density_defect,F0,A,Dwx,NX,J,q,K_B,T,NNDamping, ...
            BurstSteps,TrialGrowthLimit,ClipDensity,DensityFloor,diagnostics,solver_source_history,solver_residual_history,solver_damping_history,solver_step_count);
        [solver_source_history,solver_residual_history,solver_damping_history] = fetch_solver_histories();

        if proposal.valid && diagnostics.traditional_calls < max_updates
            nx_validation = dznd_k(m1,m2,m,J,VR,VL,b,V_L,h_bar,proposal.u_end,E_f,E_MAX,K_B,T);
            nx_validation = real(nx_validation(:));
            diagnostics.traditional_calls = diagnostics.traditional_calls + 1;
            diagnostics.traditional_validation_calls = diagnostics.traditional_validation_calls + 1;
            [u_validation,du_validation,validation_residual] = poisson_update(proposal.u_end,nx_validation,A,Dwx,NX,J,q,K_B,T,ValidationDamping);
            validation_residual_history(anchor_idx) = validation_residual;

            solver_step_count = solver_step_count + 1;
            solver_source_history{solver_step_count} = 'traditional_validation';
            solver_residual_history(solver_step_count) = validation_residual;
            solver_damping_history(solver_step_count) = ValidationDamping;

            accept_burst = isfinite(validation_residual) && validation_residual <= AcceptRatio*base_residual;
            if accept_burst
                diagnostics.accepted_bursts = diagnostics.accepted_bursts + 1;
                diagnostics.accepted_burst_steps = diagnostics.accepted_burst_steps + proposal.count;
                [save_num,saved_step_count] = append_proposal(proposal,u_history,n_history,du_history,source_history,residual_history,damping_history,save_num,saved_step_count,max_history_columns);
                [u_history,n_history,du_history,source_history,residual_history,damping_history] = fetch_histories();

                [u,save_num,saved_step_count] = save_update(u_validation,nx_validation,du_validation,'traditional_validation_accepted',validation_residual,ValidationDamping, ...
                    u_history,n_history,du_history,source_history,residual_history,damping_history,save_num,saved_step_count,max_history_columns);
                [u_history,n_history,du_history,source_history,residual_history,damping_history] = fetch_histories();
                last_traditional_residual = validation_residual;

                if validation_residual < error
                    break;
                end
            else
                diagnostics.rejected_bursts = diagnostics.rejected_bursts + 1;
                diagnostics.rejected_burst_steps = diagnostics.rejected_burst_steps + proposal.count;
                diagnostics.last_rejected_validation_residual = validation_residual;
                [u,save_num,saved_step_count] = save_update(u_base,nx_traditional,du_base,'traditional_base_reused',base_residual,TraditionalDamping, ...
                    u_history,n_history,du_history,source_history,residual_history,damping_history,save_num,saved_step_count,max_history_columns);
                [u_history,n_history,du_history,source_history,residual_history,damping_history] = fetch_histories();
            end
        else
            diagnostics.rejected_bursts = diagnostics.rejected_bursts + 1;
            [u,save_num,saved_step_count] = save_update(u_base,nx_traditional,du_base,'traditional_base_reused',base_residual,TraditionalDamping, ...
                u_history,n_history,du_history,source_history,residual_history,damping_history,save_num,saved_step_count,max_history_columns);
            [u_history,n_history,du_history,source_history,residual_history,damping_history] = fetch_histories();
        end
    else
        diagnostics.traditional_only_steps = diagnostics.traditional_only_steps + 1;
        [u,save_num,saved_step_count] = save_update(u_base,nx_traditional,du_base,'traditional_base',base_residual,TraditionalDamping, ...
            u_history,n_history,du_history,source_history,residual_history,damping_history,save_num,saved_step_count,max_history_columns);
        [u_history,n_history,du_history,source_history,residual_history,damping_history] = fetch_histories();
    end
end

diagnostics.final_residual = last_traditional_residual;
diagnostics.saved_updates = save_num - 1;
diagnostics.iterations = save_num - 1;
diagnostics.converged = isfinite(last_traditional_residual) && last_traditional_residual < error;
if diagnostics.converged
    diagnostics.break_reason = 'traditional_tolerance';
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
diagnostics.defect_norm_history = defect_norm_history(1:diagnostics.anchor_count);
diagnostics.base_residual_history = base_residual_history(1:diagnostics.anchor_count);
diagnostics.validation_residual_history = validation_residual_history(1:diagnostics.anchor_count);
diagnostics.max_updates = max_updates;
diagnostics.tolerance = error;
diagnostics.gummel_time_sec = toc(gummel_timer);
strategy_diagnostics = diagnostics;

u_history = u_history(:,1:save_num);
n_history = n_history(:,1:save_num-1);
du_history = du_history(:,1:save_num-1);

    function [u_history_out,n_history_out,du_history_out,source_history_out,residual_history_out,damping_history_out] = fetch_histories()
        u_history_out = u_history;
        n_history_out = n_history;
        du_history_out = du_history;
        source_history_out = source_history;
        residual_history_out = residual_history;
        damping_history_out = damping_history;
    end

    function [solver_source_history_out,solver_residual_history_out,solver_damping_history_out] = fetch_solver_histories()
        solver_source_history_out = solver_source_history;
        solver_residual_history_out = solver_residual_history;
        solver_damping_history_out = solver_damping_history;
    end

    function [u_new,save_num_new,saved_step_count_new] = save_update(u_next,nx,du,source,residual,damping, ...
            u_history_in,n_history_in,du_history_in,source_history_in,residual_history_in,damping_history_in,save_num_in,saved_step_count_in,max_columns)
        n_history_in(:,save_num_in) = nx(:);
        du_history_in(:,save_num_in) = [0;du;0];
        saved_step_count_in = saved_step_count_in + 1;
        source_history_in{saved_step_count_in} = source;
        residual_history_in(saved_step_count_in) = residual;
        damping_history_in(saved_step_count_in) = damping;
        save_num_in = save_num_in + 1;
        if save_num_in > size(u_history_in,2)
            [u_history_in,n_history_in,du_history_in] = grow_histories(u_history_in,n_history_in,du_history_in,max_columns);
        end
        u_history_in(:,save_num_in) = u_next(:);

        u_history = u_history_in;
        n_history = n_history_in;
        du_history = du_history_in;
        source_history = source_history_in;
        residual_history = residual_history_in;
        damping_history = damping_history_in;
        u_new = u_next;
        save_num_new = save_num_in;
        saved_step_count_new = saved_step_count_in;
    end

    function [save_num_new,saved_step_count_new] = append_proposal(proposal_in,u_history_in,n_history_in,du_history_in,source_history_in,residual_history_in,damping_history_in,save_num_in,saved_step_count_in,max_columns)
        for kk = 1:proposal_in.count
            n_history_in(:,save_num_in) = proposal_in.n(:,kk);
            du_history_in(:,save_num_in) = proposal_in.du(:,kk);
            saved_step_count_in = saved_step_count_in + 1;
            source_history_in{saved_step_count_in} = 'nn_defect_corrected';
            residual_history_in(saved_step_count_in) = proposal_in.residual(kk);
            damping_history_in(saved_step_count_in) = NNDamping;
            save_num_in = save_num_in + 1;
            if save_num_in > size(u_history_in,2)
                [u_history_in,n_history_in,du_history_in] = grow_histories(u_history_in,n_history_in,du_history_in,max_columns);
            end
            u_history_in(:,save_num_in) = proposal_in.u(:,kk);
        end

        u_history = u_history_in;
        n_history = n_history_in;
        du_history = du_history_in;
        source_history = source_history_in;
        residual_history = residual_history_in;
        damping_history = damping_history_in;
        save_num_new = save_num_in;
        saved_step_count_new = saved_step_count_in;
    end

    function [proposal,solver_step_count_new,diagnostics_out] = build_corrected_burst(u_start,density_defect,F0_in,A_in,Dwx_in,NX_in,J_in,q_in,K_B_in,T_in,damping, ...
            burst_steps,growth_limit,clip_density,density_floor,diagnostics_in,solver_source_history_in,solver_residual_history_in,solver_damping_history_in,solver_step_count_in)
        proposal.u = zeros(J_in+1,burst_steps);
        proposal.n = zeros(J_in+1,burst_steps);
        proposal.du = zeros(J_in+1,burst_steps);
        proposal.residual = nan(burst_steps,1);
        proposal.count = 0;
        proposal.valid = false;

        u_trial_start = u_start;
        previous_residual = inf;
        for kk = 1:burst_steps
            nx_nn = predict_n_operator(u_trial_start,F0_in);
            nx_nn = real(nx_nn(:));
            diagnostics_in.nn_calls = diagnostics_in.nn_calls + 1;
            diagnostics_in.nn_burst_calls = diagnostics_in.nn_burst_calls + 1;
            nx_corrected = nx_nn + density_defect;
            if clip_density
                nx_corrected = max(nx_corrected,density_floor);
            end
            [u_trial_next,du_trial,residual_trial] = poisson_update(u_trial_start,nx_corrected,A_in,Dwx_in,NX_in,J_in,q_in,K_B_in,T_in,damping);

            solver_step_count_in = solver_step_count_in + 1;
            solver_source_history_in{solver_step_count_in} = 'nn_defect_corrected_trial';
            solver_residual_history_in(solver_step_count_in) = residual_trial;
            solver_damping_history_in(solver_step_count_in) = damping;

            if ~isfinite(residual_trial) || residual_trial > growth_limit*max(previous_residual,error)
                diagnostics_in.invalid_burst_trials = diagnostics_in.invalid_burst_trials + 1;
                break;
            end

            proposal.count = proposal.count + 1;
            proposal.u(:,proposal.count) = u_trial_next(:);
            proposal.n(:,proposal.count) = nx_corrected(:);
            proposal.du(:,proposal.count) = [0;du_trial;0];
            proposal.residual(proposal.count) = residual_trial;
            u_trial_start = u_trial_next;
            previous_residual = residual_trial;
        end

        proposal.u = proposal.u(:,1:proposal.count);
        proposal.n = proposal.n(:,1:proposal.count);
        proposal.du = proposal.du(:,1:proposal.count);
        proposal.residual = proposal.residual(1:proposal.count);
        proposal.valid = proposal.count > 0;
        if proposal.valid
            proposal.u_end = proposal.u(:,proposal.count);
        else
            proposal.u_end = u_start;
        end

        solver_source_history = solver_source_history_in;
        solver_residual_history = solver_residual_history_in;
        solver_damping_history = solver_damping_history_in;
        solver_step_count_new = solver_step_count_in;
        diagnostics_out = diagnostics_in;
    end
end

function [u_history,n_history,du_history] = grow_histories(u_history,n_history,du_history,max_columns)
current_columns = size(u_history,2);
new_columns = min(max_columns,max(current_columns+1,2*current_columns));
if new_columns <= current_columns
    return;
end
u_history(:,new_columns) = 0;
n_history(:,new_columns) = 0;
du_history(:,new_columns) = 0;
end

function diagnostics = init_diagnostics(BurstSteps,AcceptRatio,TraditionalDamping,NNDamping,ValidationDamping,BurstResidualThresholdFactor,TrialGrowthLimit,ClipDensity,DensityFloor)
diagnostics.strategy = 'defect_corrected_nn_burst';
diagnostics.BurstSteps = BurstSteps;
diagnostics.AcceptRatio = AcceptRatio;
diagnostics.TraditionalDamping = TraditionalDamping;
diagnostics.NNDamping = NNDamping;
diagnostics.ValidationDamping = ValidationDamping;
diagnostics.BurstResidualThresholdFactor = BurstResidualThresholdFactor;
diagnostics.TrialGrowthLimit = TrialGrowthLimit;
diagnostics.ClipDensity = ClipDensity;
diagnostics.DensityFloor = DensityFloor;
diagnostics.anchor_count = 0;
diagnostics.traditional_calls = 0;
diagnostics.traditional_anchor_calls = 0;
diagnostics.traditional_validation_calls = 0;
diagnostics.nn_calls = 0;
diagnostics.nn_anchor_calls = 0;
diagnostics.nn_burst_calls = 0;
diagnostics.accepted_bursts = 0;
diagnostics.rejected_bursts = 0;
diagnostics.accepted_burst_steps = 0;
diagnostics.rejected_burst_steps = 0;
diagnostics.invalid_burst_trials = 0;
diagnostics.traditional_only_steps = 0;
diagnostics.last_rejected_validation_residual = nan;
diagnostics.final_residual = nan;
diagnostics.saved_updates = 0;
end

function [u_next,du,residual] = poisson_update(u,nx,A,Dwx,NX,J,q,K_B,T,damping)
D1 = A*u(2:J) - q*q*NX(2:J) + q*q*nx(2:J) + Dwx;
D2 = A - diag(q*q/K_B/T*nx(2:J));
du = purse(D2,D1);
u_next = u;
u_next(2:J) = u(2:J) - damping*du;
residual = max(abs(u_next-u))/q;
end

function r = relative_norm(a,b)
denom = norm(b);
if ~isfinite(denom) || denom <= 0
    r = nan;
else
    r = norm(a)/denom;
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
