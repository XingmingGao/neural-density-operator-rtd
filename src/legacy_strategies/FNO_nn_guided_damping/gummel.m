function [u,u_history,n_history,du_history,strategy_diagnostics] = gummel(m1,m2,m,J,VR,VL,V_L,h_bar,delta_x,b,u,q,K_B,T,error,varepsilon,NX,E_f,E_MAX,F0)
%GUMMEL Traditional solve with NN-guided damping selection.
% The electron density used for the accepted update is always computed by
% the traditional quantum solver dznd_k. The neural density operator is used
% only as a cheap line-search surrogate to score several damping candidates.

max_updates = 2001;
gummel_timer = tic;

DefaultDamping = 0.50;
FirstDefaultDamping = 1.00;
% CandidateDampings = [0.35 0.50 0.80 1.00 1.20];
FirstCandidateDampings = [0.50 0.80 1.00 1.20];
% GuideAcceptRatio = 0.98;
% GuidanceResidualThresholdFactor = 10.0;
ProbeDamping = 1.0;
ClipDensity = true;
DensityFloor = 0.0;

GuidanceResidualThresholdFactor = 50.0;
CandidateDampings = [0.50 0.80 1.00];
GuideAcceptRatio = 0.98;

max_candidates = max(numel(CandidateDampings),numel(FirstCandidateDampings));
history_capacity = min(max_updates+1,1024);
u_history = zeros(J+1,history_capacity);
n_history = zeros(J+1,history_capacity);
du_history = zeros(J+1,history_capacity);
source_history = cell(max_updates,1);
residual_history = nan(max_updates,1);
damping_history = nan(max_updates,1);
base_damping_history = nan(max_updates,1);
guide_used_history = false(max_updates,1);
guide_accepted_history = false(max_updates,1);
selected_candidate_index_history = nan(max_updates,1);
candidate_damping_history = nan(max_updates,max_candidates);
candidate_score_history = nan(max_updates,max_candidates);
base_score_history = nan(max_updates,1);
save_num = 1;
u_history(:,save_num) = u(:);

A = build_poisson_matrix(J, varepsilon, delta_x);
Dwx = zeros(J-1,1);
Dwx(1) = varepsilon(1)/delta_x/delta_x * u(1);
Dwx(J-1) = varepsilon(J)/delta_x/delta_x * u(J+1);

traditional_calls = 0;
nn_calls = 0;
guidance_used_count = 0;
guidance_accept_count = 0;
guidance_fallback_count = 0;
larger_damping_accept_count = 0;
smaller_damping_accept_count = 0;

for update_idx = 1:max_updates
    nx = dznd_k(m1,m2,m,J,VR,VL,b,V_L,h_bar,u,E_f,E_MAX,K_B,T);
    traditional_calls = traditional_calls + 1;
    source_history{update_idx} = 'traditional_nn_guided_damping';
    nx = real(nx(:));
    n_history(:,save_num) = nx(:);

    u_old = u;
    D1 = A*u(2:J) - q*q*NX(2:J) + q*q*nx(2:J) + Dwx;
    D2 = A - diag(q*q/K_B/T*nx(2:J));
    du = purse(D2,D1);
    du_history(:,save_num) = [0;du;0];

    if update_idx == 1
        base_damping = FirstDefaultDamping;
        candidates = FirstCandidateDampings;
    else
        base_damping = DefaultDamping;
        candidates = CandidateDampings;
    end
    candidates = unique([candidates(:); base_damping],'stable').';
    candidate_damping_history(update_idx,1:numel(candidates)) = candidates;
    base_damping_history(update_idx) = base_damping;

    base_step_residual = base_damping*max(abs(du))/q;
    use_guidance = isfinite(base_step_residual) && ...
        base_step_residual > GuidanceResidualThresholdFactor*error;

    selected_damping = base_damping;
    selected_candidate_idx = find(abs(candidates-base_damping) < 1e-12,1);

    if use_guidance
        guidance_used_count = guidance_used_count + 1;
        guide_used_history(update_idx) = true;

        scores = nan(1,numel(candidates));
        for cc = 1:numel(candidates)
            alpha = candidates(cc);
            u_trial = u_old;
            u_trial(2:J) = u_old(2:J) - alpha*du;

            nx_nn = predict_n_operator(u_trial,F0);
            nn_calls = nn_calls + 1;
            nx_nn = real(nx_nn(:));
            if ClipDensity
                nx_nn = max(nx_nn,DensityFloor);
            end

            scores(cc) = nn_poisson_residual(u_trial,nx_nn,A,Dwx,NX,J,q,K_B,T,ProbeDamping);
        end
        candidate_score_history(update_idx,1:numel(scores)) = scores;

        if isempty(selected_candidate_idx)
            selected_candidate_idx = 1;
        end
        base_score = scores(selected_candidate_idx);
        base_score_history(update_idx) = base_score;

        finite_scores = isfinite(scores);
        if any(finite_scores) && isfinite(base_score)
            finite_idx = find(finite_scores);
            [best_score,best_pos] = min(scores(finite_scores));
            best_idx = finite_idx(best_pos);
            best_damping = candidates(best_idx);

            if best_score <= GuideAcceptRatio*base_score
                selected_damping = best_damping;
                selected_candidate_idx = best_idx;
                guide_accepted_history(update_idx) = true;
                guidance_accept_count = guidance_accept_count + 1;
                if selected_damping > base_damping + 1e-12
                    larger_damping_accept_count = larger_damping_accept_count + 1;
                elseif selected_damping < base_damping - 1e-12
                    smaller_damping_accept_count = smaller_damping_accept_count + 1;
                end
            else
                guidance_fallback_count = guidance_fallback_count + 1;
            end
        else
            guidance_fallback_count = guidance_fallback_count + 1;
        end
    end

    selected_candidate_index_history(update_idx) = selected_candidate_idx;
    damping_history(update_idx) = selected_damping;
    u(2:J) = u_old(2:J) - selected_damping*du;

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
base_damping_history = base_damping_history(1:iteration_count);
guide_used_history = guide_used_history(1:iteration_count);
guide_accepted_history = guide_accepted_history(1:iteration_count);
selected_candidate_index_history = selected_candidate_index_history(1:iteration_count);
candidate_damping_history = candidate_damping_history(1:iteration_count,:);
candidate_score_history = candidate_score_history(1:iteration_count,:);
base_score_history = base_score_history(1:iteration_count);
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
strategy_diagnostics.strategy = 'nn_guided_damping';
strategy_diagnostics.iterations = iteration_count;
strategy_diagnostics.saved_updates = iteration_count;
strategy_diagnostics.traditional_calls = traditional_calls;
strategy_diagnostics.nn_calls = nn_calls;
strategy_diagnostics.final_residual = final_residual;
strategy_diagnostics.converged = converged;
strategy_diagnostics.break_reason = break_reason;
strategy_diagnostics.source_history = source_history;
strategy_diagnostics.residual_history = residual_history;
strategy_diagnostics.damping_history = damping_history;
strategy_diagnostics.base_damping_history = base_damping_history;
strategy_diagnostics.guide_used_history = guide_used_history;
strategy_diagnostics.guide_accepted_history = guide_accepted_history;
strategy_diagnostics.selected_candidate_index_history = selected_candidate_index_history;
strategy_diagnostics.candidate_damping_history = candidate_damping_history;
strategy_diagnostics.candidate_score_history = candidate_score_history;
strategy_diagnostics.base_score_history = base_score_history;
strategy_diagnostics.max_updates = max_updates;
strategy_diagnostics.tolerance = error;
strategy_diagnostics.DefaultDamping = DefaultDamping;
strategy_diagnostics.FirstDefaultDamping = FirstDefaultDamping;
strategy_diagnostics.CandidateDampings = CandidateDampings;
strategy_diagnostics.FirstCandidateDampings = FirstCandidateDampings;
strategy_diagnostics.GuideAcceptRatio = GuideAcceptRatio;
strategy_diagnostics.GuidanceResidualThresholdFactor = GuidanceResidualThresholdFactor;
strategy_diagnostics.ProbeDamping = ProbeDamping;
strategy_diagnostics.ClipDensity = ClipDensity;
strategy_diagnostics.DensityFloor = DensityFloor;
strategy_diagnostics.guidance_used_count = guidance_used_count;
strategy_diagnostics.guidance_accept_count = guidance_accept_count;
strategy_diagnostics.guidance_fallback_count = guidance_fallback_count;
strategy_diagnostics.larger_damping_accept_count = larger_damping_accept_count;
strategy_diagnostics.smaller_damping_accept_count = smaller_damping_accept_count;
strategy_diagnostics.gummel_time_sec = toc(gummel_timer);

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

function residual = nn_poisson_residual(u,nx,A,Dwx,NX,J,q,K_B,T,damping)
D1 = A*u(2:J) - q*q*NX(2:J) + q*q*nx(2:J) + Dwx;
D2 = A - diag(q*q/K_B/T*nx(2:J));
du = purse(D2,D1);
residual = damping*max(abs(du))/q;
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
