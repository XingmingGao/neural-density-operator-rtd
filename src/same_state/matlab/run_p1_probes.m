function run_p1_probes(max_conditions, output_folder_name)
%RUN_P1_PROBES Evaluate paired Poisson steps on identical stored states.

if nargin < 1 || isempty(max_conditions)
    max_conditions = inf;
end
if nargin < 2 || isempty(output_folder_name)
    output_folder_name = 'raw_results';
end

matlab_dir = fileparts(mfilename("fullpath"));
p1_root = fileparts(fileparts(matlab_dir));
input_dir = fullfile(p1_root, "intermediate");
output_dir = fullfile(p1_root, output_folder_name);
if ~isfolder(output_dir)
    mkdir(output_dir);
end
existing = dir(fullfile(output_dir, "p1_probe_*.mat"));
if ~isempty(existing)
    error("run_p1_probes:outputNotEmpty", ...
        "P1 output folder is not empty: %s", output_dir);
end

input_files = dir(fullfile(input_dir, "predictions_*.mat"));
[~, order] = sort({input_files.name});
input_files = input_files(order);
condition_count = min(numel(input_files), max_conditions);
if condition_count == 0
    error("run_p1_probes:noInput", "No prediction MAT files found.");
end

replay_tolerance = 1e-10;
run_id = 'P1_SAME_STATE_POISSON_PROBE_20260730';
for condition_index = 1:condition_count
    input_path = fullfile(input_files(condition_index).folder, ...
        input_files(condition_index).name);
    prediction_data = load(input_path);
    source_mat = char(prediction_data.source_mat);
    source_data = load(source_mat);
    device = build_device(source_data.V_L);

    state_columns_1based = double( ...
        prediction_data.state_columns_1based(:)).';
    normalized_state_position = double( ...
        prediction_data.normalized_state_position(:)).';
    u_states = double(prediction_data.u_states);
    n_traditional = double(prediction_data.n_traditional);
    u_next_stored = double(prediction_data.u_next_stored);
    du_next_stored = double(prediction_data.du_next_stored);
    alpha_current = double(prediction_data.alpha_current(:)).';
    alpha_next = double(prediction_data.alpha_next(:)).';
    n_predictions = double(prediction_data.n_predictions);
    model_names = reshape(prediction_data.model_names, 1, []);
    checkpoint_paths = reshape(prediction_data.checkpoint_paths, 1, []);
    checkpoint_sha256 = reshape( ...
        prediction_data.checkpoint_sha256, 1, []);
    source_mat_sha256 = char(prediction_data.source_mat_sha256);
    E_f = double(prediction_data.Ef);
    bias_index = double(prediction_data.bias_index);
    bias_voltage = double(prediction_data.bias_voltage);

    state_count = numel(state_columns_1based);
    model_count = numel(model_names);
    n_points = size(u_states, 1);
    u_next_traditional = zeros(n_points, state_count);
    du_current_traditional = zeros(n_points, state_count);
    replay_max_abs = zeros(state_count, 1);
    replay_rel_l2 = zeros(state_count, 1);
    immediate_step_residual_traditional = zeros(state_count, 1);
    raw_fixed_point_defect_after_traditional = zeros(state_count, 1);
    damped_exact_residual_after_traditional = zeros(state_count, 1);

    u_next_nn = zeros(n_points, state_count, model_count);
    du_current_nn = zeros(n_points, state_count, model_count);
    n_exact_at_u_next_nn = zeros(n_points, state_count, model_count);
    du_exact_after_nn = zeros(n_points, state_count, model_count);
    density_rel_l2 = nan(state_count, model_count);
    charge_rel_error = nan(state_count, model_count);
    potential_next_rel_l2 = nan(state_count, model_count);
    potential_next_max_abs_over_q = nan(state_count, model_count);
    immediate_step_residual_nn = nan(state_count, model_count);
    raw_fixed_point_defect_after_nn = nan(state_count, model_count);
    damped_exact_residual_after_nn = nan(state_count, model_count);
    residual_amplification_ratio = nan(state_count, model_count);
    density_to_potential_transfer_ratio = nan(state_count, model_count);
    probe_finite = false(state_count, model_count);

    for state_index = 1:state_count
        u_k = u_states(:, state_index);
        n_exact = n_traditional(:, state_index);
        [u_traditional, du_traditional] = poisson_step( ...
            u_k, n_exact, alpha_current(state_index), ...
            source_data.NX, device);
        u_next_traditional(:, state_index) = u_traditional;
        du_current_traditional(:, state_index) = du_traditional;
        replay_difference = u_traditional - ...
            u_next_stored(:, state_index);
        replay_max_abs(state_index) = max(abs(replay_difference));
        replay_rel_l2(state_index) = norm(replay_difference) / ...
            max(norm(u_next_stored(:, state_index)), 1e-30);
        if replay_max_abs(state_index) > replay_tolerance
            error("run_p1_probes:exactReplayFailed", ...
                "Exact replay failed for Ef=%0.6f bias=%d state=%d: %g", ...
                E_f, bias_index, state_columns_1based(state_index), ...
                replay_max_abs(state_index));
        end
        immediate_step_residual_traditional(state_index) = ...
            max(abs(alpha_current(state_index) * du_traditional)) / ...
            device.q;
        raw_fixed_point_defect_after_traditional(state_index) = ...
            max(abs(du_next_stored(:, state_index))) / device.q;
        damped_exact_residual_after_traditional(state_index) = ...
            max(abs(alpha_next(state_index) * ...
            du_next_stored(:, state_index))) / device.q;

        for model_index = 1:model_count
            n_nn = n_predictions(:, state_index, model_index);
            [next_nn, du_nn] = poisson_step( ...
                u_k, n_nn, alpha_current(state_index), ...
                source_data.NX, device);
            u_next_nn(:, state_index, model_index) = next_nn;
            du_current_nn(:, state_index, model_index) = du_nn;

            n_after_nn = dznd_k( ...
                device.m1, device.m2, device.m, device.J, ...
                device.VR, device.VL, device.b, source_data.V_L, ...
                device.h_bar, next_nn, E_f, device.E_max, ...
                device.K_B, device.T);
            n_after_nn = real(n_after_nn(:));
            n_exact_at_u_next_nn(:, state_index, model_index) = ...
                n_after_nn;
            [~, du_after_nn] = poisson_step( ...
                next_nn, n_after_nn, alpha_next(state_index), ...
                source_data.NX, device);
            du_exact_after_nn(:, state_index, model_index) = ...
                du_after_nn;

            density_rel_l2(state_index, model_index) = ...
                norm(n_nn - n_exact) / max(norm(n_exact), 1e-30);
            charge_rel_error(state_index, model_index) = ...
                abs(sum(n_nn) - sum(n_exact)) / ...
                max(abs(sum(n_exact)), 1e-30);
            potential_difference = next_nn - u_traditional;
            potential_next_rel_l2(state_index, model_index) = ...
                norm(potential_difference) / ...
                max(norm(u_traditional), 1e-30);
            potential_next_max_abs_over_q(state_index, model_index) = ...
                max(abs(potential_difference)) / device.q;
            immediate_step_residual_nn(state_index, model_index) = ...
                max(abs(alpha_current(state_index) * du_nn)) / ...
                device.q;
            raw_fixed_point_defect_after_nn(state_index, model_index) = ...
                max(abs(du_after_nn)) / device.q;
            damped_exact_residual_after_nn(state_index, model_index) = ...
                max(abs(alpha_next(state_index) * du_after_nn)) / ...
                device.q;
            residual_amplification_ratio(state_index, model_index) = ...
                damped_exact_residual_after_nn(state_index, model_index) / ...
                max(damped_exact_residual_after_traditional(state_index), ...
                1e-30);
            density_to_potential_transfer_ratio(state_index, model_index) = ...
                norm(potential_difference) / ...
                max(norm(n_nn - n_exact), 1e-30);
            probe_finite(state_index, model_index) = ...
                all(isfinite(n_nn)) && all(isfinite(next_nn)) && ...
                all(isfinite(n_after_nn)) && ...
                all(isfinite(du_after_nn));
        end
    end

    timestamp = char(datetime("now", ...
        "Format", "yyyy-MM-dd'T'HH:mm:ss"));
    matlab_version = version;
    output_path = fullfile(output_dir, sprintf( ...
        "p1_probe_Ef%0.6f_bias%02d.mat", E_f, bias_index));
    save(output_path, ...
        'run_id','timestamp','matlab_version','input_path', ...
        'source_mat','source_mat_sha256','E_f','bias_index', ...
        'bias_voltage','state_columns_1based', ...
        'normalized_state_position','model_names','checkpoint_paths', ...
        'checkpoint_sha256','u_states','n_traditional','n_predictions', ...
        'u_next_stored','u_next_traditional','u_next_nn', ...
        'du_current_traditional','du_current_nn', ...
        'n_exact_at_u_next_nn','du_exact_after_nn','alpha_current', ...
        'alpha_next','replay_max_abs','replay_rel_l2', ...
        'immediate_step_residual_traditional', ...
        'immediate_step_residual_nn', ...
        'raw_fixed_point_defect_after_traditional', ...
        'raw_fixed_point_defect_after_nn', ...
        'damped_exact_residual_after_traditional', ...
        'damped_exact_residual_after_nn','density_rel_l2', ...
        'charge_rel_error','potential_next_rel_l2', ...
        'potential_next_max_abs_over_q', ...
        'residual_amplification_ratio', ...
        'density_to_potential_transfer_ratio','probe_finite');
    fprintf([ ...
        'Completed P1 condition %d/%d: Ef=%0.6f bias=%02d ' ...
        'states=%d models=%d replay_max=%g\n'], ...
        condition_index, condition_count, E_f, bias_index, ...
        state_count, model_count, max(replay_max_abs));
end
end

function device = build_device(V_L)
nm = 1;
h_bar = 1.05467;
ev = 1.60218;
q = 1.60218;
me = 9.10938;
K_B = 1.380650524e-4;
T = 300;
epsilon = 0.08854187817;
sl = 0.3;
bcxs = 1;
delta_x = 1 / bcxs * nm;
J = 135 * bcxs;
J1 = 60 * bcxs + 1;
J2 = 65 * bcxs + 1;
J3 = 70 * bcxs + 1;
J4 = 75 * bcxs + 1;
m = 0.067 * me * ones(J, 1);
m1 = 0.067 * me;
m2 = 0.067 * me;
varepsilon = 11.4 * epsilon * ones(J + 1, 1);
V_intal = zeros(J + 1, 1);
VL_intal = zeros(J + 1, 1);
VR_intal = zeros(J + 1, 1);
for j = 1:J+1
    if (j < J2) && (j > J1)
        V_intal(j) = sl * ev;
    elseif (j < J4) && (j > J3)
        V_intal(j) = sl * ev;
    end
end
for j = 1:J+1
    if (j ~= J1) && (j ~= J2) && (j ~= J3) && (j ~= J4)
        VL_intal(j) = V_intal(j);
        VR_intal(j) = V_intal(j);
    end
end
VL_intal(J1) = 0 * ev;
VR_intal(J1) = sl * ev;
VL_intal(J2) = sl * ev;
VR_intal(J2) = 0 * ev;
VL_intal(J3) = 0 * ev;
VR_intal(J3) = sl * ev;
VL_intal(J4) = sl * ev;
VR_intal(J4) = 0 * ev;
b = (1:J).' * delta_x;

device = struct();
device.h_bar = h_bar;
device.q = q;
device.K_B = K_B;
device.T = T;
device.delta_x = delta_x;
device.J = J;
device.m = m;
device.m1 = m1;
device.m2 = m2;
device.varepsilon = varepsilon;
device.VR = VR_intal;
device.VL = VL_intal;
device.b = b;
device.V_L = V_L;
device.E_max = (0.5 + 1i * 1e-10) * ev;
device.A = build_poisson_matrix(J, varepsilon, delta_x);
end

function [u_next, du_full] = poisson_step(u, n, alpha, NX, device)
J = device.J;
Dwx = zeros(J - 1, 1);
Dwx(1) = device.varepsilon(1) / ...
    device.delta_x^2 * u(1);
Dwx(J - 1) = device.varepsilon(J) / ...
    device.delta_x^2 * u(J + 1);
D1 = device.A * u(2:J) - device.q^2 * NX(2:J) + ...
    device.q^2 * n(2:J) + Dwx;
D2 = device.A - diag( ...
    device.q^2 / (device.K_B * device.T) * n(2:J));
du = purse(D2, D1);
du_full = [0; du; 0];
u_next = u;
u_next(2:J) = u(2:J) - alpha * du;
end

function A = build_poisson_matrix(J, varepsilon, delta_x)
A = zeros(J - 1, J - 1);
for j = 1:J-1
    if j == 1
        A(j,j) = -varepsilon(j+1) / delta_x^2 - ...
            varepsilon(j) / delta_x^2;
        A(j,j+1) = varepsilon(j+1) / delta_x^2;
    elseif j == J-1
        A(j,j-1) = varepsilon(j) / delta_x^2;
        A(j,j) = -varepsilon(j) / delta_x^2 - ...
            varepsilon(j+1) / delta_x^2;
    else
        A(j,j-1) = varepsilon(j) / delta_x^2;
        A(j,j) = -varepsilon(j) / delta_x^2 - ...
            varepsilon(j+1) / delta_x^2;
        A(j,j+1) = varepsilon(j+1) / delta_x^2;
    end
end
end
