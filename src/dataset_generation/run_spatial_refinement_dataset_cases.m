function manifest = run_spatial_refinement_dataset_cases(cfg)
%RUN_SPATIAL_REFINEMENT_DATASET_CASES Run all configured traditional cases.

rng(cfg.RandomSeed);
rows = {};

for gf_idx = 1:numel(cfg.GridFactors)
    bcxs = cfg.GridFactors(gf_idx);
    grid_dir = fullfile(cfg.OutputRoot, sprintf('bcxs%d_dx%.6gnm', bcxs, 1/bcxs));
    if ~exist(grid_dir, 'dir')
        mkdir(grid_dir);
    end

    for ef_idx = 1:numel(cfg.EfValues)
        E_f = cfg.EfValues(ef_idx);
        device = build_stage2_refined_device(bcxs, E_f, cfg);
        ef_dir = fullfile(grid_dir, sprintf('Ef%.6f_IV', E_f));
        if ~exist(ef_dir, 'dir')
            mkdir(ef_dir);
        end

        U_b = cfg.Biases(:).';
        I_b = nan(numel(U_b),1);
        time_b = nan(numel(U_b),1);
        iter_b = nan(numel(U_b),1);
        conv_b = false(numel(U_b),1);

        u = [];
        prev_V_L = 0;
        fprintf('Grid bcxs=%d, dx=%.6g nm, Ef=%.6f, cases=%d\n', ...
            bcxs, device.delta_x, E_f, numel(U_b));

        for bi = 1:numel(U_b)
            bias = U_b(bi);
            V_L = -bias * device.q;

            if bi == 1 || ~cfg.UseBiasContinuation || isempty(u)
                u = make_bias_potential(device, V_L);
            else
                u = u + make_bias_potential(device, V_L - prev_V_L);
            end

            [u, J_b, diagnostics] = solve_training_bias_case(device, cfg, u, V_L, bias, bi, ef_dir);
            I_b(bi) = J_b;
            time_b(bi) = diagnostics.total_time_sec;
            iter_b(bi) = diagnostics.iterations;
            conv_b(bi) = diagnostics.converged;
            prev_V_L = V_L;

            rows(end+1,:) = {bcxs, device.delta_x, E_f, bias, bi, J_b, ...
                diagnostics.total_time_sec, diagnostics.iterations, ...
                diagnostics.final_residual, diagnostics.converged, ...
                diagnostics.outputuv_file}; %#ok<AGROW>
        end

        save(fullfile(ef_dir, sprintf('Newton_1_Ef%f_IV.mat', E_f)), ...
            'U_b', 'I_b', 'time_b', 'iter_b', 'conv_b', 'E_f', 'bcxs');
        save(fullfile(ef_dir, 'device_config.mat'), 'device', 'cfg');
    end
end

manifest = cell2table(rows, 'VariableNames', { ...
    'bcxs','delta_x_nm','E_f','bias_voltage','bias_index','current_density', ...
    'total_time_sec','iterations','final_residual','converged','outputuv_file'});
end
