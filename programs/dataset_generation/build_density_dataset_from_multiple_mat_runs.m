function build_density_dataset_from_multiple_mat_runs()
%BUILD_DENSITY_DATASET_FROM_MULTIPLE_MAT_RUNS Merge several mat_runs into one .pt dataset.
%
% This builder is intended for cases such as merging dx1_train and
% dx1_dense_ef after they were generated in separate runs. It does not run
% the traditional solver, does not train a model, and only reads generated
% NT1_Ef*_outputuv*.mat trajectory files.

script_dir = fileparts(mfilename('fullpath'));
PYTHON_EXE = string(getenv('RTD_PYTHON'));
if strlength(PYTHON_EXE) == 0, PYTHON_EXE = "python"; end

% Option A, recommended for daily use:
% Leave RUN_DIRS empty and let the script pick the latest directory matching
% each pattern under mat_runs.
RUN_DIRS = {};
RUN_NAME_PATTERNS = ["dx1_train_*", "dx1_dense_ef_*"];

% Option B, explicit merge:
% Fill RUN_DIRS with full paths and set RUN_NAME_PATTERNS = strings(0,1).
% RUN_DIRS = {
%     fullfile(script_dir, 'mat_runs', 'dx1_train_20260616_223756')
%     fullfile(script_dir, 'mat_runs', 'dx1_dense_ef_20260616_222752')
% };
% RUN_NAME_PATTERNS = strings(0,1);

file_glob = '**/NT1_Ef*_outputuv*.mat';
input_mode = 'u_x_logNd';
drop_last_step = true;
train_frac = 0.70;
val_frac = 0.15;
seed = 42;

if isempty(RUN_DIRS)
    RUN_DIRS = find_latest_runs_by_pattern(fullfile(script_dir, 'mat_runs'), RUN_NAME_PATTERNS);
end
RUN_DIRS = normalize_run_dirs(RUN_DIRS);

if numel(RUN_DIRS) < 2
    error('At least two mat_runs folders are expected for merging. Found %d.', numel(RUN_DIRS));
end

timestamp = datestr(datetime('now'), 'yyyymmdd_HHMMSS');
output_root = fullfile(script_dir, 'merged_datasets', ['merge_' timestamp]);
if ~exist(output_root, 'dir')
    mkdir(output_root);
end

diary_path = fullfile(output_root, 'merge_log.txt');
diary(diary_path);

try
    fprintf('Merged density-dataset builder\n');
    fprintf('OutputRoot: %s\n', output_root);
    fprintf('Input run folders:\n');
    for i = 1:numel(RUN_DIRS)
        fprintf('  %02d: %s\n', i, RUN_DIRS{i});
    end
    fprintf('FileGlob: %s\n', file_glob);
    fprintf('InputMode: %s\n', input_mode);
    fprintf('DropLastStep: %d\n', drop_last_step);
    fprintf('Seed: %d\n\n', seed);

    grid_names = find_common_grid_names(RUN_DIRS);
    if isempty(grid_names)
        error('No bcxs*_dx* grid folders were found in the selected run folders.');
    end

    save(fullfile(output_root, 'merge_config.mat'), ...
        'RUN_DIRS', 'RUN_NAME_PATTERNS', 'file_glob', 'input_mode', ...
        'drop_last_step', 'train_frac', 'val_frac', 'seed', 'output_root');
    write_merge_config_text(fullfile(output_root, 'merge_config.txt'), ...
        RUN_DIRS, RUN_NAME_PATTERNS, file_glob, input_mode, drop_last_step, ...
        train_frac, val_frac, seed, output_root);

    outputs = strings(numel(grid_names), 1);
    for gi = 1:numel(grid_names)
        grid_name = grid_names{gi};
        grid_roots = {};
        for ri = 1:numel(RUN_DIRS)
            candidate = fullfile(RUN_DIRS{ri}, grid_name);
            if isfolder(candidate)
                grid_roots{end+1,1} = candidate; %#ok<AGROW>
            end
        end

        if numel(grid_roots) < 2
            fprintf('Skipping %s: only %d run folder has this grid.\n', grid_name, numel(grid_roots));
            continue;
        end

        grid_output_root = fullfile(output_root, grid_name);
        if ~exist(grid_output_root, 'dir')
            mkdir(grid_output_root);
        end
        output_path = fullfile(grid_output_root, sprintf('density_dataset_Nd_merged_%s.pt', grid_name));
        outputs(gi) = string(output_path);

        cmd = build_python_command(PYTHON_EXE, ...
            fullfile(script_dir, 'build_density_dataset_ef_multi.py'), ...
            grid_roots, file_glob, output_path, input_mode, drop_last_step, ...
            train_frac, val_frac, seed);

        fprintf('\nBuilding merged dataset for %s\n', grid_name);
        fprintf('%s\n', cmd);
        status = system(cmd);
        if status ~= 0
            error('Merged dataset build failed for %s with status %d.', grid_name, status);
        end
    end

    latest_file = fullfile(script_dir, 'latest_merged_dataset_path.txt');
    write_text_file(latest_file, output_root);
    save(fullfile(output_root, 'merge_outputs.mat'), 'outputs', 'grid_names', 'RUN_DIRS', 'output_root');

    fprintf('\nFinished merged dataset build.\n');
    fprintf('OutputRoot: %s\n', output_root);
    fprintf('LatestMergedPathFile: %s\n', latest_file);
    diary off;
catch ME
    write_error_report(ME, fullfile(output_root, 'merge_error_report.txt'));
    diary off;
    rethrow(ME);
end
end

function run_dirs = find_latest_runs_by_pattern(mat_runs_root, patterns)
if ~isfolder(mat_runs_root)
    error('mat_runs folder does not exist: %s', mat_runs_root);
end

run_dirs = {};
for pi = 1:numel(patterns)
    matches = dir(fullfile(mat_runs_root, char(patterns(pi))));
    matches = matches([matches.isdir]);
    matches = matches(~ismember({matches.name}, {'.','..'}));
    if isempty(matches)
        error('No mat_runs folder matches pattern: %s', patterns(pi));
    end
    [~, newest_idx] = max([matches.datenum]);
    run_dirs{end+1,1} = fullfile(matches(newest_idx).folder, matches(newest_idx).name); %#ok<AGROW>
end
end

function run_dirs = normalize_run_dirs(run_dirs)
if isstring(run_dirs)
    run_dirs = cellstr(run_dirs(:));
elseif ischar(run_dirs)
    run_dirs = {run_dirs};
else
    run_dirs = run_dirs(:);
end

for i = 1:numel(run_dirs)
    if ~isfolder(run_dirs{i})
        error('Input run folder does not exist: %s', run_dirs{i});
    end
end
run_dirs = unique(run_dirs, 'stable');
end

function grid_names = find_common_grid_names(run_dirs)
grid_names = {};
for ri = 1:numel(run_dirs)
    grid_dirs = dir(fullfile(run_dirs{ri}, 'bcxs*_dx*'));
    grid_dirs = grid_dirs([grid_dirs.isdir]);
    for gi = 1:numel(grid_dirs)
        grid_names{end+1,1} = grid_dirs(gi).name; %#ok<AGROW>
    end
end
grid_names = unique(grid_names, 'stable');
end

function cmd = build_python_command(python_exe, script_path, input_roots, file_glob, ...
    output_path, input_mode, drop_last_step, train_frac, val_frac, seed)
quoted_inputs = strings(numel(input_roots), 1);
for i = 1:numel(input_roots)
    quoted_inputs(i) = """" + string(input_roots{i}) + """";
end

cmd = sprintf('"%s" "%s" --input %s --file_glob "%s" --output "%s" --input_mode %s --train_frac %.12g --val_frac %.12g --seed %d', ...
    python_exe, script_path, strjoin(quoted_inputs, ' '), file_glob, output_path, ...
    input_mode, train_frac, val_frac, seed);
if drop_last_step
    cmd = [cmd ' --drop_last_step'];
end
end

function write_merge_config_text(path, run_dirs, patterns, file_glob, input_mode, ...
    drop_last_step, train_frac, val_frac, seed, output_root)
fid = fopen(path, 'w');
if fid < 0
    error('Cannot write config text: %s', path);
end
cleanup = onCleanup(@() fclose(fid));

fprintf(fid, 'OutputRoot: %s\n', output_root);
fprintf(fid, 'RunNamePatterns: %s\n', strjoin(patterns, ', '));
fprintf(fid, 'InputRunFolders:\n');
for i = 1:numel(run_dirs)
    fprintf(fid, '  %02d: %s\n', i, run_dirs{i});
end
fprintf(fid, 'FileGlob: %s\n', file_glob);
fprintf(fid, 'InputMode: %s\n', input_mode);
fprintf(fid, 'DropLastStep: %d\n', drop_last_step);
fprintf(fid, 'TrainFrac: %.12g\n', train_frac);
fprintf(fid, 'ValFrac: %.12g\n', val_frac);
fprintf(fid, 'Seed: %d\n', seed);
end

function write_text_file(path, text)
fid = fopen(path, 'w');
if fid < 0
    error('Cannot write text file: %s', path);
end
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '%s\n', text);
end

function write_error_report(ME, path)
fid = fopen(path, 'w');
if fid < 0
    return;
end
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, 'Error: %s\n\n', ME.message);
for k = 1:numel(ME.stack)
    fprintf(fid, '#%d %s line %d\n', k, ME.stack(k).file, ME.stack(k).line);
end
end
