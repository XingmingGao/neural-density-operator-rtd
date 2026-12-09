function build_density_dataset_from_generated_mat()
%BUILD_DENSITY_DATASET_FROM_GENERATED_MAT Convert generated .mat histories to .pt datasets.
% Run this after run_generate_spatial_refinement_training_data has produced
% a full run. The Python builder is copied from the existing Stage 2 path.

script_dir = fileparts(mfilename('fullpath'));
PYTHON_EXE = string(getenv('RTD_PYTHON'));
if strlength(PYTHON_EXE) == 0, PYTHON_EXE = "python"; end

latest_file = fullfile(script_dir, 'latest_mat_run_path.txt');
if ~isfile(latest_file)
    error('No latest_mat_run_path.txt found. Run run_generate_spatial_refinement_training_data first, or set input_root manually.');
end
input_root = strtrim(fileread(latest_file));
if ~isfolder(input_root)
    error('Generated MAT run folder does not exist: %s', input_root);
end

grid_dirs = dir(fullfile(input_root, 'bcxs*_dx*'));
if isempty(grid_dirs)
    error('No bcxs*_dx* grid folders found in %s.', input_root);
end

for gi = 1:numel(grid_dirs)
    grid_root = fullfile(grid_dirs(gi).folder, grid_dirs(gi).name);
    output_path = fullfile(grid_root, sprintf('density_dataset_Nd_%s.pt', grid_dirs(gi).name));
    file_glob = '**/NT1_Ef*_outputuv*.mat';
    cmd = sprintf('"%s" "%s" --input "%s" --file_glob "%s" --output "%s" --input_mode u_x_logNd --drop_last_step', ...
        PYTHON_EXE, fullfile(script_dir, 'build_density_dataset_ef.py'), grid_root, file_glob, output_path);

    fprintf('\nBuilding dataset for %s\n', grid_dirs(gi).name);
    fprintf('%s\n', cmd);
    status = system(cmd);
    if status ~= 0
        error('Dataset build failed for %s with status %d.', grid_root, status);
    end
end
end
