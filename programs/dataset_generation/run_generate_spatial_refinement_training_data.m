function run_generate_spatial_refinement_training_data()
%RUN_GENERATE_SPATIAL_REFINEMENT_TRAINING_DATA Generate refined-grid training trajectories.
%
% This program only runs the traditional Poisson-Schrodinger self-consistent
% solver and saves iteration histories for training the neural density
% operator. It does not train a model and does not read any .pt dataset.

MODE = "dx1_dense_ef";  % "smoke", "dx1_train", "dx1_dense_ef", "dx2_train"

script_dir = fileparts(mfilename('fullpath'));
cfg = make_spatial_refinement_config(MODE);
cfg.ScriptDir = script_dir;
cfg.StartTime = datetime('now');
cfg.RunTag = sprintf('%s_%s', char(MODE), datestr(cfg.StartTime, 'yyyymmdd_HHMMSS'));
cfg.OutputRoot = fullfile(script_dir, 'mat_runs', cfg.RunTag);

if ~exist(cfg.OutputRoot, 'dir')
    mkdir(cfg.OutputRoot);
end

diary_path = fullfile(cfg.OutputRoot, 'run_log.txt');
diary(diary_path);

try
    fprintf('Spatial refinement training-data generation\n');
    fprintf('MODE: %s\n', MODE);
    fprintf('OutputRoot: %s\n', cfg.OutputRoot);
    fprintf('GridFactors: %s\n', mat2str(cfg.GridFactors));
    fprintf('EfValues: %s\n', mat2str(cfg.EfValues));
    fprintf('Biases: %s\n', mat2str(cfg.Biases));
    fprintf('ComputeCurrent: %d\n', cfg.ComputeCurrent);
    fprintf('MaxUpdates: %d\n', cfg.MaxUpdates);
    fprintf('StartTime: %s\n\n', datestr(cfg.StartTime));

    save(fullfile(cfg.OutputRoot, 'generation_config.mat'), 'cfg');
    write_config_text(cfg, fullfile(cfg.OutputRoot, 'generation_config.txt'));
    write_latest_pointer(script_dir, cfg.OutputRoot);

    manifest = run_spatial_refinement_dataset_cases(cfg);
    writetable(manifest, fullfile(cfg.OutputRoot, 'generation_manifest.csv'));
    save(fullfile(cfg.OutputRoot, 'generation_manifest.mat'), 'manifest');

    fprintf('\nFinished spatial refinement generation.\n');
    fprintf('EndTime: %s\n', datestr(datetime('now')));
    fprintf('Manifest: %s\n', fullfile(cfg.OutputRoot, 'generation_manifest.csv'));
    fprintf('Next step: run build_density_dataset_from_generated_mat after you generate full data.\n');
    diary off;
catch ME
    fprintf(2, '\nGeneration failed: %s\n', ME.message);
    write_error_report(ME, fullfile(cfg.OutputRoot, 'error_report.txt'));
    diary off;
    rethrow(ME);
end
end

function write_config_text(cfg, path)
fid = fopen(path, 'w');
cleanup = onCleanup(@() fclose(fid));
fields = fieldnames(cfg);
for ii = 1:numel(fields)
    name = fields{ii};
    value = cfg.(name);
    if isnumeric(value) || islogical(value)
        text = mat2str(value);
    elseif isstring(value) || ischar(value)
        text = char(value);
    elseif isa(value, 'datetime')
        text = datestr(value);
    else
        text = evalc('disp(value)');
        text = strtrim(text);
    end
    fprintf(fid, '%s = %s\n', name, text);
end
end

function write_latest_pointer(script_dir, output_root)
fid = fopen(fullfile(script_dir, 'latest_mat_run_path.txt'), 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '%s\n', output_root);
end

function write_error_report(ME, path)
fid = fopen(path, 'w');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, 'Error: %s\n\n', ME.message);
for ii = 1:numel(ME.stack)
    fprintf(fid, '%s:%d in %s\n', ME.stack(ii).file, ME.stack(ii).line, ME.stack(ii).name);
end
end
