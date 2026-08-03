function nx = predict_n_operator(u, nd_heavy, x_over_L)
%PREDICT_N_OPERATOR Predict electron density n(x) with the trained FNO.
%
% Minimal FNO adaptation of the original MLP strategy code: the strategy
% scripts, Gummel rules, and saving behavior are kept as copied from MLP.
% Only this neural density prediction entry point is switched to FNO.

persistent predictor np loaded_checkpoint

bridge_dir = fileparts(mfilename("fullpath"));
python_exe = "D:\Users\Administrator\anaconda3\envs\neuralops\python.exe";

fno_root = fullfile(bridge_dir, "..", "..", "..", "stage2_several_Ef_FNO");
candidate_paths = {
    fullfile(fno_root, "fno_n_operator_hparam_sweep_Nd", "overall_best_n_operator_full.pt")
    fullfile(fno_root, "fno_n_operator_runs_Nd", "best_n_operator_full.pt")
    fullfile(fno_root, "fno_sweep_smoke_test", "overall_best_n_operator_full.pt")
    "E:\REX\Research Issue\ai4sch\operater_learning\NEW\FNO_mainline\stage2_several_Ef_FNO\fno_n_operator_hparam_sweep_Nd\overall_best_n_operator_full.pt"
};

checkpoint_path = "";
for kk = 1:numel(candidate_paths)
    path_k = string(candidate_paths{kk});
    if isfile(path_k)
        [ok,attrs] = fileattrib(path_k);
        if ok
            checkpoint_path = string(attrs.Name);
        else
            checkpoint_path = path_k;
        end
        break;
    end
end
if checkpoint_path == ""
    error("predict_n_operator:checkpointNotFound", ...
        "No FNO n-operator checkpoint found in %s.", bridge_dir);
end

if isempty(predictor) || loaded_checkpoint ~= checkpoint_path
    pe = pyenv;
    if pe.Status == "NotLoaded"
        pyenv("Version", python_exe);
    end

    if count(py.sys.path, bridge_dir) == 0
        insert(py.sys.path, int32(0), bridge_dir);
    end

    bridge = py.importlib.import_module("n_operator_matlab_bridge");
    bridge = py.importlib.reload(bridge);
    predictor = bridge.make_predictor(checkpoint_path, "auto");
    np = py.importlib.import_module("numpy");
    loaded_checkpoint = checkpoint_path;
    fprintf("Loaded FNO n-operator checkpoint: %s\n", checkpoint_path);
end

u_row = reshape(double(u), 1, []);
u_py = np.asarray(u_row, pyargs("dtype", "float32"));

has_nd = nargin >= 2 && ~isempty(nd_heavy);
has_x = nargin >= 3 && ~isempty(x_over_L);

if has_x
    x_row = reshape(double(x_over_L), 1, []);
    x_py = np.asarray(x_row, pyargs("dtype", "float32"));
end

if has_nd && has_x
    n_py = predictor.predict(u_py, double(nd_heavy), x_py);
elseif has_nd
    n_py = predictor.predict(u_py, double(nd_heavy));
elseif has_x
    n_py = predictor.predict(u_py, py.None, x_py);
else
    n_py = predictor.predict(u_py);
end

nx = double(n_py);
nx = reshape(nx, size(u));
end
